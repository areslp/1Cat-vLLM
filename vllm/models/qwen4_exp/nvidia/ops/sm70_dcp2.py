# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SM70 fused DCP=2 Q-exchange and LSE-combine+gate for Host-KV DCP=2.

Uses direct 2-GPU NVLink P2P when available, and falls back to a NUMA-local
pinned-host SHM transport (dcp2_host_*) on PCIe hosts without peer access.
"""

import importlib
import os
import uuid

import torch
import torch.distributed as dist

from vllm.distributed.parallel_state import in_the_same_node_as
from vllm.logger import init_logger
from vllm.platforms import current_platform

logger = init_logger(__name__)

DCP2_MAX_M = 64
DCP2_HOST_MAX_M = max(1, min(256, int(os.environ.get("VLLM_SM70_DCP2_HOST_MAX_M", "256"))))
DCP2_H_LOCAL = 6
DCP2_DIM = 256
# Double-buffered uint2 (8B) ping-pong exchange slots per rank (NVLink P2P).
_Q_SLOT_WORDS = DCP2_MAX_M * DCP2_H_LOCAL * (DCP2_DIM // 2)
_O_SLOT_WORDS = DCP2_MAX_M * DCP2_H_LOCAL * (DCP2_DIM + 1)
_Q_BYTES = 2 * _Q_SLOT_WORDS * 8
_O_BYTES = 2 * _O_SLOT_WORDS * 8


class Sm70Dcp2Runtime:
    """Direct 2-GPU NVLink P2P or NUMA-local Host-SHM buffers for DCP=2 QSA."""

    def __init__(self, device: torch.device):
        from vllm.distributed import get_dcp_group
        from vllm.distributed.device_communicators.custom_all_reduce import (
            CustomAllreduce,
        )

        self.reason: str | None = None
        self.backend: str = "none"
        self.max_m: int = DCP2_MAX_M
        self._host_handle: int | None = None

        if not current_platform.is_device_capability(70):
            self.reason = "requires_SM70"
            return
        dcp = get_dcp_group()
        if dcp.world_size != 2:
            self.reason = "requires_dcp2"
            return

        group = dcp.cpu_group
        self.dcp_rank = int(dcp.rank_in_group)
        peer_rank = 1 - self.dcp_rank
        local_dev = device.index

        # 1. Try direct NVLink P2P first (unless disabled via env).
        nvlink_ready = False
        if os.environ.get("VLLM_SM70_DCP2_FORCE_HOST", "0") != "1":
            try:
                importlib.import_module("vllm._sm70_qsa_device_C")
                has_nvlink_ops = (
                    hasattr(torch.ops.vllm_sm70_qsa_device, "dcp2_q_prep")
                    and hasattr(torch.ops.vllm_sm70_qsa_device, "dcp2_combine_gate")
                    and hasattr(torch.ops._C, "sm70_ring_native_peer_atomics")
                )
            except ImportError:
                has_nvlink_ops = False

            if has_nvlink_ops:
                import pynvml

                uuids = ["", ""]
                dist.all_gather_object(
                    uuids, current_platform.get_device_uuid(local_dev), group=group
                )
                visible = {
                    current_platform.get_device_uuid(i): i
                    for i in range(torch.accelerator.device_count())
                }
                ok = False
                peer_dev = -1
                if uuids[peer_rank] in visible:
                    peer_dev = visible[uuids[peer_rank]]
                    pynvml.nvmlInit()
                    try:
                        h_local = pynvml.nvmlDeviceGetHandleByUUID(uuids[self.dcp_rank])
                        h_peer = pynvml.nvmlDeviceGetHandleByUUID(uuids[peer_rank])
                        nvlink_ok = (
                            pynvml.nvmlDeviceGetP2PStatus(
                                h_local, h_peer, pynvml.NVML_P2P_CAPS_INDEX_NVLINK
                            )
                            == pynvml.NVML_P2P_STATUS_OK
                        )
                    finally:
                        pynvml.nvmlShutdown()
                    ok = bool(
                        nvlink_ok
                        and torch.ops._C.sm70_ring_native_peer_atomics(
                            local_dev, peer_dev
                        )
                    )
                admitted = [False, False]
                dist.all_gather_object(admitted, ok, group=group)
                if all(admitted):
                    total = _Q_BYTES + _O_BYTES
                    with torch.accelerator.device_index(local_dev):
                        pointers = CustomAllreduce.create_shared_buffer(
                            total, group=group, peer_ranks={0, 1}
                        )
                        self._pointers = pointers
                        self.my_q_ptr = int(pointers[self.dcp_rank])
                        self.peer_q_ptr = int(pointers[peer_rank])
                        self.my_o_ptr = self.my_q_ptr + _Q_BYTES
                        self.peer_o_ptr = self.peer_q_ptr + _Q_BYTES
                        self.q_seq = torch.zeros(2, dtype=torch.int32, device=device)
                        self.o_seq = torch.zeros(2, dtype=torch.int32, device=device)
                        self.gathered_q = torch.empty(
                            (DCP2_MAX_M, 2 * DCP2_H_LOCAL, DCP2_DIM),
                            dtype=torch.float16,
                            device=device,
                        )
                        self.local_positions = torch.empty(
                            (DCP2_MAX_M,), dtype=torch.int64, device=device
                        )
                        self.local_lengths = torch.empty(
                            (128,), dtype=torch.int32, device=device
                        )
                        torch.accelerator.synchronize()
                    dist.barrier(group=group)
                    self.backend = "nvlink"
                    self.max_m = DCP2_MAX_M
                    nvlink_ready = True
                    logger.info_once(
                        "SM70 NVLink P2P fused DCP=2 Q-exchange & LSE-combine+gate "
                        "enabled (dcp_rank=%d, local_dev=%d, peer_dev=%d).",
                        self.dcp_rank,
                        local_dev,
                        peer_dev,
                    )

        if nvlink_ready:
            return

        # 2. Fallback: NUMA-local pinned Host-SHM DCP=2 transport (for PCIe V100).
        if os.environ.get("VLLM_SM70_DCP2_HOST", "1") == "0":
            self.reason = "host_dcp2_disabled_by_env"
            return
        host_ops = (
            "dcp2_host_open",
            "dcp2_host_close",
            "dcp2_host_q_prep",
            "dcp2_host_combine_gate",
        )
        missing = [op for op in host_ops if not hasattr(torch.ops._C, op)]
        if missing:
            self.reason = "host_dcp2_ops_missing:" + ",".join(missing)
            return
        same_node = in_the_same_node_as(group, source_rank=0)
        if len(same_node) != 2 or not all(same_node):
            self.reason = "not_in_the_same_node"
            return

        paths = [f"/dev/shm/vllm_dcp2_host_{uuid.uuid4().hex}"]
        dist.broadcast_object_list(
            paths, src=dist.get_global_rank(group, 0), group=group
        )
        with torch.accelerator.device_index(local_dev):
            for r in range(2):
                if self.dcp_rank == r:
                    self._host_handle = torch.ops._C.dcp2_host_open(
                        paths[0], self.dcp_rank, DCP2_HOST_MAX_M
                    )
                dist.barrier(group=group)
            self.gathered_q = torch.empty(
                (DCP2_HOST_MAX_M, 2 * DCP2_H_LOCAL, DCP2_DIM),
                dtype=torch.float16,
                device=device,
            )
            self.local_positions = torch.empty(
                (DCP2_HOST_MAX_M,), dtype=torch.int64, device=device
            )
            self.local_lengths = torch.empty(
                (256,), dtype=torch.int32, device=device
            )
            torch.accelerator.synchronize()
        dist.barrier(group=group)
        if self.dcp_rank == 0:
            try:
                os.unlink(paths[0])
            except FileNotFoundError:
                pass
        self.backend = "host_shm"
        self.max_m = DCP2_HOST_MAX_M
        logger.info_once(
            "SM70 Host-SHM fused DCP=2 Q-exchange & LSE-combine+gate enabled "
            "(dcp_rank=%d, local_dev=%d, max_m=%d).",
            self.dcp_rank,
            local_dev,
            self.max_m,
        )

    @property
    def enabled(self) -> bool:
        return self.reason is None

    def q_prep(
        self,
        query: torch.Tensor,
        positions: torch.Tensor,
        lengths: torch.Tensor,
        interleave: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        m = query.shape[0]
        b = lengths.shape[0]
        gq = self.gathered_q[:m]
        lp = self.local_positions[:m]
        ll = self.local_lengths[:b]
        if self.backend == "host_shm":
            assert self._host_handle is not None
            torch.ops._C.dcp2_host_q_prep(
                query,
                gq,
                positions.contiguous(),
                lengths.contiguous(),
                lp,
                ll,
                self._host_handle,
                int(interleave),
            )
        else:
            torch.ops.vllm_sm70_qsa_device.dcp2_q_prep(
                query,
                gq,
                positions.contiguous(),
                lengths.contiguous(),
                lp,
                ll,
                self.my_q_ptr,
                self.peer_q_ptr,
                self.q_seq,
                self.dcp_rank,
                int(interleave),
            )
        return gq, lp, ll

    def combine_gate(
        self,
        partial_output: torch.Tensor,
        partial_lse: torch.Tensor,
        gate: torch.Tensor,
        output: torch.Tensor,
    ) -> None:
        if self.backend == "host_shm":
            assert self._host_handle is not None
            torch.ops._C.dcp2_host_combine_gate(
                partial_output,
                partial_lse,
                gate,
                output,
                self._host_handle,
            )
        else:
            torch.ops.vllm_sm70_qsa_device.dcp2_combine_gate(
                partial_output,
                partial_lse,
                gate,
                output,
                self.my_o_ptr,
                self.peer_o_ptr,
                self.o_seq,
                self.dcp_rank,
            )


_DCP2_RUNTIME: Sm70Dcp2Runtime | None = None


def get_sm70_dcp2_runtime(device: torch.device) -> Sm70Dcp2Runtime:
    global _DCP2_RUNTIME
    if _DCP2_RUNTIME is None:
        _DCP2_RUNTIME = Sm70Dcp2Runtime(device)
    return _DCP2_RUNTIME
