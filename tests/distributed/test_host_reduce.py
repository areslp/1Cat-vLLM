# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The host-memory two-rank all-reduce gives NCCL's bits, eagerly and in a graph."""

import os

import pytest
import torch
try:
    import vllm._C  # noqa: F401
except Exception:
    pass
import torch.distributed as dist
import torch.multiprocessing as mp

from vllm.distributed.device_communicators.host_reduce import (
    HostReduceCommunicator,
)

SIZES = [8, 4096, 5120, 3 * 5120, 8 * 5120, 131072]


def _worker(rank: int, port: int, failures) -> None:
    os.environ["NCCL_P2P_DISABLE"] = "1"
    torch.accelerator.set_device_index(rank)
    device = torch.device("cuda", rank)
    init = f"tcp://127.0.0.1:{port}"
    dist.init_process_group("nccl", init_method=init, rank=rank, world_size=2)
    cpu_group = dist.new_group(backend="gloo")
    comm = HostReduceCommunicator(cpu_group, device, "tp:0")
    try:
        assert comm.status["enabled"], comm.status
        generator = torch.Generator(device=device).manual_seed(1234 + rank)
        for size in SIZES:
            for _ in range(3):
                x = torch.randn(size, generator=generator, device=device)
                x = x.half()
                expected = x.clone()
                dist.all_reduce(expected)
                got = comm.all_reduce(x)
                assert got is not None
                assert torch.equal(got, expected), size
        static = torch.randn(5120, generator=generator, device=device).half()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            graph_out = comm.all_reduce(static)
        for _ in range(4):
            static.copy_(torch.randn(5120, device=device).half())
            expected = static.clone()
            dist.all_reduce(expected)
            graph.replay()
            torch.accelerator.synchronize()
            assert torch.equal(graph_out, expected)
        assert comm.all_reduce(torch.ones(3, device=device).half()) is None
        assert comm.all_reduce(torch.ones(8, device=device)) is None
    except Exception as exc:  # noqa: BLE001 - reported to the parent
        failures.put(f"rank {rank}: {exc!r}")
        raise
    finally:
        comm.close()
        dist.destroy_process_group()


@pytest.mark.skipif(
    torch.accelerator.device_count() < 2
    or not hasattr(torch.ops._C, "host_reduce_open"),
    reason="needs two GPUs and the native host all-reduce",
)
def test_host_reduce_matches_nccl():
    import socket

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    ctx = mp.get_context("spawn")
    failures = ctx.Queue()
    mp.spawn(_worker, args=(port, failures), nprocs=2, join=True)
    assert failures.empty()


def _worker4(rank: int, port: int, failures) -> None:
    os.environ["NCCL_P2P_DISABLE"] = "1"
    os.environ["VLLM_HOST_REDUCE_TP4"] = "1"
    os.environ["VLLM_HOST_REDUCE_MAX_BYTES"] = "524288"
    os.environ["VLLM_HOST_REDUCE_STRIPED_MIN_BYTES"] = "98304"
    torch.accelerator.set_device_index(rank)
    device = torch.device("cuda", rank)
    init = f"tcp://127.0.0.1:{port}"
    dist.init_process_group("nccl", init_method=init, rank=rank, world_size=4)
    cpu_group = dist.new_group(backend="gloo")
    comm = HostReduceCommunicator(cpu_group, device, "tp:0")
    try:
        assert comm.status["enabled"], comm.status
        assert comm.world_size == 4
        generator = torch.Generator(device=device).manual_seed(4321 + rank)
        for size in (2560, 6 * 2560, 48 * 2560, 72 * 2560):
            x = torch.randn(size, generator=generator, device=device).half()
            x2 = torch.randn(size, generator=generator, device=device).half()
            gathered = [torch.empty_like(x) for _ in range(4)]
            dist.all_gather(gathered, x)
            ref = (
                (gathered[0].float() + gathered[1].float())
                + (gathered[2].float() + gathered[3].float())
            ).half()
            got = comm.all_reduce(x)
            assert got is not None
            assert torch.equal(got, ref), f"mismatch size={size}"

            # Verify bit-identity across all 4 ranks
            got_all = [torch.empty_like(got) for _ in range(4)]
            dist.all_gather(got_all, got)
            for r in range(1, 4):
                assert torch.equal(got_all[0], got_all[r]), f"rank drift size={size}"

            # Verify fused sum2
            s_local = x + x2
            g_sum2 = [torch.empty_like(s_local) for _ in range(4)]
            dist.all_gather(g_sum2, s_local)
            ref2 = (
                (g_sum2[0].float() + g_sum2[1].float())
                + (g_sum2[2].float() + g_sum2[3].float())
            ).half()
            got2 = comm.all_reduce_sum2(x, x2)
            assert got2 is not None
            assert torch.equal(got2, ref2), f"sum2 mismatch size={size}"

        # CUDA graph capture + replay (both direct and striped sizes)
        for gsize in (6 * 2560, 48 * 2560):
            static = torch.randn(gsize, generator=generator, device=device).half()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                graph_out = comm.all_reduce(static)
            for _ in range(4):
                static.copy_(torch.randn(gsize, generator=generator, device=device).half())
                g_ref = [torch.empty_like(static) for _ in range(4)]
                dist.all_gather(g_ref, static)
                ref = (
                    (g_ref[0].float() + g_ref[1].float())
                    + (g_ref[2].float() + g_ref[3].float())
                ).half()
                graph.replay()
                torch.accelerator.synchronize()
                assert torch.equal(graph_out, ref), f"graph mismatch size={gsize}"
    except Exception as exc:  # noqa: BLE001
        failures.put(f"rank {rank}: {exc!r}")
        raise
    finally:
        comm.close()
        dist.destroy_process_group()


@pytest.mark.skipif(
    torch.accelerator.device_count() < 4
    or not hasattr(torch.ops._C, "host_reduce4_open"),
    reason="needs four GPUs and the native 4-rank host all-reduce",
)
def test_host_reduce4_matches_fp32_and_graph():
    import socket

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    ctx = mp.get_context("spawn")
    failures = ctx.Queue()
    mp.spawn(_worker4, args=(port, failures), nprocs=4, join=True)
    assert failures.empty()
