// SPDX-License-Identifier: Apache-2.0
// 2x2 NUMA-Local Full-Duplex Pipelined DMA + AVX2/F16C AllReduce v2
// for 4x V100-PCIE-32GB dual-socket hosts (Socket 0: ranks 0,1; Socket 1: ranks 2,3).
// Eliminates remote GPU PCIe-over-QPI, cuts cross-socket QPI traffic by 3x-4x,
// and uses hybrid spin-then-sleep helper threads (0% CPU during decode/idle).

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <fcntl.h>
#include <immintrin.h>
#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <torch/all.h>
#include <torch/library.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>

namespace {

constexpr int kSlots = 4;
constexpr size_t kMaxChunkBytes = 2 * 1024 * 1024;  // up to 2 MiB FP16 per pipeline slot

struct alignas(64) PaddedAtomic {
  std::atomic<uint64_t> v{0};
};

struct alignas(4096) SocketShm {
  PaddedAtomic d2h_done[kSlots][2];
  PaddedAtomic mid_done[kSlots][2];
  PaddedAtomic out_done[kSlots][2];
  PaddedAtomic h2d_done[kSlots][2];
  alignas(4096) uint16_t in_buf[kSlots][2][kMaxChunkBytes / 2];
  alignas(4096) uint16_t mid_f16[kSlots][kMaxChunkBytes / 2];
  alignas(4096) uint16_t out_buf[kSlots][kMaxChunkBytes / 2];
};

static void avx2_add2_f16_to_f16(const uint16_t* __restrict__ a,
                                 const uint16_t* __restrict__ b,
                                 uint16_t* __restrict__ dst,
                                 size_t s, size_t e) {
  size_t i = s;
  for (; i + 16 <= e; i += 16) {
    __m256 s0 = _mm256_add_ps(
        _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i))),
        _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i))));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i),
                     _mm256_cvtps_ph(s0, _MM_FROUND_TO_NEAREST_INT));
    __m256 s1 = _mm256_add_ps(
        _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i + 8))),
        _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i + 8))));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i + 8),
                     _mm256_cvtps_ph(s1, _MM_FROUND_TO_NEAREST_INT));
  }
  for (; i + 8 <= e; i += 8) {
    __m256 s0 = _mm256_add_ps(
        _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i))),
        _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i))));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i),
                     _mm256_cvtps_ph(s0, _MM_FROUND_TO_NEAREST_INT));
  }
  for (; i < e; ++i) {
    float fa = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(a[i])));
    float fb = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(b[i])));
    dst[i] = static_cast<uint16_t>(_mm_cvtsi128_si32(
        _mm_cvtps_ph(_mm_set_ss(fa + fb), _MM_FROUND_TO_NEAREST_INT)));
  }
}

static void avx2_add2_f16_to_f16_nt(const uint16_t* __restrict__ a,
                                    const uint16_t* __restrict__ b,
                                    uint16_t* __restrict__ dst,
                                    size_t s, size_t e) {
  size_t i = s;
  // Require 16-byte alignment for _mm_stream_si128; fallback to storeu if unaligned
  const bool aligned = ((reinterpret_cast<uintptr_t>(dst + i) & 15) == 0);
  if (aligned) {
    for (; i + 16 <= e; i += 16) {
      __m256 s0 = _mm256_add_ps(
          _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i))),
          _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i))));
      _mm_stream_si128(reinterpret_cast<__m128i*>(dst + i),
                       _mm256_cvtps_ph(s0, _MM_FROUND_TO_NEAREST_INT));
      __m256 s1 = _mm256_add_ps(
          _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i + 8))),
          _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i + 8))));
      _mm_stream_si128(reinterpret_cast<__m128i*>(dst + i + 8),
                       _mm256_cvtps_ph(s1, _MM_FROUND_TO_NEAREST_INT));
    }
    for (; i + 8 <= e; i += 8) {
      __m256 s0 = _mm256_add_ps(
          _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i))),
          _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i))));
      _mm_stream_si128(reinterpret_cast<__m128i*>(dst + i),
                       _mm256_cvtps_ph(s0, _MM_FROUND_TO_NEAREST_INT));
    }
    _mm_sfence();
  }
  for (; i < e; ++i) {
    float fa = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(a[i])));
    float fb = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(b[i])));
    dst[i] = static_cast<uint16_t>(_mm_cvtsi128_si32(
        _mm_cvtps_ph(_mm_set_ss(fa + fb), _MM_FROUND_TO_NEAREST_INT)));
  }
}

struct NumaPool {
  static constexpr int kHelpers = 4;          // 5 threads/rank = 10 cores/socket
  static constexpr int kHotSpinIters = 800000; // ~8-15 ms hot spin across prefill layer gaps, then sleep!
  std::thread workers[kHelpers];
  std::atomic<uint64_t> epoch{0};
  std::atomic<int> done_count{0};
  std::atomic<int> sleepers{0};
  std::atomic<bool> stop{false};
  std::mutex sleep_mu;
  std::condition_variable sleep_cv;

  int op_mode = 0;  // 0: f16 storeu, 1: f16 NT-store (_mm_stream_si128)
  const uint16_t *pa = nullptr, *pb = nullptr;
  uint16_t* dst = nullptr;
  size_t q_start = 0, q_len = 0;

  void exec_slice(size_t s, size_t e) {
    if (s >= e) return;
    if (op_mode == 1) {
      avx2_add2_f16_to_f16_nt(pa, pb, dst, s, e);
    } else {
      avx2_add2_f16_to_f16(pa, pb, dst, s, e);
    }
  }

  void start(int rank) {
    int sock = rank >> 1;
    int lrank = rank & 1;
    // Detect CPU count defensively so affinity works on any core count
    long ncpu = ::sysconf(_SC_NPROCESSORS_ONLN);
    int per_sock = (ncpu >= 28) ? 14 : std::max<int>(1, static_cast<int>(ncpu / 2));
    int base_cpu = sock * per_sock + lrank * 6 + 1;
    for (int t = 0; t < kHelpers; ++t) {
      int cpu = (ncpu > 0) ? ((base_cpu + t) % static_cast<int>(ncpu)) : (base_cpu + t);
      workers[t] = std::thread([this, t, cpu]() {
        cpu_set_t cpuset;
        CPU_ZERO(&cpuset);
        CPU_SET(cpu, &cpuset);
        pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &cpuset);
        uint64_t seen = 0;
        while (true) {
          uint64_t cur = epoch.load(std::memory_order_acquire);
          if (cur == seen) {
            int spins = 0;
            while (cur == seen && spins < kHotSpinIters) {
              if (stop.load(std::memory_order_relaxed)) return;
              _mm_pause();
              cur = epoch.load(std::memory_order_acquire);
              ++spins;
            }
            if (cur == seen) {
              sleepers.fetch_add(1, std::memory_order_seq_cst);
              std::unique_lock<std::mutex> lk(sleep_mu);
              sleep_cv.wait(lk, [&]() {
                return epoch.load(std::memory_order_seq_cst) != seen ||
                       stop.load(std::memory_order_acquire);
              });
              lk.unlock();
              sleepers.fetch_sub(1, std::memory_order_acq_rel);
              if (stop.load(std::memory_order_acquire)) return;
              cur = epoch.load(std::memory_order_acquire);
            }
          }
          if (stop.load(std::memory_order_acquire)) return;
          seen = cur;
          size_t per = ((q_len + kHelpers) / (kHelpers + 1) + 15) & ~size_t(15);
          size_t s = q_start + static_cast<size_t>(t + 1) * per;
          size_t e = std::min(q_start + q_len, s + per);
          exec_slice(s, e);
          done_count.fetch_add(1, std::memory_order_release);
        }
      });
    }
  }

  void run(int mode, const uint16_t* a, const uint16_t* b, uint16_t* out,
           size_t start_e, size_t len_e) {
    op_mode = mode;
    pa = a;
    pb = b;
    dst = out;
    q_start = start_e;
    q_len = len_e;
    if (len_e < 16384) {
      exec_slice(start_e, start_e + len_e);
      return;
    }
    done_count.store(0, std::memory_order_relaxed);
    epoch.fetch_add(1, std::memory_order_seq_cst);
    if (sleepers.load(std::memory_order_seq_cst) > 0) {
      std::lock_guard<std::mutex> lk(sleep_mu);
      sleep_cv.notify_all();
    }
    size_t per = ((len_e + kHelpers) / (kHelpers + 1) + 15) & ~size_t(15);
    exec_slice(start_e, std::min(start_e + len_e, start_e + per));
    while (done_count.load(std::memory_order_acquire) < kHelpers) _mm_pause();
  }

  void shutdown() {
    if (!stop.exchange(true, std::memory_order_acq_rel)) {
      {
        std::lock_guard<std::mutex> lk(sleep_mu);
        epoch.fetch_add(1, std::memory_order_release);
      }
      sleep_cv.notify_all();
      for (int t = 0; t < kHelpers; ++t) {
        if (workers[t].joinable()) workers[t].join();
      }
    }
  }
  ~NumaPool() { shutdown(); }
};

struct NumaDmaChan {
  int rank = 0, sock = 0, lrank = 0, device = 0;
  SocketShm* shm[2] = {nullptr, nullptr};
  cudaStream_t d2h_stream = nullptr;
  cudaStream_t h2d_stream = nullptr;
  cudaEvent_t ev_in = nullptr;
  cudaEvent_t ev_done = nullptr;
  cudaEvent_t ev_d2h[kSlots] = {};
  cudaEvent_t ev_h2d[kSlots] = {};
  uint64_t seq = 0;
  NumaPool pool;
};

std::mutex g_mu;
int64_t g_next_id = 1;
std::unordered_map<int64_t, std::unique_ptr<NumaDmaChan>> g_chans;

static SocketShm* map_shm(const std::string& p) {
  int fd = ::open(p.c_str(), O_CREAT | O_RDWR, 0600);
  TORCH_CHECK(fd >= 0, "host_reduce_dma_v2: open failed: ", p);
  TORCH_CHECK(::ftruncate(fd, static_cast<off_t>(sizeof(SocketShm))) == 0,
              "host_reduce_dma_v2: ftruncate failed");
  void* mem = ::mmap(nullptr, sizeof(SocketShm), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
  ::close(fd);
  TORCH_CHECK(mem != MAP_FAILED, "host_reduce_dma_v2: mmap failed");
  return reinterpret_cast<SocketShm*>(mem);
}

static inline void wait_val(PaddedAtomic& a, uint64_t target) {
  while (a.v.load(std::memory_order_acquire) < target) _mm_pause();
}

int64_t host_reduce_dma_v2_open(std::string path_prefix, int64_t rank) {
  TORCH_CHECK(rank >= 0 && rank < 4, "host_reduce_dma_v2: rank must be 0..3");
  int dev = -1;
  C10_CUDA_CHECK(cudaGetDevice(&dev));
  int sock = static_cast<int>(rank >> 1);
  int lrank = static_cast<int>(rank & 1);
  long ncpu = ::sysconf(_SC_NPROCESSORS_ONLN);
  int per_sock = (ncpu >= 28) ? 14 : std::max<int>(1, static_cast<int>(ncpu / 2));

  cpu_set_t orig_set, loc_set;
  sched_getaffinity(0, sizeof(orig_set), &orig_set);
  CPU_ZERO(&loc_set);
  CPU_SET((sock * per_sock + lrank * 6) % std::max<long>(1, ncpu), &loc_set);
  sched_setaffinity(0, sizeof(loc_set), &loc_set);

  SocketShm* s0 = map_shm(path_prefix + ".s0");
  SocketShm* s1 = map_shm(path_prefix + ".s1");
  SocketShm* my_shm = (sock == 0) ? s0 : s1;
  if (lrank == 0) {
    std::memset(my_shm, 0, sizeof(SocketShm));
  }
  C10_CUDA_CHECK(cudaHostRegister(my_shm, sizeof(SocketShm), cudaHostRegisterDefault));
  sched_setaffinity(0, sizeof(orig_set), &orig_set);

  auto ch = std::make_unique<NumaDmaChan>();
  ch->rank = static_cast<int>(rank);
  ch->sock = sock;
  ch->lrank = lrank;
  ch->device = dev;
  ch->shm[0] = s0;
  ch->shm[1] = s1;
  C10_CUDA_CHECK(cudaStreamCreateWithFlags(&ch->d2h_stream, cudaStreamNonBlocking));
  C10_CUDA_CHECK(cudaStreamCreateWithFlags(&ch->h2d_stream, cudaStreamNonBlocking));
  C10_CUDA_CHECK(cudaEventCreateWithFlags(&ch->ev_in, cudaEventDisableTiming));
  C10_CUDA_CHECK(cudaEventCreateWithFlags(&ch->ev_done, cudaEventDisableTiming));
  for (int i = 0; i < kSlots; ++i) {
    C10_CUDA_CHECK(cudaEventCreateWithFlags(&ch->ev_d2h[i], cudaEventDisableTiming));
    C10_CUDA_CHECK(cudaEventCreateWithFlags(&ch->ev_h2d[i], cudaEventDisableTiming));
  }
  ch->pool.start(static_cast<int>(rank));

  std::lock_guard<std::mutex> lk(g_mu);
  int64_t id = g_next_id++;
  g_chans.emplace(id, std::move(ch));
  return id;
}

void host_reduce_dma_v2_close(int64_t handle) {
  std::unique_ptr<NumaDmaChan> ch;
  {
    std::lock_guard<std::mutex> lk(g_mu);
    auto it = g_chans.find(handle);
    if (it == g_chans.end()) return;
    ch = std::move(it->second);
    g_chans.erase(it);
  }
  ch->pool.shutdown();
  c10::cuda::CUDAGuard guard(ch->device);
  cudaStreamSynchronize(ch->d2h_stream);
  cudaStreamSynchronize(ch->h2d_stream);
  for (int i = 0; i < kSlots; ++i) {
    cudaEventDestroy(ch->ev_d2h[i]);
    cudaEventDestroy(ch->ev_h2d[i]);
  }
  cudaEventDestroy(ch->ev_in);
  cudaEventDestroy(ch->ev_done);
  cudaStreamDestroy(ch->d2h_stream);
  cudaStreamDestroy(ch->h2d_stream);
  cudaHostUnregister(ch->shm[ch->sock]);
  ::munmap(ch->shm[0], sizeof(SocketShm));
  ::munmap(ch->shm[1], sizeof(SocketShm));
}

void host_reduce_dma_v2_out(torch::Tensor output, torch::Tensor input,
                            int64_t handle, int64_t chunk_bytes_arg,
                            int64_t nt_store) {
  NumaDmaChan* ch = nullptr;
  {
    std::lock_guard<std::mutex> lk(g_mu);
    auto it = g_chans.find(handle);
    TORCH_CHECK(it != g_chans.end(), "host_reduce_dma_v2: invalid handle");
    ch = it->second.get();
  }
  TORCH_CHECK(input.is_cuda() && output.is_cuda() &&
              input.is_contiguous() && output.is_contiguous() &&
              input.scalar_type() == torch::kHalf &&
              output.scalar_type() == torch::kHalf &&
              input.numel() == output.numel(),
              "host_reduce_dma_v2: requires contiguous CUDA FP16 tensors of equal size");
  const size_t total_bytes = static_cast<size_t>(input.numel()) * 2;
  if (total_bytes == 0) return;
  const size_t chunk_bytes = std::min<size_t>(
      std::max<size_t>(static_cast<size_t>(chunk_bytes_arg), 65536), kMaxChunkBytes);
  const size_t nchunks = (total_bytes + chunk_bytes - 1) / chunk_bytes;
  const int sock = ch->sock;
  const int lr = ch->lrank;
  const int partner = lr ^ 1;
  SocketShm* loc = ch->shm[sock];
  SocketShm* rem = ch->shm[sock ^ 1];

  c10::cuda::CUDAGuard guard(ch->device);
  cudaStream_t main_stream = at::cuda::getCurrentCUDAStream().stream();
  C10_CUDA_CHECK(cudaEventRecord(ch->ev_in, main_stream));
  C10_CUDA_CHECK(cudaStreamWaitEvent(ch->d2h_stream, ch->ev_in, 0));

  const uint8_t* dev_in = reinterpret_cast<const uint8_t*>(input.data_ptr());
  uint8_t* dev_out = reinterpret_cast<uint8_t*>(output.data_ptr());

  const uint64_t base_seq = ch->seq + 1;
  ch->seq += nchunks;
  const int op_mode = (nt_store != 0) ? 1 : 0;

  auto issue_d2h = [&](size_t c) {
    const uint64_t tgt = base_seq + c;
    const int s = static_cast<int>((tgt - 1) % kSlots);
    if (tgt > static_cast<uint64_t>(kSlots)) {
      const uint64_t prev = tgt - kSlots;
      wait_val(loc->mid_done[s][0], prev);
      wait_val(loc->mid_done[s][1], prev);
      wait_val(rem->out_done[s][0], prev);
      wait_val(rem->out_done[s][1], prev);
      wait_val(loc->h2d_done[s][0], prev);
      wait_val(loc->h2d_done[s][1], prev);
    }
    const size_t off = c * chunk_bytes;
    const size_t nb = std::min(chunk_bytes, total_bytes - off);
    C10_CUDA_CHECK(cudaMemcpyAsync(loc->in_buf[s][lr], dev_in + off, nb,
                                   cudaMemcpyDeviceToHost, ch->d2h_stream));
    C10_CUDA_CHECK(cudaEventRecord(ch->ev_d2h[s], ch->d2h_stream));
  };

  size_t issued_d2h = 0;
  uint64_t h2d_pending_tgt = 0;
  bool has_h2d_pending = false;

  if (nchunks > 0) {
    issue_d2h(0);
    issued_d2h = 1;
  }

  for (size_t c = 0; c < nchunks; ++c) {
    const uint64_t tgt = base_seq + c;
    const int slot = static_cast<int>((tgt - 1) % kSlots);
    const size_t off = c * chunk_bytes;
    const size_t nb = std::min(chunk_bytes, total_bytes - off);
    const size_t nelems = nb / 2;
    // Align split point to 8 FP16 elements (16 bytes) for _mm_stream_si128
    const size_t half = std::min(nelems, ((nelems / 2) + 7) & ~size_t(7));
    const size_t my_s = (lr == 0) ? 0 : half;
    const size_t my_len = (lr == 0) ? half : (nelems - half);

    if (issued_d2h < nchunks && issued_d2h < c + 2) {
      issue_d2h(issued_d2h++);
    }

    while (cudaEventQuery(ch->ev_d2h[slot]) == cudaErrorNotReady) _mm_pause();
    loc->d2h_done[slot][lr].v.store(tgt, std::memory_order_release);
    wait_val(loc->d2h_done[slot][partner], tgt);

    // Stage 1: NUMA-local 2-rank sum (in_buf[0] + in_buf[1] -> mid_f16)
    ch->pool.run(0, loc->in_buf[slot][0], loc->in_buf[slot][1], loc->mid_f16[slot], my_s, my_len);
    loc->mid_done[slot][lr].v.store(tgt, std::memory_order_release);

    if (has_h2d_pending) {
      const int pslot = static_cast<int>((h2d_pending_tgt - 1) % kSlots);
      if (cudaEventQuery(ch->ev_h2d[pslot]) == cudaSuccess) {
        loc->h2d_done[pslot][lr].v.store(h2d_pending_tgt, std::memory_order_release);
        has_h2d_pending = false;
      }
    }

    // Stage 2: Cross-socket final sum (local mid_f16 + remote mid_f16 -> local out_buf)
    wait_val(rem->mid_done[slot][lr], tgt);
    ch->pool.run(op_mode, loc->mid_f16[slot], rem->mid_f16[slot], loc->out_buf[slot], my_s, my_len);
    loc->out_done[slot][lr].v.store(tgt, std::memory_order_release);
    wait_val(loc->out_done[slot][partner], tgt);

    // Stage 3: Full-duplex NUMA-local H2D async
    if (has_h2d_pending) {
      const int pslot = static_cast<int>((h2d_pending_tgt - 1) % kSlots);
      while (cudaEventQuery(ch->ev_h2d[pslot]) == cudaErrorNotReady) _mm_pause();
      loc->h2d_done[pslot][lr].v.store(h2d_pending_tgt, std::memory_order_release);
    }
    C10_CUDA_CHECK(cudaMemcpyAsync(dev_out + off, loc->out_buf[slot], nb,
                                   cudaMemcpyHostToDevice, ch->h2d_stream));
    C10_CUDA_CHECK(cudaEventRecord(ch->ev_h2d[slot], ch->h2d_stream));
    h2d_pending_tgt = tgt;
    has_h2d_pending = true;
  }

  if (has_h2d_pending) {
    const int pslot = static_cast<int>((h2d_pending_tgt - 1) % kSlots);
    while (cudaEventQuery(ch->ev_h2d[pslot]) == cudaErrorNotReady) _mm_pause();
    loc->h2d_done[pslot][lr].v.store(h2d_pending_tgt, std::memory_order_release);
  }
  C10_CUDA_CHECK(cudaEventRecord(ch->ev_done, ch->h2d_stream));
  C10_CUDA_CHECK(cudaStreamWaitEvent(main_stream, ch->ev_done, 0));
}

}  // namespace

TORCH_LIBRARY_FRAGMENT(_C, m) {
  m.def("host_reduce_dma_v2_open(str path_prefix, int rank) -> int");
  m.def("host_reduce_dma_v2_close(int handle) -> ()");
  m.def("host_reduce_dma_v2_out(Tensor(a!) output, Tensor input, int handle, int chunk_bytes, int nt_store) -> ()");
}

TORCH_LIBRARY_IMPL(_C, CompositeExplicitAutograd, m) {
  m.impl("host_reduce_dma_v2_open", &host_reduce_dma_v2_open);
  m.impl("host_reduce_dma_v2_close", &host_reduce_dma_v2_close);
  m.impl("host_reduce_dma_v2_out", &host_reduce_dma_v2_out);
}
