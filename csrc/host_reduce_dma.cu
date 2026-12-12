// SPDX-License-Identifier: Apache-2.0
// Pipelined Full-Duplex DMA + Multi-Threaded AVX2/F16C Host-CPU AllReduce v2
// for 4-GPU PCIe-only systems (oh-my-gpu 4x V100-PCIE-32GB).
//
// Moves ONLY 1.0x payload D2H + 1.0x payload H2D per GPU (full-duplex overlapped)
// vs 1.5x D2H + 1.5x H2D for 4-GPU Ring AllReduce, while reducing in Xeon L3
// with AVX2+F16C FP32 accumulation (exact 4-rank FP32 sum -> FP16).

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

#include <atomic>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>

namespace {

constexpr int kWorld = 4;
constexpr int kSlots = 2;
constexpr size_t kMaxChunkBytes = 2 * 1024 * 1024;  // 2 MiB per pipeline slot

struct alignas(64) PaddedAtomic {
  std::atomic<uint64_t> v{0};
};

struct alignas(4096) DmaShmHeader {
  PaddedAtomic d2h_done[kSlots][kWorld];
  PaddedAtomic red_done[kSlots][kWorld];
  PaddedAtomic h2d_done[kSlots][kWorld];
};

static inline size_t shm_total_bytes() {
  return sizeof(DmaShmHeader) + kSlots * (kWorld + 1) * kMaxChunkBytes;
}

static inline uint16_t* shm_in_ptr(DmaShmHeader* hdr, int slot, int r) {
  auto* base = reinterpret_cast<uint8_t*>(hdr) + sizeof(DmaShmHeader);
  return reinterpret_cast<uint16_t*>(
      base + (static_cast<size_t>(slot) * kWorld + r) * kMaxChunkBytes);
}

static inline uint16_t* shm_out_ptr(DmaShmHeader* hdr, int slot) {
  auto* base = reinterpret_cast<uint8_t*>(hdr) + sizeof(DmaShmHeader);
  return reinterpret_cast<uint16_t*>(
      base + static_cast<size_t>(kSlots * kWorld + slot) * kMaxChunkBytes);
}

static void avx2_reduce4_fp16(const uint16_t* __restrict__ p0,
                              const uint16_t* __restrict__ p1,
                              const uint16_t* __restrict__ p2,
                              const uint16_t* __restrict__ p3,
                              uint16_t* __restrict__ dst,
                              size_t elem_start, size_t elem_end) {
  size_t i = elem_start;
#if defined(__AVX2__) && defined(__F16C__)
  for (; i + 16 <= elem_end; i += 16) {
    __m128i h0a = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p0 + i));
    __m128i h1a = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p1 + i));
    __m128i h2a = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p2 + i));
    __m128i h3a = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p3 + i));
    __m256 sa = _mm256_add_ps(
        _mm256_add_ps(_mm256_cvtph_ps(h0a), _mm256_cvtph_ps(h1a)),
        _mm256_add_ps(_mm256_cvtph_ps(h2a), _mm256_cvtph_ps(h3a)));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i),
                     _mm256_cvtps_ph(sa, _MM_FROUND_TO_NEAREST_INT));

    __m128i h0b = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p0 + i + 8));
    __m128i h1b = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p1 + i + 8));
    __m128i h2b = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p2 + i + 8));
    __m128i h3b = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p3 + i + 8));
    __m256 sb = _mm256_add_ps(
        _mm256_add_ps(_mm256_cvtph_ps(h0b), _mm256_cvtph_ps(h1b)),
        _mm256_add_ps(_mm256_cvtph_ps(h2b), _mm256_cvtph_ps(h3b)));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i + 8),
                     _mm256_cvtps_ph(sb, _MM_FROUND_TO_NEAREST_INT));
  }
  for (; i + 8 <= elem_end; i += 8) {
    __m128i h0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p0 + i));
    __m128i h1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p1 + i));
    __m128i h2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p2 + i));
    __m128i h3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p3 + i));
    __m256 s = _mm256_add_ps(
        _mm256_add_ps(_mm256_cvtph_ps(h0), _mm256_cvtph_ps(h1)),
        _mm256_add_ps(_mm256_cvtph_ps(h2), _mm256_cvtph_ps(h3)));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i),
                     _mm256_cvtps_ph(s, _MM_FROUND_TO_NEAREST_INT));
  }
#endif
  for (; i < elem_end; ++i) {
    auto h2f = [](uint16_t h) -> float {
      __m128i v = _mm_cvtsi32_si128(h);
      return _mm_cvtss_f32(_mm_cvtph_ps(v));
    };
    float s = (h2f(p0[i]) + h2f(p1[i])) + (h2f(p2[i]) + h2f(p3[i]));
    __m128 vs = _mm_set_ss(s);
    dst[i] = static_cast<uint16_t>(_mm_cvtsi128_si32(
        _mm_cvtps_ph(vs, _MM_FROUND_TO_NEAREST_INT)));
  }
}

struct SpinThreadPool {
  static constexpr int kHelpers = 3;
  std::thread workers[kHelpers];
  std::atomic<uint64_t> epoch{0};
  std::atomic<int> done_count{0};
  std::atomic<bool> stop{false};

  const uint16_t *p0 = nullptr, *p1 = nullptr, *p2 = nullptr, *p3 = nullptr;
  uint16_t* dst = nullptr;
  size_t q_start = 0, q_len = 0;

  void start(int rank) {
    int base_cpu = (rank < 2) ? (rank * 6 + 1) : (14 + (rank - 2) * 6 + 1);
    for (int t = 0; t < kHelpers; ++t) {
      int cpu = base_cpu + t;
      workers[t] = std::thread([this, t, cpu]() {
        cpu_set_t cpuset;
        CPU_ZERO(&cpuset);
        CPU_SET(cpu, &cpuset);
        pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &cpuset);
        uint64_t seen = 0;
        while (true) {
          uint64_t cur = epoch.load(std::memory_order_acquire);
          while (cur == seen) {
            if (stop.load(std::memory_order_relaxed)) return;
            _mm_pause();
            cur = epoch.load(std::memory_order_acquire);
          }
          seen = cur;
          size_t per = ((q_len + kHelpers) / (kHelpers + 1) + 7) & ~size_t(7);
          size_t s = q_start + static_cast<size_t>(t + 1) * per;
          size_t e = std::min(q_start + q_len, s + per);
          if (s < e) {
            avx2_reduce4_fp16(p0, p1, p2, p3, dst, s, e);
          }
          done_count.fetch_add(1, std::memory_order_release);
        }
      });
    }
  }

  void run(const uint16_t* a0, const uint16_t* a1, const uint16_t* a2,
           const uint16_t* a3, uint16_t* out, size_t start_e, size_t len_e) {
    if (len_e < 32768) {
      avx2_reduce4_fp16(a0, a1, a2, a3, out, start_e, start_e + len_e);
      return;
    }
    p0 = a0; p1 = a1; p2 = a2; p3 = a3; dst = out;
    q_start = start_e; q_len = len_e;
    done_count.store(0, std::memory_order_relaxed);
    epoch.fetch_add(1, std::memory_order_release);
    size_t per = ((len_e + kHelpers) / (kHelpers + 1) + 7) & ~size_t(7);
    size_t e0 = std::min(start_e + len_e, start_e + per);
    avx2_reduce4_fp16(a0, a1, a2, a3, out, start_e, e0);
    while (done_count.load(std::memory_order_acquire) < kHelpers) {
      _mm_pause();
    }
  }

  void shutdown() {
    if (!stop.exchange(true, std::memory_order_release)) {
      epoch.fetch_add(1, std::memory_order_release);
      for (int t = 0; t < kHelpers; ++t) {
        if (workers[t].joinable()) workers[t].join();
      }
    }
  }

  ~SpinThreadPool() { shutdown(); }
};

struct DmaChannel {
  int rank = 0;
  int device = 0;
  void* shm_raw = nullptr;
  size_t shm_size = 0;
  DmaShmHeader* hdr = nullptr;
  cudaStream_t d2h_stream = nullptr;
  cudaStream_t h2d_stream = nullptr;
  cudaEvent_t ev_in = nullptr;
  cudaEvent_t ev_done = nullptr;
  cudaEvent_t ev_d2h[kSlots] = {nullptr, nullptr};
  cudaEvent_t ev_h2d[kSlots] = {nullptr, nullptr};
  uint64_t seq = 0;
  SpinThreadPool pool;
};

std::mutex g_mu;
int64_t g_next_id = 1;
std::unordered_map<int64_t, std::unique_ptr<DmaChannel>> g_chans;

static inline void wait_all4(PaddedAtomic arr[kWorld], uint64_t target) {
  for (int r = 0; r < kWorld; ++r) {
    while (arr[r].v.load(std::memory_order_acquire) < target) {
      _mm_pause();
    }
  }
}

}  // namespace

int64_t host_reduce4_dma_open(std::string path, int64_t rank) {
  TORCH_CHECK(rank >= 0 && rank < kWorld, "rank must be 0..3");
  int dev = -1;
  C10_CUDA_CHECK(cudaGetDevice(&dev));
  const size_t total = shm_total_bytes();
  int fd = ::open(path.c_str(), O_CREAT | O_RDWR, 0600);
  TORCH_CHECK(fd >= 0, "open failed for ", path, ": ", std::strerror(errno));
  TORCH_CHECK(::ftruncate(fd, static_cast<off_t>(total)) == 0,
              "ftruncate failed: ", std::strerror(errno));
  void* mem = ::mmap(nullptr, total, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
  ::close(fd);
  TORCH_CHECK(mem != MAP_FAILED, "mmap failed: ", std::strerror(errno));

  auto* hdr = reinterpret_cast<DmaShmHeader*>(mem);
  // NUMA-local first-touch: each rank touches its own header atomics & input slots
  for (int s = 0; s < kSlots; ++s) {
    hdr->d2h_done[s][rank].v.store(0, std::memory_order_relaxed);
    hdr->red_done[s][rank].v.store(0, std::memory_order_relaxed);
    hdr->h2d_done[s][rank].v.store(0, std::memory_order_relaxed);
    std::memset(shm_in_ptr(hdr, s, static_cast<int>(rank)), 0, kMaxChunkBytes);
    if (rank == 0) {
      std::memset(shm_out_ptr(hdr, s), 0, kMaxChunkBytes);
    }
  }

  // Pin whole region with Mapped flag (matches proven host_reduce.cu)
  C10_CUDA_CHECK(cudaHostRegister(mem, total, cudaHostRegisterMapped));

  auto ch = std::make_unique<DmaChannel>();
  ch->rank = static_cast<int>(rank);
  ch->device = dev;
  ch->shm_raw = mem;
  ch->shm_size = total;
  ch->hdr = hdr;
  C10_CUDA_CHECK(cudaStreamCreateWithFlags(&ch->d2h_stream, cudaStreamNonBlocking));
  C10_CUDA_CHECK(cudaStreamCreateWithFlags(&ch->h2d_stream, cudaStreamNonBlocking));
  C10_CUDA_CHECK(cudaEventCreateWithFlags(&ch->ev_in, cudaEventDisableTiming));
  C10_CUDA_CHECK(cudaEventCreateWithFlags(&ch->ev_done, cudaEventDisableTiming));
  for (int s = 0; s < kSlots; ++s) {
    C10_CUDA_CHECK(cudaEventCreateWithFlags(&ch->ev_d2h[s], cudaEventDisableTiming));
    C10_CUDA_CHECK(cudaEventCreateWithFlags(&ch->ev_h2d[s], cudaEventDisableTiming));
  }
  ch->pool.start(ch->rank);

  std::lock_guard<std::mutex> lk(g_mu);
  int64_t id = g_next_id++;
  g_chans[id] = std::move(ch);
  return id;
}

void host_reduce4_dma_close(int64_t handle) {
  std::unique_ptr<DmaChannel> ch;
  {
    std::lock_guard<std::mutex> lk(g_mu);
    auto it = g_chans.find(handle);
    if (it == g_chans.end()) return;
    ch = std::move(it->second);
    g_chans.erase(it);
  }
  // MUST stop worker threads BEFORE unmapping SHM!
  ch->pool.shutdown();
  const c10::cuda::CUDAGuard guard(ch->device);
  cudaStreamDestroy(ch->d2h_stream);
  cudaStreamDestroy(ch->h2d_stream);
  cudaEventDestroy(ch->ev_in);
  cudaEventDestroy(ch->ev_done);
  for (int s = 0; s < kSlots; ++s) {
    cudaEventDestroy(ch->ev_d2h[s]);
    cudaEventDestroy(ch->ev_h2d[s]);
  }
  cudaHostUnregister(ch->shm_raw);
  ::munmap(ch->shm_raw, ch->shm_size);
}

void host_reduce4_dma_out(torch::Tensor output, torch::Tensor input,
                          int64_t handle, int64_t chunk_bytes_arg) {
  DmaChannel* ch = nullptr;
  {
    std::lock_guard<std::mutex> lk(g_mu);
    auto it = g_chans.find(handle);
    TORCH_CHECK(it != g_chans.end(), "invalid host_reduce4_dma handle");
    ch = it->second.get();
  }
  const c10::cuda::CUDAGuard guard(input.device());
  TORCH_CHECK(input.dtype() == torch::kHalf && input.is_contiguous());
  TORCH_CHECK(output.dtype() == torch::kHalf && output.is_contiguous() &&
              output.numel() == input.numel());
  const size_t total_bytes = static_cast<size_t>(input.numel()) * 2;
  if (total_bytes == 0) return;

  size_t chunk_bytes = static_cast<size_t>(
      chunk_bytes_arg > 0 ? chunk_bytes_arg : (1024 * 1024));
  if (chunk_bytes > kMaxChunkBytes) chunk_bytes = kMaxChunkBytes;
  chunk_bytes &= ~size_t(63);

  auto main_stream = at::cuda::getCurrentCUDAStream();
  C10_CUDA_CHECK(cudaEventRecord(ch->ev_in, main_stream.stream()));
  C10_CUDA_CHECK(cudaStreamWaitEvent(ch->d2h_stream, ch->ev_in, 0));

  const uint8_t* in_gpu = reinterpret_cast<const uint8_t*>(input.data_ptr());
  uint8_t* out_gpu = reinterpret_cast<uint8_t*>(output.data_ptr());
  const int r = ch->rank;
  const int n_chunks =
      static_cast<int>((total_bytes + chunk_bytes - 1) / chunk_bytes);

  auto queue_d2h = [&](int c) {
    const int slot = c & 1;
    const size_t off = static_cast<size_t>(c) * chunk_bytes;
    const size_t len = std::min(chunk_bytes, total_bytes - off);
    C10_CUDA_CHECK(cudaMemcpyAsync(shm_in_ptr(ch->hdr, slot, r), in_gpu + off,
                                   len, cudaMemcpyDeviceToHost, ch->d2h_stream));
    C10_CUDA_CHECK(cudaEventRecord(ch->ev_d2h[slot], ch->d2h_stream));
  };

  queue_d2h(0);
  if (n_chunks > 1) queue_d2h(1);

  uint64_t slot_seq[kSlots] = {0, 0};

  for (int c = 0; c < n_chunks; ++c) {
    const int slot = c & 1;
    const size_t off = static_cast<size_t>(c) * chunk_bytes;
    const size_t len = std::min(chunk_bytes, total_bytes - off);
    const size_t elems = len / 2;

    const uint64_t cur_seq = ++ch->seq;
    C10_CUDA_CHECK(cudaEventSynchronize(ch->ev_d2h[slot]));
    ch->hdr->d2h_done[slot][r].v.store(cur_seq, std::memory_order_release);
    wait_all4(ch->hdr->d2h_done[slot], cur_seq);

    if (c >= kSlots) {
      C10_CUDA_CHECK(cudaEventSynchronize(ch->ev_h2d[slot]));
      ch->hdr->h2d_done[slot][r].v.store(slot_seq[slot],
                                         std::memory_order_release);
      wait_all4(ch->hdr->h2d_done[slot], slot_seq[slot]);
    }

    const size_t q_elems = ((elems + 3) / 4 + 7) & ~size_t(7);
    const size_t s_e = std::min(elems, static_cast<size_t>(r) * q_elems);
    const size_t e_e = std::min(elems, s_e + q_elems);
    if (s_e < e_e) {
      ch->pool.run(shm_in_ptr(ch->hdr, slot, 0), shm_in_ptr(ch->hdr, slot, 1),
                   shm_in_ptr(ch->hdr, slot, 2), shm_in_ptr(ch->hdr, slot, 3),
                   shm_out_ptr(ch->hdr, slot), s_e, e_e - s_e);
    }

    ch->hdr->red_done[slot][r].v.store(cur_seq, std::memory_order_release);
    wait_all4(ch->hdr->red_done[slot], cur_seq);

    C10_CUDA_CHECK(cudaMemcpyAsync(out_gpu + off, shm_out_ptr(ch->hdr, slot),
                                   len, cudaMemcpyHostToDevice, ch->h2d_stream));
    C10_CUDA_CHECK(cudaEventRecord(ch->ev_h2d[slot], ch->h2d_stream));
    slot_seq[slot] = cur_seq;

    if (c + kSlots < n_chunks) {
      queue_d2h(c + kSlots);
    }
  }

  for (int s = 0; s < std::min(n_chunks, kSlots); ++s) {
    C10_CUDA_CHECK(cudaEventSynchronize(ch->ev_h2d[s]));
    ch->hdr->h2d_done[s][r].v.store(slot_seq[s], std::memory_order_release);
  }
  for (int s = 0; s < std::min(n_chunks, kSlots); ++s) {
    wait_all4(ch->hdr->h2d_done[s], slot_seq[s]);
  }
  C10_CUDA_CHECK(cudaEventRecord(ch->ev_done, ch->h2d_stream));
  C10_CUDA_CHECK(cudaStreamWaitEvent(main_stream.stream(), ch->ev_done, 0));
}

TORCH_LIBRARY_FRAGMENT(_C, ops) {
  ops.def("host_reduce4_dma_open(str path, int rank) -> int",
          &host_reduce4_dma_open);
  ops.def("host_reduce4_dma_close(int handle) -> ()", &host_reduce4_dma_close);
  ops.def(
      "host_reduce4_dma_out(Tensor(a!) output, Tensor input, "
      "int handle, int chunk_bytes=1048576) -> ()");
}
TORCH_LIBRARY_IMPL(_C, CUDA, m) {
  m.impl("host_reduce4_dma_out", &host_reduce4_dma_out);
}
