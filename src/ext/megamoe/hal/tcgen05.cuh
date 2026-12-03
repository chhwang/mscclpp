// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#ifndef MSCCLPP_EXT_MEGAMOE_HAL_TCGEN05_CUH_
#define MSCCLPP_EXT_MEGAMOE_HAL_TCGEN05_CUH_

#include <cstdint>
#include <mscclpp/device.hpp>

#include "hal/arch.cuh"

namespace mscclpp::megamoe::hal {

using ClusterBarrier = uint64_t;

// Hardware named-barrier IDs.
inline constexpr uint32_t EpilogueBarrierId = 1u;
inline constexpr uint32_t TransformBarrierId = 3u;
inline constexpr uint32_t FirstUserBarrierId = 8u;

template <int TileN = 128>
__host__ __device__ constexpr uint32_t accumulatorStage(uint32_t base, int stage) {
  return base + uint32_t(TileN * stage);
}

#if defined(__CUDACC__)

MSCCLPP_DEVICE_INLINE void clusterSync() {
  asm volatile("barrier.cluster.arrive.aligned;" ::);
  asm volatile("barrier.cluster.wait.aligned;" ::);
}

MSCCLPP_DEVICE_INLINE uint32_t clusterRank() {
  uint32_t rank;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank));
  return rank;
}

MSCCLPP_DEVICE_INLINE dim3 blockIdInCluster() {
  uint32_t x, y, z;
  asm volatile("mov.u32 %0, %%cluster_ctaid.x;" : "=r"(x));
  asm volatile("mov.u32 %0, %%cluster_ctaid.y;" : "=r"(y));
  asm volatile("mov.u32 %0, %%cluster_ctaid.z;" : "=r"(z));
  return {x, y, z};
}

MSCCLPP_DEVICE_INLINE bool electOneSync() {
  uint32_t pred = 0;
  uint32_t lane = 0;
  asm volatile(
      "{\n\t.reg .b32 rx;\n\t.reg .pred px;\n\t"
      "elect.sync rx|px, %2;\n\t@px mov.s32 %1, 1;\n\tmov.s32 %0, rx;\n}"
      : "+r"(lane), "+r"(pred)
      : "r"(0xffffffffu));
  return pred != 0u;
}

MSCCLPP_DEVICE_INLINE void fenceBarrierInit() { asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }

MSCCLPP_DEVICE_INLINE void fenceAsyncShared() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }

MSCCLPP_DEVICE_INLINE void fenceTmemLoad() { asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory"); }

MSCCLPP_DEVICE_INLINE void fenceTmemStore() { asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory"); }

template <uint32_t RegCount>
MSCCLPP_DEVICE_INLINE void regAlloc() {
#if !defined(CUDA_CTA_RECONFIG_ACTIVATED) || CUDA_CTA_RECONFIG_ACTIVATED
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" ::"n"(RegCount));
#endif
}

template <uint32_t RegCount>
MSCCLPP_DEVICE_INLINE void regDealloc() {
#if !defined(CUDA_CTA_RECONFIG_ACTIVATED) || CUDA_CTA_RECONFIG_ACTIVATED
  asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" ::"n"(RegCount));
#endif
}

MSCCLPP_DEVICE_INLINE void namedBarrierSync(int numThreads, uint32_t barrierId) {
  asm volatile("bar.sync %0, %1;" ::"r"(barrierId), "r"(numThreads) : "memory");
}

MSCCLPP_DEVICE_INLINE void namedBarrierArrive(int numThreads, uint32_t barrierId) {
  asm volatile("bar.arrive %0, %1;" ::"r"(barrierId), "r"(numThreads) : "memory");
}

MSCCLPP_DEVICE_INLINE uint32_t testClusterBarrierWait(const uint64_t* barrier, uint32_t phase, uint32_t pred = 1u) {
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(barrier));
  uint32_t ready;
  asm volatile(
      "{\n\t.reg .pred P1;\n\t.reg .pred P2;\n\tsetp.eq.u32 P2, %3, 1;\n\t"
      "@P2 mbarrier.test_wait.parity.shared::cta.b64 P1, [%1], %2;\n\t"
      "selp.b32 %0, 1, 0, P1;\n}"
      : "=r"(ready)
      : "r"(addr), "r"(phase), "r"(pred)
      : "memory");
  return ready;
}

MSCCLPP_DEVICE_INLINE void arriveAndExpectTx(const uint64_t* barrier, uint32_t txBytes) {
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(barrier));
  asm volatile("{\n\tmbarrier.arrive.expect_tx.shared::cta.b64 _, [%1], %0;\n}" ::"r"(txBytes), "r"(addr) : "memory");
}

template <int ClusterSize>
struct TmemAllocator {
  static_assert(ClusterSize == 1 || ClusterSize == 2);

  MSCCLPP_DEVICE_INLINE void allocate(int columns, uint32_t* dst) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
    asm volatile("tcgen05.alloc.cta_group::%2.sync.aligned.shared::cta.b32 [%0], %1;" ::"r"(addr), "r"(columns),
                 "n"(ClusterSize));
  }

  MSCCLPP_DEVICE_INLINE void free(uint32_t tmem, int columns) {
    asm volatile("{\n\ttcgen05.dealloc.cta_group::%2.sync.aligned.b32 %0, %1;\n}" ::"r"(tmem), "r"(columns),
                 "n"(ClusterSize));
  }

  MSCCLPP_DEVICE_INLINE void release_allocation_lock() {
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::%0.sync.aligned;" ::"n"(ClusterSize));
  }
};

template <class Arch = ActiveArch>
MSCCLPP_DEVICE_INLINE void issueMmaF16(uint32_t destination, uint32_t weightAddress, uint64_t activationDescriptor,
                                       uint32_t instruction, uint32_t accumulate) {
  asm volatile(
      "{ .reg .pred p; setp.ne.b32 p, %4, 0;"
      "tcgen05.mma.cta_group::2.kind::f16 [%0], [%1], %2, %3,"
      "{%5,%5,%5,%5,%5,%5,%5,%5}, p; }"
      :
      : "r"(destination), "r"(weightAddress), "l"(activationDescriptor), "r"(instruction), "r"(accumulate),
        "r"(uint32_t(0)));
}

template <int ClusterSize, class Arch = ActiveArch>
MSCCLPP_DEVICE_INLINE void issueMmaBlockScaled(uint32_t destination, uint64_t descriptorA, uint64_t descriptorB,
                                               uint32_t instruction, uint32_t scaleA, uint32_t scaleB,
                                               uint32_t accumulate) {
  static_assert(ClusterSize == 1 || ClusterSize == 2);
  if constexpr (ClusterSize == 1) {
    asm volatile(
        "{ .reg .pred p; setp.ne.b32 p, %6, 0;"
        "tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale [%0], %1, %2, %3, [%4], [%5], p; }"
        :
        : "r"(destination), "l"(descriptorA), "l"(descriptorB), "r"(instruction), "r"(scaleA), "r"(scaleB),
          "r"(accumulate));
  } else {
    asm volatile(
        "{ .reg .pred p; setp.ne.b32 p, %6, 0;"
        "tcgen05.mma.cta_group::2.kind::mxf8f6f4.block_scale [%0], %1, %2, %3, [%4], [%5], p; }"
        :
        : "r"(destination), "l"(descriptorA), "l"(descriptorB), "r"(instruction), "r"(scaleA), "r"(scaleB),
          "r"(accumulate));
  }
}

template <int ClusterSize, class Arch = ActiveArch>
MSCCLPP_DEVICE_INLINE void copyScaleAtomToTmem(uint32_t tmemAddress, uint64_t smemDescriptor) {
  static_assert(ClusterSize == 1 || ClusterSize == 2);
  if constexpr (ClusterSize == 1) {
    asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;" ::"r"(tmemAddress), "l"(smemDescriptor));
  } else {
    asm volatile("tcgen05.cp.cta_group::2.32x128b.warpx4 [%0], %1;" ::"r"(tmemAddress), "l"(smemDescriptor));
  }
}

template <class Arch = ActiveArch>
MSCCLPP_DEVICE_INLINE void storeTmem32x32b8x(uint32_t tmemAddress, const uint32_t (&words)[8]) {
  asm volatile("tcgen05.st.sync.aligned.32x32b.x8.b32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};" ::"r"(tmemAddress),
               "r"(words[0]), "r"(words[1]), "r"(words[2]), "r"(words[3]), "r"(words[4]), "r"(words[5]), "r"(words[6]),
               "r"(words[7]));
}

template <int ReadTokens, class Arch = ActiveArch>
MSCCLPP_DEVICE_INLINE void loadFc1Accumulators(uint32_t address, uint32_t (&values)[ReadTokens]) {
  static_assert(ReadTokens == 8 || ReadTokens == 16 || ReadTokens == 32);
#pragma unroll
  for (int token = 0; token < ReadTokens; token += 8) {
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x8.b32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];\n"
                 : "=r"(values[token]), "=r"(values[token + 1]), "=r"(values[token + 2]), "=r"(values[token + 3]),
                   "=r"(values[token + 4]), "=r"(values[token + 5]), "=r"(values[token + 6]), "=r"(values[token + 7])
                 : "r"(address + token));
  }
}

// 16-datapath TMEM loads return stmatrix fragments: for each 8-column group, thread t receives lanes t/4 and
// t/4 + 8 at columns 2(t%4) and 2(t%4) + 1.
template <int Groups, class Arch = ActiveArch>
MSCCLPP_DEVICE_INLINE void loadFc2Accumulators(uint32_t address, uint32_t (&data)[4 * Groups]) {
  if constexpr (Groups == 4) {
    asm volatile(
        "tcgen05.ld.sync.aligned.16x256b.x4.b32 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, [%16];"
        : "=r"(data[0]), "=r"(data[1]), "=r"(data[2]), "=r"(data[3]), "=r"(data[4]), "=r"(data[5]), "=r"(data[6]),
          "=r"(data[7]), "=r"(data[8]), "=r"(data[9]), "=r"(data[10]), "=r"(data[11]), "=r"(data[12]), "=r"(data[13]),
          "=r"(data[14]), "=r"(data[15])
        : "r"(address));
  } else if constexpr (Groups == 2) {
    asm volatile("tcgen05.ld.sync.aligned.16x256b.x2.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                 : "=r"(data[0]), "=r"(data[1]), "=r"(data[2]), "=r"(data[3]), "=r"(data[4]), "=r"(data[5]),
                   "=r"(data[6]), "=r"(data[7])
                 : "r"(address));
  } else {
    static_assert(Groups == 1);
    asm volatile("tcgen05.ld.sync.aligned.16x256b.x1.b32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(data[0]), "=r"(data[1]), "=r"(data[2]), "=r"(data[3])
                 : "r"(address));
  }
}

template <class Arch = ActiveArch>
MSCCLPP_DEVICE_INLINE void storeMatrixTileTranspose(uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3,
                                                    void* dstShared16B) {
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(dstShared16B));
  asm volatile("stmatrix.sync.aligned.x4.trans.m8n8.shared.b16 [%0], {%1,%2,%3,%4};" ::"r"(addr), "r"(w0), "r"(w1),
               "r"(w2), "r"(w3));
}

#endif  // defined(__CUDACC__)

}  // namespace mscclpp::megamoe::hal

#endif  // MSCCLPP_EXT_MEGAMOE_HAL_TCGEN05_CUH_
