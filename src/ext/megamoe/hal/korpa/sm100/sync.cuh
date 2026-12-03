// Copyright (c) 2026 Changho Hwang
// Licensed under the MIT License.

#ifndef KORPA_ARCH_SM100_SYNC_CUH_
#define KORPA_ARCH_SM100_SYNC_CUH_

#include <cstdint>

#if defined(__CUDA_ARCH__) && (!defined(__CUDA_ARCH_FAMILY_SPECIFIC__) || __CUDA_ARCH_FAMILY_SPECIFIC__ != 1000)
#error "korpa/arch/sm100 requires an sm_100f or sm_100a compilation target"
#endif

namespace korpa::sm100 {

// Hardware named-barrier IDs on SM100 (distinct from CUTLASS user IDs, which offset by +8).
inline constexpr uint32_t kEpilogueBarrierId = 1u;
inline constexpr uint32_t kTransformBarrierId = 3u;
inline constexpr uint32_t kFirstUserBarrierId = 8u;

// Elect exactly one active lane in a full converged warp.
// Unit: Warp scheduler (ELECT) | Arch: sm_100f/sm_100a
// Preconditions: All 32 lanes of the warp must execute convergently.
// Provenance: PTX ISA 9.0 / NVIDIA CUTLASS 4.2.1 / MSCCL++ MegaMoE.
__device__ __forceinline__ bool warp_elect() {
  uint32_t pred = 0u;
  uint32_t lane = 0u;
  asm volatile(
      "{\n\t"
      ".reg .b32 rx;\n\t"
      ".reg .pred px;\n\t"
      "elect.sync rx|px, %2;\n\t"
      "@px mov.s32 %1, 1;\n\t"
      "mov.s32 %0, rx;\n\t"
      "}"
      : "+r"(lane), "+r"(pred)
      : "r"(0xffffffffu));
  return pred != 0u;
}

// Query this CTA's linear rank within its thread-block cluster.
// Unit: SREG (S2R SR_CLUSTER_CTARANK) | Arch: sm_100f/sm_100a
// Provenance: PTX ISA 9.0 / NVIDIA CUTLASS 4.2.1 / DeepGEMM / MSCCL++ MegaMoE.
__device__ __forceinline__ uint32_t cluster_rank() {
  uint32_t rank;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank));
  return rank;
}

// Query this CTA's X/Y/Z coordinate within its thread-block cluster.
// Unit: SREG | Arch: sm_100f/sm_100a
// Provenance: PTX ISA 9.0 / NVIDIA CUTLASS 4.2.1 / MSCCL++ MegaMoE.
__device__ __forceinline__ uint32_t cluster_id_x() {
  uint32_t x;
  asm volatile("mov.u32 %0, %%cluster_ctaid.x;" : "=r"(x));
  return x;
}

__device__ __forceinline__ uint32_t cluster_id_y() {
  uint32_t y;
  asm volatile("mov.u32 %0, %%cluster_ctaid.y;" : "=r"(y));
  return y;
}

__device__ __forceinline__ uint32_t cluster_id_z() {
  uint32_t z;
  asm volatile("mov.u32 %0, %%cluster_ctaid.z;" : "=r"(z));
  return z;
}

// Initialize one 8-byte shared-memory mbarrier with expected arrival count.
// Unit: SMEM barrier unit (SYNCS.EXCH.64) | Arch: sm_100f/sm_100a
// Preconditions: Single elected lane; mbar_smem_addr is 8-byte aligned SMEM offset (__cvta_generic_to_shared);
//                follow with fence_mbar_init_cluster() before any CTA or TMA uses the barrier.
// Provenance: PTX ISA 9.0 / NVIDIA CUTLASS 4.2.1 / MSCCL++ MegaMoE.
__device__ __forceinline__ void mbar_init_cta(uint32_t mbar_smem_addr, uint32_t arrive_count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(mbar_smem_addr), "r"(arrive_count) : "memory");
}

// Make mbarrier.init writes visible to all CTAs in the cluster and the async proxy.
// Unit: Memory fence | Arch: sm_100f/sm_100a
// Preconditions: Execute after mbar_init_cta() and before cluster/CTA sync publishing the barriers.
// Provenance: PTX ISA 9.0 / NVIDIA CUTLASS 4.2.1 / MSCCL++ MegaMoE.
__device__ __forceinline__ void fence_mbar_init_cluster() {
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}

// Order generic SMEM writes before async proxy reads (e.g. TMA store or UTCCP/UMMA after SMEM init).
// Unit: Async proxy fence (FENCE.VIEW.ASYNC.S) | Arch: sm_100f/sm_100a
// Preconditions: Call in threads that wrote SMEM before signaling TMA/UMMA to read it.
// Provenance: PTX ISA 9.0 / NVIDIA CUTLASS 4.2.1 / MSCCL++ MegaMoE.
__device__ __forceinline__ void fence_async_smem_cta() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }

// Order generic global writes before async proxy global reads (e.g. TMA load of freshly written global buffers).
// Unit: Async proxy fence (FENCE.VIEW.ASYNC.G) | Arch: sm_100f/sm_100a
// Preconditions: Call in threads that wrote global memory before publishing readiness for a TMA consumer.
// Provenance: PTX ISA 9.0 / MSCCL++ MegaMoE.
__device__ __forceinline__ void fence_async_global() { asm volatile("fence.proxy.async.global;" ::: "memory"); }

// Local-CTA arrival on a shared-memory mbarrier (arrival count += 1, tx bytes += 0).
// Unit: SMEM barrier unit (SYNCS.ARRIVE) | Arch: sm_100f/sm_100a
// Preconditions: mbar_smem_addr is an initialized 8-byte aligned local SMEM mbarrier address.
// Provenance: PTX ISA 9.0 / NVIDIA CUTLASS 4.2.1.
__device__ __forceinline__ void mbar_arrive_cta(uint32_t mbar_smem_addr) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(mbar_smem_addr) : "memory");
}

// Local-CTA arrival adding expected TMA transaction bytes to a shared-memory mbarrier.
// Unit: SMEM barrier unit (SYNCS.ARRIVE.TRANS64) | Arch: sm_100f/sm_100a
// Preconditions: Single elected producer lane (CTA 0 in a 2-CTA TMA group); tx_bytes must match total
//                bytes delivered to this barrier across all issued TMA transfers for the stage.
// Provenance: PTX ISA 9.0 / NVIDIA CUTLASS 4.2.1 / MSCCL++ MegaMoE.
__device__ __forceinline__ void mbar_arrive_tx_cta(uint32_t mbar_smem_addr, uint32_t tx_bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(mbar_smem_addr), "r"(tx_bytes)
               : "memory");
}

// Remote-CTA cluster arrival on a peer CTA's mbarrier via mapa.shared::cluster.
// Unit: Cluster SMEM + barrier unit (MAPA + SYNCS.ARRIVE) | Arch: sm_100f/sm_100a
// Preconditions: Executing inside a valid cluster; target_cta_rank < cluster_size; mbar_smem_addr is the
//                local SMEM offset matching the symmetric mbarrier offset on target_cta_rank.
// Provenance: PTX ISA 9.0 / NVIDIA CUTLASS 4.2.1 / MSCCL++ MegaMoE.
__device__ __forceinline__ void mbar_arrive_peer(uint32_t mbar_smem_addr, uint32_t target_cta_rank) {
  asm volatile(
      "{\n\t"
      ".reg .b32 rem_addr;\n\t"
      "mapa.shared::cluster.u32 rem_addr, %0, %1;\n\t"
      "mbarrier.arrive.shared::cluster.b64 _, [rem_addr];\n\t"
      "}" ::"r"(mbar_smem_addr),
      "r"(target_cta_rank)
      : "memory");
}

// Fast arrival to CTA 0 (even peer) in a 2-CTA cluster without a mapa instruction.
// Unit: Cluster barrier unit (SYNCS.ARRIVE) | Arch: sm_100f/sm_100a
// Preconditions: 2-CTA cluster (ranks 0 and 1); bit 24 of shared::cluster address encodes CTA rank parity,
//                so clearing bit 24 (& 0xfeffffffu) maps CTA 1's mbarrier offset directly to CTA 0.
// Provenance: MSCCL++ MegaMoE / NVIDIA CUTLASS 4.2.1.
__device__ __forceinline__ void mbar_arrive_leader_cta2(uint32_t mbar_smem_addr) {
  const uint32_t leader_addr = mbar_smem_addr & 0xfeffffffu;
  asm volatile("mbarrier.arrive.shared::cluster.b64 _, [%0];" ::"r"(leader_addr) : "memory");
}

// Predicated remote-CTA expect-tx arrival (used when a leader updates a peer CTA's mbarrier).
// Unit: Cluster SMEM + barrier unit (MAPA + SYNCS.ARRIVE.TRANS64) | Arch: sm_100f/sm_100a
// Preconditions: When pred != 0, maps mbar_smem_addr to target_cta_rank and adds tx_bytes + 1 arrival.
// Provenance: PTX ISA 9.0 / NVIDIA CUTLASS 4.2.1.
__device__ __forceinline__ void mbar_arrive_peer_tx(uint32_t mbar_smem_addr, uint32_t target_cta_rank,
                                                    uint32_t tx_bytes, uint32_t pred) {
  asm volatile(
      "{\n\t"
      ".reg .pred p;\n\t"
      ".reg .b32 rem_addr;\n\t"
      "setp.ne.u32 p, %2, 0;\n\t"
      "@p mapa.shared::cluster.u32 rem_addr, %0, %1;\n\t"
      "@p mbarrier.arrive.expect_tx.shared::cluster.b64 _, [rem_addr], %3;\n\t"
      "}" ::"r"(mbar_smem_addr),
      "r"(target_cta_rank), "r"(pred), "r"(tx_bytes)
      : "memory");
}

// Non-blocking parity try-wait for next-stage pipeline lookahead (skips spin loop when stage is ready).
// Unit: SMEM barrier unit (SYNCS.PHASECHK.TRANS64.TRYWAIT) | Arch: sm_100f/sm_100a
// Preconditions: phase is 0 or 1. Returns true if the barrier has already completed `phase`.
// Provenance: PTX ISA 9.0 / NVIDIA CUTLASS 4.2.1 / MSCCL++ MegaMoE.
__device__ __forceinline__ bool mbar_try_wait_parity_cta(uint32_t mbar_smem_addr, uint32_t phase) {
  uint32_t ready;
  asm volatile(
      "{\n\t"
      ".reg .pred p;\n\t"
      "mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n\t"
      "selp.b32 %0, 1, 0, p;\n\t"
      "}"
      : "=r"(ready)
      : "r"(mbar_smem_addr), "r"(phase)
      : "memory");
  return ready != 0u;
}

// Non-blocking parity test-wait (does not sleep/yield; ideal for telemetry or speculative readiness checks).
// Unit: SMEM barrier unit (SYNCS.PHASECHK.TRANS64) | Arch: sm_100f/sm_100a
// Preconditions: phase is 0 or 1; when pred == 0, skips the hardware probe.
// Provenance: PTX ISA 9.0 / NVIDIA CUTLASS 4.2.1 / MSCCL++ MegaMoE.
__device__ __forceinline__ bool mbar_test_wait_parity_cta(uint32_t mbar_smem_addr, uint32_t phase, uint32_t pred = 1u) {
  uint32_t ready;
  asm volatile(
      "{\n\t"
      ".reg .pred p_ready;\n\t"
      ".reg .pred p_en;\n\t"
      "setp.ne.u32 p_en, %3, 0;\n\t"
      "@p_en mbarrier.test_wait.parity.shared::cta.b64 p_ready, [%1], %2;\n\t"
      "selp.b32 %0, 1, 0, p_ready;\n\t"
      "}"
      : "=r"(ready)
      : "r"(mbar_smem_addr), "r"(phase), "r"(pred)
      : "memory");
  return ready != 0u;
}

// Blocking parity wait on a shared-memory mbarrier with 10 ms suspend-hint timeout loop.
// Unit: SMEM barrier unit (SYNCS.PHASECHK.TRANS64.TRYWAIT + NANOSLEEP) | Arch: sm_100f/sm_100a
// Preconditions: phase is 0 or 1; pair with mbar_try_wait_parity_cta() lookahead to skip entering this loop
//                in the steady state.
// Provenance: PTX ISA 9.0 / NVIDIA CUTLASS 4.2.1 / MSCCL++ MegaMoE.
__device__ __forceinline__ void mbar_wait_parity_cta(uint32_t mbar_smem_addr, uint32_t phase) {
  constexpr uint32_t kTimeoutNs = 0x989680u;  // 10,000,000 ns suspend hint
  asm volatile(
      "{\n\t"
      ".reg .pred p;\n\t"
      "LAB_WAIT:\n\t"
      "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1, %2;\n\t"
      "@p bra DONE;\n\t"
      "bra LAB_WAIT;\n\t"
      "DONE:\n\t"
      "}" ::"r"(mbar_smem_addr),
      "r"(phase), "r"(kTimeoutNs)
      : "memory");
}

// Hardware named-barrier sync/arrive across a subset of warps in a CTA.
// Unit: CTA barrier unit (BAR.SYNC / BAR.ARV) | Arch: sm_100f/sm_100a
// Preconditions: barrier_id in [0, 15]; thread_count is a multiple of 32 matching all participating warps.
//                Use kFirstUserBarrierId + N (>= 8) for custom producer/consumer warpgroup handoffs so they
//                do not collide with kEpilogueBarrierId (1) or kTransformBarrierId (3).
// Provenance: PTX ISA 9.0 / NVIDIA CUTLASS 4.2.1 / MSCCL++ MegaMoE.
__device__ __forceinline__ void bar_sync_cta(uint32_t barrier_id, uint32_t thread_count) {
  asm volatile("bar.sync %0, %1;" ::"r"(barrier_id), "r"(thread_count) : "memory");
}

__device__ __forceinline__ void bar_arrive_cta(uint32_t barrier_id, uint32_t thread_count) {
  asm volatile("bar.arrive %0, %1;" ::"r"(barrier_id), "r"(thread_count) : "memory");
}

// Dynamic per-warpgroup register reallocation for warp-specialized kernels.
// Unit: Register file allocator (USETMAXREG.TRY_ALLOC.CTAPOOL / USETMAXREG.DEALLOC.CTAPOOL) | Arch: sm_100f/sm_100a
// Preconditions: Executed convergently by a complete 128-thread warpgroup; RegCount in [24, 256] multiple of 8;
//                total registers across all warpgroups must stay within the CTA's launch-time register budget.
// Provenance: PTX ISA 9.0 / MSCCL++ MegaMoE.
template <uint32_t RegCount>
__device__ __forceinline__ void reg_inc_wg() {
  static_assert(RegCount >= 24 && RegCount <= 256 && RegCount % 8 == 0);
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" ::"n"(RegCount));
}

template <uint32_t RegCount>
__device__ __forceinline__ void reg_dec_wg() {
  static_assert(RegCount >= 24 && RegCount <= 256 && RegCount % 8 == 0);
  asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" ::"n"(RegCount));
}

// Full cluster-wide barrier (arrive + wait) across all CTAs in the cluster.
// Unit: Cluster barrier | Arch: sm_100f/sm_100a
// Preconditions: All threads of all CTAs in the cluster must arrive convergently.
// Provenance: PTX ISA 9.0 / MSCCL++ MegaMoE.
__device__ __forceinline__ void cluster_sync() {
  asm volatile("barrier.cluster.arrive.aligned;" ::: "memory");
  asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
}

// Split relaxed cluster barrier arrive / wait so independent local setup (e.g. TMEM alloc or TMA prefetch)
// can overlap with cluster arrival propagation before waiting.
// Unit: Cluster barrier | Arch: sm_100f/sm_100a
// Preconditions: All CTAs in the cluster must execute arrive before wait; relaxed does not order prior global writes.
// Provenance: PTX ISA 9.0 / DeepGEMM.
__device__ __forceinline__ void cluster_arrive_relaxed() {
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
}

__device__ __forceinline__ void cluster_wait() { asm volatile("barrier.cluster.wait.aligned;" ::: "memory"); }

}  // namespace korpa::sm100

#endif  // KORPA_ARCH_SM100_SYNC_CUH_
