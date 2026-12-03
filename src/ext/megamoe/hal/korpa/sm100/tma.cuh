// Copyright (c) 2026 Changho Hwang
// Licensed under the MIT License.

#ifndef KORPA_ARCH_SM100_TMA_CUH_
#define KORPA_ARCH_SM100_TMA_CUH_

#include <cstdint>

#if defined(__CUDA_ARCH__) && (!defined(__CUDA_ARCH_FAMILY_SPECIFIC__) || __CUDA_ARCH_FAMILY_SPECIFIC__ != 1000)
#error "korpa/arch/sm100 requires an sm_100f or sm_100a compilation target"
#endif

namespace korpa::sm100 {

// L2 cache eviction priority descriptors for the TMA L2::cache_hint operand.
inline constexpr uint64_t kTmaL2EvictNormal = 0x1000000000000000ull;
inline constexpr uint64_t kTmaL2EvictFirst = 0x12F0000000000000ull;
inline constexpr uint64_t kTmaL2EvictLast = 0x14F0000000000000ull;

// Prefetch a 128-byte CUtensorMap descriptor into constant/L1 cache before entering the K-tile loop.
// Unit: TMA descriptor cache | Arch: sm_100f/sm_100a
// Preconditions: Call once from an elected loader lane; tmap_ptr points to a 64-byte-aligned CUtensorMap
//                (typically in __grid_constant__ kernel parameters).
// Provenance: PTX ISA 9.0 / NVIDIA CUTLASS 4.2.1 / DeepGEMM / MSCCL++ MegaMoE.
__device__ __forceinline__ void tma_prefetch(const void* tmap_ptr) {
  const uint64_t addr = reinterpret_cast<uint64_t>(tmap_ptr);
  asm volatile("prefetch.tensormap [%0];" ::"l"(addr) : "memory");
}

// 2D TMA load in a 2-CTA cooperative MMA cluster (cta_group::2).
// Unit: TMA load (UTMALDG.2D.2CTA) | Arch: sm_100f/sm_100a
// Preconditions: Single elected lane on each CTA of a 2-CTA cluster; smem_dst is 128-byte aligned local SMEM;
//                bit 24 of mbar_smem_addr is cleared so both CTA 0 and CTA 1 credit CTA 0's mbarrier.
// Provenance: PTX ISA 9.0 / DeepGEMM.
__device__ __forceinline__ void tma_load_2d_cta2(uint32_t smem_dst, const void* tmap_ptr, uint32_t mbar_smem_addr,
                                                 int32_t c0, int32_t c1, uint64_t l2_hint = kTmaL2EvictNormal) {
  const uint64_t tmap = reinterpret_cast<uint64_t>(tmap_ptr);
  const uint32_t leader_mbar = mbar_smem_addr & 0xfeffffffu;
  asm volatile(
      "cp.async.bulk.tensor.2d.cta_group::2.shared::cluster.global."
      "mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%3, %4}], [%2], %5;" ::"r"(smem_dst),
      "l"(tmap), "r"(leader_mbar), "r"(c0), "r"(c1), "l"(l2_hint)
      : "memory");
}

// 3D TMA load for a 1-CTA cluster (e.g. K-major A/B tensor indexed by (k, row, expert/batch)).
// Unit: TMA load (UTMALDG.3D) | Arch: sm_100f/sm_100a
// Preconditions: Single elected loader lane; smem_dst 128-byte aligned; mbar_smem_addr already armed via
//                mbar_arrive_tx_cta().
// Provenance: PTX ISA 9.0 / NVIDIA CUTLASS 4.2.1 / MSCCL++ MegaMoE.
__device__ __forceinline__ void tma_load_3d_cta1(uint32_t smem_dst, const void* tmap_ptr, uint32_t mbar_smem_addr,
                                                 int32_t c0, int32_t c1, int32_t c2,
                                                 uint64_t l2_hint = kTmaL2EvictNormal) {
  const uint64_t tmap = reinterpret_cast<uint64_t>(tmap_ptr);
  asm volatile(
      "cp.async.bulk.tensor.3d.shared::cluster.global."
      "mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%3, %4, %5}], [%2], %6;" ::"r"(smem_dst),
      "l"(tmap), "r"(mbar_smem_addr), "r"(c0), "r"(c1), "r"(c2), "l"(l2_hint)
      : "memory");
}

// 3D TMA load for a 2-CTA cooperative cluster (cta_group::2), crediting leader CTA 0's mbarrier.
// Unit: TMA load (UTMALDG.3D.2CTA) | Arch: sm_100f/sm_100a
// Preconditions: Elected lane on CTA 0 and CTA 1; CTA 0 arms mbar_smem_addr with combined cluster tx_bytes;
//                each CTA loads its own SMEM slice (e.g. half of M for weights, half of N for activations).
// Provenance: PTX ISA 9.0 / MSCCL++ MegaMoE.
__device__ __forceinline__ void tma_load_3d_cta2(uint32_t smem_dst, const void* tmap_ptr, uint32_t mbar_smem_addr,
                                                 int32_t c0, int32_t c1, int32_t c2,
                                                 uint64_t l2_hint = kTmaL2EvictNormal) {
  const uint64_t tmap = reinterpret_cast<uint64_t>(tmap_ptr);
  const uint32_t leader_mbar = mbar_smem_addr & 0xfeffffffu;
  asm volatile(
      "cp.async.bulk.tensor.3d.cta_group::2.shared::cluster.global."
      "mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%3, %4, %5}], [%2], %6;" ::"r"(smem_dst),
      "l"(tmap), "r"(leader_mbar), "r"(c0), "r"(c1), "r"(c2), "l"(l2_hint)
      : "memory");
}

// 4D TMA load for a 1-CTA cluster (block-scaled SFA/SFB 512-byte 128x128 scale atoms).
// Unit: TMA load (UTMALDG.4D) | Arch: sm_100f/sm_100a
// Preconditions: Single elected loader lane; smem_dst 128-byte aligned; tensor map encodes
//                (256 u16 pairs, k_or_row_blocks, row_or_k_blocks, experts).
// Provenance: PTX ISA 9.0 / NVIDIA CUTLASS 4.2.1 / MSCCL++ MegaMoE.
__device__ __forceinline__ void tma_load_4d_cta1(uint32_t smem_dst, const void* tmap_ptr, uint32_t mbar_smem_addr,
                                                 int32_t c0, int32_t c1, int32_t c2, int32_t c3,
                                                 uint64_t l2_hint = kTmaL2EvictNormal) {
  const uint64_t tmap = reinterpret_cast<uint64_t>(tmap_ptr);
  asm volatile(
      "cp.async.bulk.tensor.4d.shared::cluster.global."
      "mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%3, %4, %5, %6}], [%2], %7;" ::"r"(smem_dst),
      "l"(tmap), "r"(mbar_smem_addr), "r"(c0), "r"(c1), "r"(c2), "r"(c3), "l"(l2_hint)
      : "memory");
}

// 4D TMA load for a 2-CTA cooperative cluster without multicast (e.g. per-CTA weight scales SFA).
// Unit: TMA load (UTMALDG.4D.2CTA) | Arch: sm_100f/sm_100a
// Preconditions: Elected lane on CTA 0 and CTA 1; each CTA loads its own 128-row SFA atom into local SMEM
//                while crediting CTA 0's mbarrier via bit-24 masking.
// Provenance: PTX ISA 9.0 / MSCCL++ MegaMoE.
__device__ __forceinline__ void tma_load_4d_cta2(uint32_t smem_dst, const void* tmap_ptr, uint32_t mbar_smem_addr,
                                                 int32_t c0, int32_t c1, int32_t c2, int32_t c3,
                                                 uint64_t l2_hint = kTmaL2EvictNormal) {
  const uint64_t tmap = reinterpret_cast<uint64_t>(tmap_ptr);
  const uint32_t leader_mbar = mbar_smem_addr & 0xfeffffffu;
  asm volatile(
      "cp.async.bulk.tensor.4d.cta_group::2.shared::cluster.global."
      "mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%3, %4, %5, %6}], [%2], %7;" ::"r"(smem_dst),
      "l"(tmap), "r"(leader_mbar), "r"(c0), "r"(c1), "r"(c2), "r"(c3), "l"(l2_hint)
      : "memory");
}

// 4D TMA multicast load in a 2-CTA cluster (e.g. activation scale factors SFB replicated to both CTAs).
// Unit: TMA multicast load (UTMALDG.4D.MULTICAST.2CTA) | Arch: sm_100f/sm_100a
// Preconditions: Elected lane on CTA 0 and CTA 1; cta_mask = 0x3u broadcasts each CTA's slice to both CTAs
//                at identical smem_dst offsets; CTA 0 arms mbar with total multicast bytes across both CTAs.
// Provenance: PTX ISA 9.0 / MSCCL++ MegaMoE.
__device__ __forceinline__ void tma_load_4d_cta2_mcast(uint32_t smem_dst, const void* tmap_ptr, uint32_t mbar_smem_addr,
                                                       uint16_t cta_mask, int32_t c0, int32_t c1, int32_t c2,
                                                       int32_t c3, uint64_t l2_hint = kTmaL2EvictLast) {
  const uint64_t tmap = reinterpret_cast<uint64_t>(tmap_ptr);
  const uint32_t leader_mbar = mbar_smem_addr & 0xfeffffffu;
  asm volatile(
      "cp.async.bulk.tensor.4d.cta_group::2.shared::cluster.global."
      "mbarrier::complete_tx::bytes.multicast::cluster.L2::cache_hint "
      "[%0], [%1, {%4, %5, %6, %7}], [%2], %3, %8;" ::"r"(smem_dst),
      "l"(tmap), "r"(leader_mbar), "h"(cta_mask), "r"(c0), "r"(c1), "r"(c2), "r"(c3), "l"(l2_hint)
      : "memory");
}

// Scenario helper: 2-row-atom SFB TMA multicast load for wide TileN in {192, 256} on a 2-CTA cluster.
// Each CTA loads one complete 128-row scale atom (all KBlocks = TileK / 128) and multicasts it to both CTAs
// so both CTAs observe identical [row_atom=0..1][k_block=0..KBlocks-1][512B] SMEM stages.
// Unit: TMA multicast load (UTMALDG.4D.MULTICAST.2CTA) | Arch: sm_100f/sm_100a
// Preconditions: Elected lane on CTA 0 and CTA 1; sfb_tmap has extent {256, kBlocks, rowBlocks, experts} and
//                box {256, k_blocks_per_tile, 1, 1}; start_row_block = (tile_idx * TileN) / 128.
// Provenance: MSCCL++ MegaMoE.
__device__ __forceinline__ void tma_load_4d_sfb2row_cta2_mcast(uint32_t smem_sfb_base, const void* sfb_tmap,
                                                               uint32_t mbar_smem_addr, uint32_t cta_idx,
                                                               uint32_t stage, uint32_t k_blocks_per_tile,
                                                               int32_t start_row_block, int32_t k_tile,
                                                               int32_t expert) {
  const uint32_t atom_bytes = k_blocks_per_tile * 512u;
  const uint32_t stage_bytes = 2u * atom_bytes;
  const uint32_t smem_dst = smem_sfb_base + stage * stage_bytes + cta_idx * atom_bytes;
  tma_load_4d_cta2_mcast(smem_dst, sfb_tmap, mbar_smem_addr, 0x3u, 0, k_tile * int32_t(k_blocks_per_tile),
                         start_row_block + int32_t(cta_idx), expert, kTmaL2EvictLast);
}

// Indexed 2D TMA Gather4 load for a 1-CTA cluster: gathers 4 non-contiguous rows at a shared column offset.
// Unit: TMA gather load (UTMALDG.2D.GATHER4) | Arch: sm_100f/sm_100a
// Preconditions: Single elected loader lane; smem_dst is 128-byte aligned; mbar_smem_addr is armed via
//                mbar_arrive_tx_cta(); tensor map encodes a 2D global matrix with tile box width matching `col`.
// Provenance: PTX ISA 9.0 / CUDA 13.0 CCCL.
__device__ __forceinline__ void tma_load_2d_gather4_cta1(uint32_t smem_dst, const void* tmap_ptr,
                                                         uint32_t mbar_smem_addr, int32_t col, int32_t row0,
                                                         int32_t row1, int32_t row2, int32_t row3) {
  const uint64_t tmap = reinterpret_cast<uint64_t>(tmap_ptr);
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cta.global.tile::gather4.mbarrier::complete_tx::bytes "
      "[%0], [%1, {%2, %3, %4, %5, %6}], [%7];" ::"r"(smem_dst),
      "l"(tmap), "r"(col), "r"(row0), "r"(row1), "r"(row2), "r"(row3), "r"(mbar_smem_addr)
      : "memory");
}

// Indexed 2D TMA Gather4 load in a 2-CTA cooperative cluster (cta_group::2), crediting leader CTA 0's mbarrier.
// Unit: TMA gather load (UTMALDG.2D.GATHER4.2CTA) | Arch: sm_100f/sm_100a
// Preconditions: Elected lane on CTA 0 and CTA 1; smem_dst is 128-byte aligned; bit 24 of mbar_smem_addr is cleared
//                so both CTAs credit leader CTA 0's mbarrier.
// Provenance: PTX ISA 9.0 / CUDA 13.0 CCCL.
__device__ __forceinline__ void tma_load_2d_gather4_cta2(uint32_t smem_dst, const void* tmap_ptr,
                                                         uint32_t mbar_smem_addr, int32_t col, int32_t row0,
                                                         int32_t row1, int32_t row2, int32_t row3) {
  const uint64_t tmap = reinterpret_cast<uint64_t>(tmap_ptr);
  const uint32_t leader_mbar = mbar_smem_addr & 0xfeffffffu;
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cta.global.tile::gather4.mbarrier::complete_tx::bytes.cta_group::2 "
      "[%0], [%1, {%2, %3, %4, %5, %6}], [%7];" ::"r"(smem_dst),
      "l"(tmap), "r"(col), "r"(row0), "r"(row1), "r"(row2), "r"(row3), "r"(leader_mbar)
      : "memory");
}

// Indexed 2D TMA Gather4 multicast load in a 2-CTA cooperative cluster (cta_group::2, multicast::cluster).
// Unit: TMA gather multicast load (UTMALDG.2D.GATHER4.MULTICAST.2CTA) | Arch: sm_100f/sm_100a
// Preconditions: Elected lane on CTA 0 and CTA 1; cta_mask (e.g. 0x3u) broadcasts gathered rows to peer CTAs;
//                CTA 0 arms mbar with combined multicast transaction bytes across participating CTAs.
// Provenance: PTX ISA 9.0 / CUDA 13.0 CCCL.
__device__ __forceinline__ void tma_load_2d_gather4_cta2_mcast(uint32_t smem_dst, const void* tmap_ptr,
                                                               uint32_t mbar_smem_addr, uint16_t cta_mask, int32_t col,
                                                               int32_t row0, int32_t row1, int32_t row2, int32_t row3) {
  const uint64_t tmap = reinterpret_cast<uint64_t>(tmap_ptr);
  const uint32_t leader_mbar = mbar_smem_addr & 0xfeffffffu;
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cluster.global.tile::gather4.mbarrier::complete_tx::bytes."
      "multicast::cluster.cta_group::2 [%0], [%1, {%2, %3, %4, %5, %6}], [%7], %8;" ::"r"(smem_dst),
      "l"(tmap), "r"(col), "r"(row0), "r"(row1), "r"(row2), "r"(row3), "r"(leader_mbar), "h"(cta_mask)
      : "memory");
}

// 2D TMA store from CTA shared memory to global memory (bulk_group tracking).
// Unit: TMA store (UTMASTG.2D) | Arch: sm_100f/sm_100a
// Preconditions: Single elected epilogue lane after fence_async_smem_cta() + epilogue bar.sync;
//                follow with tma_commit_store() and tma_wait_store_read<N>().
// Provenance: PTX ISA 9.0 / DeepGEMM.
__device__ __forceinline__ void tma_store_2d_cta(const void* tmap_ptr, uint32_t smem_src, int32_t c0, int32_t c1) {
  const uint64_t tmap = reinterpret_cast<uint64_t>(tmap_ptr);
  asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%2, %3}], [%1];" ::"l"(tmap), "r"(smem_src),
               "r"(c0), "r"(c1)
               : "memory");
}

// 3D TMA store from CTA shared memory to global memory (bulk_group tracking).
// Unit: TMA store (UTMASTG.3D) | Arch: sm_100f/sm_100a
// Preconditions: Single elected epilogue lane after fence_async_smem_cta() + epilogue bar.sync;
//                follow with tma_commit_store() and tma_wait_store_read<N>().
// Provenance: PTX ISA 9.0 / NVIDIA CUTLASS 4.2.1.
__device__ __forceinline__ void tma_store_3d_cta(const void* tmap_ptr, uint32_t smem_src, int32_t c0, int32_t c1,
                                                 int32_t c2) {
  const uint64_t tmap = reinterpret_cast<uint64_t>(tmap_ptr);
  asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];" ::"l"(tmap),
               "r"(smem_src), "r"(c0), "r"(c1), "r"(c2)
               : "memory");
}

// 2D TMA async bulk atomic reduce-add from CTA shared memory into global memory (bulk_group tracking).
// Unit: TMA reduce-add (UTMAREDG.2D.ADD) | Arch: sm_100f/sm_100a
// Preconditions: Single elected epilogue/combine lane after fence_async_smem_cta(); tensor map element type must
//                support TMA reduction (e.g. FP16/BF16/FP32/S32/U32); track via tma_commit_store() + wait.
// Provenance: PTX ISA 9.0 / NVIDIA CUTLASS 4.2.1.
__device__ __forceinline__ void tma_reduce_add_2d_cta(const void* tmap_ptr, uint32_t smem_src, int32_t c0, int32_t c1) {
  const uint64_t tmap = reinterpret_cast<uint64_t>(tmap_ptr);
  asm volatile("cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.bulk_group [%0, {%2, %3}], [%1];" ::"l"(tmap),
               "r"(smem_src), "r"(c0), "r"(c1)
               : "memory");
}

// 3D TMA async bulk atomic reduce-add from CTA shared memory into global memory (bulk_group tracking).
// Unit: TMA reduce-add (UTMAREDG.3D.ADD) | Arch: sm_100f/sm_100a
// Preconditions: Single elected epilogue/combine lane after fence_async_smem_cta(); tensor map element type must
//                support TMA reduction; track completion via tma_commit_store() + tma_wait_store_read<N>().
// Provenance: PTX ISA 9.0 / NVIDIA CUTLASS 4.2.1.
__device__ __forceinline__ void tma_reduce_add_3d_cta(const void* tmap_ptr, uint32_t smem_src, int32_t c0, int32_t c1,
                                                      int32_t c2) {
  const uint64_t tmap = reinterpret_cast<uint64_t>(tmap_ptr);
  asm volatile("cp.reduce.async.bulk.tensor.3d.global.shared::cta.add.bulk_group [%0, {%2, %3, %4}], [%1];" ::"l"(tmap),
               "r"(smem_src), "r"(c0), "r"(c1), "r"(c2)
               : "memory");
}

// Seal all prior bulk_group TMA stores into one commit group for pipelined read-completion waits.
// Unit: TMA store pipeline | Arch: sm_100f/sm_100a
// Provenance: PTX ISA 9.0 / NVIDIA CUTLASS 4.2.1 / DeepGEMM.
__device__ __forceinline__ void tma_commit_store() { asm volatile("cp.async.bulk.commit_group;" ::: "memory"); }

// Wait until at most `MaxPendingGroups` TMA store groups still read from SMEM (source-reuse safe).
// Unit: TMA store pipeline (DEPBAR) | Arch: sm_100f/sm_100a
// Preconditions: Use MaxPendingGroups = 0 before kernel exit; use N - 1 for an N-stage epilogue SMEM ring.
// Provenance: PTX ISA 9.0 / NVIDIA CUTLASS 4.2.1 / DeepGEMM.
template <int MaxPendingGroups>
__device__ __forceinline__ void tma_wait_store_read() {
  static_assert(MaxPendingGroups >= 0 && MaxPendingGroups <= 7);
  asm volatile("cp.async.bulk.wait_group.read %0;" ::"n"(MaxPendingGroups) : "memory");
}

}  // namespace korpa::sm100

#endif  // KORPA_ARCH_SM100_TMA_CUH_
