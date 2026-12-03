// Copyright (c) 2026 Changho Hwang
// Licensed under the MIT License.

#ifndef KORPA_ARCH_SM100_UMMA_CUH_
#define KORPA_ARCH_SM100_UMMA_CUH_

#include <cstdint>

#if defined(__CUDA_ARCH__) && (!defined(__CUDA_ARCH_FAMILY_SPECIFIC__) || __CUDA_ARCH_FAMILY_SPECIFIC__ != 1000)
#error "korpa/arch/sm100 requires an sm_100f or sm_100a compilation target"
#endif

namespace korpa::sm100 {

// ============================================================================
// SM100 SMEM Matrix Descriptors (32-bit low-word arithmetic in 16-byte units)
// ============================================================================
// CRITICAL CODEGEN RULE:
// Always compute SMEM descriptor offsets in 16-byte units using unsigned 32-bit
// addition on the low word (`base_lo + offset16`), then OR/concat the constant
// upper 32-bit layout word (`hi << 32`). Because SM100 SMEM is <= 228 KB
// (< 16,384 16-byte units, 14 bits), `(base_addr >> 4) + offset16` cannot carry
// out of bits [0..13], let alone bit 31.
//
// WARNING: Adding a signed byte offset (`desc + offset / 16`) in 64-bit math
// forces ptxas to emit `UIADD3.64` + `USHF.R.S32.HI` sign-extension on the MMA
// issue path (adding ~26 SASS slots per K128 stage and measurable kernel latency
// regressions on Blackwell block-scaled MMA loops).

// Precompute the invariant low 32-bit base word for an SM100 SMEM descriptor.
// Encodes leading-dimension offset = 1 (bit 16) and 14-bit 16-byte-aligned SMEM base address.
// Unit: Integer ALU | Arch: sm_100f/sm_100a
// Provenance: PTX ISA 9.0 / NVIDIA CUTLASS 4.2.1 / MSCCL++ MegaMoE.
__host__ __device__ __forceinline__ constexpr uint32_t desc_base_lo_smem(uint32_t smem_addr) {
  return (1u << 16) | ((smem_addr >> 4) & 0x3fffu);
}

// Construct a 64-bit SM100 SW128 K-major data SMEM descriptor (SBO = 64 in 16B units, swizzle = 128B, v1).
// Unit: Uniform ALU (zero UIADD3.64 / USHF.R.S32.HI) | Arch: sm_100f/sm_100a
// Preconditions: offset16 is non-negative byte_offset / 16 within the SMEM buffer.
// Provenance: PTX ISA 9.0 / NVIDIA CUTLASS 4.2.1 / MSCCL++ MegaMoE.
__host__ __device__ __forceinline__ constexpr uint64_t desc_smem_sw128_u16(uint32_t base_lo, uint32_t offset16) {
  constexpr uint32_t kHigh = (2u << 29) | (1u << 14) | 64u;  // 0x40004040u
  const uint32_t low = base_lo + offset16;
  return (uint64_t{kHigh} << 32) | low;
}

// Construct a 64-bit SM100 unswizzled scale-factor SMEM descriptor for UTCCP (SBO = 8 in 16B units, v1).
// Unit: Uniform ALU (zero UIADD3.64 / USHF.R.S32.HI) | Arch: sm_100f/sm_100a
// Preconditions: offset16 is atom_index * 32 (each 512-byte 128x128 scale atom = 32 16-byte units).
// Provenance: PTX ISA 9.0 / NVIDIA CUTLASS 4.2.1 / MSCCL++ MegaMoE.
__host__ __device__ __forceinline__ constexpr uint64_t desc_smem_scale_u16(uint32_t base_lo, uint32_t offset16) {
  constexpr uint32_t kHigh = (1u << 14) | 8u;  // 0x00004008u
  const uint32_t low = base_lo + offset16;
  return (uint64_t{kHigh} << 32) | low;
}

// Encode the 32-bit UMMA instruction descriptor for MXFP4 (E2M1) x MXFP8 (E4M3) -> FP32 with UE8M0 scales.
// Bitfields: [4:5]=b_sf_id, [7:9]=a_fmt(5=E2M1), [10:12]=b_fmt(0=E4M3), [17:22]=N/8 (supports N up to 256),
//            [23]=scale_fmt(1=UE8M0), [24:28]=M/16 (8 for C1, 16 for C2), [29:30]=a_sf_id.
// Unit: Uniform ALU | Arch: sm_100f/sm_100a
// Preconditions: cluster_size in {1, 2}; valid_rows in [1, 256]; tmem_sfa/tmem_sfb carry sf_id in bits [30:31].
// Provenance: PTX ISA 9.0 / NVIDIA CUTLASS 4.2.1 / MSCCL++ MegaMoE.
__host__ __device__ __forceinline__ constexpr uint32_t desc_idesc_mxfp4_mxfp8(uint32_t cluster_size,
                                                                              uint32_t valid_rows, uint32_t tmem_sfa,
                                                                              uint32_t tmem_sfb) {
  const uint32_t n_div_8 = ((valid_rows + 15u) / 16u) * 2u;
  return ((8u * cluster_size) << 24) | (1u << 23) | (n_div_8 << 17) | (5u << 7) | ((tmem_sfa >> 1) & 0x60000000u) |
         ((tmem_sfb >> 26) & 0x00000030u);
}

// Operand format codes for SM100 kind::f8f6f4 UMMA instruction descriptors (bits [7:9] for A, [10:12] for B).
inline constexpr uint32_t kUmmaFmtE4m3 = 0u;
inline constexpr uint32_t kUmmaFmtE5m2 = 1u;
inline constexpr uint32_t kUmmaFmtE2m3 = 3u;
inline constexpr uint32_t kUmmaFmtE3m2 = 4u;
inline constexpr uint32_t kUmmaFmtE2m1 = 5u;

// Encode the 32-bit UMMA instruction descriptor for K-major BF16 x BF16 -> FP32 (1-CTA M=128 or 2-CTA M=256).
// Bitfields: [4:5]=d_fmt(1=FP32), [7:9]=a_fmt(1=BF16), [10:12]=b_fmt(1=BF16), [17:22]=N/8, [24:28]=M/16.
// Unit: Uniform ALU | Arch: sm_100f/sm_100a
// Preconditions: cluster_size in {1, 2}; valid_rows in [1, 256].
// Provenance: PTX ISA 9.0 / NVIDIA CUTLASS 4.2.1 / MSCCL++ MegaMoE.
__host__ __device__ __forceinline__ constexpr uint32_t desc_idesc_bf16(uint32_t cluster_size, uint32_t valid_rows) {
  const uint32_t n_div_8 = ((valid_rows + 15u) / 16u) * 2u;
  return ((8u * cluster_size) << 24) | (n_div_8 << 17) | (1u << 10) | (1u << 7) | (1u << 4);
}

// Encode the 32-bit UMMA instruction descriptor for unscaled FP8/FP6/FP4 (kind::f8f6f4) -> FP32 accumulation.
// Bitfields: [4:5]=d_fmt(1=FP32), [7:9]=a_fmt, [10:12]=b_fmt, [15]=a_major(0=K,1=MN), [16]=b_major(0=K,1=MN),
//            [17:22]=N/8, [24:28]=M/16 (8 for C1 M=128, 16 for C2 M=256).
// Unit: Uniform ALU | Arch: sm_100f/sm_100a
// Preconditions: cluster_size in {1, 2}; valid_rows in [1, 256]; a_fmt/b_fmt in {kUmmaFmtE4m3..kUmmaFmtE2m1};
//                MN-major (1) is valid only for E4M3/E5M2 operands.
// Provenance: PTX ISA 9.0 / NVIDIA CUTLASS 4.2.1.
__host__ __device__ __forceinline__ constexpr uint32_t desc_idesc_f8f6f4(uint32_t cluster_size, uint32_t valid_rows,
                                                                         uint32_t a_fmt = kUmmaFmtE4m3,
                                                                         uint32_t b_fmt = kUmmaFmtE4m3,
                                                                         uint32_t a_major = 0u, uint32_t b_major = 0u) {
  const uint32_t n_div_8 = ((valid_rows + 15u) / 16u) * 2u;
  return ((8u * cluster_size) << 24) | (n_div_8 << 17) | ((b_major & 1u) << 16) | ((a_major & 1u) << 15) |
         ((b_fmt & 7u) << 10) | ((a_fmt & 7u) << 7) | (1u << 4);
}

// ============================================================================
// UTCCP: Scale-Factor SMEM -> TMEM Broadcast Copy (tcgen05.cp)
// ============================================================================

// Copy one 512-byte 128x128 scale-factor atom from SMEM to 4 TMEM columns (replicated warpx4) on 1 CTA.
// Unit: Tensor Core copy engine (UTCCP.T.S.4x32dp128bit) | Arch: sm_100f/sm_100a
// Preconditions: Single elected MMA-warp lane; smem_desc built via desc_smem_scale_u16();
//                tmem_col is 4-column aligned.
// Provenance: PTX ISA 9.0 / NVIDIA CUTLASS 4.2.1 / MSCCL++ MegaMoE.
__device__ __forceinline__ void utccp_cp_32x128b_cta1(uint32_t tmem_col, uint64_t smem_desc) {
  asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;" ::"r"(tmem_col), "l"(smem_desc) : "memory");
}

// Copy one 512-byte 128x128 scale-factor atom from SMEM to 4 TMEM columns across a 2-CTA pair.
// Unit: Tensor Core copy engine (UTCCP.T.S.2CTA.4x32dp128bit) | Arch: sm_100f/sm_100a
// Preconditions: Single elected MMA-warp lane on leader CTA 0; both CTAs hold their respective SMEM atoms
//                at identical SMEM offsets (SFA per-CTA, SFB multicast).
// Provenance: PTX ISA 9.0 / MSCCL++ MegaMoE.
__device__ __forceinline__ void utccp_cp_32x128b_cta2(uint32_t tmem_col, uint64_t smem_desc) {
  asm volatile("tcgen05.cp.cta_group::2.32x128b.warpx4 [%0], %1;" ::"r"(tmem_col), "l"(smem_desc) : "memory");
}

// ============================================================================
// UMMA Issue: Block-Scaled MXFP4xMXFP8 & Mixed-Input / Dense BF16 (tcgen05.mma)
// ============================================================================

// Issue one 1-CTA block-scaled MXFP4 x MXFP8 -> FP32 UMMA (K=32, M=128, runtime N<=256).
// Unit: Blackwell Tensor Core (UTCQMMA) | Arch: sm_100f/sm_100a
// Preconditions: Single elected MMA-warp lane; desc_a/desc_b via desc_smem_sw128_u16();
//                tmem_sfa/tmem_sfb populated by utccp_cp_32x128b_cta1(); accumulate=0 on k==0 else 1.
// Provenance: PTX ISA 9.0 / NVIDIA CUTLASS 4.2.1 / MSCCL++ MegaMoE.
__device__ __forceinline__ void umma_mma_mxfp4_mxfp8_cta1(uint32_t tmem_d, uint64_t desc_a, uint64_t desc_b,
                                                          uint32_t idesc, uint32_t tmem_sfa, uint32_t tmem_sfb,
                                                          uint32_t accumulate) {
  asm volatile(
      "{\n\t"
      ".reg .pred p;\n\t"
      "setp.ne.b32 p, %6, 0;\n\t"
      "tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale [%0], %1, %2, %3, [%4], [%5], p;\n\t"
      "}" ::"r"(tmem_d),
      "l"(desc_a), "l"(desc_b), "r"(idesc), "r"(tmem_sfa), "r"(tmem_sfb), "r"(accumulate)
      : "memory");
}

// Issue one 2-CTA block-scaled MXFP4 x MXFP8 -> FP32 UMMA (K=32, M=256, runtime N<=256).
// Unit: Blackwell Tensor Core (UTCQMMA.2CTA) | Arch: sm_100f/sm_100a
// Preconditions: Single elected MMA-warp lane on leader CTA 0 only; CTA 0 & CTA 1 SMEM operands ready.
// Provenance: PTX ISA 9.0 / MSCCL++ MegaMoE.
__device__ __forceinline__ void umma_mma_mxfp4_mxfp8_cta2(uint32_t tmem_d, uint64_t desc_a, uint64_t desc_b,
                                                          uint32_t idesc, uint32_t tmem_sfa, uint32_t tmem_sfb,
                                                          uint32_t accumulate) {
  asm volatile(
      "{\n\t"
      ".reg .pred p;\n\t"
      "setp.ne.b32 p, %6, 0;\n\t"
      "tcgen05.mma.cta_group::2.kind::mxf8f6f4.block_scale [%0], %1, %2, %3, [%4], [%5], p;\n\t"
      "}" ::"r"(tmem_d),
      "l"(desc_a), "l"(desc_b), "r"(idesc), "r"(tmem_sfa), "r"(tmem_sfb), "r"(accumulate)
      : "memory");
}

// Issue one 1-CTA TS (TMEM A x SMEM B) BF16 -> FP32 UMMA (mixed-input where A is transformed in TMEM).
// Unit: Blackwell Tensor Core (UTCHMMA) | Arch: sm_100f/sm_100a
// Preconditions: Single elected MMA-warp lane; tmem_a holds dequantized BF16 A written by tmem_store_32x32b_x8()
//                + tmem_wait_store(); desc_b via desc_smem_sw128_u16(); idesc via desc_idesc_bf16(1, N).
// Provenance: PTX ISA 9.0 / NVIDIA CUTLASS 4.2.1.
__device__ __forceinline__ void umma_mma_bf16_ts_cta1(uint32_t tmem_d, uint32_t tmem_a, uint64_t desc_b, uint32_t idesc,
                                                      uint32_t accumulate) {
  const uint32_t zero = 0u;
  asm volatile(
      "{\n\t"
      ".reg .pred p;\n\t"
      "setp.ne.b32 p, %4, 0;\n\t"
      "tcgen05.mma.cta_group::1.kind::f16 [%0], [%1], %2, %3, {%5,%5,%5,%5}, p;\n\t"
      "}" ::"r"(tmem_d),
      "r"(tmem_a), "l"(desc_b), "r"(idesc), "r"(accumulate), "r"(zero)
      : "memory");
}

// Issue one 2-CTA TS (TMEM A x SMEM B) BF16 -> FP32 UMMA (M=256, K=16, runtime N<=128).
// Unit: Blackwell Tensor Core (UTCHMMA.2CTA) | Arch: sm_100f/sm_100a
// Preconditions: Single elected MMA-warp lane on leader CTA 0 only; both CTAs hold transformed BF16 weights in TMEM.
// Provenance: PTX ISA 9.0 / MSCCL++ MegaMoE.
__device__ __forceinline__ void umma_mma_bf16_ts_cta2(uint32_t tmem_d, uint32_t tmem_a, uint64_t desc_b, uint32_t idesc,
                                                      uint32_t accumulate) {
  const uint32_t zero = 0u;
  asm volatile(
      "{\n\t"
      ".reg .pred p;\n\t"
      "setp.ne.b32 p, %4, 0;\n\t"
      "tcgen05.mma.cta_group::2.kind::f16 [%0], [%1], %2, %3, {%5,%5,%5,%5,%5,%5,%5,%5}, p;\n\t"
      "}" ::"r"(tmem_d),
      "r"(tmem_a), "l"(desc_b), "r"(idesc), "r"(accumulate), "r"(zero)
      : "memory");
}

// Issue one 2-CTA SS (SMEM A x SMEM B) BF16 -> FP32 UMMA (M=256, K=16).
// Unit: Blackwell Tensor Core (UTCHMMA.2CTA) | Arch: sm_100f/sm_100a
// Preconditions: Single elected MMA-warp lane on leader CTA 0 only; desc_a and desc_b via desc_smem_sw128_u16().
// Provenance: PTX ISA 9.0 / DeepGEMM.
__device__ __forceinline__ void umma_mma_bf16_ss_cta2(uint32_t tmem_d, uint64_t desc_a, uint64_t desc_b, uint32_t idesc,
                                                      uint32_t accumulate) {
  asm volatile(
      "{\n\t"
      ".reg .pred p;\n\t"
      "setp.ne.b32 p, %4, 0;\n\t"
      "tcgen05.mma.cta_group::2.kind::f16 [%0], %1, %2, %3, p;\n\t"
      "}" ::"r"(tmem_d),
      "l"(desc_a), "l"(desc_b), "r"(idesc), "r"(accumulate)
      : "memory");
}

// Issue one 1-CTA unscaled SS (SMEM A x SMEM B) FP8/FP6/FP4 -> FP32 UMMA (M=128, K=32).
// Unit: Blackwell Tensor Core (UTCQMMA) | Arch: sm_100f/sm_100a
// Preconditions: Single elected MMA-warp lane; desc_a/desc_b via desc_smem_sw128_u16();
//                idesc via desc_idesc_f8f6f4(1, N, a_fmt, b_fmt); accumulate=0 on k==0 else 1.
// Provenance: PTX ISA 9.0 / NVIDIA CUTLASS 4.2.1.
__device__ __forceinline__ void umma_mma_f8f6f4_ss_cta1(uint32_t tmem_d, uint64_t desc_a, uint64_t desc_b,
                                                        uint32_t idesc, uint32_t accumulate) {
  const uint32_t zero = 0u;
  asm volatile(
      "{\n\t"
      ".reg .pred p;\n\t"
      "setp.ne.b32 p, %4, 0;\n\t"
      "tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], %1, %2, %3, {%5,%5,%5,%5}, p;\n\t"
      "}" ::"r"(tmem_d),
      "l"(desc_a), "l"(desc_b), "r"(idesc), "r"(accumulate), "r"(zero)
      : "memory");
}

// Issue one 2-CTA unscaled SS (SMEM A x SMEM B) FP8/FP6/FP4 -> FP32 UMMA (M=256, K=32).
// Unit: Blackwell Tensor Core (UTCQMMA.2CTA) | Arch: sm_100f/sm_100a
// Preconditions: Single elected MMA-warp lane on leader CTA 0 only; CTA 0 & CTA 1 SMEM operands ready;
//                idesc via desc_idesc_f8f6f4(2, N, a_fmt, b_fmt); accumulate=0 on k==0 else 1.
// Provenance: PTX ISA 9.0 / NVIDIA CUTLASS 4.2.1.
__device__ __forceinline__ void umma_mma_f8f6f4_ss_cta2(uint32_t tmem_d, uint64_t desc_a, uint64_t desc_b,
                                                        uint32_t idesc, uint32_t accumulate) {
  const uint32_t zero = 0u;
  asm volatile(
      "{\n\t"
      ".reg .pred p;\n\t"
      "setp.ne.b32 p, %4, 0;\n\t"
      "tcgen05.mma.cta_group::2.kind::f8f6f4 [%0], %1, %2, %3, {%5,%5,%5,%5,%5,%5,%5,%5}, p;\n\t"
      "}" ::"r"(tmem_d),
      "l"(desc_a), "l"(desc_b), "r"(idesc), "r"(accumulate), "r"(zero)
      : "memory");
}

// ============================================================================
// UMMA Async Completion Commit & Thread-Sync Fences
// ============================================================================

// Track completion of all prior 1-CTA UMMA/UTCCP ops on `mbar_smem_addr` (release stage or signal consumer).
// Unit: Tensor Core commit (UTCBAR) | Arch: sm_100f/sm_100a
// Preconditions: Single elected MMA-warp lane.
// Provenance: PTX ISA 9.0 / NVIDIA CUTLASS 4.2.1 / MSCCL++ MegaMoE.
__device__ __forceinline__ void umma_commit_cta1(uint32_t mbar_smem_addr) {
  asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];" ::"r"(mbar_smem_addr)
               : "memory");
}

// Track completion of all prior 2-CTA UMMA/UTCCP ops and multicast arrival to both CTAs in the pair (`cta_mask=0x3`).
// Unit: Tensor Core commit multicast (UTCBAR.2CTA.MULTICAST) | Arch: sm_100f/sm_100a
// Preconditions: Single elected MMA-warp lane on leader CTA 0; cta_mask selects the 2-CTA MMA pair (e.g. 0x3u).
// Provenance: PTX ISA 9.0 / DeepGEMM / MSCCL++ MegaMoE.
__device__ __forceinline__ void umma_commit_cta2_mcast(uint32_t mbar_smem_addr, uint16_t cta_mask) {
  asm volatile(
      "tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%0], %1;" ::"r"(
          mbar_smem_addr),
      "h"(cta_mask)
      : "memory");
}

// Order TMEM accesses across an intra-CTA thread sync (e.g. between UMMA completion wait and TMEM loads, or
// between TMEM loads and mbarrier arrival releasing the accumulator slot).
// Unit: Tensor Core fence | Arch: sm_100f/sm_100a
// Provenance: PTX ISA 9.0 / DeepGEMM.
__device__ __forceinline__ void umma_fence_before_sync() {
  asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
}

__device__ __forceinline__ void umma_fence_after_sync() {
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
}

}  // namespace korpa::sm100

#endif  // KORPA_ARCH_SM100_UMMA_CUH_
