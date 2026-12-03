// Copyright (c) 2026 Changho Hwang
// Licensed under the MIT License.

#ifndef KORPA_ARCH_SM100_TMEM_CUH_
#define KORPA_ARCH_SM100_TMEM_CUH_

#include <cstdint>

#if defined(__CUDA_ARCH__) && (!defined(__CUDA_ARCH_FAMILY_SPECIFIC__) || __CUDA_ARCH_FAMILY_SPECIFIC__ != 1000)
#error "korpa/arch/sm100 requires an sm_100f or sm_100a compilation target"
#endif

namespace korpa::sm100 {

// ============================================================================
// TMEM Allocation, Relinquish Permit, and Deallocation (1-CTA & 2-CTA)
// ============================================================================

// Allocate `num_cols` TMEM columns (power of 2 in [32, 512]) for a 1-CTA kernel; writes base addr to SMEM.
// Unit: Tensor Memory allocator | Arch: sm_100f/sm_100a
// Preconditions: Executed convergently by ONE warp in the CTA; dst_smem_addr is 4-byte aligned SMEM offset.
// Provenance: PTX ISA 9.0 / NVIDIA CUTLASS 4.2.1 / MSCCL++ MegaMoE.
__device__ __forceinline__ void tmem_alloc_cta1(uint32_t dst_smem_addr, uint32_t num_cols) {
  asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;" ::"r"(dst_smem_addr), "r"(num_cols)
               : "memory");
}

// Allocate `num_cols` TMEM columns cooperatively across a 2-CTA MMA pair.
// Unit: Tensor Memory allocator | Arch: sm_100f/sm_100a
// Preconditions: Executed convergently by ONE warp on BOTH CTAs in the 2-CTA pair.
// Provenance: PTX ISA 9.0 / DeepGEMM / MSCCL++ MegaMoE.
__device__ __forceinline__ void tmem_alloc_cta2(uint32_t dst_smem_addr, uint32_t num_cols) {
  asm volatile("tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%0], %1;" ::"r"(dst_smem_addr), "r"(num_cols)
               : "memory");
}

// Relinquish TMEM allocation permit before deallocating (allows other CTAs on the SM to allocate TMEM).
// Unit: Tensor Memory allocator | Arch: sm_100f/sm_100a
// Preconditions: Executed convergently by the allocating warp before tmem_dealloc_cta{1,2}().
// Provenance: PTX ISA 9.0 / NVIDIA CUTLASS 4.2.1 / MSCCL++ MegaMoE.
__device__ __forceinline__ void tmem_relinquish_cta1() {
  asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
}

__device__ __forceinline__ void tmem_relinquish_cta2() {
  asm volatile("tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned;" ::: "memory");
}

// Deallocate TMEM columns before kernel exit (must match the base and column count from tmem_alloc_cta{1,2}).
// Unit: Tensor Memory allocator | Arch: sm_100f/sm_100a
// Preconditions: Executed convergently by the allocating warp after all TMEM loads/stores/MMAs complete
//                (after cluster_sync() for cta2).
// Provenance: PTX ISA 9.0 / NVIDIA CUTLASS 4.2.1 / DeepGEMM / MSCCL++ MegaMoE.
__device__ __forceinline__ void tmem_dealloc_cta1(uint32_t tmem_base, uint32_t num_cols) {
  asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" ::"r"(tmem_base), "r"(num_cols) : "memory");
}

__device__ __forceinline__ void tmem_dealloc_cta2(uint32_t tmem_base, uint32_t num_cols) {
  asm volatile("tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0, %1;" ::"r"(tmem_base), "r"(num_cols) : "memory");
}

// ============================================================================
// TMEM Stores (Mixed-Input Weight Transform) & Loads (Accumulator Drain)
// ============================================================================

// Store 8 32-bit words (16 packed BF16 weights) per lane into 32 TMEM datapaths x 8 columns.
// Unit: TMEM store (STTM.x8) | Arch: sm_100f/sm_100a
// Preconditions: Executed convergently by a warp whose warp-in-warpgroup (0..3) matches
//                ((tmem_addr >> 16) / 32) % 4; follow all stores in the stage with tmem_wait_store().
// Provenance: PTX ISA 9.0 / NVIDIA CUTLASS 4.2.1 / MSCCL++ MegaMoE.
__device__ __forceinline__ void tmem_store_32x32b_x8(uint32_t tmem_addr, const uint32_t (&words)[8]) {
  asm volatile("tcgen05.st.sync.aligned.32x32b.x8.b32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};" ::"r"(tmem_addr), "r"(words[0]),
               "r"(words[1]), "r"(words[2]), "r"(words[3]), "r"(words[4]), "r"(words[5]), "r"(words[6]), "r"(words[7])
               : "memory");
}

// Wait for all prior tcgen05.st instructions issued by this warp to complete in TMEM.
// Unit: TMEM fence | Arch: sm_100f/sm_100a
// Preconditions: Call before arriving on the transform->MMA mbarrier.
// Provenance: PTX ISA 9.0 / NVIDIA CUTLASS 4.2.1 / MSCCL++ MegaMoE.
__device__ __forceinline__ void tmem_wait_store() { asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory"); }

// Load 8 32-bit FP32 accumulator columns per lane from 32 TMEM datapaths (row-major slice).
// Unit: TMEM load (LDTM.x8) | Arch: sm_100f/sm_100a
// Preconditions: Executed convergently by a warp whose warp-in-warpgroup matches ((tmem_addr >> 16) / 32) % 4;
//                follow with tmem_wait_load() before reading `out` or releasing the accumulator mbarrier.
// Provenance: PTX ISA 9.0 / MSCCL++ MegaMoE.
__device__ __forceinline__ void tmem_load_32x32b_x8(uint32_t tmem_addr, uint32_t (&out)[8]) {
  asm volatile("tcgen05.ld.sync.aligned.32x32b.x8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
               : "=r"(out[0]), "=r"(out[1]), "=r"(out[2]), "=r"(out[3]), "=r"(out[4]), "=r"(out[5]), "=r"(out[6]),
                 "=r"(out[7])
               : "r"(tmem_addr)
               : "memory");
}

// Wide 32-column TMEM load: reads 32 FP32 accumulator columns per lane in a single LDTM.x32 instruction.
// Unit: TMEM load (LDTM.x32) | Arch: sm_100f/sm_100a
// Preconditions: Same warp-in-warpgroup datapath alignment as x8; requires 32 live output registers per thread
//                (check register budget before replacing 4x LDTM.x8).
// Provenance: PTX ISA 9.0 / NVIDIA CUTLASS 4.2.1.
__device__ __forceinline__ void tmem_load_32x32b_x32(uint32_t tmem_addr, uint32_t (&out)[32]) {
  asm volatile(
      "tcgen05.ld.sync.aligned.32x32b.x32.b32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, [%32];"
      : "=r"(out[0]), "=r"(out[1]), "=r"(out[2]), "=r"(out[3]), "=r"(out[4]), "=r"(out[5]), "=r"(out[6]), "=r"(out[7]),
        "=r"(out[8]), "=r"(out[9]), "=r"(out[10]), "=r"(out[11]), "=r"(out[12]), "=r"(out[13]), "=r"(out[14]),
        "=r"(out[15]), "=r"(out[16]), "=r"(out[17]), "=r"(out[18]), "=r"(out[19]), "=r"(out[20]), "=r"(out[21]),
        "=r"(out[22]), "=r"(out[23]), "=r"(out[24]), "=r"(out[25]), "=r"(out[26]), "=r"(out[27]), "=r"(out[28]),
        "=r"(out[29]), "=r"(out[30]), "=r"(out[31])
      : "r"(tmem_addr)
      : "memory");
}

// 16-datapath TMEM loads returning fragments directly in `stmatrix.x4.trans` register order:
// For each 8-column group, lane `t` receives rows `t/4` and `t/4 + 8` at columns `2*(t%4)` and `2*(t%4) + 1`.
// Unit: TMEM load (LDTM.16dp256bit.{x1,x2,x4}) | Arch: sm_100f/sm_100a
// Preconditions: Convergent warp; call twice per warp (half = 0 at row_base + 0, half = 1 at row_base + 16)
//                to cover all 32 TMEM rows of the warp's quarter; follow with tmem_wait_load().
// Provenance: PTX ISA 9.0 / DeepGEMM / MSCCL++ MegaMoE.
__device__ __forceinline__ void tmem_load_16x256b_x1(uint32_t tmem_addr, uint32_t (&out)[4]) {
  asm volatile("tcgen05.ld.sync.aligned.16x256b.x1.b32 {%0,%1,%2,%3}, [%4];"
               : "=r"(out[0]), "=r"(out[1]), "=r"(out[2]), "=r"(out[3])
               : "r"(tmem_addr)
               : "memory");
}

__device__ __forceinline__ void tmem_load_16x256b_x2(uint32_t tmem_addr, uint32_t (&out)[8]) {
  asm volatile("tcgen05.ld.sync.aligned.16x256b.x2.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
               : "=r"(out[0]), "=r"(out[1]), "=r"(out[2]), "=r"(out[3]), "=r"(out[4]), "=r"(out[5]), "=r"(out[6]),
                 "=r"(out[7])
               : "r"(tmem_addr)
               : "memory");
}

__device__ __forceinline__ void tmem_load_16x256b_x4(uint32_t tmem_addr, uint32_t (&out)[16]) {
  asm volatile(
      "tcgen05.ld.sync.aligned.16x256b.x4.b32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, [%16];"
      : "=r"(out[0]), "=r"(out[1]), "=r"(out[2]), "=r"(out[3]), "=r"(out[4]), "=r"(out[5]), "=r"(out[6]), "=r"(out[7]),
        "=r"(out[8]), "=r"(out[9]), "=r"(out[10]), "=r"(out[11]), "=r"(out[12]), "=r"(out[13]), "=r"(out[14]),
        "=r"(out[15])
      : "r"(tmem_addr)
      : "memory");
}

// Wait for all prior tcgen05.ld instructions issued by this warp to complete into registers.
// Unit: TMEM fence | Arch: sm_100f/sm_100a
// Preconditions: Call before consuming loaded fragments or releasing the accumulator mbarrier.
// Provenance: PTX ISA 9.0 / NVIDIA CUTLASS 4.2.1 / DeepGEMM / MSCCL++ MegaMoE.
__device__ __forceinline__ void tmem_wait_load() { asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory"); }

// ============================================================================
// Transposed Matrix Store to Shared Memory (stmatrix)
// ============================================================================

// Store four 8x8 BF16/FP16 tiles transposed into shared memory (32 threads x 4 regs -> 16x16 or 8x32 SMEM tile).
// Unit: Shared memory matrix store (STSM.16.MT88.4) | Arch: sm_100f/sm_100a
// Preconditions: Executed convergently by a full warp; smem_addr is a 16-byte-aligned per-lane row pointer
//                (pad BF16 SMEM row stride by +8 elements = 16 bytes for bank-conflict-free writes); pairs directly
//                with fragments from tmem_load_16x256b_x{1,2,4}() converted via cvt_f32x2_to_bf16x2().
// Provenance: PTX ISA 9.0 / DeepGEMM / MSCCL++ MegaMoE.
__device__ __forceinline__ void stmatrix_store_x4_trans_b16(uint32_t smem_addr, uint32_t w0, uint32_t w1, uint32_t w2,
                                                            uint32_t w3) {
  asm volatile("stmatrix.sync.aligned.x4.trans.m8n8.shared.b16 [%0], {%1,%2,%3,%4};" ::"r"(smem_addr), "r"(w0), "r"(w1),
               "r"(w2), "r"(w3)
               : "memory");
}

}  // namespace korpa::sm100

#endif  // KORPA_ARCH_SM100_TMEM_CUH_
