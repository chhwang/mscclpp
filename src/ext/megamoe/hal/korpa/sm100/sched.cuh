// Copyright (c) 2026 Changho Hwang
// Licensed under the MIT License.

#ifndef KORPA_ARCH_SM100_SCHED_CUH_
#define KORPA_ARCH_SM100_SCHED_CUH_

#include <cstdint>

#if defined(__CUDA_ARCH__) && (!defined(__CUDA_ARCH_FAMILY_SPECIFIC__) || __CUDA_ARCH_FAMILY_SPECIFIC__ != 1000)
#error "korpa/arch/sm100 requires an sm_100f or sm_100a compilation target"
#endif

namespace korpa::sm100 {

// ============================================================================
// CLC (Cluster Launch Control) Dynamic Work-Stealing
// ============================================================================

// Request async cancellation of one unlaunched CTA in a 1-CTA cluster, writing a 16-byte CLC response into SMEM.
// Unit: Grid work scheduler (UGETNEXTWORKID.SELFCAST) | Arch: sm_100f/sm_100a
// Preconditions: Single elected scheduler lane; resp_smem_addr is 16-byte aligned local SMEM;
//                mbar_smem_addr is armed with 16 expected transaction bytes via mbar_arrive_tx_cta(mbar, 16u).
// Provenance: PTX ISA 9.0 / CUDA 13.0 CCCL.
__device__ __forceinline__ void clc_try_cancel_cta(uint32_t resp_smem_addr, uint32_t mbar_smem_addr) {
  asm volatile("clusterlaunchcontrol.try_cancel.async.shared::cta.mbarrier::complete_tx::bytes.b128 [%0], [%1];" ::"r"(
                   resp_smem_addr),
               "r"(mbar_smem_addr)
               : "memory");
}

// Request async cancellation of one unlaunched cluster and multicast the 16-byte CLC response to all CTAs in cluster.
// Unit: Grid work scheduler (UGETNEXTWORKID.BROADCAST) | Arch: sm_100f/sm_100a
// Preconditions: Single elected scheduler lane on leader CTA; resp_smem_addr (16-byte aligned) and mbar_smem_addr
//                (armed with 16 expected tx bytes per CTA) sit at symmetric offsets across every CTA in the cluster.
// Provenance: PTX ISA 9.0 / NVIDIA CUTLASS 4.2.1 / CUDA 13.0 CCCL.
__device__ __forceinline__ void clc_try_cancel_cluster(uint32_t resp_smem_addr, uint32_t mbar_smem_addr) {
  asm volatile(
      "clusterlaunchcontrol.try_cancel.async.shared::cta.mbarrier::complete_tx::bytes.multicast::cluster::all.b128 "
      "[%0], [%1];" ::"r"(resp_smem_addr),
      "r"(mbar_smem_addr)
      : "memory");
}

// Load and decode a 16-byte SMEM CLC response, returning true and writing the canceled CTA's (x, y, z) coordinates.
// Unit: SMEM load + bitfield decode (LDS.128) | Arch: sm_100f/sm_100a
// Preconditions: Call after the associated CLC mbarrier phase completes; execute fence_async_smem_cta() before
//                reusing resp_smem_addr for a subsequent clc_try_cancel_*() request.
// Provenance: PTX ISA 9.0 / NVIDIA CUTLASS 4.2.1.
__device__ __forceinline__ bool clc_query_cancel_cta(uint32_t resp_smem_addr, uint32_t& cta_x, uint32_t& cta_y,
                                                     uint32_t& cta_z) {
  uint32_t valid = 0u;
  asm volatile(
      "{\n\t"
      ".reg .pred p1;\n\t"
      ".reg .b128 clc_result;\n\t"
      "ld.shared.b128 clc_result, [%4];\n\t"
      "clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 p1, clc_result;\n\t"
      "selp.u32 %3, 1, 0, p1;\n\t"
      "@p1 clusterlaunchcontrol.query_cancel.get_first_ctaid.v4.b32.b128 {%0, %1, %2, _}, clc_result;\n\t"
      "}"
      : "=r"(cta_x), "=r"(cta_y), "=r"(cta_z), "=r"(valid)
      : "r"(resp_smem_addr)
      : "memory");
  return valid != 0u;
}

// ============================================================================
// PDL (Programmatic Dependent Launch / Grid Dependency Control)
// ============================================================================

// Wait until all primary-grid writes from the predecessor kernel are visible before issuing dependent global loads.
// Unit: Grid dependency controller (ACQBULK) | Arch: sm_100f/sm_100a
// Preconditions: Secondary kernel launched with cudaLaunchAttributeProgrammaticStreamSerialization; place before
//                any global memory read consuming predecessor outputs.
// Provenance: PTX ISA 9.0 / NVIDIA CUTLASS 4.2.1 / CUDA 13.0 SDK.
__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }

// Signal the hardware grid scheduler that a programmatically dependent successor kernel may begin its prologue.
// Unit: Grid dependency controller (PREEXIT) | Arch: sm_100f/sm_100a
// Preconditions: Primary kernel; acts as a scheduling hint and does not guarantee visibility of subsequent writes
//                (the successor must still execute pdl_wait() before reading primary outputs).
// Provenance: PTX ISA 9.0 / NVIDIA CUTLASS 4.2.1 / CUDA 13.0 SDK.
__device__ __forceinline__ void pdl_launch() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }

}  // namespace korpa::sm100

#endif  // KORPA_ARCH_SM100_SCHED_CUH_
