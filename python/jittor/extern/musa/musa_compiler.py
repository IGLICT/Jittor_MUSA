# ***************************************************************
# Copyright (c) 2026 Jittor. All Rights Reserved.
# This file is subject to the terms and conditions defined in
# file 'LICENSE.txt', which is part of this source code package.
# ***************************************************************
import os
from jittor_utils import env_or_try_find
import jittor_utils
from jittor_utils import cache_path, LOG
import ctypes
import glob
import jittor.compiler as compiler

has_musa = 0
cc_flags = ""
compiler.has_musa = has_musa
musa_home = ""
dlopen_flags = os.RTLD_NOW | os.RTLD_GLOBAL


def install():
    import jittor.compiler as compiler
    global has_musa, cc_flags, musa_home
    musa_compiler_home = os.path.dirname(__file__)
    cc_files = sorted(glob.glob(musa_compiler_home + "/**/*.cc", recursive=True))
    jittor_utils.LOG.i("MUSA detected")

    mod = jittor_utils.compile_module('''
#include "common.h"
#include "utils/str_utils.h"

namespace jittor {
// @pyjt(process)
string process_musa(const string& src, const string& name, const map<string,string>& kargs) {
    auto new_src = src;
    // Replace CUDA runtime headers with MUSA equivalents
    new_src = replace(new_src, "#include <cuda_runtime.h>", "#include <musa_runtime.h>");
    new_src = replace(new_src, "#include <cuda.h>", "#include <musa.h>");
    new_src = replace(new_src, "#include <cuda_fp16.h>", "#include <musa_fp16.h>");
    new_src = replace(new_src, "#include <cuda_bf16.h>", "#include <musa_bf16.h>");
    new_src = replace(new_src, "#include <cuda_runtime_api.h>", "#include <musa_runtime_api.h>");
    new_src = replace(new_src, "#include <cuda_profiler_api.h>", "#include <musa_profiler_api.h>");

    // Replace CUDA library headers with MUSA equivalents
    new_src = replace(new_src, "#include <cublas.h>", "#include <mublas.h>");
    new_src = replace(new_src, "#include <cublas_v2.h>", "#include <mublas.h>");
    new_src = replace(new_src, "#include <cudnn.h>", "#include <mudnn.h>");
    new_src = replace(new_src, "#include <curand.h>", "#include <murand.h>");
    new_src = replace(new_src, "#include <cufft.h>", "#include <mufft.h>");
    new_src = replace(new_src, "#include <cusparse.h>", "#include <musparse.h>");
    // Also handle quoted include (used in Jittor cusparse ops files)
    new_src = replace(new_src, "#include \\"cusparse.h\\"", "#include \\"musparse.h\\"");
    new_src = replace(new_src, "#include <nccl.h>", "#include <mccl.h>");
    new_src = replace(new_src, "#include <curand_kernel.h>", "#include <murand_kernel.h>");
    new_src = replace(new_src, "#include <cusolver_common.h>", "#include <musolver_common.h>");
    new_src = replace(new_src, "#include <cusolverDn.h>", "#include <musolverDn.h>");

    // Replace CUDA API prefix with MUSA prefix
    // Runtime API: cuda -> musa
    new_src = replace(new_src, "cudaMalloc", "musaMalloc");
    new_src = replace(new_src, "cudaFree", "musaFree");
    new_src = replace(new_src, "cudaMemcpy", "musaMemcpy");
    new_src = replace(new_src, "cudaMemset", "musaMemset");
    new_src = replace(new_src, "cudaGetDeviceCount", "musaGetDeviceCount");
    new_src = replace(new_src, "cudaSetDevice", "musaSetDevice");
    new_src = replace(new_src, "cudaGetDevice", "musaGetDevice");
    new_src = replace(new_src, "cudaDeviceSynchronize", "musaDeviceSynchronize");
    new_src = replace(new_src, "cudaDeviceReset", "musaDeviceReset");
    new_src = replace(new_src, "cudaGetLastError", "musaGetLastError");
    new_src = replace(new_src, "cudaPeekAtLastError", "musaPeekAtLastError");
    new_src = replace(new_src, "cudaGetErrorString", "musaGetErrorString");
    new_src = replace(new_src, "cudaGetErrorName", "musaGetErrorName");
    new_src = replace(new_src, "cudaGetDeviceProperties", "musaGetDeviceProperties");
    new_src = replace(new_src, "cudaDeviceGetAttribute", "musaDeviceGetAttribute");
    new_src = replace(new_src, "cudaOccupancyMaxActiveBlocksPerMultiprocessor", "musaOccupancyMaxActiveBlocksPerMultiprocessor");

    // Stream API
    new_src = replace(new_src, "cudaStreamCreate", "musaStreamCreate");
    new_src = replace(new_src, "cudaStreamDestroy", "musaStreamDestroy");
    new_src = replace(new_src, "cudaStreamSynchronize", "musaStreamSynchronize");
    new_src = replace(new_src, "cudaStreamWaitEvent", "musaStreamWaitEvent");
    new_src = replace(new_src, "cudaStreamAddCallback", "musaStreamAddCallback");
    new_src = replace(new_src, "cudaLaunchHostFunc", "musaLaunchHostFunc");

    // Event API
    new_src = replace(new_src, "cudaEventCreate", "musaEventCreate");
    new_src = replace(new_src, "cudaEventDestroy", "musaEventDestroy");
    new_src = replace(new_src, "cudaEventRecord", "musaEventRecord");
    new_src = replace(new_src, "cudaEventSynchronize", "musaEventSynchronize");
    new_src = replace(new_src, "cudaEventElapsedTime", "musaEventElapsedTime");
    new_src = replace(new_src, "cudaEventQuery", "musaEventQuery");

    // Types
    new_src = replace(new_src, "cudaError_t", "musaError_t");
    new_src = replace(new_src, "cudaSuccess", "musaSuccess");
    new_src = replace(new_src, "cudaStream_t", "musaStream_t");
    new_src = replace(new_src, "cudaEvent_t", "musaEvent_t");
    new_src = replace(new_src, "cudaDeviceProp", "musaDeviceProp");

    // Memory copy types
    new_src = replace(new_src, "cudaMemcpyHostToHost", "musaMemcpyHostToHost");
    new_src = replace(new_src, "cudaMemcpyHostToDevice", "musaMemcpyHostToDevice");
    new_src = replace(new_src, "cudaMemcpyDeviceToHost", "musaMemcpyDeviceToHost");
    new_src = replace(new_src, "cudaMemcpyDeviceToDevice", "musaMemcpyDeviceToDevice");
    new_src = replace(new_src, "cudaMemcpyDefault", "musaMemcpyDefault");

    // Event flags
    new_src = replace(new_src, "cudaEventDefault", "musaEventDefault");
    new_src = replace(new_src, "cudaEventBlockingSync", "musaEventBlockingSync");
    new_src = replace(new_src, "cudaEventDisableTiming", "musaEventDisableTiming");

    // Stream flags
    new_src = replace(new_src, "cudaStreamDefault", "musaStreamDefault");
    new_src = replace(new_src, "cudaStreamNonBlocking", "musaStreamNonBlocking");

    // Device attributes
    new_src = replace(new_src, "cudaDevAttr", "musaDevAttr");

    // Additional memory management APIs
    new_src = replace(new_src, "cudaMemGetInfo", "musaMemGetInfo");
    new_src = replace(new_src, "cudaMallocHost", "musaMallocHost");
    new_src = replace(new_src, "cudaMallocManaged", "musaMallocManaged");
    new_src = replace(new_src, "cudaFreeHost", "musaFreeHost");
    new_src = replace(new_src, "cudaHostAlloc", "musaHostAlloc");
    new_src = replace(new_src, "cudaHostRegister", "musaHostRegister");
    new_src = replace(new_src, "cudaHostUnregister", "musaHostUnregister");

    // Async memory operations
    new_src = replace(new_src, "cudaMemcpyAsync", "musaMemcpyAsync");
    new_src = replace(new_src, "cudaMemsetAsync", "musaMemsetAsync");

    // Peer access
    new_src = replace(new_src, "cudaDeviceCanAccessPeer", "musaDeviceCanAccessPeer");
    new_src = replace(new_src, "cudaDeviceEnablePeerAccess", "musaDeviceEnablePeerAccess");
    new_src = replace(new_src, "cudaDeviceDisablePeerAccess", "musaDeviceDisablePeerAccess");

    // Error handling
    new_src = replace(new_src, "cudaErrorMemoryAllocation", "musaErrorMemoryAllocation");
    new_src = replace(new_src, "cudaErrorInvalidValue", "musaErrorInvalidValue");
    new_src = replace(new_src, "cudaErrorNotReady", "musaErrorNotReady");

    // Memory types
    new_src = replace(new_src, "cudaMemoryType", "musaMemoryType");
    new_src = replace(new_src, "cudaMemoryTypeDevice", "musaMemoryTypeDevice");
    new_src = replace(new_src, "cudaMemoryTypeHost", "musaMemoryTypeHost");
    new_src = replace(new_src, "cudaMemoryTypeManaged", "musaMemoryTypeManaged");

    // Host alloc flags
    new_src = replace(new_src, "cudaHostAllocDefault", "musaHostAllocDefault");
    new_src = replace(new_src, "cudaHostAllocPortable", "musaHostAllocPortable");
    new_src = replace(new_src, "cudaHostAllocMapped", "musaHostAllocMapped");
    new_src = replace(new_src, "cudaHostAllocWriteCombined", "musaHostAllocWriteCombined");

    // CUDART_VERSION -> MUSART_VERSION (but keep the define for compatibility)
    new_src = replace(new_src, "CUDART_VERSION", "MUSART_VERSION");

    // CUDA_VISIBLE_DEVICES -> MUSA_VISIBLE_DEVICES
    new_src = replace(new_src, "CUDA_VISIBLE_DEVICES", "MUSA_VISIBLE_DEVICES");

    // Replace helper_cuda.h include path
    new_src = replace(new_src, "helper_cuda.h", "../inc/helper_cuda.h");

    // cufftXt.h does not exist in MUSA SDK -- replace with mufft.h
    // The original cufftXt.h provides the main cuFFT type definitions.
    // Without this include, mufftHandle and other types are undeclared.
    new_src = replace(new_src, "#include <cufftXt.h>", "#include <mufft.h>");

    // fp16_emu: MUSA has its own native fp16 support via musa_fp16.h.
    // The CUDA fp16_emu files provide CPU half-precision emulation that
    // is incompatible with MUSA's __half struct layout. Skip them entirely.
    if (name == "fp16_emu.h" || name == "fp16_emu.cc") {
        new_src = "// Disabled for MUSA: native fp16 support via musa_fp16.h\\n";
    }

    // string_view compatibility
    if (name == "string_view_map.h")
        new_src = replace(new_src, "using std::string_view;", "using string_view = string;");

    // nan_checker specific fix
    if (name == "nan_checker.cu")
        new_src = replace(new_src, "__trap()", "assert(0)");

    // jit_compiler.cc specific fixes for MUSA
    if (name == "jit_compiler.cc") {
        // remove asm tuner
        new_src = token_replace_all(new_src, "cmd = python_path$1;", "");
        new_src = token_replace_all(new_src, "JPU(op_compiler($1));",
        R"(JPU(op_compiler($1));
            *extra_flags2 = replace(*extra_flags2, "--extended-lambda", "");
            *extra_flags2 = replace(*extra_flags2, "--expt-relaxed-constexpr", "");
        )");
        new_src = token_replace_all(new_src,
            "if (is_cuda_op && $1 != string::npos)",
            "if (is_cuda_op)");
    }
    // helper_cublas.cc: Replace the whole error-to-string function with
    // muBLAS-compatible version. CUDA has status values (ARCH_MISMATCH,
    // MAPPING_ERROR, LICENSE_ERROR, NOT_SUPPORTED) that don't exist in muBLAS,
    // and multiple CUDA statuses map to the same muBLAS value causing duplicate case errors.
    if (name == "helper_cublas.cc") {
        new_src = R"(#include <musa_runtime.h>
#include <mublas.h>
#include "helper_cuda.h"

#ifdef _MUBLAS_H_
const char *_cudaGetErrorEnum(mublasStatus_t error) {
  switch (error) {
    case MUBLAS_STATUS_SUCCESS:          return "MUBLAS_STATUS_SUCCESS";
    case MUBLAS_STATUS_INVALID_HANDLE:   return "MUBLAS_STATUS_INVALID_HANDLE";
    case MUBLAS_STATUS_NOT_IMPLEMENTED:  return "MUBLAS_STATUS_NOT_IMPLEMENTED";
    case MUBLAS_STATUS_INVALID_POINTER:  return "MUBLAS_STATUS_INVALID_POINTER";
    case MUBLAS_STATUS_INVALID_SIZE:     return "MUBLAS_STATUS_INVALID_SIZE";
    case MUBLAS_STATUS_MEMORY_ERROR:     return "MUBLAS_STATUS_MEMORY_ERROR";
    case MUBLAS_STATUS_INTERNAL_ERROR:   return "MUBLAS_STATUS_INTERNAL_ERROR";
    case MUBLAS_STATUS_INVALID_VALUE:    return "MUBLAS_STATUS_INVALID_VALUE";
  }
  return "<unknown>";
}
#endif
)";
        return new_src;
    }

    // helper_curand.cc: Replace with muRAND-compatible version.
    // Same issue as cublas: CUDA has status values (PREEXISTING_FAILURE,
    // INITIALIZATION_FAILED, ARCH_MISMATCH) that don't exist in muRAND.
    if (name == "helper_curand.cc") {
        new_src = R"(#include <musa_runtime.h>
#include <mublas.h>
#include "utils/log.h"
#include "helper_cuda.h"
#include <murand.h>

const char *_cudaGetErrorEnum(murandStatus_t error) {
  switch (error) {
    case MURAND_STATUS_SUCCESS:                   return "MURAND_STATUS_SUCCESS";
    case MURAND_STATUS_VERSION_MISMATCH:          return "MURAND_STATUS_VERSION_MISMATCH";
    case MURAND_STATUS_NOT_CREATED:               return "MURAND_STATUS_NOT_CREATED";
    case MURAND_STATUS_ALLOCATION_FAILED:          return "MURAND_STATUS_ALLOCATION_FAILED";
    case MURAND_STATUS_TYPE_ERROR:                return "MURAND_STATUS_TYPE_ERROR";
    case MURAND_STATUS_OUT_OF_RANGE:              return "MURAND_STATUS_OUT_OF_RANGE";
    case MURAND_STATUS_LENGTH_NOT_MULTIPLE:       return "MURAND_STATUS_LENGTH_NOT_MULTIPLE";
    case MURAND_STATUS_DOUBLE_PRECISION_REQUIRED: return "MURAND_STATUS_DOUBLE_PRECISION_REQUIRED";
    case MURAND_STATUS_LAUNCH_FAILURE:            return "MURAND_STATUS_LAUNCH_FAILURE";
    case MURAND_STATUS_INTERNAL_ERROR:            return "MURAND_STATUS_INTERNAL_ERROR";
    case MURAND_STATUS_NOT_IMPLEMENTED:           return "MURAND_STATUS_NOT_IMPLEMENTED";
  }
  return "<unknown>";
}
)";
        return new_src;
    }

    // helper_cusparse.cc: Replace with muSPARSE-compatible version.
    // Provides _cudaGetErrorEnum(musparseStatus_t) overload needed by
    // checkCudaErrors macro in helper_cuda.h.
    if (name == "helper_cusparse.cc") {
        new_src = R"(#include <musa_runtime.h>
#include <musparse.h>
#include "helper_cuda.h"

const char *_cudaGetErrorEnum(musparseStatus_t error) {
  switch (error) {
    case MUSPARSE_STATUS_SUCCESS:           return "MUSPARSE_STATUS_SUCCESS";
    case MUSPARSE_STATUS_INVALID_HANDLE:    return "MUSPARSE_STATUS_INVALID_HANDLE";
    case MUSPARSE_STATUS_NOT_IMPLEMENTED:   return "MUSPARSE_STATUS_NOT_IMPLEMENTED";
    case MUSPARSE_STATUS_INVALID_POINTER:   return "MUSPARSE_STATUS_INVALID_POINTER";
    case MUSPARSE_STATUS_INVALID_SIZE:      return "MUSPARSE_STATUS_INVALID_SIZE";
    case MUSPARSE_STATUS_MEMORY_ERROR:      return "MUSPARSE_STATUS_MEMORY_ERROR";
    case MUSPARSE_STATUS_INTERNAL_ERROR:    return "MUSPARSE_STATUS_INTERNAL_ERROR";
    case MUSPARSE_STATUS_INVALID_VALUE:     return "MUSPARSE_STATUS_INVALID_VALUE";
    case MUSPARSE_STATUS_ARCH_MISMATCH:     return "MUSPARSE_STATUS_ARCH_MISMATCH";
    case MUSPARSE_STATUS_ZERO_PIVOT:        return "MUSPARSE_STATUS_ZERO_PIVOT";
    case MUSPARSE_STATUS_NOT_INITIALIZED:   return "MUSPARSE_STATUS_NOT_INITIALIZED";
    case MUSPARSE_STATUS_TYPE_MISMATCH:     return "MUSPARSE_STATUS_TYPE_MISMATCH";
  }
  return "<unknown>";
}
)";
        return new_src;
    }

    if (name == "where_op.cc") {
        // default where kernel cannot handle 64 warp size, use cub_where instead
        new_src = token_replace_all(new_src, "if (cub_where$1) {", "if (cub_where) {");
    }
    if (name == "loop_var_analyze_pass.cc") {
        new_src = token_replace_all(new_src, "DEFINE_FLAG($1, para_opt_level,$2,$3);",
                                             "DEFINE_FLAG($1, para_opt_level, 4,$3);");
    }

    // cuBLAS API mapping: cublas -> mublas
    new_src = replace(new_src, "cublasCreate", "mublasCreate");
    new_src = replace(new_src, "cublasDestroy", "mublasDestroy");
    new_src = replace(new_src, "cublasSetStream", "mublasSetStream");
    new_src = replace(new_src, "cublasGetStream", "mublasGetStream");
    new_src = replace(new_src, "cublasHandle_t", "mublasHandle_t");
    new_src = replace(new_src, "cublasStatus_t", "mublasStatus_t");
    new_src = replace(new_src, "cublasOperation_t", "mublasOperation_t");
    new_src = replace(new_src, "cublasSgemm", "mublasSgemm");
    new_src = replace(new_src, "cublasDgemm", "mublasDgemm");
    new_src = replace(new_src, "cublasHgemm", "mublasHgemm");
    new_src = replace(new_src, "cublasSgemmBatched", "mublasSgemmBatched");
    new_src = replace(new_src, "cublasSgemmStridedBatched", "mublasSgemmStridedBatched");
    new_src = replace(new_src, "cublasGemmStridedBatchedEx", "mublasGemmStridedBatchedEx");
    new_src = replace(new_src, "cublasGemmBatchedEx", "mublasGemmBatchedEx");
    new_src = replace(new_src, "CUBLAS_STATUS_SUCCESS", "MUBLAS_STATUS_SUCCESS");
    new_src = replace(new_src, "CUBLAS_STATUS_NOT_INITIALIZED", "MUBLAS_STATUS_INVALID_HANDLE");
    new_src = replace(new_src, "CUBLAS_STATUS_ARCH_MISMATCH", "MUBLAS_STATUS_INTERNAL_ERROR");
    new_src = replace(new_src, "CUBLAS_STATUS_MAPPING_ERROR", "MUBLAS_STATUS_INTERNAL_ERROR");
    new_src = replace(new_src, "CUBLAS_STATUS_NOT_SUPPORTED", "MUBLAS_STATUS_NOT_IMPLEMENTED");
    new_src = replace(new_src, "CUBLAS_STATUS_LICENSE_ERROR", "MUBLAS_STATUS_INTERNAL_ERROR");
    new_src = replace(new_src, "CUBLAS_STATUS_ALLOC_FAILED", "MUBLAS_STATUS_MEMORY_ERROR");
    new_src = replace(new_src, "CUBLAS_STATUS_INVALID_VALUE", "MUBLAS_STATUS_INVALID_VALUE");
    new_src = replace(new_src, "CUBLAS_STATUS_EXECUTION_FAILED", "MUBLAS_STATUS_INTERNAL_ERROR");
    new_src = replace(new_src, "CUBLAS_STATUS_INTERNAL_ERROR", "MUBLAS_STATUS_INTERNAL_ERROR");
    // Use prefix-level replacement for CUBLAS_OP_ to handle JIT templates
    // like CUBLAS_OP_@Trans_b where @Trans_b expands to N/T/C at runtime
    new_src = replace(new_src, "CUBLAS_OP_", "MUBLAS_OP_");
    new_src = replace(new_src, "CUBLAS_API_H_", "_MUBLAS_H_");
    new_src = replace(new_src, "cublasGemmEx", "mublasGemmEx");
    new_src = replace(new_src, "cublasGemmAlgo_t", "mublasGemmAlgo_t");
    new_src = replace(new_src, "CUBLAS_GEMM_DEFAULT_TENSOR_OP", "MUBLAS_GEMM_DEFAULT_TENSOR_OP");
    new_src = replace(new_src, "CUBLAS_GEMM_DEFAULT", "MUBLAS_GEMM_DEFAULT");
    new_src = replace(new_src, "cublasComputeType_t", "mublasComputeType_t");
    new_src = replace(new_src, "CUBLAS_COMPUTE", "MUBLAS_COMPUTE");
    new_src = replace(new_src, "cublasSetMathMode", "mublasSetMathMode");
    new_src = replace(new_src, "cublasMath_t", "mublasMath_t");

    // cuDNN: muDNN has a fundamentally different C++ class-based API
    // (musa::dnn::Handle, musa::dnn::Convolution, etc.) that is incompatible
    // with cuDNN's C API (cudnnHandle_t, cudnnConvolutionForward, etc.).
    // Skip all cudnn files entirely -- they cannot be compiled with MUSA.
    if (name.find("cudnn") != string::npos) {
        new_src = "// Disabled for MUSA: muDNN has incompatible C++ API (not a drop-in replacement for cuDNN C API)\\n";
        return new_src;
    }

    // cuRAND API mapping: curand -> murand
    new_src = replace(new_src, "curandCreateGenerator", "murandCreateGenerator");
    new_src = replace(new_src, "curandDestroyGenerator", "murandDestroyGenerator");
    new_src = replace(new_src, "curandSetPseudoRandomGeneratorSeed", "murandSetPseudoRandomGeneratorSeed");
    new_src = replace(new_src, "curandSetStream", "murandSetStream");
    new_src = replace(new_src, "curandGenerateUniform", "murandGenerateUniform");
    new_src = replace(new_src, "curandGenerateNormal", "murandGenerateNormal");
    new_src = replace(new_src, "curandGenerator_t", "murandGenerator_t");
    new_src = replace(new_src, "curandStatus_t", "murandStatus_t");
    new_src = replace(new_src, "curandRngType_t", "murandRngType_t");
    new_src = replace(new_src, "CURAND_STATUS_SUCCESS", "MURAND_STATUS_SUCCESS");
    new_src = replace(new_src, "CURAND_STATUS_VERSION_MISMATCH", "MURAND_STATUS_VERSION_MISMATCH");
    new_src = replace(new_src, "CURAND_STATUS_NOT_INITIALIZED", "MURAND_STATUS_NOT_CREATED");
    new_src = replace(new_src, "CURAND_STATUS_ALLOCATION_FAILED", "MURAND_STATUS_ALLOCATION_FAILED");
    new_src = replace(new_src, "CURAND_STATUS_TYPE_ERROR", "MURAND_STATUS_TYPE_ERROR");
    new_src = replace(new_src, "CURAND_STATUS_OUT_OF_RANGE", "MURAND_STATUS_OUT_OF_RANGE");
    new_src = replace(new_src, "CURAND_STATUS_LENGTH_NOT_MULTIPLE", "MURAND_STATUS_LENGTH_NOT_MULTIPLE");
    new_src = replace(new_src, "CURAND_STATUS_DOUBLE_PRECISION_REQUIRED", "MURAND_STATUS_DOUBLE_PRECISION_REQUIRED");
    new_src = replace(new_src, "CURAND_STATUS_LAUNCH_FAILURE", "MURAND_STATUS_LAUNCH_FAILURE");
    new_src = replace(new_src, "CURAND_STATUS_PREEXISTING_FAILURE", "MURAND_STATUS_NOT_IMPLEMENTED");
    new_src = replace(new_src, "CURAND_STATUS_INITIALIZATION_FAILED", "(murandStatus_t)109");
    new_src = replace(new_src, "CURAND_STATUS_ARCH_MISMATCH", "(murandStatus_t)110");
    new_src = replace(new_src, "CURAND_STATUS_INTERNAL_ERROR", "MURAND_STATUS_INTERNAL_ERROR");
    new_src = replace(new_src, "CURAND_RNG_PSEUDO_DEFAULT", "MURAND_RNG_PSEUDO_DEFAULT");
    new_src = replace(new_src, "CURAND_RNG_PSEUDO_XORWOW", "MURAND_RNG_PSEUDO_XORWOW");
    new_src = replace(new_src, "CURAND_RNG_PSEUDO_MRG32K3A", "MURAND_RNG_PSEUDO_MRG32K3A");
    new_src = replace(new_src, "CURAND_RNG_PSEUDO_MTGP32", "MURAND_RNG_PSEUDO_MTGP32");
    new_src = replace(new_src, "CURAND_RNG_PSEUDO_PHILOX4_32_10", "MURAND_RNG_PSEUDO_PHILOX4_32_10");
    new_src = replace(new_src, "CURAND_H_", "MURAND_H_");

    // cuFFT API mapping: cufft -> mufft
    new_src = replace(new_src, "cufftCreate", "mufftCreate");
    new_src = replace(new_src, "cufftPlanMany", "mufftPlanMany");
    new_src = replace(new_src, "cufftPlan1d", "mufftPlan1d");
    new_src = replace(new_src, "cufftPlan2d", "mufftPlan2d");
    new_src = replace(new_src, "cufftPlan3d", "mufftPlan3d");
    new_src = replace(new_src, "cufftDestroy", "mufftDestroy");
    new_src = replace(new_src, "cufftSetStream", "mufftSetStream");
    new_src = replace(new_src, "cufftExecC2C", "mufftExecC2C");
    new_src = replace(new_src, "cufftExecZ2Z", "mufftExecZ2Z");
    new_src = replace(new_src, "cufftExecR2C", "mufftExecR2C");
    new_src = replace(new_src, "cufftExecC2R", "mufftExecC2R");
    new_src = replace(new_src, "cufftExecD2Z", "mufftExecD2Z");
    new_src = replace(new_src, "cufftExecZ2D", "mufftExecZ2D");
    new_src = replace(new_src, "cufftHandle", "mufftHandle");
    new_src = replace(new_src, "cufftResult", "mufftResult");
    new_src = replace(new_src, "cufftType_t", "mufftType_t");
    new_src = replace(new_src, "cufftType", "mufftType");
    new_src = replace(new_src, "cufftDoubleComplex", "mufftDoubleComplex");
    new_src = replace(new_src, "cufftComplex", "mufftComplex");
    new_src = replace(new_src, "CUFFT_SUCCESS", "MUFFT_SUCCESS");
    new_src = replace(new_src, "CUFFT_FORWARD", "MUFFT_FORWARD");
    new_src = replace(new_src, "CUFFT_INVERSE", "MUFFT_INVERSE");
    new_src = replace(new_src, "CUFFT_C2C", "MUFFT_C2C");
    new_src = replace(new_src, "CUFFT_Z2Z", "MUFFT_Z2Z");
    new_src = replace(new_src, "CUFFT_R2C", "MUFFT_R2C");
    new_src = replace(new_src, "CUFFT_C2R", "MUFFT_C2R");
    new_src = replace(new_src, "CUFFT_D2Z", "MUFFT_D2Z");
    new_src = replace(new_src, "CUFFT_Z2D", "MUFFT_Z2D");
    new_src = replace(new_src, "CUFFT_CALL", "MUFFT_CALL");
    new_src = replace(new_src, "_CUFFT_H_", "_MUFFT_H_");

    // cuSPARSE API mapping: cusparse -> musparse
    new_src = replace(new_src, "cusparseCreate", "musparseCreate");
    new_src = replace(new_src, "cusparseDestroy", "musparseDestroy");
    new_src = replace(new_src, "cusparseSetStream", "musparseSetStream");
    new_src = replace(new_src, "cusparseGetStream", "musparseGetStream");
    new_src = replace(new_src, "cusparseHandle_t", "musparseHandle_t");
    new_src = replace(new_src, "cusparseStatus_t", "musparseStatus_t");
    new_src = replace(new_src, "cusparseIndexType_t", "musparseIndexType_t");
    new_src = replace(new_src, "cusparseOperation_t", "musparseOperation_t");
    new_src = replace(new_src, "cusparseOrder_t", "musparseOrder_t");
    new_src = replace(new_src, "cusparseSpMatDescr_t", "musparseSpMatDescr_t");
    new_src = replace(new_src, "cusparseDnMatDescr_t", "musparseDnMatDescr_t");
    new_src = replace(new_src, "cusparseDnVecDescr_t", "musparseDnVecDescr_t");
    new_src = replace(new_src, "cusparseSpMM", "musparseSpMM");
    new_src = replace(new_src, "cusparseSpMV", "musparseSpMV");
    new_src = replace(new_src, "cusparseCreateCsr", "musparseCreateCsr");
    new_src = replace(new_src, "cusparseCreateCoo", "musparseCreateCoo");
    new_src = replace(new_src, "cusparseCreateDnMat", "musparseCreateDnMat");
    new_src = replace(new_src, "cusparseCreateDnVec", "musparseCreateDnVec");
    new_src = replace(new_src, "cusparseDestroySpMat", "musparseDestroySpMat");
    new_src = replace(new_src, "cusparseDestroyDnMat", "musparseDestroyDnMat");
    new_src = replace(new_src, "cusparseDestroyDnVec", "musparseDestroyDnVec");
    new_src = replace(new_src, "cusparseSpMM_bufferSize", "musparseSpMM_bufferSize");
    new_src = replace(new_src, "cusparseSpMV_bufferSize", "musparseSpMV_bufferSize");
    new_src = replace(new_src, "CUSPARSE_STATUS_SUCCESS", "MUSPARSE_STATUS_SUCCESS");
    new_src = replace(new_src, "CUSPARSE_STATUS_NOT_INITIALIZED", "MUSPARSE_STATUS_NOT_INITIALIZED");
    new_src = replace(new_src, "CUSPARSE_STATUS_ALLOC_FAILED", "MUSPARSE_STATUS_MEMORY_ERROR");
    new_src = replace(new_src, "CUSPARSE_STATUS_INVALID_VALUE", "MUSPARSE_STATUS_INVALID_VALUE");
    new_src = replace(new_src, "CUSPARSE_STATUS_ARCH_MISMATCH", "MUSPARSE_STATUS_ARCH_MISMATCH");
    new_src = replace(new_src, "CUSPARSE_STATUS_MAPPING_ERROR", "MUSPARSE_STATUS_INTERNAL_ERROR");
    new_src = replace(new_src, "CUSPARSE_STATUS_EXECUTION_FAILED", "MUSPARSE_STATUS_INTERNAL_ERROR");
    new_src = replace(new_src, "CUSPARSE_STATUS_INTERNAL_ERROR", "MUSPARSE_STATUS_INTERNAL_ERROR");
    new_src = replace(new_src, "CUSPARSE_STATUS_MATRIX_TYPE_NOT_SUPPORTED", "MUSPARSE_STATUS_INTERNAL_ERROR");
    new_src = replace(new_src, "CUSPARSE_STATUS_ZERO_PIVOT", "MUSPARSE_STATUS_ZERO_PIVOT");
    new_src = replace(new_src, "CUSPARSE_INDEX_32I", "MUSPARSE_INDEX_32I");
    new_src = replace(new_src, "CUSPARSE_INDEX_64I", "MUSPARSE_INDEX_64I");
    new_src = replace(new_src, "CUSPARSE_INDEX_BASE_ZERO", "MUSPARSE_INDEX_BASE_ZERO");
    new_src = replace(new_src, "CUSPARSE_INDEX_BASE_ONE", "MUSPARSE_INDEX_BASE_ONE");
    new_src = replace(new_src, "CUSPARSE_ORDER_ROW", "MUSPARSE_ORDER_ROW");
    new_src = replace(new_src, "CUSPARSE_ORDER_COL", "MUSPARSE_ORDER_COLUMN");
    new_src = replace(new_src, "CUSPARSE_OPERATION_NON_TRANSPOSE", "MUSPARSE_OPERATION_NON_TRANSPOSE");
    new_src = replace(new_src, "CUSPARSE_OPERATION_TRANSPOSE", "MUSPARSE_OPERATION_TRANSPOSE");
    new_src = replace(new_src, "CUSPARSE_OPERATION_CONJUGATE_TRANSPOSE", "MUSPARSE_OPERATION_CONJUGATE_TRANSPOSE");
    // cuSPARSE SpMM algorithm constants -> muSPARSE equivalents
    new_src = replace(new_src, "CUSPARSE_SPMM_COO_ALG4", "MUSPARSE_SPMM_ALG_COO_ATOMIC");
    new_src = replace(new_src, "CUSPARSE_SPMM_CSR_ALG2", "MUSPARSE_SPMM_ALG_CSR_MERGE");
    new_src = replace(new_src, "CUSPARSE_SPMM_CSR_ALG1", "MUSPARSE_SPMM_ALG_CSR_ROW_SPLIT");
    new_src = replace(new_src, "CUSPARSE_SPMM_COO_ALG1", "MUSPARSE_SPMM_ALG_COO_SEGMENTED");
    new_src = replace(new_src, "CUSPARSE_SPMM_COO_ALG2", "MUSPARSE_SPMM_ALG_COO_ATOMIC");
    new_src = replace(new_src, "CUSPARSE_MM_ALG_DEFAULT", "MUSPARSE_SPMM_ALG_DEFAULT");
    new_src = replace(new_src, "CUSPARSE_SPMM_ALG_DEFAULT", "MUSPARSE_SPMM_ALG_DEFAULT");
    // Map CUSPARSEAPI to _MUSPARSE_H_ because MUSA SDK's musparse.h
    // does NOT define MUSPARSEAPI, but it does define _MUSPARSE_H_.
    // This is needed for the #ifdef guard in helper_cuda.h.
    new_src = replace(new_src, "CUSPARSEAPI", "_MUSPARSE_H_");

    // NCCL API mapping: nccl -> mccl
    new_src = replace(new_src, "ncclGetUniqueId", "mcclGetUniqueId");
    new_src = replace(new_src, "ncclCommInitRank", "mcclCommInitRank");
    new_src = replace(new_src, "ncclCommInitAll", "mcclCommInitAll");
    new_src = replace(new_src, "ncclCommDestroy", "mcclCommDestroy");
    new_src = replace(new_src, "ncclGetErrorString", "mcclGetErrorString");
    new_src = replace(new_src, "ncclAllReduce", "mcclAllReduce");
    new_src = replace(new_src, "ncclBroadcast", "mcclBroadcast");
    new_src = replace(new_src, "ncclReduce", "mcclReduce");
    new_src = replace(new_src, "ncclAllGather", "mcclAllGather");
    new_src = replace(new_src, "ncclSend", "mcclSend");
    new_src = replace(new_src, "ncclRecv", "mcclRecv");
    new_src = replace(new_src, "ncclGroupStart", "mcclGroupStart");
    new_src = replace(new_src, "ncclGroupEnd", "mcclGroupEnd");
    new_src = replace(new_src, "ncclComm_t", "mcclComm_t");
    new_src = replace(new_src, "ncclUniqueId", "mcclUniqueId");
    new_src = replace(new_src, "ncclResult_t", "mcclResult_t");
    new_src = replace(new_src, "ncclDataType_t", "mcclDataType_t");
    new_src = replace(new_src, "ncclRedOp_t", "mcclRedOp_t");
    new_src = replace(new_src, "ncclSuccess", "mcclSuccess");
    new_src = replace(new_src, "ncclFloat16", "mcclFloat16");
    new_src = replace(new_src, "ncclFloat32", "mcclFloat32");
    new_src = replace(new_src, "ncclFloat64", "mcclFloat64");
    new_src = replace(new_src, "ncclFloat", "mcclFloat");
    new_src = replace(new_src, "ncclHalf", "mcclHalf");
    new_src = replace(new_src, "ncclBfloat16", "mcclBfloat16");
    new_src = replace(new_src, "ncclInt32", "mcclInt32");
    new_src = replace(new_src, "ncclInt64", "mcclInt64");
    new_src = replace(new_src, "ncclInt8", "mcclInt8");
    new_src = replace(new_src, "ncclInt", "mcclInt");
    new_src = replace(new_src, "ncclUint8", "mcclUint8");
    new_src = replace(new_src, "ncclSum", "mcclSum");
    new_src = replace(new_src, "ncclProd", "mcclProd");
    new_src = replace(new_src, "ncclMax", "mcclMax");
    new_src = replace(new_src, "ncclMin", "mcclMin");

    // CUDA data types used in cuBLAS/cuSPARSE
    new_src = replace(new_src, "cudaDataType", "musaDataType");
    new_src = replace(new_src, "CUDA_R_32F", "MUSA_R_32F");
    new_src = replace(new_src, "CUDA_R_64F", "MUSA_R_64F");
    new_src = replace(new_src, "CUDA_R_16F", "MUSA_R_16F");
    new_src = replace(new_src, "CUDA_R_16BF", "MUSA_R_16BF");
    new_src = replace(new_src, "CUDA_R_8I", "MUSA_R_8I");
    new_src = replace(new_src, "CUDA_R_8U", "MUSA_R_8U");
    new_src = replace(new_src, "CUDA_C_32F", "MUSA_C_32F");
    new_src = replace(new_src, "CUDA_C_64F", "MUSA_C_64F");

    // CUB include fix
    new_src = replace(new_src, "#include <cub/", "#include <cub/");

    // bfloat16 type mapping: __nv_bfloat16 -> __mt_bfloat16
    new_src = replace(new_src, "__nv_bfloat16", "__mt_bfloat16");
    new_src = replace(new_src, "__nv_bfloat162", "__mt_bfloat162");

    // IS_ROCM guard for bfloat16 - use IS_MUSA similarly
    new_src = replace(new_src, "IS_ROCM", "IS_MUSA");

    return new_src;
}
}''', compiler.cc_flags + " " + " ".join(cc_files) + cc_flags)
    jittor_utils.process_jittor_source("musa", mod.process)

    has_musa = 1
    compiler.has_musa = has_musa
    musa_home = os.environ.get("MUSA_HOME", "/usr/local/musa")
    compiler.nvcc_path = os.path.join(musa_home, "bin", "mcc")
    # Set cc_path to mcc as well (like CoreX), because MUSA headers
    # (musa_fp16.h, musa_runtime.h) define GPU types (__half, etc.)
    # that are only available when compiling with mcc.
    compiler.cc_path = compiler.nvcc_path
    compiler.cc_flags = compiler.cc_flags.replace("-fopenmp", "")
    compiler.cc_flags += f" -DHAS_CUDA -I\"{os.path.join(musa_home, 'include')}\" "
    compiler.cc_flags += f" -L\"{os.path.join(musa_home, 'lib')}\" -lmusart "
    compiler.nvcc_flags = compiler.cc_flags + f" -mtgpu --musa-path=\"{musa_home}\" -Ofast -DNO_ATOMIC64 -Wno-c++11-narrowing "
    compiler.convert_nvcc_flags = lambda x: x.replace("-march=native", "").replace("-Xlinker", "-Wl,")
    compiler.is_cuda = 0
    os.environ["use_cutt"] = "0"
    compiler.cc_type = "clang"


def install_musa_runtime():
    """Set up MUSA runtime libraries (analogous to setup_cuda_extern)."""
    import jittor.compiler as compiler
    global musa_home

    LOG.vv("setup musa extern...")
    musa_home_path = os.environ.get("MUSA_HOME", "/usr/local/musa")
    cache_path_cuda = os.path.join(cache_path, "cuda")
    cuda_include = os.path.join(compiler.jittor_path, "extern", "cuda", "inc")
    compiler.make_cache_dir(cache_path_cuda)
    cuda_extern_src = os.path.join(compiler.jittor_path, "extern", "cuda", "src")
    cuda_extern_files = [os.path.join(cuda_extern_src, name)
                         for name in os.listdir(cuda_extern_src)]
    so_name = os.path.join(cache_path_cuda, "libcuda_extern" + compiler.so)
    musa_flags = f" -I\"{cuda_include}\" -I\"{os.path.join(musa_home_path, 'include')}\" "
    musa_flags += f" -L\"{os.path.join(musa_home_path, 'lib')}\" -lmusart "
    compiler.compile(compiler.cc_path, compiler.cc_flags + musa_flags,
                     cuda_extern_files, so_name)
    ctypes.CDLL(so_name, dlopen_flags)
    return f" -L\"{cache_path_cuda}\" -llibcuda_extern "


def install_musa_library(musa_lib_name, cuda_name, link=True):
    """Install a MUSA library mapped to the CUDA extern interface.

    This reuses the Jittor CUDA extern source files (which use cuda API names)
    since they have been transformed by process_jittor_source to use MUSA names.
    The MUSA headers provide the actual implementations.
    """
    import jittor.compiler as compiler
    import jittor.compile_extern as compile_extern

    musa_home_path = os.environ.get("MUSA_HOME", "/usr/local/musa")
    LOG.vv(f"setup {musa_lib_name} (mapped from {cuda_name})...")

    jt_cuda_include = os.path.join(compiler.jittor_path, "extern", "cuda", "inc")
    jt_culib_include = os.path.join(compiler.jittor_path, "extern", "cuda", cuda_name, "inc")

    culib_src_dir = os.path.join(compiler.jittor_path, "extern", "cuda", cuda_name)
    culib_src_files = []
    for r, _, f in os.walk(culib_src_dir):
        for fname in f:
            culib_src_files.append(os.path.join(r, fname))

    extra_flags = f" -I\"{jt_cuda_include}\" -I\"{jt_culib_include}\" "
    extra_flags += f" -I\"{os.path.join(musa_home_path, 'include')}\" "
    extra_flags += f" -L\"{os.path.join(cache_path, 'cuda')}\" -llibcuda_extern "
    if cuda_name == "nccl":
        extra_flags += compile_extern.mpi_compile_flags

    if link:
        musa_lib_path = os.path.join(musa_home_path, "lib")
        lib_so = os.path.join(musa_lib_path, f"lib{musa_lib_name}.so")
        if os.path.exists(lib_so):
            LOG.i(f"Found {lib_so}")
        extra_flags += f" -L{musa_lib_path} -l{musa_lib_name} "

    muslib = compiler.compile_custom_ops(culib_src_files, return_module=True,
                                         extra_flags=extra_flags)
    setattr(compile_extern, cuda_name, muslib)
    setattr(compile_extern, cuda_name + "_ops", muslib.ops)


def install_extern():
    if not has_musa:
        return False
    try:
        link_cuda_extern = install_musa_runtime()
    except Exception as e:
        LOG.w(f"MUSA runtime extern setup failed: {e}")
        return True

    # Map MUSA libraries to Jittor's CUDA extern interfaces
    # mublas -> cublas, murand -> curand, mufft -> cufft, musparse -> cusparse
    # NOTE: cudnn is EXCLUDED because muDNN has an incompatible C++ class-based
    # API that cannot be used as a drop-in replacement for cuDNN's C API.
    # The cudnn source files are already disabled at the source transformation
    # level (process_musa skips files with "cudnn" in the name).
    lib_mapping = [
        ("mublas", "cublas"),
        ("murand", "curand"),
        ("mufft", "cufft"),
        ("musparse", "cusparse"),
    ]
    for musa_lib, cuda_name in lib_mapping:
        try:
            install_musa_library(musa_lib, cuda_name)
        except Exception as e:
            LOG.w(f"MUSA library {musa_lib} (-> {cuda_name}) setup failed: {e}")

    # CUB - MUSA SDK includes CUB headers
    try:
        install_musa_library("", "cub", link=False)
    except Exception as e:
        LOG.w(f"MUSA CUB setup failed: {e}")

    # NCCL -> MCCL
    try:
        install_musa_library("mccl", "nccl")
    except Exception as e:
        LOG.w(f"MUSA MCCL (-> nccl) setup failed: {e}")

    return True


def check():
    global has_musa, cc_flags
    musa_home_val = os.environ.get("MUSA_HOME", "/usr/local/musa")
    mcc_path = os.path.join(musa_home_val, "bin", "mcc")
    if os.path.isfile(mcc_path):
        try:
            install()
        except Exception as e:
            jittor_utils.LOG.w(f"load MUSA failed, exception: {e}")
            has_musa = 0
    if not has_musa:
        return False
    return True


def post_process():
    if not has_musa:
        return
