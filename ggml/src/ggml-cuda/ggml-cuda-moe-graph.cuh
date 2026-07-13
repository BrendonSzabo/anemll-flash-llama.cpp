#pragma once
// ggml-cuda-moe-graph.cuh
//
// CUDA kernel entry points for Flash-MoE CUDA Graph capture.
//
// These kernels support device-side slot indirection: instead of the host
// specifying which row of the L1 weight tensor to multiply, the kernel
// reads the slot index from a device buffer (d_active_slots).
//
// This allows a pre-captured CUDA graph to always launch the same GEMV
// kernels, with only the *contents* of d_active_slots changing per token.

#include "ggml.h"
#include "ggml-common.h"   // block_q8_0, QK8_0

#ifdef GGML_USE_CUDA

#include <cuda_runtime.h>
#include <cstdint>

// ---------------------------------------------------------------------------
// Device-side slot-indirection kernel for Q8_0 quantized weights.
//
// Each block processes one output row:
//   1. Load slot_id = d_slot_ids[expert_index]
//   2. If slot_id < 0 → output zero and return
//   3. Compute row data pointer = weight_base + slot_id * slot_stride_bytes
//   4. Dequantize Q8_0 blocks, dot-product with vec
//   5. Write result to dst[blockIdx.x]
// ---------------------------------------------------------------------------

__global__ void moe_gemv_indirect_q8_0_kernel(
    const void * __restrict__ weight_base,
    const float * __restrict__ vec,
    float * __restrict__ dst,
    const int32_t * __restrict__ d_slot_ids,
    int   expert_index,
    int64_t nrows,
    int64_t ncols,
    size_t slot_stride_bytes)
{
    const int row = blockIdx.x;
    if (row >= nrows) return;

    const int32_t slot = d_slot_ids[expert_index];
    if (slot < 0) {
        if (threadIdx.x == 0) dst[row] = 0.0f;
        return;
    }

    // Compute pointer to the quantized row data.
    const int64_t num_blocks = ncols / QK8_0;
    const block_q8_0 * row_data = (const block_q8_0 *)(
        (const char *)weight_base + (int64_t)slot * slot_stride_bytes);

    // Each thread processes blocks in a strided loop.
    float sum = 0.0f;
    for (int64_t b = threadIdx.x; b < num_blocks; b += blockDim.x) {
        const block_q8_0 & blk = row_data[b];
        const float d = __half2float(blk.d);
        const int8_t * qs = blk.qs;

        // Dot-product of this block with corresponding vec elements.
        float block_sum = 0.0f;
        for (int j = 0; j < QK8_0; ++j) {
            block_sum += (float)qs[j] * vec[b * QK8_0 + j];
        }
        sum += d * block_sum;
    }

    // Warp-level (or block-level) reduction.
    // Using shared memory for simplicity with small row counts.
    __shared__ float shared[1024];
    shared[threadIdx.x] = sum;
    __syncthreads();

    // Tree reduction within block.
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            shared[threadIdx.x] += shared[threadIdx.x + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        dst[row] = shared[0];
    }
}

// ---------------------------------------------------------------------------
// Host-callable wrapper — launches the kernel on the given stream.
// Designed for CUDA graph capture: all pointer arguments are device pointers.
// ---------------------------------------------------------------------------

static inline void moe_gemv_indirect_quantized(
    const void *  weight_data,      // L1 tensor device pointer
    const float * vec,              // input vector (device)
    float *       dst,              // output array (device, nrows elements)
    const int32_t * d_slot_ids,     // device slot-id buffer
    int           expert_index,     // which active expert (0..n_expert_used-1)
    int64_t       nrows,            // output rows
    int64_t       ncols,            // input columns
    size_t        slot_stride_bytes,// stride between L1 slot rows in bytes
    cudaStream_t  stream)
{
    if (nrows <= 0 || ncols <= 0) return;

    const int block_size = 256;
    const int grid_size = (int)nrows;

    moe_gemv_indirect_q8_0_kernel<<<grid_size, block_size, 0, stream>>>(
        weight_data, vec, dst, d_slot_ids, expert_index,
        nrows, ncols, slot_stride_bytes);
}

// ---------------------------------------------------------------------------
// Simple element-wise SiLU activation kernel (for expert intermediate output).
// dst[i] = src[i] * sigmoid(src[i])
// ---------------------------------------------------------------------------

__global__ void silu_kernel(
    const float * __restrict__ src,
    float * __restrict__ dst,
    int64_t n)
{
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
         i < n;
         i += (int64_t)gridDim.x * blockDim.x) {
        const float x = src[i];
        dst[i] = x / (1.0f + __expf(-x));
    }
}

static inline void moe_silu(
    float * data,
    int64_t n,
    cudaStream_t stream)
{
    if (n <= 0) return;
    const int block_size = 256;
    const int grid_size  = (int)((n + block_size - 1) / block_size);
    silu_kernel<<<grid_size, block_size, 0, stream>>>(data, data, n);
}

// ---------------------------------------------------------------------------
// Fused SwiGLU activation: gate * SiLU(gate) * up → for fused gate/up projections.
//
// Input: data[0..n_inter-1]       = gate projection
//        data[n_inter..2*n_inter-1] = up projection
// Output: data[0..n_inter-1] = SiLU(data[i]) * data[i + n_inter]
//
// This operates in-place on the first n_inter elements; the up half
// (second n_inter elements) is consumed and can be discarded after.
// ---------------------------------------------------------------------------

__global__ void fused_swiglu_kernel(
    float * __restrict__ data,
    int64_t n_inter)
{
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
         i < n_inter;
         i += (int64_t)gridDim.x * blockDim.x) {
        const float gate = data[i];
        const float up   = data[i + n_inter];
        data[i] = (gate / (1.0f + __expf(-gate))) * up;
    }
}

static inline void moe_fused_swiglu(
    float * data,
    int64_t n_inter,
    cudaStream_t stream)
{
    if (n_inter <= 0) return;
    const int block_size = 256;
    const int grid_size  = (int)((n_inter + block_size - 1) / block_size);
    fused_swiglu_kernel<<<grid_size, block_size, 0, stream>>>(data, n_inter);
}

// ---------------------------------------------------------------------------
// Element-wise SiLU activation (for non-fused gate path).
// ---------------------------------------------------------------------------

__global__ void silu_kernel(
    const float * __restrict__ src,
    float * __restrict__ dst,
    int64_t n)
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
         i < n;
         i += (int64_t)gridDim.x * blockDim.x) {
        float x = src[i];
        dst[i] = x / (1.0f + __expf(-x));
    }
}

static inline void moe_silu(
    float * data,
    int64_t n,
    cudaStream_t stream)
{
    const int block_size = 256;
    const int grid_size = (int)((n + block_size - 1) / block_size);
    silu_kernel<<<grid_size, block_size, 0, stream>>>(data, data, n);
}

// ---------------------------------------------------------------------------
// Float GEMV indirect (simpler, useful when weights are F32).
// ---------------------------------------------------------------------------

__global__ void moe_gemv_indirect_float_kernel(
    const float * __restrict__ weight_base,
    const float * __restrict__ vec,
    float * __restrict__ dst,
    const int32_t * __restrict__ d_slot_ids,
    int   expert_index,
    int64_t nrows,
    int64_t ncols,
    size_t slot_stride_elements)
{
    const int row = blockIdx.x;
    if (row >= nrows) return;

    const int32_t slot = d_slot_ids[expert_index];
    if (slot < 0) {
        if (threadIdx.x == 0) dst[row] = 0.0f;
        return;
    }

    const float * row_data = weight_base + (int64_t)slot * slot_stride_elements + (int64_t)row * ncols;

    // Dot product of one row.
    float sum = 0.0f;
    for (int64_t j = threadIdx.x; j < ncols; j += blockDim.x) {
        sum += row_data[j] * vec[j];
    }

    // Reduction (same pattern as above).
    __shared__ float shared[1024];
    shared[threadIdx.x] = sum;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            shared[threadIdx.x] += shared[threadIdx.x + s];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        dst[row] = shared[0];
    }
}

static inline void moe_gemv_indirect_float(
    const void *  weight_data,
    const float * vec,
    float *       dst,
    const int32_t * d_slot_ids,
    int           expert_index,
    int64_t       nrows,
    int64_t       ncols,
    size_t        slot_stride_bytes,  // unused for float, kept for API consistency
    cudaStream_t  stream)
{
    (void)slot_stride_bytes;
    if (nrows <= 0 || ncols <= 0) return;

    const int block_size = 256;
    const int grid_size = (int)nrows;
    const float * w = (const float *)weight_data;

    moe_gemv_indirect_float_kernel<<<grid_size, block_size, 0, stream>>>(
        w, vec, dst, d_slot_ids, expert_index,
        nrows, ncols, ncols /* stride in elements */);
}

// ---------------------------------------------------------------------------
// Element-wise add: dst[i] = src[i] + addend[i]
// Used by the eval callback to merge captured graph output into the residual.
// ---------------------------------------------------------------------------

__global__ void add_elementwise_kernel(
    const float * __restrict__ src,
    const float * __restrict__ addend,
    float * __restrict__ dst,
    int64_t n)
{
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
         i < n;
         i += (int64_t)gridDim.x * blockDim.x) {
        dst[i] = src[i] + addend[i];
    }
}

static inline void moe_add_elementwise(
    const float * src,
    const float * addend,
    float *       dst,
    int64_t       n,
    cudaStream_t  stream)
{
    if (n <= 0) return;
    const int block_size = 256;
    const int grid_size  = (int)((n + block_size - 1) / block_size);
    add_elementwise_kernel<<<grid_size, block_size, 0, stream>>>(src, addend, dst, n);
}

#endif // GGML_USE_CUDA
