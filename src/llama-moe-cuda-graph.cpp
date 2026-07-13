#include "llama-moe-cuda-graph.h"
#include "llama-model.h"

#ifdef GGML_USE_CUDA

#include "ggml-cuda.h"
#include "ggml-backend.h"

#include <cuda_runtime.h>
#include <cstdio>
#include <cstring>

// Include the CUDA graph kernel wrappers.
#include "../ggml/src/ggml-cuda/ggml-cuda-moe-graph.cuh"

// ---------------------------------------------------------------------------
// Logging fallback macros
// ---------------------------------------------------------------------------

#ifndef LLAMA_LOG_INFO
#define LLAMA_LOG_INFO(...)  std::fprintf(stderr, __VA_ARGS__)
#endif
#ifndef LLAMA_LOG_WARN
#define LLAMA_LOG_WARN(...)  std::fprintf(stderr, __VA_ARGS__)
#endif
#ifndef LLAMA_LOG_ERROR
#define LLAMA_LOG_ERROR(...) std::fprintf(stderr, __VA_ARGS__)
#endif

// Forward declaration for kernel defined below.
__global__ void accumulate_expert_outputs_kernel(
    const float * __restrict__ expert_buf,
    float * __restrict__ output,
    int64_t nrows,
    int n_expert_used);

// ---------------------------------------------------------------------------
// Capture one layer with real expert GEMV kernel launches.
//
// The captured graph contains n_expert_used * 3 kernel nodes:
//   For each active expert index e:
//     1. moe_gemv_indirect_quantized(gate_up_weight, vec, tmp_buf[e], ...)
//     2. (fused) SiLU gate + multiply by up → tmp_buf[e][0..inter_dim-1]
//     3. moe_gemv_indirect_quantized(down_weight, tmp_buf[e], out_buf[e], ...)
//   Final: accumulate_sum(out_buf[0..K-1], output)
//
// All kernels read slot indices from d_active_slots, which is updated
// per token by the host between Phase 1 and Phase 2.
// ---------------------------------------------------------------------------

static bool capture_layer_graph(
    llama_moe_cuda_graph_layer & layer_state,
    const moe_cuda_layer_l1_info & l1_info,
    int32_t n_expert_used,
    int32_t /*l1_slot_count*/)
{
    layer_state.status.clear();

    // Gate check: need at least gate_up and down tensor pointers.
    if (!l1_info.valid) {
        layer_state.status = "layer has no valid L1 tensors";
        return false;
    }
    if (l1_info.gate_up_data == nullptr || l1_info.down_data == nullptr) {
        layer_state.status = "L1 gate_up or down tensor missing";
        return false;
    }

    // Store metadata for later use.
    layer_state.hidden_dim    = l1_info.down_nrows;    // hidden = down output dim
    layer_state.inter_dim     = l1_info.gate_up_nrows; // intermediate = gate_up output dim
    layer_state.l1_slot_count = l1_info.l1_slot_count;
    layer_state.n_expert_used = n_expert_used;

    // Compute fused gate_up dimensions.
    // gate_up produces 2 * inter_dim elements (gate + up fused).
    // After SwiGLU activation: SiLU(gate) * up → inter_dim elements.
    const int64_t gate_up_total = l1_info.gate_up_nrows; // total fused output per expert
    const int64_t gate_up_inter = gate_up_total / 2;      // intermediate dim = gate_up_total/2
    const int64_t down_output   = l1_info.down_nrows;      // hidden dim

    // ------------------------------------------------------------------
    // 1. Create a dedicated stream for this layer (on the correct device)
    // ------------------------------------------------------------------
    cudaError_t err = cudaSetDevice(l1_info.device_id);
    if (err != cudaSuccess) {
        layer_state.status = "cudaSetDevice failed";
        return false;
    }

    err = cudaStreamCreateWithFlags(&layer_state.stream, cudaStreamNonBlocking);
    if (err != cudaSuccess) {
        layer_state.status = "cudaStreamCreateWithFlags failed";
        return false;
    }

    // ------------------------------------------------------------------
    // 2. Allocate intermediate buffers on this device
    // ------------------------------------------------------------------
    // Per-expert gate_up staging: n_expert_used * (2 * inter_dim) floats
    // (gate+up fused produces 2x intermediate dim)
    const size_t gate_up_buf_size = (size_t)n_expert_used * (size_t)l1_info.gate_up_nrows * sizeof(float);
    float * d_gate_up_buf = nullptr;
    err = cudaMalloc(&d_gate_up_buf, gate_up_buf_size);
    if (err != cudaSuccess) {
        layer_state.status = "cudaMalloc(gate_up_buf) failed";
        cudaStreamDestroy(layer_state.stream);
        layer_state.stream = nullptr;
        return false;
    }
    cudaMemsetAsync(d_gate_up_buf, 0, gate_up_buf_size, layer_state.stream);

    // Per-expert down staging + accumulation: n_expert_used * hidden_dim floats
    const size_t down_buf_size = (size_t)n_expert_used * (size_t)l1_info.down_nrows * sizeof(float);
    float * d_down_buf = nullptr;
    err = cudaMalloc(&d_down_buf, down_buf_size);
    if (err != cudaSuccess) {
        layer_state.status = "cudaMalloc(down_buf) failed";
        cudaFree(d_gate_up_buf);
        cudaStreamDestroy(layer_state.stream);
        layer_state.stream = nullptr;
        return false;
    }
    cudaMemsetAsync(d_down_buf, 0, down_buf_size, layer_state.stream);

    // ------------------------------------------------------------------
    // 2b. Allocate stable I/O buffers whose addresses never change.
    //     These are NOT freed after capture; they belong to the layer.
    // ------------------------------------------------------------------
    layer_state.stable_input_bytes = (size_t)l1_info.gate_up_ncols * sizeof(float);
    layer_state.stable_output_bytes = (size_t)down_output * sizeof(float);

    err = cudaMalloc(&layer_state.d_stable_input, layer_state.stable_input_bytes);
    if (err != cudaSuccess) {
        layer_state.status = "cudaMalloc(stable_input) failed";
        cudaFree(d_gate_up_buf); cudaFree(d_down_buf);
        cudaStreamDestroy(layer_state.stream);
        layer_state.stream = nullptr;
        return false;
    }
    cudaMemsetAsync(layer_state.d_stable_input, 0, layer_state.stable_input_bytes, layer_state.stream);

    err = cudaMalloc(&layer_state.d_stable_output, layer_state.stable_output_bytes);
    if (err != cudaSuccess) {
        layer_state.status = "cudaMalloc(stable_output) failed";
        cudaFree(layer_state.d_stable_input);
        cudaFree(d_gate_up_buf); cudaFree(d_down_buf);
        cudaStreamDestroy(layer_state.stream);
        layer_state.stream = nullptr;
        return false;
    }
    cudaMemsetAsync(layer_state.d_stable_output, 0, layer_state.stable_output_bytes, layer_state.stream);

    // Allocate stable residual buffer: holds the hidden state BEFORE the FFN
    // (same size as output = hidden_dim floats).
    layer_state.stable_residual_bytes = layer_state.stable_output_bytes;
    err = cudaMalloc(&layer_state.d_stable_residual, layer_state.stable_residual_bytes);
    if (err != cudaSuccess) {
        layer_state.status = "cudaMalloc(stable_residual) failed";
        cudaFree(layer_state.d_stable_input);
        cudaFree(layer_state.d_stable_output);
        cudaFree(d_gate_up_buf); cudaFree(d_down_buf);
        cudaStreamDestroy(layer_state.stream);
        layer_state.stream = nullptr;
        return false;
    }
    cudaMemsetAsync(layer_state.d_stable_residual, 0, layer_state.stable_residual_bytes, layer_state.stream);

    // ------------------------------------------------------------------
    // 3. Begin capture
    // ------------------------------------------------------------------
    err = cudaStreamBeginCapture(layer_state.stream, cudaStreamCaptureModeRelaxed);
    if (err != cudaSuccess) {
        layer_state.status = std::string("cudaStreamBeginCapture failed: ")
            + cudaGetErrorString(err);
        cudaFree(d_gate_up_buf);
        cudaFree(d_down_buf);
        cudaStreamDestroy(layer_state.stream);
        layer_state.stream = nullptr;
        return false;
    }

    // ------------------------------------------------------------------
    // 4. Launch expert GEMV kernels — these get recorded into the graph.
    //    The d_active_slots pointer is captured; its CONTENTS are read
    //    at replay time (per-token slot indirection).
    //
    //    For now, we capture with a null d_active_slots check — the
    //    d_active_slots buffer is valid at launch time because it was
    //    allocated separately (see llama_moe_cuda_graph_capture).
    // ------------------------------------------------------------------

    // Note: For capture, we need the d_active_slots buffer to exist.
    // The outer capture function allocates it before calling us.
    // We capture the kernel launches with the d_active_slots pointer
    // baked in. At replay time, the host writes the actual slot IDs
    // to d_active_slots before cudaGraphLaunch.

    // Capture is initially done with dummy slot_ids that will be
    // overridden before each replay. We use a placeholder value
    // (slot_id=0) to ensure kernels execute with valid data during
    // capture, producing a valid graph.

    // The FFN normed hidden state must be copied to d_stable_input before
    // cudaGraphLaunch. The stable output buffer is written by the captured
    // graph and must be copied back to the ggml residual after launch.
    // (TODO: implement H2D/D2H copies in llama_moe_cuda_graph_launch)

    // --- Expert loop: launch kernels for each active expert ---
    // Uses d_stable_input (stable address) and d_stable_output (stable address).
    for (int e = 0; e < n_expert_used; ++e) {
        float * expert_gate_up = d_gate_up_buf + (int64_t)e * gate_up_total;

        // Step A: gate_up GEMV with slot indirection.
        moe_gemv_indirect_quantized(
            l1_info.gate_up_data,
            layer_state.d_stable_input,  // stable input buffer
            expert_gate_up,
            layer_slot_ids,
            e,
            gate_up_total,
            l1_info.gate_up_ncols,
            l1_info.gate_up_slot_stride,
            layer_state.stream);

        // Step B: Fused SwiGLU activation.
        moe_fused_swiglu(expert_gate_up, gate_up_inter, layer_state.stream);

        // Step C: down GEMV with slot indirection.
        moe_gemv_indirect_quantized(
            l1_info.down_data,
            expert_gate_up,
            d_down_buf + (int64_t)e * down_output,
            layer_slot_ids,
            e,
            down_output,
            gate_up_inter,
            l1_info.down_slot_stride,
            layer_state.stream);
    }

    // Step D: Accumulate all expert outputs into stable output buffer.
    {
        const int block_size = 256;
        const int grid_size = (int)((down_output + block_size - 1) / block_size);
        accumulate_expert_outputs_kernel<<<grid_size, block_size, 0, layer_state.stream>>>(
            d_down_buf, layer_state.d_stable_output,
            down_output, n_expert_used);
    }

    // Step E: Residual add: d_stable_output = d_stable_residual + d_stable_output.
    // This makes the captured graph output the final hidden state after the FFN,
    // so the callback can directly copy it into the ggml tensor.
    moe_add_elementwise(
        layer_state.d_stable_residual,  // src: original hidden before FFN
        layer_state.d_stable_output,    // addend: accumulated expert output
        layer_state.d_stable_output,    // dst: final hidden after FFN
        down_output,                    // n: hidden dim
        layer_state.stream);

    // ------------------------------------------------------------------
    // 5. End capture
    // ------------------------------------------------------------------
    err = cudaStreamEndCapture(layer_state.stream, &layer_state.graph);
    if (err != cudaSuccess) {
        layer_state.status = std::string("cudaStreamEndCapture failed: ")
            + cudaGetErrorString(err);
        if (layer_state.graph) cudaGraphDestroy(layer_state.graph);
        layer_state.graph = nullptr;
        cudaFree(d_gate_up_buf);
        cudaFree(d_down_buf);
        cudaStreamDestroy(layer_state.stream);
        layer_state.stream = nullptr;
        return false;
    }

    // Free per-expert staging buffers (the graph records operations, not allocations).
    cudaFree(d_gate_up_buf);
    cudaFree(d_down_buf);
    // NOTE: d_stable_input and d_stable_output are NOT freed —
    // they are owned by layer_state and live as long as the graph.

    // ------------------------------------------------------------------
    // 6. Instantiate the executable graph
    // ------------------------------------------------------------------
    cudaGraphExec_t exec = nullptr;
    err = cudaGraphInstantiate(&exec, layer_state.graph, nullptr, nullptr, 0);
    if (err != cudaSuccess) {
        layer_state.status = std::string("cudaGraphInstantiate failed: ")
            + cudaGetErrorString(err);
        cudaGraphDestroy(layer_state.graph);
        layer_state.graph = nullptr;
        cudaStreamDestroy(layer_state.stream);
        layer_state.stream = nullptr;
        return false;
    }

    layer_state.instance = exec;
    layer_state.captured = true;

    // Free the mutable graph graph — the executable instance is independent.
    cudaGraphDestroy(layer_state.graph);
    layer_state.graph = nullptr;

    return true;
}

// Accumulation kernel used by the captured graph.
__global__ void accumulate_expert_outputs_kernel(
    const float * __restrict__ expert_buf,  // [n_expert_used * nrows]
    float * __restrict__ output,             // [nrows]
    int64_t nrows,
    int n_expert_used)
{
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
         i < nrows;
         i += (int64_t)gridDim.x * blockDim.x) {
        float sum = 0.0f;
        for (int e = 0; e < n_expert_used; ++e) {
            sum += expert_buf[(int64_t)e * nrows + i];
        }
        output[i] = sum;
    }
}

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

bool llama_moe_cuda_graph_capture(
    llama_moe_cuda_graph_context       & ctx,
    const std::vector<moe_cuda_layer_l1_info> & l1_info)
{
    if (l1_info.empty()) {
        return false;
    }

    // Check CUDA driver version.
    int driver_version = 0;
    cudaError_t err = cudaDriverGetVersion(&driver_version);
    if (err != cudaSuccess || driver_version < 11010) {
        LLAMA_LOG_WARN("%s: Flash-MoE CUDA graphs require CUDA driver >= 11.1; "
            "driver reports %d. Graphs disabled.\n",
            __func__, driver_version);
        return false;
    }

    // Allocate d_active_slots device buffer.
    // Size = n_layers * n_expert_used * sizeof(int32_t)
    size_t buf_bytes = ctx.n_layers * ctx.n_expert_used * sizeof(int32_t);
    int32_t * d_ptr = nullptr;
    err = cudaMalloc(&d_ptr, buf_bytes);
    if (err != cudaSuccess) {
        LLAMA_LOG_WARN("%s: cudaMalloc(d_active_slots, %zu bytes) failed. "
            "Graphs disabled.\n", __func__, buf_bytes);
        return false;
    }
    // Initialize to -1 (invalid slot) — ensures captured kernels that
    // read invalid slots produce zeros, keeping the graph valid.
    cudaMemset(d_ptr, -1, buf_bytes);
    ctx.d_active_slots = d_ptr;

    // Capture one graph per layer.
    int captured_count = 0;
    int skipped_count  = 0;

    for (size_t il = 0; il < ctx.n_layers && il < l1_info.size(); ++il) {
        auto & layer_state = ctx.layers[il];
        const auto & info = l1_info[il];

        if (!info.valid) {
            layer_state.status = "L1 info not valid for this layer";
            ++skipped_count;
            continue;
        }

        // Set device for this layer (Task 5: multi-GPU).
        cudaSetDevice(info.device_id);

        bool ok = capture_layer_graph(
            layer_state, info,
            ctx.n_expert_used, ctx.l1_slot_count);

        if (ok && layer_state.is_active()) {
            ++captured_count;
        } else {
            ++skipped_count;
            if (!layer_state.status.empty()) {
                LLAMA_LOG_WARN("%s: layer %zu on device %d: %s\n",
                    __func__, il, info.device_id, layer_state.status.c_str());
            }
        }
    }

    ctx.any_captured = (captured_count > 0);

    if (ctx.any_captured) {
        LLAMA_LOG_INFO("%s: Flash-MoE CUDA graphs captured for %d/%zu layers "
            "(skipped %d) on devices. d_active_slots buffer: %zu bytes.\n",
            __func__, captured_count, ctx.n_layers, skipped_count, buf_bytes);
    } else {
        LLAMA_LOG_WARN("%s: Flash-MoE CUDA graph capture produced 0 usable "
            "graphs. Falling back to per-kernel dispatch.\n", __func__);

        if (ctx.d_active_slots) {
            cudaFree(ctx.d_active_slots);
            ctx.d_active_slots = nullptr;
        }
    }

    return ctx.any_captured;
}

bool llama_moe_cuda_graph_launch(
    llama_moe_cuda_graph_context & ctx,
    int                            layer,
    const int32_t                * slot_ids)
{
    if (layer < 0 || (size_t)layer >= ctx.n_layers) {
        return false;
    }

    auto & ls = ctx.layers[layer];
    if (!ls.is_active()) {
        return false;
    }

    // Copy slot IDs to device buffer for this layer.
    if (slot_ids != nullptr && ctx.d_active_slots != nullptr) {
        size_t off   = ctx.active_slots_offset(layer);
        size_t bytes = (size_t)ctx.n_expert_used * sizeof(int32_t);
        cudaError_t err = cudaMemcpyAsync(
            ctx.d_active_slots + off,
            slot_ids,
            bytes,
            cudaMemcpyHostToDevice,
            ls.stream);
        if (err != cudaSuccess) {
            LLAMA_LOG_WARN("%s: layer %d cudaMemcpyAsync failed: %s\n",
                __func__, layer, cudaGetErrorString(err));
            return false;
        }
    }

    // Replay the captured graph.
    cudaError_t err = cudaGraphLaunch(ls.instance, ls.stream);
    if (err != cudaSuccess) {
        LLAMA_LOG_WARN("%s: layer %d cudaGraphLaunch failed: %s\n",
            __func__, layer, cudaGetErrorString(err));
        return false;
    }

    return true;
}

bool llama_moe_cuda_graph_launch_on_stream(
    llama_moe_cuda_graph_context & ctx,
    int                            layer,
    const int32_t                * slot_ids,
    cudaStream_t                   stream)
{
    if (layer < 0 || (size_t)layer >= ctx.n_layers) {
        return false;
    }

    auto & ls = ctx.layers[layer];
    if (!ls.is_active()) {
        return false;
    }

    // Copy slot IDs to device buffer for this layer.
    if (slot_ids != nullptr && ctx.d_active_slots != nullptr) {
        size_t off   = ctx.active_slots_offset(layer);
        size_t bytes = (size_t)ctx.n_expert_used * sizeof(int32_t);
        cudaError_t err = cudaMemcpyAsync(
            ctx.d_active_slots + off,
            slot_ids,
            bytes,
            cudaMemcpyHostToDevice,
            stream);
        if (err != cudaSuccess) {
            return false;
        }
    }

    // Replay the captured graph on the given stream.
    cudaError_t err = cudaGraphLaunch(ls.instance, stream);
    if (err != cudaSuccess) {
        return false;
    }

    return true;
}

bool llama_moe_cuda_graph_replay_and_copy(
    llama_moe_cuda_graph_context & ctx,
    int                            layer,
    ggml_tensor                  * input_tensor,
    ggml_tensor                  * dst_tensor,
    const int32_t                * slot_ids,
    cudaStream_t                   stream)
{
    if (layer < 0 || (size_t)layer >= ctx.n_layers) {
        return false;
    }
    auto & ls = ctx.layers[layer];
    if (!ls.is_active() || dst_tensor == nullptr) {
        return false;
    }

    // All operations are queued on the same stream in order,
    // ensuring correct data dependencies.

    // 1. Copy input tensor (FFN normed hidden state) to d_stable_input.
    if (input_tensor != nullptr && ls.d_stable_input != nullptr) {
        size_t in_bytes = (size_t)ggml_nbytes(input_tensor);
        if (in_bytes > ls.stable_input_bytes) {
            in_bytes = ls.stable_input_bytes;
        }
        cudaMemcpyAsync(ls.d_stable_input, input_tensor->data, in_bytes,
                        cudaMemcpyDeviceToDevice, stream);
    }

    // 2. Copy slot IDs to device buffer.
    if (slot_ids != nullptr && ctx.d_active_slots != nullptr) {
        size_t off   = ctx.active_slots_offset(layer);
        size_t sb    = (size_t)ctx.n_expert_used * sizeof(int32_t);
        cudaMemcpyAsync(ctx.d_active_slots + off, slot_ids, sb,
                        cudaMemcpyHostToDevice, stream);
    }

    // 3. Replay the captured graph (reads d_stable_input + d_active_slots,
    //    writes d_stable_output).
    cudaGraphLaunch(ls.instance, stream);

    // 4. Copy captured output to dst tensor data.
    size_t out_bytes = (size_t)ggml_nbytes(dst_tensor);
    if (out_bytes > ls.stable_output_bytes) {
        out_bytes = ls.stable_output_bytes;
    }
    cudaMemcpyAsync(dst_tensor->data, ls.d_stable_output, out_bytes,
                    cudaMemcpyDeviceToDevice, stream);

    return true;
}

void llama_moe_cuda_graph_destroy(
    llama_moe_cuda_graph_context & ctx)
{
    for (auto & ls : ctx.layers) {
        if (ls.instance != nullptr) {
            cudaGraphExecDestroy(ls.instance);
            ls.instance = nullptr;
        }
        if (ls.graph != nullptr) {
            cudaGraphDestroy(ls.graph);
            ls.graph = nullptr;
        }
        if (ls.stream != nullptr) {
            cudaStreamSynchronize(ls.stream);
            cudaStreamDestroy(ls.stream);
            ls.stream = nullptr;
        }
        if (ls.d_stable_input != nullptr) {
            cudaFree(ls.d_stable_input);
            ls.d_stable_input = nullptr;
        }
        if (ls.d_stable_output != nullptr) {
            cudaFree(ls.d_stable_output);
            ls.d_stable_output = nullptr;
        }
        if (ls.d_stable_residual != nullptr) {
            cudaFree(ls.d_stable_residual);
            ls.d_stable_residual = nullptr;
        }
        ls.captured = false;
    }

    if (ctx.d_active_slots != nullptr) {
        cudaFree(ctx.d_active_slots);
        ctx.d_active_slots = nullptr;
    }

    ctx.any_captured = false;
}

#else  // !GGML_USE_CUDA — stub implementations for non-CUDA builds

#include "llama-model.h"
#include "ggml-backend.h"

bool llama_moe_cuda_graph_capture(
    llama_moe_cuda_graph_context &,
    const std::vector<moe_cuda_layer_l1_info> &)
{
    return false;
}

bool llama_moe_cuda_graph_launch(
    llama_moe_cuda_graph_context &,
    int,
    const int32_t *)
{
    return false;
}

void llama_moe_cuda_graph_destroy(
    llama_moe_cuda_graph_context &)
{
}

#endif // GGML_USE_CUDA
