#pragma once

#include "ggml.h"

#ifdef GGML_USE_CUDA

#include <cuda_runtime.h>

#include <string>
#include <vector>

struct llama_model;

// Per-layer L1 GPU tensor pointers. Populated from the slot runtime's
// per-layer state during construction and passed to graph capture.
struct moe_cuda_layer_l1_info {
    void * gate_up_data = nullptr; // device pointer to L1 gate_up tensor
    void * gate_data    = nullptr; // device pointer to L1 gate tensor (optional)
    void * up_data      = nullptr; // device pointer to L1 up tensor (optional)
    void * down_data    = nullptr; // device pointer to L1 down tensor

    int64_t gate_up_nrows = 0; // rows in gate_up projection (expert intermediate dim)
    int64_t gate_up_ncols = 0; // cols (hidden dim)
    int64_t down_nrows    = 0; // rows in down projection (hidden dim)
    int64_t down_ncols    = 0; // cols (expert intermediate dim)

    size_t gate_up_slot_stride = 0; // stride bytes between L1 slot rows for gate_up
    size_t gate_slot_stride    = 0; // stride bytes for gate tensor
    size_t up_slot_stride      = 0; // stride bytes for up tensor
    size_t down_slot_stride    = 0; // stride bytes for down tensor

    ggml_type weight_type = GGML_TYPE_F16; // quantization type of L1 tensors
    int32_t   l1_slot_count = 0; // L1 slot count for this layer

    int device_id = 0; // CUDA device for this layer
    bool valid   = false; // true if all required pointers are non-null
};

// Per-layer CUDA graph state — one instance per decoder layer that has
// L1 GPU slot-bank tensors allocated and is eligible for graph capture.
struct llama_moe_cuda_graph_layer {
    cudaGraph_t     graph      = nullptr; // captured mutable graph (may be freed after instantiation)
    cudaGraphExec_t instance   = nullptr; // executable instance for replay
    cudaStream_t    stream     = nullptr; // dedicated stream for graph replay
    bool            captured   = false;   // true if capture + instantiation succeeded

    // Per-layer L1 tensor reference information (populated at capture time)
    int64_t hidden_dim   = 0;
    int64_t inter_dim    = 0;
    int32_t l1_slot_count = 0;
    int32_t n_expert_used = 0;

    // Stable I/O buffers whose device pointers never change.
    // The captured graph reads/writes these addresses; the host
    // copies data into/out of them before/after cudaGraphLaunch.
    float * d_stable_input  = nullptr; // FFN normed hidden state (ncols elements)
    float * d_stable_output = nullptr; // final output: residual_in + expert_out (hidden_dim)
    float * d_stable_residual = nullptr; // hidden state BEFORE FFN norm (residual_in)
    size_t  stable_input_bytes  = 0;
    size_t  stable_output_bytes = 0;
    size_t  stable_residual_bytes = 0;

    // Reason capture was not attempted or failed, for diagnostics.
    std::string     status;

    bool is_active() const { return captured && instance != nullptr; }
};

// Top-level context owned by llama_context when --moe-cuda-graphs is
// enabled and the runtime is running with a two-level slot-bank.
struct llama_moe_cuda_graph_context {
    std::vector<llama_moe_cuda_graph_layer> layers;
    size_t n_layers      = 0;
    bool   any_captured  = false;
    int32_t l1_slot_count = 0;
    int32_t n_expert_used = 0;

    // Device-side active-slot buffer.
    // The host writes resolved slot IDs here after Phase 1.
    // Graph kernels read from this buffer during Phase 2 replay.
    // Size: n_layers × n_expert_used entries of int32_t.
    int32_t * d_active_slots = nullptr;

    // Per-layer flags used during eval callback to skip downstream
    // expert-path tensors after the captured graph has been replayed.
    std::vector<bool> layer_skip_experts;

    // Data pointers of FFN norm output tensors per layer.
    // Populated during the eval callback's ask=false phase.
    std::vector<const void *> layer_norm_ptrs;

    // Data pointers of residual input tensors (ffn_inp = hidden state before
    // FFN norm) per layer. Populated from ffn_norm tensor's src[0].
    std::vector<const void *> layer_residual_ptrs;

    size_t active_slots_offset(int layer) const {
        return (size_t)layer * (size_t)n_expert_used;
    }

    bool is_active() const { return any_captured; }
};

// Attempt to capture one CUDA graph per decoder layer that has valid L1
// GPU slot-bank tensors. Must be called AFTER allocate_l1_tensors_on_gpu()
// has completed and BEFORE the first decode token is processed.
//
// l1_info[i] provides the L1 tensor pointers and metadata for layer i.
// Layers with l1_info[i].valid == false are skipped.
//
// Returns true if at least one layer was captured successfully.
// Per-layer failures are recorded in layer.status and do not block
// other layers — the per-kernel fallback is used for failed layers.
bool llama_moe_cuda_graph_capture(
    llama_moe_cuda_graph_context       & ctx,
    const std::vector<moe_cuda_layer_l1_info> & l1_info);

// Replay a previously captured CUDA graph for a single layer.
// slot_ids points to n_expert_used int32_t values in host memory
// that are copied to d_active_slots before replay.
// Pass nullptr for slot_ids to skip the copy (e.g., if already set).
bool llama_moe_cuda_graph_launch(
    llama_moe_cuda_graph_context & ctx,
    int                            layer,
    const int32_t                * slot_ids);

// Variant that launches on an arbitrary stream (used by the eval callback).
bool llama_moe_cuda_graph_launch_on_stream(
    llama_moe_cuda_graph_context & ctx,
    int                            layer,
    const int32_t                * slot_ids,
    cudaStream_t                   stream);

// Replay the captured graph for a layer and copy its stable output into
// a ggml tensor's data buffer. Called from the eval callback during
// ask=true to replace ggml expert computation.
// input_tensor provides the FFN normed hidden state (copied to d_stable_input).
// dst_tensor receives the accumulated expert output (from d_stable_output).
// All operations are queued on the given stream (must be the scheduler's stream).
// Returns true if the graph was replayed and output was copied.
bool llama_moe_cuda_graph_replay_and_copy(
    llama_moe_cuda_graph_context & ctx,
    int                            layer,
    struct ggml_tensor           * input_tensor,
    struct ggml_tensor           * dst_tensor,
    const int32_t                * slot_ids,
    cudaStream_t                   stream);

// Free all CUDA graph resources and the d_active_slots buffer.
void llama_moe_cuda_graph_destroy(
    llama_moe_cuda_graph_context & ctx);

#else // !GGML_USE_CUDA — stub types for non-CUDA builds

struct moe_cuda_layer_l1_info {
    bool valid = false;
};

struct llama_moe_cuda_graph_layer {
    bool captured = false;
    bool is_active() const { return false; }
};

struct llama_moe_cuda_graph_context {
    bool any_captured = false;
    bool is_active() const { return false; }
};

#endif // GGML_USE_CUDA
