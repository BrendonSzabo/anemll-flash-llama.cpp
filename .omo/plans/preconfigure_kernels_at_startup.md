# Pre-Configured CUDA Graph Execution for Flash-MoE Slot-Bank Decode

## Implementation Plan

---

## 0. Architecture Summary

### 0.1 Key Codebase Findings

| Component | Location | Role |
|-----------|----------|------|
| `llama_flash_moe_slot_runtime` | `src/llama-context.cpp:879` | Full decode slot-bank runtime (construction, promotion, trace) |
| `llm_flash_moe_slot_runtime_i` | `src/llama-graph.h:30` | Base interface: `select_routed_weight_tensor()`, `build_slot_ids_tensor()`, `bind_slot_ids_input()` |
| `layer_state` struct | `src/llama-context.cpp:2134` | Per-layer state: `l1_gate_up_tensor`, `l1_gate_tensor`, `l1_up_tensor`, `l1_down_tensor`, `n_slots`, `two_level_enabled` |
| `allocate_l1_tensors_on_gpu()` | `src/llama-context.cpp:1108` | Allocates `[n_expert_dim, l1_slot_count]` tensors per layer on GPU |
| `select_routed_weight_tensor()` | `src/llama-context.cpp:1393` | Swaps model-layer tensor pointer → L1 GPU tensor during graph eval |
| `l1_upload_expert_bytes()` | `src/llama-context.cpp:7246` | Copies expert bytes L2→L1 (host→GPU), supports IQ4_NL→Q8_0 GPU dequant |
| `llama_context::decode()` | `src/llama-context.cpp:12694` | Token decode entry point → `process_ubatch()` → scheduler → ggml CUDA backend |
| `ggml_backend_cuda_graph_compute` | `ggml/src/ggml-cuda/ggml-cuda.cu:4123` | Existing CUDA graph orchestration (warmup, capture, instantiate, launch, fallback) |
| `ggml_backend_cuda_context` | `ggml/src/ggml-cuda/common.cuh:1340` | CUDA state: streams (`cudaStreamNonBlocking`), pools, `cublasHandle_t` |
| `ggml_cuda_graph` struct | `ggml/src/ggml-cuda/common.cuh:1158` | `cudaGraph_t graph`, `cudaGraphExec_t instance`, warmup state, property snapshot |
| CLI: `common_arg` bool pattern | `common/arg.cpp:2495` | `--moe-prefetch-temporal` / `--no-moe-prefetch-temporal` with `.set_env()` |
| `llama_context_params` | `include/llama.h:405` | Context-level params (execution behavior), booleans at end for ABI |
| `common_context_params_to_llama()` | `common/common.cpp:1483` | Propagates `common_params` → `llama_context_params` |

### 0.2 Critical Design Insights

1. **Expert GEMVs use `GGML_OP_MUL_MAT_ID`**. The ggml graph builder emits `mul_mat_id` nodes where the ID tensor contains expert indices resolved to L1 slot positions. The `select_routed_weight_tensor()` callback swaps the original model tensor for the L1 tensor at graph execution time.

2. **The entire model is one ggml compute graph** — not per-layer. `build_graph()` emits all layers' attention, FFN, and expert ops into one `ggml_cgraph`. The scheduler dispatches nodes to backends.

3. **The existing ggml CUDA graph system** captures the entire compute graph (all layers) using `cudaStreamBeginCapture` / `cudaStreamEndCapture` with warmup protocol. It keys graphs by `cgraph->nodes[0]` pointer and tracks property changes for re-capture.

4. **L1 tensor device pointers are stable** after `allocate_l1_tensors_on_gpu()`. The spec's requirement of pointer stability is satisfied: L1 tensors are allocated on GPU via `ggml_backend_alloc_ctx_tensors()` and never freed until teardown.

5. **KV cache is pre-allocated** (this fork uses pre-allocated KV cache), so attention tensor pointers are stable for the lifetime of the context.

### 0.3 Design Decision: Approach Selection

After analyzing the codebase, two viable approaches exist:

| Approach | Description | Pros | Cons |
|----------|-------------|------|------|
| **A. Per-layer standalone capture** | Build per-layer ggml sub-graphs at init, capture each as CUDA graph, replay per layer during decode. Bypasses the scheduler. | Minimal ggml graph builder changes, simple replay. | Requires recreating the layer compute in isolation; needs access to internal ggml-cuda kernel functions. |
| **B. Extended ggml graph capture** | Modify the ggml graph builder to emit full-slot mul_mat_id nodes when capture mode is active; capture entire model graph once via existing ggml CUDA graph infrastructure. | Reuses all existing graph machinery. No new streaming or capture infrastructure. | Requires modifying architecture-specific graph builders (`llama-graph.cpp`). Full-model graph is large; warmup protocol adds complexity. |

**Selected: Approach A — Per-layer standalone capture.**

Rationale:
- The spec explicitly calls for per-layer graphs (28 `cudaGraphLaunch` per token, not 1)
- Per-layer capture is simpler to debug, reason about, and fall back from
- The existing ggml CUDA graph system is designed for full-graph capture; retrofitting it for per-layer partial capture with all-slot nodes would be invasive
- Per-layer capture allows us to isolate the expert GEMV path: dense ops (attention, norms) can remain in the scheduler, while expert ops run from the captured graph
- The L1 tensor pointer stability makes per-layer capture natural — the tensors ARE per-layer

---

## 1. File Inventory

### 1.1 New Files

| File | Purpose |
|------|---------|
| `src/llama-moe-cuda-graph.h` | CUDA graph capture/launch/destroy API for Flash-MoE layers |
| `src/llama-moe-cuda-graph.cpp` | Implementation: capture loop per layer, instantiation, replay dispatch, teardown |
| `ggml/src/ggml-cuda/ggml-cuda-moe-graph.cuh` | MoE-specific CUDA kernel wrappers for graph-capturable GEMV launches |

### 1.2 Modified Files

| File | Change | Detail |
|------|--------|--------|
| `include/llama.h` | Add `bool moe_cuda_graphs` to `llama_context_params` | At end of struct, default `false` in `llama_context_default_params()` |
| `common/common.h` | Add `bool moe_cuda_graphs = false` to `common_params` | In the bools section near other MoE flags |
| `common/arg.cpp` | Add `--moe-cuda-graphs` / `--no-moe-cuda-graphs` CLI flag | Use canonical 4-arg `common_arg` bool pattern with `.set_env()` |
| `common/common.cpp` | Propagate `params.moe_cuda_graphs` → `cparams.moe_cuda_graphs` | In `common_context_params_to_llama()` at ~line 1520 |
| `src/llama-context.h` | Add `std::unique_ptr<llama_moe_cuda_graph_context>` member | Owned by `llama_context`, initialized after slot runtime construction |
| `src/llama-context.cpp` | Integrate graph capture at construction, graph replay in decode, graph teardown in destructor | Conditioned on `cparams.moe_cuda_graphs` AND two-level slot bank enabled |
| `ggml/src/ggml-cuda/CMakeLists.txt` | Add `ggml-cuda-moe-graph.cuh` to source list | Only when `GGML_CUDA` is enabled |

### 1.3 Files NOT Modified

| File | Reason |
|------|--------|
| `src/llama-graph.h` / `llama-graph.cpp` | Graph builder unchanged — expert routing still resolved to slot IDs via existing `build_slot_ids_tensor()` path |
| `ggml/src/ggml-cuda/ggml-cuda.cu` | Existing CUDA graph infrastructure untouched; new code uses separate capture path |
| `src/llama-model.h` / `llama-model.cpp` | No model-level changes; CUDA graphs are a runtime behavior, not model metadata |
| `src/llama-model-loader.cpp` | No loading changes |

---

## 2. Implementation Steps

### Step 1: Feature Flag Plumbing

**Files**: `include/llama.h`, `common/common.h`, `common/arg.cpp`, `common/common.cpp`

1.1. Add `bool moe_cuda_graphs` to `llama_context_params` (at end, after `moe_force_prefill_batch`):

```cpp
// include/llama.h, after line 463, inside llama_context_params:
bool moe_cuda_graphs; // pre-capture CUDA graphs for Flash-MoE slot-bank expert launches
```

1.2. Set default to `false` in `llama_context_default_params()`:

```cpp
// src/llama.cpp (or wherever defaults are defined):
cparams.moe_cuda_graphs = false;
```

1.3. Add `bool moe_cuda_graphs = false` to `common_params` in `common/common.h` (~line 681):

```cpp
bool moe_cuda_graphs = false;
```

1.4. Add CLI flag in `common/arg.cpp` (near `--moe-prefetch-temporal`, ~line 2502):

```cpp
add_opt(common_arg(
    {"--moe-cuda-graphs"},
    {"--no-moe-cuda-graphs"},
    string_format("pre-capture CUDA graphs for Flash-MoE slot-bank decode expert launches (default: %s)", params.moe_cuda_graphs ? "enabled" : "disabled"),
    [](common_params & params, bool value) {
        params.moe_cuda_graphs = value;
    }
).set_env("LLAMA_ARG_MOE_CUDA_GRAPHS"));
```

1.5. Propagate in `common_context_params_to_llama()` in `common/common.cpp` (~line 1520):

```cpp
cparams.moe_cuda_graphs = params.moe_cuda_graphs;
```

**Verification**: Build and run `llama-cli --help | grep moe-cuda-graphs`. Confirm `--no-moe-cuda-graphs` toggles correctly.

---

### Step 2: CUDA Graph Capture Infrastructure

**Files**: `src/llama-moe-cuda-graph.h`, `src/llama-moe-cuda-graph.cpp` (new)

#### 2.1 Data Structures

```cpp
// src/llama-moe-cuda-graph.h
#pragma once

#include "ggml.h"
#include <cuda_runtime.h>
#include <vector>
#include <string>

struct llama_moe_cuda_graph_layer {
    cudaGraph_t     graph    = nullptr;  // mutable graph from capture
    cudaGraphExec_t instance = nullptr;  // executable instantiated from graph
    bool            captured = false;    // true if capture + instantiation succeeded
    std::string     error_msg;           // human-readable failure reason if !captured
};

struct llama_moe_cuda_graph_context {
    std::vector<llama_moe_cuda_graph_layer> layers;  // one per model layer
    size_t                                   n_layers = 0;
    bool                                     any_captured = false;
    int32_t                                  l1_slot_count = 0;
    int32_t                                  n_expert_used = 0;

    // Device-side active-slot buffer. Router writes top-K slot IDs here.
    // Size: n_layers × n_expert_used int32_t entries
    ggml_backend_buffer_t d_active_slots_buf = nullptr;
    int32_t * d_active_slots = nullptr;       // device pointer

    bool is_active() const { return any_captured; }
};
```

#### 2.2 Capture Function

```cpp
// Called once during runtime init, AFTER allocate_l1_tensors_on_gpu() completes.
// Returns true if at least one layer was captured successfully.
bool llama_moe_cuda_graph_capture(
    llama_moe_cuda_graph_context & ctx,
    const llama_flash_moe_slot_runtime & runtime,
    const llama_model & model);
```

**Internal capture logic per layer**:

1. **Gate checks** (any failure → `captured=false`, log warning, continue):
   - Layer must have `two_level_enabled` and non-null L1 tensors
   - CUDA device must be assigned to this layer (`model.dev_layer(il)`)
   - `cudaStreamBeginCapture()` must succeed
   - `cudaStreamEndCapture()` must succeed
   - `cudaGraphInstantiate()` must succeed

2. **Stream**: Use a **dedicated** `cudaStream_t` per layer, created with `cudaStreamCreateWithFlags(cudaStreamNonBlocking)`. This stream is used ONLY for graph replay. Destroyed in teardown. This avoids contention with the scheduler's compute stream.

3. **Capture content** — the graph records these CUDA kernel launches:

   ```
   // -- Attention Block --
   ggml_cuda_op_rms_norm(input, weight_norm, output_norm1)
   ggml_cuda_op_mul_mat(qkv_weight, output_norm1, qkv_output)
   ggml_cuda_op_rope(q_output, k_output, positions, ...)
   flash_attn_kernel(q, k_cache, v_cache, attn_output, mask, ...)
   ggml_cuda_op_mul_mat(wo_weight, attn_output, attn_residual)

   // residual_add(input, attn_residual) → hidden_states

   // -- FFN Block --
   ggml_cuda_op_rms_norm(hidden_states, weight_norm_ffn, normed_ffn)

   // -- Router --
   ggml_cuda_op_mul_mat(router_weight, normed_ffn, router_logits)
   softmax_topk_kernel(router_logits, d_active_slots + layer_offset, n_expert_used, temperature)

   // -- Expert GEMVs (n_expert_used × 3 nodes, indirection via d_active_slots) --
   for (int e = 0; e < n_expert_used; e++) {
       moe_gemv_indirect_kernel(l1_gate_up_tensor, normed_ffn, gate_up_output[e],
                                d_active_slots + layer_offset, e)
       activation_kernel(gate_up_output[e])  // SiLU or GELU
       moe_gemv_indirect_kernel(l1_down_tensor, gate_up_output[e], down_output[e],
                                d_active_slots + layer_offset, e)
   }

   // -- Accumulation --
   accumulate_weighted_sum(down_output[0..K-1], router_weights, expert_sum)

   // -- Residual --
   residual_add(hidden_states, expert_sum) → layer_output
   ```

4. **GEMV kernel**: The spec's indirection means the GEMV kernel reads `d_active_slots[layer_offset + expert_index]` to get the L1 slot row to multiply against. This requires a new or modified GEMV kernel entry point that accepts a device-side slot ID buffer. Implementation options:
   - **Option A**: Write a thin wrapper kernel that reads `d_active_slots[index]`, computes the L1 row offset, then calls the existing `ggml_cuda_mul_mat_vec_q` kernel with that row.
   - **Option B**: Modify the existing `ggml_cuda_op_mul_mat` to accept an indirect row index from device memory (more invasive).
   - **Selected**: Option A — minimal change to existing kernel code, clear separation of concerns.

#### 2.3 The `moe_gemv_indirect` Kernel Wrapper

```cuda
// ggml/src/ggml-cuda/ggml-cuda-moe-graph.cuh
// Launches a GEMV where the row index comes from device memory.
// This is the "indirection" mechanism: the captured graph always
// launches the GEMV, but which L1 slot row is used depends on
// d_active_slots at graph launch time.

template<typename T>
__global__ void moe_gemv_indirect_kernel(
    const T * __restrict__ weight,   // L1 tensor: [ncols, n_slots]
    const float * __restrict__ vec,  // input vector: [ncols]
    float * __restrict__ dst,         // output: [nrows]
    const int32_t * __restrict__ slot_ids, // device: which L1 slot to use
    int expert_index,                 // which active expert (0..K-1)
    int64_t ncols,                    // hidden dim
    int64_t nrows,                    // expert intermediate dim
    int64_t stride                    // L1 tensor row stride
) {
    int32_t slot = slot_ids[expert_index];
    if (slot < 0) {
        // No slot assigned — output zero
        for (int i = threadIdx.x + blockIdx.x * blockDim.x; i < nrows; i += gridDim.x * blockDim.x) {
            dst[i] = 0.0f;
        }
        return;
    }
    const T * row = weight + slot * stride;
    // Dequantize row, multiply by vec, accumulate into dst
    // ... (reuse existing dequant + dot-product logic)
}
```

This kernel is **captured once** as part of the layer graph. At replay time, it reads the current `d_active_slots` values, which were written by the router (also inside the graph) during the same replay.

#### 2.4 Device Buffer Allocation

Allocate `d_active_slots` once:

```cpp
// Size: n_layers × n_expert_used × sizeof(int32_t)
// e.g., 28 layers × 8 experts × 4 bytes = 896 bytes
size_t buf_size = ctx.n_layers * ctx.n_expert_used * sizeof(int32_t);
ctx.d_active_slots_buf = ggml_backend_alloc_buffer(backend, buf_size);
ctx.d_active_slots = (int32_t *)ggml_backend_buffer_get_base(ctx.d_active_slots_buf);
```

Initialize with -1 (invalid slot) via `cudaMemset`.

#### 2.5 Teardown

```cpp
void llama_moe_cuda_graph_destroy(llama_moe_cuda_graph_context & ctx) {
    for (auto & layer : ctx.layers) {
        if (layer.instance) cudaGraphExecDestroy(layer.instance);
        if (layer.graph)   cudaGraphDestroy(layer.graph);
    }
    if (ctx.d_active_slots_buf) ggml_backend_buffer_free(ctx.d_active_slots_buf);
    ctx = {};
}
```

---

### Step 3: Runtime Integration

**File**: `src/llama-context.cpp`

#### 3.1 Construction — Trigger Capture

In `llama_flash_moe_slot_runtime` constructor, after `allocate_l1_tensors_on_gpu()` (line 1072):

```cpp
// src/llama-context.cpp, after line 1072:
if (two_level_enabled && /* cparams.moe_cuda_graphs && */ backend_is_cuda()) {
    llama_moe_cuda_graph_context moe_graph_ctx;
    moe_graph_ctx.n_layers = layers.size();
    moe_graph_ctx.l1_slot_count = l1_slot_count;
    moe_graph_ctx.n_expert_used = std::max(1, model.moe_n_expert_used());
    
    bool ok = llama_moe_cuda_graph_capture(moe_graph_ctx, *this, model);
    if (ok) {
        LLAMA_LOG_INFO("%s: Flash-MoE CUDA graphs captured for %zu/%zu layers\n",
            __func__,
            std::count_if(moe_graph_ctx.layers.begin(), moe_graph_ctx.layers.end(),
                [](auto &l) { return l.captured; }),
            moe_graph_ctx.layers.size());
    } else {
        LLAMA_LOG_WARN("%s: Flash-MoE CUDA graph capture failed; falling back to per-kernel dispatch\n", __func__);
    }
    // Store moe_graph_ctx in llama_context
}
```

**Note on `cparams.moe_cuda_graphs`**: The `llama_flash_moe_slot_runtime` currently receives `model` and flags as constructor args. The `cparams` is owned by `llama_context`. Two options:
- **Option A**: Pass `moe_cuda_graphs` as a constructor parameter to the runtime
- **Option B**: Store the graph context in `llama_context` (not the runtime), since `llama_context` owns `cparams`

**Selected: Option B**. The CUDA graph context is stored alongside `flash_moe_slot_runtime` in `llama_context`:

```cpp
// src/llama-context.h, in llama_context private section:
std::unique_ptr<llama_flash_moe_slot_runtime> flash_moe_slot_runtime;
std::unique_ptr<llama_moe_cuda_graph_context> moe_cuda_graph_ctx; // NEW
```

#### 3.2 Decode — Replay Graphs

The decode path currently flows through:
```
llama_context::decode() → process_ubatch() → graph_compute() → scheduler → ggml backend
```

When CUDA graphs are active, we intercept at the scheduler level. The approach:

**Intercept `flash_moe_eval_cb`**: The existing `flash_moe_eval_cb` callback (line 258 in `llama-context.h`) is called during graph evaluation. When `moe_cuda_graph_ctx->is_active()`, we do:

1. **Before graph compute**: Call `install_loads()` (existing) to promote experts L2→L1. This populates L1 slot tensors with the currently active expert weights. This is the same existing path — no change.

2. **Replace expert GEMV nodes**: During the scheduler's `ggml_backend_sched_graph_compute_async()`, the expert `mul_mat_id` nodes (for layers with captured graphs) are NOT dispatched individually. Instead:

   **Implementation**: Override `ggml_backend_sched_eval_callback` to detect when a layer's expert node would be dispatched. Instead of dispatching, mark the layer as needing graph replay. After all non-expert nodes complete, replay the captured graphs.

   Alternatively: **Modify `process_ubatch`** to split compute into two phases:
   - Phase 1: Build and execute a ggml graph containing only non-expert ops (attention, norms, router). Router writes to `d_active_slots`.
   - Phase 2: For each layer, `cudaGraphLaunch(moe_graph_ctx->layers[il].instance, stream)` to execute expert GEMVs and accumulation.

   **Selected: Phase-split approach**. This is cleaner because:
   - Dense ops (attention, norms) continue using the existing ggml infrastructure
   - Expert ops are fully captured in the CUDA graph
   - The split is at the logical boundary: router output → expert GEMV input

3. **Streaming**: Expert graph replay uses the same CUDA stream as the scheduler's compute stream (`streams[device][0]`). Graph launches happen after the Phase 1 stream operations complete.

4. **Fallback**: If a layer's graph is not captured (`captured == false`), use the existing per-kernel dispatch path for that layer. This is per-layer granular fallback — partial capture is valid.

#### 3.3 Decode Sequence Detailed

```
For each token decode:
  ┌─ Promote experts L2→L1 (install_loads, existing, unchanged)
  │   Populates L1 slot tensor rows with expert weights
  │
  ├─ Phase 1: Dense + Router ggml graph
  │   ┌─ rms_norm (attention)
  │   ├─ qkv_gemm
  │   ├─ flash_attn (all layers batched by scheduler)
  │   ├─ wo_gemm
  │   ├─ residual_add
  │   ├─ rms_norm (FFN, all layers batched)
  │   ├─ router_gemm + softmax + topk (all layers batched)
  │   │   Router writes slot IDs → d_active_slots for each layer
  │   └─ scheduler synchronizes stream after Phase 1
  │
  ├─ Phase 2: Per-layer CUDA graph replay
  │   For layer 0..n_layers-1:
  │     if moe_graph_ctx->layers[il].captured:
  │       cudaGraphLaunch(moe_graph_ctx->layers[il].instance, stream)
  │     else:
  │       dispatch_layer_expert_kernels(il, ...)  // existing fallback
  │
  └─ Phase 3: Final ggml graph (LM head, logits)
      scheduler executes remaining nodes
```

**Key constraint**: Phase 1 must complete before Phase 2 begins, because Phase 2 reads `d_active_slots` written by Phase 1's router. This is enforced by the existing CUDA stream ordering — Phase 1 and Phase 2 use the same stream, so no explicit synchronization is needed.

---

### Step 4: Gating and Graceful Degradation

#### 4.1 Activation Conditions

| Condition | Check | If Fails |
|-----------|-------|----------|
| CUDA backend present | `#ifdef GGML_USE_CUDA` | Compile out feature |
| CUDA ≥ 11.1 (graph support) | `CUDART_VERSION >= 11010` and device CC ≥ 7.0 | `captured=false`, log info |
| Two-level slot bank enabled | `model.flash_moe_two_level_slot_bank_enabled()` | `captured=false`, log info |
| L1 GPU tensors allocated | `state.l1_gate_up_tensor != nullptr` per layer | Layer disabled, log warning |
| `--moe-cuda-graphs` flag set | `cparams.moe_cuda_graphs` | `captured=false`, log info |
| Capture succeeds per layer | `cudaStreamBeginCapture` + `cudaStreamEndCapture` + `cudaGraphInstantiate` | Layer disabled, log warning |

#### 4.2 Graceful Degradation Table

| Failure | Behavior | Log Level |
|---------|----------|-----------|
| CUDA < 11.1 at compile time | `moe_cuda_graphs` member not compiled, no-op | None (compile omission) |
| CUDA driver < 11.1 at runtime | `cudaStreamBeginCapture` returns error → `captured=false` per layer | WARN |
| Graph capture fails (unsupported op) | Layer disabled, existing per-kernel path used for that layer | WARN |
| Graph instantiate fails (OOM) | Layer disabled, existing per-kernel path used | WARN |
| `d_active_slots` allocation fails | All layers disabled | ERROR |
| Layer has no GPU device | Layer skipped | INFO |
| Metal/Vulkan backend | Feature not compiled, flag ignored | None |

#### 4.3 Re-Capture Triggers

Graph is re-captured (full re-capture, not update) when:
- Context is destroyed and recreated (model reload, architecture change)
- L1 slot count changes (triggers `allocate_l1_tensors_on_gpu()` re-run → new context)

These are already handled by the existing runtime lifecycle.

#### 4.4 Interaction With Warmup

The existing decode warmup flag (`set_warmup`) bypasses the expert path entirely (`moe_shared_only` / `moe_router_only`). No change needed.

---

### Step 5: Metrics and Telemetry

#### 5.1 Performance Counters

Add to `llama_flash_moe_progress_stats` (existing struct):

```cpp
bool  moe_cuda_graphs_active;      // whether CUDA graphs were captured at init
int32_t moe_cuda_graph_layers;     // number of layers with captured graphs
int32_t moe_cuda_graph_failures;   // number of layers where capture failed
```

The existing `flash_moe_progress_get()` returns these alongside current stats.

#### 5.2 Per-Token Counter Batching

Since individual kernel launches are replaced by graph replay, the per-token kernel count metric changes:
- Before: ~840 kernel launches measured by the CUDA driver
- After: ~28 `cudaGraphLaunch` calls + non-MoE kernel launches

Update `flash_moe_decode_eval_us` timing to measure the graph replay wall time.

---

### Step 6: Build System

#### 6.1 New Source Files

In `src/CMakeLists.txt`, conditionally add:

```cmake
if (GGML_CUDA)
    list(APPEND LLAMA_SOURCES
        llama-moe-cuda-graph.cpp
        llama-moe-cuda-graph.h
    )
endif()
```

#### 6.2 ggml-cuda New Kernel File

In `ggml/src/ggml-cuda/CMakeLists.txt`:

```cmake
if (GGML_CUDA)
    list(APPEND GGML_CUDA_SOURCES
        ggml-cuda-moe-graph.cuh
    )
endif()
```

#### 6.3 Compile Gating

The entire feature is gated behind `GGML_USE_CUDA` at compile time (already the case for CUDA builds). No new CMake option needed — the feature is always compiled in CUDA builds but disabled-by-default at runtime via the CLI flag.

---

## 3. Implementation Order

### Phase A: Plumbing (Steps 1-2, no graph capture yet)

| # | Task | Files | Verification |
|---|------|-------|-------------|
| A.1 | Add `moe_cuda_graphs` to `llama_context_params` + default | `include/llama.h`, llama defaults impl | Compile |
| A.2 | Add `moe_cuda_graphs` to `common_params` | `common/common.h` | Compile |
| A.3 | Add CLI flag `--moe-cuda-graphs` / `--no-moe-cuda-graphs` | `common/arg.cpp` | `llama-cli --help` shows flag |
| A.4 | Propagate `common_params` → `llama_context_params` | `common/common.cpp` | Trace with `LLAMA_LOG_DEBUG` |
| A.5 | Create empty `llama_moe_cuda_graph_context` struct + stubs | `src/llama-moe-cuda-graph.h`, `.cpp` | Compile, link |
| A.6 | Integrate in `llama_context` — allocate context on construction | `src/llama-context.h`, `llama-context.cpp` | Lint, compile |

### Phase B: Graph Capture (Step 3)

| # | Task | Files | Verification |
|---|------|-------|-------------|
| B.1 | Implement `llama_moe_cuda_graph_capture()` — stream, capture begin/end, instantiate | `src/llama-moe-cuda-graph.cpp` | Check `cudaError_t` returns |
| B.2 | Implement `d_active_slots` buffer allocation | `src/llama-moe-cuda-graph.cpp` | `cudaMemset` succeeds |
| B.3 | Implement teardown `llama_moe_cuda_graph_destroy()` | `src/llama-moe-cuda-graph.cpp` | Valgrind/`cuda-memcheck` clean |
| B.4 | Add capture call after `allocate_l1_tensors_on_gpu()` | `src/llama-context.cpp` | Runtime log shows capture success count |
| B.5 | Add per-layer failure logging with reason strings | `src/llama-moe-cuda-graph.cpp` | Log shows which layers failed and why |

### Phase C: Kernel Wrappers (Step 4)

| # | Task | Files | Verification |
|---|------|-------|-------------|
| C.1 | Implement `moe_gemv_indirect_kernel` CUDA kernel | `ggml/src/ggml-cuda/ggml-cuda-moe-graph.cuh` | Unit test with known L1 tensor + slot IDs |
| C.2 | Implement attention and norm kernel wrappers for graph capture | `ggml/src/ggml-cuda/ggml-cuda-moe-graph.cuh` | Unit test per kernel type |
| C.3 | Integrate wrappers into capture loop | `src/llama-moe-cuda-graph.cpp` | Capture succeeds without CUDA errors |

### Phase D: Decode Integration (Step 5)

| # | Task | Files | Verification |
|---|------|-------|-------------|
| D.1 | Implement Phase 1 / Phase 2 split in decode path | `src/llama-context.cpp` | Router output matches non-graph path |
| D.2 | Implement `cudaGraphLaunch` per layer in decode loop | `src/llama-context.cpp` | Graph launches without errors |
| D.3 | Implement per-layer fallback for non-captured layers | `src/llama-context.cpp` | Mixed captured/non-captured layers work |
| D.4 | Add timing metrics | `src/llama-context.cpp` | `flash_moe_progress_get()` shows graph stats |

### Phase E: Verification & QA (Step 6)

| # | Task | Verification |
|---|------|-------------|
| E.1 | Token-identical output test: same prompt, seed, temp → same output with/without `--moe-cuda-graphs` | `llama-cli` with `--seed 0 --temp 0` |
| E.2 | Performance benchmark: `llama-bench` with/without flag | Decode tok/s improvement ≥ 1.2× on RTX 4090 |
| E.3 | Graceful failure: no flag (default) → no graphs → identical to today | `llama-cli` without `--moe-cuda-graphs` |
| E.4 | Fallback test: `GGML_CUDA_DISABLE_GRAPHS=1` env → per-kernel path | Env var suppresses graphs |
| E.5 | Multi-GPU test: layers on different devices | Each device captures independently |
| E.6 | Memory leak test: 1000 token decode → no VRAM growth | `nvidia-smi` before/after |

---

## 4. Risk Assessment

### 4.1 Technical Risks

| Risk | Probability | Impact | Mitigation |
|------|------------|--------|------------|
| `cudaGraphInstantiate` OOM with many layers | Medium | High | Capture graphs one layer at a time, free graph after instantiate. Per-layer measurement. |
| Graph capture rejects some ggml kernel types | Medium | Medium | Per-layer fallback: any layer that fails capture uses per-kernel path. |
| KV cache pointer changes between tokens (paged KV) | Low | High | This fork uses pre-allocated KV cache. Verify pointer stability before capture. |
| Router inside graph produces different results than outside | Low | High | Bit-exact verification test (E.1). Router uses same kernel — should be identical. |
| Dedicated streams cause deadlock with scheduler | Low | Medium | Use scheduler's stream (not dedicated) for graph replay. Phase 1 and Phase 2 on same stream. |
| Flash Attention inside graph capture unsupported | Medium | High | Test early; if flash_attn fails in capture, split it out of the graph (run outside graph). |
| IQ4_NL→Q8_0 dequant on GPU interacts poorly with graph | Low | Medium | Promotion happens outside graph (existing path). Graph only reads Q8_0 L1 tensors. |

### 4.2 Mitigation Strategy

The **per-layer fallback** is the primary mitigation. A single layer failing graph capture does not disable the feature for other layers. The decode loop checks `captured` per layer and falls through to the existing dispatch path.

---

## 5. Testing Plan

### 5.1 Unit Tests

- `test_moe_gemv_indirect`: Launch GEMV with known L1 tensor, slot IDs → verify output matches direct GEMV with correct row
- `test_cuda_graph_capture_empty_slots`: Capture graph with zeroed L1 slots → replay → verify all-zero output
- `test_cuda_graph_capture_single_expert`: Upload one expert, capture, replay with slot ID → verify output matches direct computation
- `test_cuda_graph_teardown`: Capture + destroy → `cuda-memcheck` reports no leaks

### 5.2 Integration Tests

- `test_decode_output_parity`: 128 tokens with same seed/temp, with and without `--moe-cuda-graphs` → identical output
- `test_decode_perf_regression`: Without flag → performance unchanged from current baseline
- `test_fallback_when_capture_fails`: Simulate capture failure → decode still works via per-kernel path
- `test_mixed_layers`: Some layers captured, some not → decode produces correct output

### 5.3 Performance Benchmarks

Run on RTX 4090, Qwen3.5-35B-A3B, `--moe-slot-bank 64 --moe-topk 4`:

| Metric | Target | Measurement Method |
|--------|--------|--------------------|
| Decode tok/s improvement | ≥ 1.2× | `llama-bench` before/after |
| Kernel launches/token | ~28 (from ~840) | CUDA profiler (nsys) |
| GPU scheduler idle reduction | ~4ms/token saved | nsys timeline comparison |
| Memory overhead | < 5 MiB per layer for graph executables | `nvidia-smi` delta |
| No accuracy regression | Bit-exact output | verify.py comparison |

---

## 6. Commit Plan

Single squashed commit with the complete feature:

```
feat(moe): pre-configured CUDA graph execution for Flash-MoE slot-bank decode

Capture one CUDA graph per decoder layer at runtime init after L1 GPU tensor
allocation. Each graph contains all n_expert_used×3 expert GEMVs with
device-side slot indirection via d_active_slots buffer. Router runs inside
the graph, writing selected slot IDs; expert GEMV kernels read from this
buffer to determine which L1 slot rows to compute.

Feature gate: --moe-cuda-graphs / --no-moe-cuda-graphs (default: disabled).
Requires CUDA ≥ 11.1 and two-level slot-bank mode. Per-layer fallback:
any layer where capture fails uses existing per-kernel dispatch.

Expected decode improvement: 1.3-1.5× on RTX 4090 by collapsing ~840
individual kernel launches into 28 cudaGraphLaunch calls per token.

Files:
- include/llama.h: add bool moe_cuda_graphs to llama_context_params
- common/common.h: add bool moe_cuda_graphs to common_params
- common/arg.cpp: add --moe-cuda-graphs/--no-moe-cuda-graphs CLI flag
- common/common.cpp: propagate common_params → llama_context_params
- src/llama-moe-cuda-graph.h: new — CUDA graph context, capture/launch/teardown API
- src/llama-moe-cuda-graph.cpp: new — capture loop, instantiation, replay dispatch
- ggml/src/ggml-cuda/ggml-cuda-moe-graph.cuh: new — indirect GEMV kernel wrapper
- src/llama-context.h: add moe_cuda_graph_ctx member to llama_context
- src/llama-context.cpp: integrate capture at construction, replay in decode, teardown
```

---

## 7. Appendix: CUDA Graph Capture Detail

### 7.1 Capture Stream Management

```
graph_stream[layer] = cudaStreamCreateWithFlags(cudaStreamNonBlocking)

// Capture phase (init only):
cudaStreamBeginCapture(graph_stream[layer], cudaStreamCaptureModeRelaxed)

  // Launch all kernels for this layer's graph...
  rms_norm_kernel<<<grid, block, 0, graph_stream[layer]>>>(...)
  qkv_gemm_kernel<<<grid, block, 0, graph_stream[layer]>>>(...)
  // ... etc for all K expert GEMVs ...

cudaStreamEndCapture(graph_stream[layer], &graph[layer])

// Instantiate:
cudaGraphInstantiate(&instance[layer], graph[layer], NULL, NULL, 0)

// Free the mutable graph (instance is independent):
cudaGraphDestroy(graph[layer])
graph[layer] = nullptr

// Replay phase (per token):
cudaGraphLaunch(instance[layer], scheduler_stream)
// Note: replay on scheduler_stream, NOT graph_stream
// graph_stream is destroyed after capture
```

### 7.2 Memory Footprint Estimate

For Qwen3.5-35B-A3B: 60 layers, K=4 active experts, L1=64 slots, hidden=2048:

| Component | Size |
|-----------|------|
| `cudaGraphExec_t` per layer | ~0.5-2 MiB (CUDA driver internal) |
| `d_active_slots` buffer | 60 × 4 × 4 = 960 bytes |
| Total per-context overhead | ~30-120 MiB for 60 layers |

Negligible vs. the GPU memory used by L1 tensors (~500 MiB for 64 slots × 2048 dim × Q8_0).

### 7.3 Graph Capture Mode Selection

`cudaStreamCaptureModeRelaxed` is selected because:
- We own the entire capture stream — no interleaved non-captured ops
- This mode allows the driver to optimize graph topology
- `cudaStreamCaptureModeGlobal` is not needed (we control the stream)

### 7.4 Kernel Argument Stability

CUDA graph capture records kernel arguments by value (for scalar args) and by pointer (for pointer args). The captured graph's kernel nodes reference specific device memory addresses. For the replay to be valid:

1. **L1 tensor pointers**: Must not change. ✓ Guaranteed by `allocate_l1_tensors_on_gpu()` — allocated once, never freed until teardown.
2. **Input/output activation buffers**: Must not change between tokens. △ These are managed by the ggml scheduler's memory pool. Need to verify: are per-token activation buffers at stable addresses?
   - **Mitigation**: If activation buffers are pooled (addresses may change), use `cudaGraphExecUpdate` for each token. Or allocate "graph-dedicated" I/O buffers that are separate from the scheduler's pool.
   - **Investigation**: Check the ggml memory pool allocator for pointer stability across `ggml_backend_sched_graph_compute_async` calls.
3. **KV cache pointer**: ✓ Pre-allocated in this fork.

### 7.5 Open Investigation Items

These must be resolved during implementation:

1. **Activation buffer pointer stability**: Verify that the ggml scheduler's compute buffer pool returns stable addresses across decode iterations. If not, add dedicated graph I/O buffers.

2. **Flash Attention compatibility**: Some flash attention implementations use CUDA APIs (e.g., `cudaLaunchCooperativeKernel`) that are incompatible with graph capture. Test early; if incompatible, exclude attention from the graph and keep it in the scheduler.

3. **Multi-token ubatch interaction**: The spec targets single-token decode (`-ub 1`). Multi-token ubatch may produce different graph topologies. For now, disable CUDA graphs when `n_tokens > 1` in the decode ubatch.

4. **`cudaGraphExecUpdate` vs. `cudaGraphInstantiate` per token**: Even with stable pointers, some kernel arguments (like the `positions` input to RoPE/attention) change per token. These must be updated via `cudaGraphExecUpdate` or by including them in the captured graph as pointer reads from a stable buffer.

5. **Concurrent stream events**: The existing ggml CUDA graph system disables graphs when concurrent events (QKV fork/join) are active. For the per-layer capture, we control the stream and do not use concurrent events — no conflict.
