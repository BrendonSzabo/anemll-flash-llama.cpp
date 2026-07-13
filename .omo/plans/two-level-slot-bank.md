# Two-Level Slot-Bank Cache: L1 (GPU VRAM) + L2 (Host RAM)

## 1. Problem Statement

The current Flash-MoE slot-bank system places the entire per-layer slot-bank tensor on **one device** — either GPU VRAM (experimental GPU-bank mode) or host RAM (default). This forces a tradeoff:

| Mode | Advantage | Disadvantage |
|------|-----------|-------------|
| GPU-bank (`flash_moe_experimental_gpu_bank=ON`) | Zero-PCIe-hit for slot hits | Limited by VRAM; small bank → low hit rate |
| Host-backed (default) | Large bank possible (128–256 experts/layer) | Every slot access crosses PCIe bus for GPU compute |

**Goal**: Remove the tradeoff. Place a **small L1 cache in GPU VRAM** for zero-PCIe hits on frequently-used experts, backed by a **large L2 cache in host RAM** to maintain high hit rates. The L2 absorbs the PCIe cost of populating L1, but only on the fraction of requests that miss L1.

## 2. Architecture Overview

```
                         ┌─────────────────────────────────┐
                         │          SSD (Sidecar)           │
                         │  Cold miss path — unchanged      │
                         │  pread() from layer_XXX.bin      │
                         └──────────────┬──────────────────┘
                                        │ L2 miss
                                        ▼
                         ┌─────────────────────────────────┐
                         │       L2 Cache (Host RAM)        │
                         │  Large bank: N_l2 slots/layer    │
                         │  Resident slot tensors on CPU    │
                         │  LRU eviction (existing policy)  │
                         └──────────────┬──────────────────┘
                                        │ L1 miss, L2 hit
                                        │ memcpy H→D or cudaMemcpyAsync
                                        ▼
                         ┌─────────────────────────────────┐
                         │       L1 Cache (GPU VRAM)        │
                         │  Small bank: N_l1 slots/layer    │
                         │  Slot tensors on GPU device      │
                         │  LRU eviction (L1-specific)      │
                         └──────────────┬──────────────────┘
                                        │ L1 hit
                                        │ zero-PCIe
                                        ▼
                         ┌─────────────────────────────────┐
                         │       GPU Compute (MUL_MAT)      │
                         │  GGML_OP_MUL_MAT_ID              │
                         │  Metal: GGML_OP_FLASHMOE_SPLIT_GLU│
                         │  CUDA: mmf/mmq with expert_bounds │
                         └─────────────────────────────────┘
```

### 2.1 Hit/Miss/Promotion Flow

For each expert request at decode time:

```
1. L1 LOOKUP: state.l1_expert_to_slot[expert]
   ├── L1 HIT (slot >= 0):
   │   ├── Mark L1 slot reserved for this epoch
   │   ├── Update L1 LRU age
   │   ├── Return L1 slot_id for compute
   │   └── DONE — zero PCIe, instant
   │
   └── L1 MISS (slot < 0):
       2. L2 LOOKUP: state.l2_expert_to_slot[expert]
          ├── L2 HIT (slot >= 0):
          │   ├── Select L1 victim via L1 LRU scan
          │   ├── Evict L1 victim (update L1→expert mapping)
          │   ├── COPY expert bytes L2→L1 (memcpy or cudaMemcpyAsync)
          │   ├── Update L1 mapping: slot_to_expert, expert_to_slot
          │   ├── Mark L1 slot reserved for this epoch
          │   ├── Update L1 LRU age
          │   ├── Return L1 slot_id
          │   └── DONE — PCIe copy cost, but no SSD I/O
          │
          └── L2 MISS (slot < 0):
              ├── Select L2 victim via L2 LRU scan
              ├── Select L1 victim via L1 LRU scan
              ├── READ expert bytes from SSD via pread() (existing path)
              ├── COPY bytes into L2 slot (host memcpy — existing path)
              ├── COPY bytes into L1 slot (memcpy H→D or cudaMemcpyAsync)
              ├── Update L2 mapping: slot_to_expert, expert_to_slot
              ├── Update L1 mapping: slot_to_expert, expert_to_slot
              ├── Mark both L1 and L2 slots reserved
              ├── Update both L1 and L2 LRU ages
              ├── Return L1 slot_id
              └── DONE — SSD I/O + PCIe copy (worst case, existing cost)
```

### 2.2 Prefetch Integration

Temporal prefetch (`temporal_prefetch_after_decode()`) populates L2 only. On next token, L1 naturally promotes from L2 on-hit. This avoids polluting L1 with speculative prefetches.

Oracle all-hit replay populates both L1 and L2 eagerly.

## 3. File Modification Inventory

### 3.1 CLI & Configuration (3 files)

#### `common/common.h` (lines ~660–661)
Add two new fields to `common_params`:
```cpp
int32_t moe_slot_bank_l1 = 0;  // L1 GPU slot count per layer (0 → follow moe_slot_bank)
int32_t moe_slot_bank_l2 = 0;  // L2 host slot count per layer (0 → follow moe_slot_bank)
```
**Line**: insert after `moe_slot_bank` (line 660)

#### `common/arg.cpp` (lines ~2337–2346)
Add two new CLI flags after `--moe-slot-bank`:
```cpp
add_opt(common_arg(
    {"--moe-slot-bank-l1"}, "N",
    "Flash-MoE L1 GPU slot-bank capacity per routed MoE layer (0 = follow --moe-slot-bank)",
    [](common_params & params, int value) {
        if (value < 0) throw std::invalid_argument("invalid value");
        params.moe_slot_bank_l1 = value;
    }
).set_env("LLAMA_ARG_MOE_SLOT_BANK_L1"));
add_opt(common_arg(
    {"--moe-slot-bank-l2"}, "N",
    "Flash-MoE L2 host-RAM slot-bank capacity per routed MoE layer (0 = follow --moe-slot-bank)",
    [](common_params & params, int value) {
        if (value < 0) throw std::invalid_argument("invalid value");
        params.moe_slot_bank_l2 = value;
    }
).set_env("LLAMA_ARG_MOE_SLOT_BANK_L2"));
```
**Line**: insert after line 2346

#### `include/llama.h` (lines ~384–385)
Add to `llama_model_params`:
```cpp
int32_t moe_slot_bank_l1;  // L1 GPU slots
int32_t moe_slot_bank_l2;  // L2 host slots
```
**Line**: insert after `moe_slot_bank` (line 385)

### 3.2 Parameter Plumbing (2 files)

#### `common/common.cpp` (lines ~1435)
Transfer new params to model params:
```cpp
mparams.moe_slot_bank_l1  = params.moe_slot_bank_l1;
mparams.moe_slot_bank_l2  = params.moe_slot_bank_l2;
```
**Line**: insert after line 1435

#### `src/llama-model.cpp` (line ~10349, `llama_model_default_params()`)
Add defaults:
```cpp
.moe_slot_bank_l1 = 0,
.moe_slot_bank_l2 = 0,
```

### 3.3 Model-Level Accessors (2 files)

#### `src/llama-model.h` (lines ~616–652)
Add accessor declarations:
```cpp
int32_t flash_moe_slot_bank_l1_size() const;
int32_t flash_moe_slot_bank_l2_size() const;
bool    flash_moe_two_level_slot_bank_enabled() const;
```
Add pimpl members:
```cpp
int32_t flash_moe_slot_bank_l1 = 0;
int32_t flash_moe_slot_bank_l2 = 0;
```

#### `src/llama-model.cpp`
Implement accessors:
```cpp
int32_t llama_model::flash_moe_slot_bank_l1_size() const {
    return pimpl->flash_moe_slot_bank_l1;
}
int32_t llama_model::flash_moe_slot_bank_l2_size() const {
    return pimpl->flash_moe_slot_bank_l2;
}
bool llama_model::flash_moe_two_level_slot_bank_enabled() const {
    return pimpl->flash_moe_slot_bank_l1 > 0 && pimpl->flash_moe_slot_bank_l2 > 0;
}
```

**Critical resolution logic** (in `llama_model::load_tensors()`, around line 3187–3192):

When `flash_moe_slot_bank_l1 > 0 && flash_moe_slot_bank_l2 > 0`:
- L1 tensor dimension = `flash_moe_slot_bank_l1`, placed on GPU device
- L2 tensor dimension = `flash_moe_slot_bank_l2`, placed on CPU/host buffer

When only one is set, fall back to single-tier behavior (existing path).

**Resolution rules for `slot_bank_size_for()`** additions (around line 125):

```cpp
// Resolve L1 and L2 from params, with fallback chain:
//   --moe-slot-bank-l1 → --moe-slot-bank → max(1, n_expert)
//   --moe-slot-bank-l2 → --moe-slot-bank → max(1, n_expert)
//
// Two-level mode active when BOTH l1 > 0 AND l2 > 0.
// Single-level backwards compat when either is 0.
```

### 3.4 Slot-Bank Tensor Allocation (1 file)

#### `src/llama-model.cpp` — `create_routed_expert_tensor` lambda (lines 3677–3703)

**Current behavior**: All routed experts get one slot-bank tensor with dim `flash_moe_slot_count`, placed on either GPU (experimental GPU-bank) or CPU.

**Two-level change**: Create TWO sets of tensors per expert family per layer:

| Tensor | Dim | Device | Buffer |
|--------|-----|--------|--------|
| `ffn_gate_exps_l1` | `[n_l1, width]` | GPU | `dev_layer[bid].buft_list` |
| `ffn_gate_exps_l2` | `[n_l2, width]` | CPU | CPU buft list or host-buffer |
| `ffn_up_exps_l1` | `[n_l1, width]` | GPU | GPU |
| `ffn_up_exps_l2` | `[n_l2, width]` | CPU | CPU |
| `ffn_down_exps_l1` | `[n_l1, width]` | GPU | GPU |
| `ffn_down_exps_l2` | `[n_l2, width]` | CPU | CPU |

The **graph-compute path** always reads from L1 tensors (they are what `select_routed_weight_tensor()` returns). L2 tensors are purely for data staging — they never appear in the compute graph.

**Key constraint**: L1 GPU tensors must use the same device as the dense layer's tensors so `MUL_MAT_ID` can directly index into them.

### 3.5 Layer State (1 file — THE core change)

#### `src/llama-context.cpp` — `layer_state` struct (lines 1874–1927)

Add L1-specific fields alongside existing (which become L2):

```cpp
struct layer_state {
    // ... existing fields become L2 implicitly ...

    // ---- L1 fields (GPU VRAM) ----
    ggml_tensor * l1_gate_up_tensor = nullptr;
    ggml_tensor * l1_gate_tensor    = nullptr;
    ggml_tensor * l1_up_tensor      = nullptr;
    ggml_tensor * l1_down_tensor    = nullptr;

    const llama_flash_moe_sidecar_entry * l1_gate_up_entry = nullptr;
    // ... (mirror for gate/up/down) ...

    std::vector<int32_t>  l1_slot_to_expert;      // L1 slot → expert_id
    std::vector<int32_t>  l1_expert_to_slot;      // expert_id → L1 slot
    std::vector<uint64_t> l1_slot_age;            // L1 LRU age
    std::vector<uint32_t> l1_slot_reserved_epoch; // L1 reservation epoch
    int32_t l1_n_slots = 0;
    int32_t l1_resident_count = 0;

    // L1 mixed-slot staging (for batched L2→L1 promotion)
    std::vector<mixed_slot_field> l1_mixed_slot_fields;
    size_t l1_mixed_slot_bytes = 0;

    // Two-level flag
    bool two_level_enabled = false;
};
```

**Line**: insert after existing tensor pointers (line 1882) and after existing slot arrays (line 1927).

**Backwards compat**: When `two_level_enabled == false`, the L1 fields are unused and existing code paths run unchanged.

### 3.6 Reset Logic (1 file)

#### `src/llama-context.cpp` — `reset_transient_layer_state()` (lines 1929–1945)

Add L1 reset:
```cpp
if (state.two_level_enabled) {
    std::fill(state.l1_slot_to_expert.begin(), state.l1_slot_to_expert.end(), -1);
    std::fill(state.l1_expert_to_slot.begin(), state.l1_expert_to_slot.end(), -1);
    std::fill(state.l1_slot_age.begin(), state.l1_slot_age.end(), 0);
    std::fill(state.l1_slot_reserved_epoch.begin(), state.l1_slot_reserved_epoch.end(), 0);
    state.l1_resident_count = 0;
}
```

### 3.7 Runtime Constructor (1 file)

#### `src/llama-context.cpp` — `llama_flash_moe_slot_runtime` constructor (lines 875–1074)

Add new member fields:
```cpp
int32_t l1_slot_count = 0;   // L1 GPU slot count (per layer)
int32_t l2_slot_count = 0;   // L2 host slot count (per layer)
bool two_level_enabled = false;
```

**Constructor changes** (around line 886–889):
```cpp
two_level_enabled = !transient_shared_scratch &&
    model.flash_moe_two_level_slot_bank_enabled();

if (two_level_enabled) {
    l1_slot_count = model.flash_moe_slot_bank_l1_size();
    l2_slot_count = model.flash_moe_slot_bank_l2_size();
    slot_count = l2_slot_count;  // keep for existing L2-sized allocations
} else {
    slot_count = transient_shared_scratch ?
        std::max<int32_t>(1, model.hparams.n_expert) :
        model.flash_moe_slot_bank_size();
}
```

**Per-layer init** (around line 969–977):
```cpp
state.two_level_enabled = two_level_enabled;
if (two_level_enabled) {
    state.l1_n_slots = l1_slot_count;
    state.l1_slot_to_expert.assign(l1_slot_count, -1);
    state.l1_expert_to_slot.assign(expert_count, -1);
    state.l1_slot_age.assign(l1_slot_count, 0);
    state.l1_slot_reserved_epoch.assign(l1_slot_count, 0);
    // Bind L1 tensors from model layers
    // ...
}
```

### 3.8 Core Slot Resolution — THE HOT PATH (1 file)

#### `src/llama-context.cpp` — `reserve_expert_slot()` (lines 1422–1467)

**Two-level modification**:

```cpp
reserved_slot reserve_expert_slot(layer_state & state, int layer,
        int32_t expert, uint32_t epoch,
        int64_t n_tokens, int64_t n_expert_used) const {
    reserved_slot result;

    // === L1 LOOKUP ===
    if (state.two_level_enabled) {
        result.slot = state.l1_expert_to_slot[expert];
        if (result.slot >= 0) {
            state.l1_slot_reserved_epoch[result.slot] = epoch;
            return result;  // L1 HIT — zero PCIe
        }
    }

    // === L2 LOOKUP (existing path, now with L1 promotion) ===
    result.slot = state.expert_to_slot[expert];
    if (result.slot >= 0) {
        if (state.two_level_enabled) {
            // L2 HIT but L1 MISS — need L1 promotion
            result.l1_slot = select_l1_slot(state, epoch);
            result.needs_l1_promotion = true;
        }
        state.slot_reserved_epoch[result.slot] = epoch;
        return result;
    }

    // === L2 MISS — evict from L2 (existing), plus L1 eviction if two-level ===
    result.slot = select_slot(state, epoch);
    if (result.slot < 0) {
        // overflow error (existing)
        // ...
    }

    if (state.two_level_enabled) {
        result.l1_slot = select_l1_slot(state, epoch);
        result.needs_l1_promotion = true;
    }

    state.slot_reserved_epoch[result.slot] = epoch;
    result.miss = true;
    result.evicted_expert = state.slot_to_expert[result.slot];
    result.cold = result.evicted_expert < 0;
    return result;
}
```

**New fields in `reserved_slot`** (line 1373):
```cpp
struct reserved_slot {
    int32_t slot = -1;          // L2 slot (or L1 in single-level mode)
    int32_t evicted_expert = -1;
    bool miss = false;
    bool cold = false;
    // Two-level additions:
    int32_t l1_slot = -1;               // assigned L1 slot
    bool needs_l1_promotion = false;    // L2→L1 copy needed
    int32_t l1_evicted_expert = -1;    // expert evicted from L1
};
```

### 3.9 L1 Eviction Policy (1 file — new function)

#### `src/llama-context.cpp` — new `select_l1_slot()` function

Insert after `select_slot()` (line 6355):

```cpp
static int32_t select_l1_slot(const layer_state & state, uint32_t epoch) {
    // Pass 1: free L1 slot
    for (int32_t slot = 0; slot < state.l1_n_slots; ++slot) {
        if (state.l1_slot_reserved_epoch[slot] != epoch &&
            state.l1_slot_to_expert[slot] < 0) {
            return slot;
        }
    }

    // Pass 2: LRU victim
    int32_t victim = -1;
    uint64_t oldest = std::numeric_limits<uint64_t>::max();
    for (int32_t slot = 0; slot < state.l1_n_slots; ++slot) {
        if (state.l1_slot_reserved_epoch[slot] == epoch) continue;
        if (state.l1_slot_age[slot] < oldest) {
            oldest = state.l1_slot_age[slot];
            victim = slot;
        }
    }
    return victim;
}
```

### 3.10 Commit Logic (1 file)

#### `src/llama-context.cpp` — `commit_reserved_slot()` (lines 1469–1483)

Extend for two-level:
```cpp
void commit_reserved_slot(layer_state & state, int32_t expert,
        const reserved_slot & reserved) {
    // L2 commit (existing logic)
    if (reserved.miss && reserved.slot >= 0) {
        if (reserved.evicted_expert >= 0 && reserved.evicted_expert < expert_count) {
            state.expert_to_slot[reserved.evicted_expert] = -1;
        } else {
            state.resident_count++;
            // ...
        }
        state.slot_to_expert[reserved.slot] = expert;
        state.expert_to_slot[expert] = reserved.slot;
    }

    // L1 commit (two-level only)
    if (state.two_level_enabled && reserved.l1_slot >= 0) {
        if (reserved.l1_evicted_expert >= 0) {
            state.l1_expert_to_slot[reserved.l1_evicted_expert] = -1;
        } else {
            state.l1_resident_count++;
        }
        state.l1_slot_to_expert[reserved.l1_slot] = expert;
        state.l1_expert_to_slot[expert] = reserved.l1_slot;
    }
}
```

### 3.11 Install Pipeline (1 file — the crux)

#### `src/llama-context.cpp` — `install_loads()` (lines 6893–7300+)

For two-level mode, after the SSD→L2 install completes (existing code), add an L2→L1 promotion step:

```cpp
// After existing install loop:

if (state.two_level_enabled) {
    // Promote L2→L1 for each load that needs it
    for (const auto & load : scheduled_loads) {
        if (!load.needs_l1_promotion) continue;

        // Copy each tensor family from L2 slot to L1 slot
        for (const auto & field : entries_for_load(load).mixed_fields) {
            // Read from L2 tensor at L2 slot offset
            // Write to L1 tensor at L1 slot offset
            // This is a host→device memcpy
            l1_upload_expert_bytes(
                field.l1_tensor,
                field.entry,
                load.l1_slot,
                field.l2_tensor,  // source is L2 tensor data
                load.slot,        // L2 slot index
                field.entry->bytes_per_expert);
        }
    }
}
```

**New function `l1_upload_expert_bytes()`** (insert after `upload_expert_bytes()` at line 6859):

```cpp
install_metrics l1_upload_expert_bytes(
        ggml_tensor * l1_tensor,        // GPU tensor
        const llama_flash_moe_sidecar_entry * entry,
        int32_t l1_slot,
        ggml_tensor * l2_tensor,        // host tensor (source)
        int32_t l2_slot,
        size_t bytes) {

    install_metrics metrics;
    const int64_t t_start = ggml_time_us();

    // Option A: If L2 tensor is CPU-visible (host backed):
    //   Direct memcpy from L2 data → L1 GPU via ggml_backend_tensor_set_async
    // Option B: If L2 tensor on GPU (unlikely): device-to-device copy

    if (uint8_t * l2_base = tensor_cpu_visible_data(l2_tensor)) {
        const uint8_t * src = l2_base + size_t(l2_slot) * entry->bytes_per_expert;
        staging.resize(bytes);
        std::memcpy(staging.data(), src, bytes);
        ggml_backend_tensor_set(l1_tensor, staging.data(),
            size_t(l1_slot) * entry->bytes_per_expert, bytes);
    } else {
        // Fallback: get from L2, set to L1
        staging.resize(bytes);
        ggml_backend_tensor_get(l2_tensor, staging.data(),
            size_t(l2_slot) * entry->bytes_per_expert, bytes);
        ggml_backend_tensor_set(l1_tensor, staging.data(),
            size_t(l1_slot) * entry->bytes_per_expert, bytes);
    }

    metrics.upload_us += ggml_time_us() - t_start;
    metrics.install_us += ggml_time_us() - t_start;
    return metrics;
}
```

### 3.12 Age Update in process_topk_tensor (1 file)

#### `src/llama-context.cpp` — `process_topk_tensor()` (lines 1485–1674)

After existing L2 age update (line 1647–1648), add L1 age update:

```cpp
// existing:
for (const int32_t slot : touched_slots) {
    state.slot_age[slot] = ++age;
}

// two-level addition:
if (state.two_level_enabled) {
    for (const auto & reserved : resolved_slots) {  // new: track L1 slots used
        if (reserved.l1_slot >= 0) {
            state.l1_slot_age[reserved.l1_slot] = ++age;
        }
    }
}
```

### 3.13 Metrics (1 file)

#### `src/llama-context.cpp` — `routed_metrics` and `install_metrics` (lines 1684–1758)

Add L1-specific counters:
```cpp
struct routed_metrics {
    // ... existing fields ...
    // L1 counters (two-level only):
    uint64_t l1_hit_experts = 0;
    uint64_t l1_miss_experts = 0;
    uint64_t l1_promotions = 0;       // L2→L1 promotion events
    uint64_t l1_promotion_bytes = 0;  // bytes copied L2→L1
    uint64_t l1_promotion_us = 0;     // time spent in L2→L1 copies
};
```

### 3.14 Graph Building — Select L1 Weights (1 file)

#### `src/llama-context.cpp` — `select_routed_weight_tensor()` (lines ~1183–1236)

In two-level mode, always return the **L1 tensor** for graph use:
```cpp
ggml_tensor * select_routed_weight_tensor(int layer, ggml_tensor * tensor) override {
    auto & state = layers[layer];
    // ... existing logic ...
    // In two-level: return l1_tensor instead of slot tensor
    if (state.two_level_enabled) {
        // map tensor to corresponding l1 tensor
        if (tensor == state.gate_up_tensor) return state.l1_gate_up_tensor;
        if (tensor == state.gate_tensor)    return state.l1_gate_tensor;
        if (tensor == state.up_tensor)      return state.l1_up_tensor;
        if (tensor == state.down_tensor)    return state.l1_down_tensor;
    }
    return tensor;
}
```

### 3.15 Logging / Stats Output (1 file)

#### `src/llama-context.cpp` — `log_perf_profile_table()` and progress functions

Add L1 hit rate to performance table output. Add to `llama_flash_moe_progress_stats`:
```cpp
float cache_hit_pct_l1;  // L1 hit rate
float cache_hit_pct_l2;  // L2 hit rate (of L1 misses)
```

## 4. Summary of Every Function/Struct/Field to Change

| What | File | Lines | Change |
|------|------|-------|--------|
| `common_params` struct | `common/common.h` | ~660 | Add `moe_slot_bank_l1`, `moe_slot_bank_l2` |
| `--moe-slot-bank-l1` | `common/arg.cpp` | ~2346 | New CLI flag |
| `--moe-slot-bank-l2` | `common/arg.cpp` | ~2346 | New CLI flag |
| `llama_model_params` struct | `include/llama.h` | ~385 | Add `moe_slot_bank_l1`, `moe_slot_bank_l2` |
| `llama_model_default_params()` | `src/llama-model.cpp` | ~10387 | Default to `0` |
| Param transfer | `common/common.cpp` | ~1435 | Copy new params |
| Model pimpl | `src/llama-model.h` | ~547 | Add `flash_moe_slot_bank_l1`, `flash_moe_slot_bank_l2` |
| Model accessors | `src/llama-model.h` | ~616 | Add `flash_moe_slot_bank_l1_size()`, etc. |
| Accessor impls | `src/llama-model.cpp` | ~9450 | Implement accessors |
| Slot count resolution | `src/llama-model.cpp` | ~3187–3192 | Compute L1/L2 sizes |
| `create_routed_expert_tensor` | `src/llama-model.cpp` | ~3677–3703 | Create L1 + L2 tensor pairs |
| `reserved_slot` struct | `src/llama-context.cpp` | ~1373 | Add `l1_slot`, `needs_l1_promotion`, `l1_evicted_expert` |
| `layer_state` struct | `src/llama-context.cpp` | ~1874–1927 | Add L1 tensor ptrs, L1 slot arrays, `two_level_enabled` |
| `reset_transient_layer_state()` | `src/llama-context.cpp` | ~1929–1945 | Reset L1 arrays |
| Runtime member fields | `src/llama-context.cpp` | ~1947–1950 | Add `l1_slot_count`, `l2_slot_count`, `two_level_enabled` |
| Runtime constructor | `src/llama-context.cpp` | ~875–1050 | Init L1 state, bind L1 tensors |
| `reserve_expert_slot()` | `src/llama-context.cpp` | ~1422–1467 | Add L1 lookup, L1 promotion flag |
| `commit_reserved_slot()` | `src/llama-context.cpp` | ~1469–1483 | Add L1 commit path |
| `select_slot()` | `src/llama-context.cpp` | ~6335–6355 | No change (remains L2 eviction) |
| `select_l1_slot()` | `src/llama-context.cpp` | NEW after 6355 | New L1 LRU eviction |
| `process_topk_tensor()` | `src/llama-context.cpp` | ~1485–1674 | Add L1 age update, track L1 slots |
| `upload_expert_bytes()` | `src/llama-context.cpp` | ~6808–6859 | No change (handles L2 upload) |
| `l1_upload_expert_bytes()` | `src/llama-context.cpp` | NEW after 6859 | New L2→L1 promotion helper |
| `install_loads()` | `src/llama-context.cpp` | ~6893–7300 | Add L2→L1 promotion loop after SSD→L2 install |
| `select_routed_weight_tensor()` | `src/llama-context.cpp` | ~1183–1236 | Return L1 tensor in two-level mode |
| `routed_metrics` struct | `src/llama-context.cpp` | ~1704–1758 | Add L1 hit/miss/promotion counters |
| `install_metrics` struct | `src/llama-context.cpp` | ~1684–1702 | Add L1 promotion fields |
| `llama_flash_moe_progress_stats` | `include/llama.h` | ~1606 | Add L1 hit rate field |
| Log/perf output | `src/llama-context.cpp` | ~7300+ | Add L1 stats to profile table |

## 5. Backwards Compatibility Contract

### 5.1 Single-Tier Mode (Existing Behavior)

When `--moe-slot-bank-l1` is 0 (the default):
- `two_level_enabled == false`
- All L1 fields are uninitialized/stay at defaults
- `reserve_expert_slot()` uses original single-level logic
- `install_loads()` uses original single-level install
- `select_routed_weight_tensor()` returns original tensor
- **Zero code-path change for existing users**

### 5.2 GPU-Bank Mode

When `flash_moe_experimental_gpu_bank` is enabled AND two-level is active:
- L1 tensors placed on GPU device (already the case for single-level GPU-bank)
- L2 tensors placed on CPU (new)
- The L2→L1 promotion is a device-to-device or host-to-device copy depending on whether GPU-bank is enabled

### 5.3 Mixed Mode: L1 Only or L2 Only

If `--moe-slot-bank-l1 N --moe-slot-bank-l2 0`: single-level, all N slots on GPU
If `--moe-slot-bank-l1 0 --moe-slot-bank-l2 N`: single-level, all N slots on CPU (existing default behavior)

Only when **both** L1 > 0 and L2 > 0 does two-level mode activate.

### 5.4 Prefill Runtime

The in-memory prefill runtime (`llama_flash_moe_in_memory_prefill_runtime`, line 7485) is **not** modified. Two-level is decode-only. Prefill continues using its existing scratch-bank path.

### 5.5 Resident-Bank & Oracle Modes

When `resident_bank_source` is true (full-bank mode), both L1 and L2 can be preloaded from the resident bank files. Oracle all-hit replays populate L1 eagerly.

## 6. Risks and Open Questions

### 6.1 High Risk

| Risk | Impact | Mitigation |
|------|--------|------------|
| **GPU memory fragmentation** | L1 tensors for 40–60 layers × 4 families × N_l1 slots may not fit contiguous VRAM | Allocate L1 tensors on same device as layer; let GGML backend handle fragmentation. Fallback: auto-disable L1 if allocation fails with clear log message |
| **L2→L1 promotion latency** | Each L1 miss requires H→D copy of all 4 expert families (gate/up/down/gate_up) | Use async upload with double-buffering (`ggml_backend_tensor_set_async`) — same pattern as existing `async_slot_uploader`. Overlap L2→L1 copies with other work |
| **L1 slot overflow** | If `n_l1 < n_expert_used * n_tokens`, L1 cannot fit all experts in one batch | Catch in `select_l1_slot()`; return -1 with clear error message suggesting increasing `--moe-slot-bank-l1` |

### 6.2 Medium Risk

| Risk | Impact | Mitigation |
|------|--------|------------|
| **Thrashing: L1 too small vs working set** | Expert ping-pongs between L2 and L1 every token | L1 age-based eviction naturally keeps hot experts resident. Use `routed_metrics.l1_hit_experts` to log hit rate and guide sizing. Minimum L1 should be ≥ `model.moe_n_expert_used()` |
| **Stale L2 entries after L1 eviction with write** | L1 eviction does NOT write back to L2 (L2 already has the data). But if L2 slot was evicted for a different expert, stale mapping possible | L1 eviction only updates L1 mappings; L2 mappings are independent. Expert can be resident in L2 but not L1, or vice versa. No write-back needed — L2 is always source-of-truth for data |
| **Double the tensor registration** | Each layer now has 8 routed tensors instead of 4 (4 L1 + 4 L2) | Only L1 tensors appear in compute graph. L2 tensors are backend-only staging. Overhead is per-layer metadata, not execution |
| **Metal split-GLU incompatibility** | `GGML_OP_FLASHMOE_SPLIT_GLU` currently indexes a single tensor | Verify that the split-GLU op uses `slot_id` to index — it does (it's a `MUL_MAT_ID` variant). L1 tensor shape must match expected `[n_l1, width]` |

### 6.3 Open Questions

1. **Should L1 use the same quantization as the sidecar or a different format?**
   - **Recommendation**: Same as sidecar. L1 is just a view into slot-shaped GPU buffer. Re-quantization would add decode latency on promotion path.

2. **Should L2→L1 promotion be eager (promote on every L2 hit) or lazy (promote only if expert accessed again soon)?**
   - **Recommendation**: Eager. The whole point of L1 is zero-PCIe access. If an expert hits in L2, it was just requested — promote it immediately so the next access to the same expert is fast. Temporal locality in MoE routing is high.

3. **Should L1 eviction write dirty data back to L2?**
   - **Recommendation**: No. L2 already has the canonical data. L1 is a read-only cache. Eviction just clears the L1 slot mapping.

4. **What L1:L2 ratio is reasonable?**
   - **Recommendation**: L1 = 1–2× `n_expert_used` (e.g., 8–16 for K=8 models), L2 = 4–16× L1 (e.g., 64–128). Start with `--moe-slot-bank-l1 8 --moe-slot-bank-l2 64` for a K=8 model.

5. **Should the `--moe-slot-bank` flag control total slots (`l1 + l2`) or remain as L2-only?**
   - **Recommendation**: When both L1 and L2 are 0, `--moe-slot-bank N` sets L2 = N, L1 = 0 (existing single-level behavior). When L1 is set but L2 is 0, `--moe-slot-bank` sets L2. When both are set, `--moe-slot-bank` is ignored. Clear CLI help text should explain this.

6. **CUDA backend support?**
   - The plan is backend-agnostic. `ggml_backend_tensor_set_async` works for both Metal and CUDA. The CUDA path at `ggml-cuda.cu:2876` (`cudaMemcpyAsync`) already handles the H→D copy. No CUDA-specific changes needed beyond what's described.

## 7. Implementation Order

### Phase A: Plumbing (no behavior change)
1. Add `moe_slot_bank_l1` / `moe_slot_bank_l2` to all param structs, CLI args, defaults
2. Add model accessors for resolution
3. Verify single-level mode unchanged (both L1/L2 = 0)

### Phase B: Tensor Allocation
4. Add L1 tensor pointers to `layer_state`
5. Modify `create_routed_expert_tensor` to create L1/L2 pairs when two-level enabled
6. Bind L1 tensors in runtime constructor

### Phase C: Cache Logic
7. Add `l1_slot_to_expert`, `l1_expert_to_slot`, `l1_slot_age` to `layer_state`
8. Implement `select_l1_slot()`
9. Modify `reserve_expert_slot()` for two-level flow
10. Modify `commit_reserved_slot()` for two-level
11. Add `l1_upload_expert_bytes()` promotion path
12. Modify `install_loads()` to add L2→L1 promotion
13. Modify `select_routed_weight_tensor()` to return L1 tensors

### Phase D: Metrics & Polish
14. Add L1 counters to `routed_metrics`
15. Add L1 hit rate to progress stats and perf profile table
16. Add overflow diagnostics for L1 slot exhaustion

### Phase E: Testing
17. Verify backward compat: run existing slot-bank benchmarks with L1/L2 = 0
18. Smoke test two-level on M5 Max: `--moe-slot-bank-l1 8 --moe-slot-bank-l2 64`
19. Verify L1 hit rate > 80% on standard benchmark prompt
20. Stress test: `--moe-slot-bank-l1 2 --moe-slot-bank-l2 8` (intentionally small L1) to verify promotion path works under pressure
