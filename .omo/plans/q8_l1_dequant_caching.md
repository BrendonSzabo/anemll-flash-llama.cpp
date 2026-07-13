# L1 GPU Bank at Q8_0 — Dequant Caching Plan

## Summary

Store Q8_0 blocks in the L1 GPU bank instead of raw IQ4_NL blocks. The transform from IQ4_NL → Q8_0 happens once, at the moment expert bytes arrive in GPU VRAM before commit to the L1 slot. Q8_0 matmul kernels (already dispatched in `mmvq.cu:16`) are significantly faster than IQ4_NL matmul on NVIDIA GPUs.

**VRAM cost**: ~1.89× per expert (34 bytes/block ÷ 18 bytes/block). Bank of 8 ≈ 9 GB on GPU.

---

## Codebase Map

### Files Touched

| File | Purpose | What changes |
|------|---------|-------------|
| `ggml/src/ggml-cuda/convert.cu` | GPU kernel host | Add kernel launch wrapper, new `dequantize_block_iq4_nl` variant or repack kernel |
| `ggml/src/ggml-cuda/dequantize.cuh` | GPU kernel device | Add `iq4_nl_to_q8_0` device kernel (IQ4_NL → Q8_0 direct) |
| `ggml/src/ggml-cuda/quantize.cuh` | Quantize helpers | Reference for Q8_0 quantization math (amax→d, q=round(xi/d)) |
| `ggml/include/ggml.h` | Type enum | No change — `GGML_TYPE_Q8_0` already exists as enum value 8 |
| `ggml/src/ggml-common.h` | Block structs | No change — `block_iq4_nl` (line 436) and `block_q8_0` (line 240) already defined |
| `src/llama-context.cpp` | Core runtime | (1) L1 type override in `allocate_l1_tensors_on_gpu()` (line 1169), (2) Byte recalculation (line 1143), (3) Transform call in `l1_upload_expert_bytes()` (line 7160) |
| `src/llama-model.h` | Data structures | No struct changes needed — `quant_type` field already tracks source type |
| `src/llama-model.cpp` | Model init | Add `flash_moe_l1_dequant_q8_0` bool flag, parallel to `flash_moe_slot_bank_l1`/`l2` |
| `common/common.h` | CLI params | Add `bool moe_l1_dequant_q8_0 = false` |
| `common/arg.cpp` | CLI parsing | Add `--moe-l1-dequant-q8-0` flag |
| `ggml/src/ggml-cuda/ggml-cuda.cu` | Backend registration | Register new kernel function if needed for backend-level dispatch |

### Key Reference Locations

| What | File | Lines |
|------|------|-------|
| L1 tensor creation | `src/llama-context.cpp` | 1167–1170 |
| L1 byte calculation | `src/llama-context.cpp` | 1143 |
| L2→L1 upload (insertion point) | `src/llama-context.cpp` | 7146–7177 |
| L2→L1 promotion loop (caller) | `src/llama-context.cpp` | 7767–7807 |
| `block_q8_0` struct | `ggml/src/ggml-common.h` | 240–245 |
| `block_iq4_nl` struct | `ggml/src/ggml-common.h` | 436–441 |
| `kvalues_iq4nl` LUT | `ggml/src/ggml-common.h` | 1109–1111 |
| CPU IQ4_NL dequant | `ggml/src/ggml-quants.c` | 2710–2726 |
| CUDA IQ4_NL dequant kernel | `ggml/src/ggml-cuda/convert.cu` | ~437 (kernel) / 597 (launch) |
| Q8_1 quantize kernel (pattern) | `ggml/src/ggml-cuda/quantize.cu` | 4–48 |
| Q8_0 dequant device func | `ggml/src/ggml-cuda/dequantize.cuh` | 67–77 |
| Q8_0 matmul dispatch | `ggml/src/ggml-cuda/mmvq.cu` | 16 |
| Q8_0 vec dot impl | `ggml/src/ggml-cuda/vecdotq.cuh` | 717–732 |
| Sidecar entry struct | `src/llama-model.h` | 677–687 |
| Two-level flags in model | `src/llama-model.cpp` | 3196–3204 |
| `select_l1_slot` (LRU victim) | `src/llama-context.cpp` | 6618–6640 |
| Graph tensor substitution | `src/llama-context.cpp` | 1351–1380 |

---

## Architecture

### Data Flow

```
Sidecar SSD                    L2 Host RAM                    L1 GPU VRAM
─────────────                  ───────────                    ────────────
layer_NNN.bin                   gate_up_tensor                 l1_gate_up_tensor
  │                               │                               │
  │ pread(bytes_per_expert)       │                               │
  ├──────────────────────────────►│  IQ4_NL blocks (18B each)     │
  │                               │                               │
  │                               ├── l1_upload_expert_bytes() ──►│
  │                               │   [TRANSFORM INSERTION]       │
  │                               │                               │
  │                               │   IQ4_NL → dequant → f32      │
  │                               │         → quantize → Q8_0     │
  │                               │                               │
  │                               │   ggml_backend_tensor_set()    │
  │                               │   Q8_0 blocks (34B each)      │
  │                               ├──────────────────────────────►│
  │                               │                               │
  │                               │           ggml_graph_compute()
  │                               │           vec_dot_q8_0_q8_1 ◄─┤ L1 HIT path
```

### State Machine

```
Token arrives
  │
  ▼
reserve_expert_slot(expert_id, token_idx)
  │
  ├── L1 HIT: l1_expert_to_slot[expert] ≥ 0
  │     └── return (no work needed, Q8_0 already in L1 slot)
  │
  ├── L2 HIT, L1 MISS: expert in L2 but not L1
  │     ├── select_l1_slot() → pick victim L1 slot (LRU)
  │     ├── needs_l1_promotion = true
  │     └── commit_reserved_slot()
  │
  └── FULL MISS:
        ├── pread() from sidecar → L2 staging buffer
        ├── ggml_backend_tensor_set() → L2 tensor (IQ4_NL)
        ├── select_l1_slot() → pick victim L1 slot
        ├── needs_l1_promotion = true
        └── commit_reserved_slot()

  [Later, in install_loads()]
  ▼
l1_upload_expert_bytes()
  │
  ├── Read IQ4_NL bytes from L2 slot
  ├── IF (l2_type == IQ4_NL && l1_type == Q8_0):
  │     ├── Launch dequantize_iq4_nl_to_q8_0 kernel
  │     └── Q8_0 output written to L1 slot directly
  │   ELSE:
  │     └── Raw memcpy (existing path)
  │
  └── Update L1 slot metadata
```

---

## Implementation Steps

### Step 1: Add CLI Flag and Model Plumbing

**File**: `common/common.h` (add param), `common/arg.cpp` (parse flag), `src/llama-model.h` (declare accessor), `src/llama-model.cpp` (store + expose)

**What**:
- Add `bool moe_l1_dequant_q8_0 = false` to `gpt_params` in `common/common.h` (near `moe_slot_bank_l1`/`l2`)
- Parse `--moe-l1-dequant-q8-0` (no argument flag) in `common/arg.cpp`
- Store `bool flash_moe_l1_dequant_q8_0` in `llama_model::impl` (near `flash_moe_slot_bank_l1`)
- Expose `bool flash_moe_l1_dequant_q8_0_enabled() const` accessor in `llama-model.h`
- Set it in `load_tensors()` based on params, guarded: only valid when `flash_moe_two_level` is true AND the sidecar manifest uses `IQ4_NL`

**Verification**: Build succeeds, `--moe-l1-dequant-q8-0 --help` shows the flag.

---

### Step 2: L1 Type Override in `allocate_l1_tensors_on_gpu()`

**File**: `src/llama-context.cpp`, function `allocate_l1_tensors_on_gpu()` (~line 1104)

**What**:
Change line 1169:
```cpp
// BEFORE:
return ggml_new_tensor_2d(l1_ctx, l2_template->type,
        l2_template->ne[0], (int64_t) l1_slot_count);

// AFTER:
ggml_type l1_type = l2_template->type;
if (model.flash_moe_l1_dequant_q8_0_enabled() &&
    l2_template->type == GGML_TYPE_IQ4_NL) {
    l1_type = GGML_TYPE_Q8_0;
}
return ggml_new_tensor_2d(l1_ctx, l1_type,
        l2_template->ne[0], (int64_t) l1_slot_count);
```

Also, store the L1 type decision per layer so `l1_upload_expert_bytes()` can check it. Add to `layer_state`:
```cpp
ggml_type l1_tensor_type = GGML_TYPE_COUNT;  // GGML_TYPE_Q8_0 or original
```
Set during tensor creation.

---

### Step 3: Fix L1 Byte Calculation for Q8_0

**File**: `src/llama-context.cpp`, function `allocate_l1_tensors_on_gpu()`, around line 1143

**What**:
The current code uses `entry->bytes_per_expert` which reports IQ4_NL size. Must use Q8_0 size instead when the override is active.

```cpp
// BEFORE:
layer_l1_bytes += (size_t) l1_slot_count * entry->bytes_per_expert;

// AFTER:
size_t bytes_per_expert = entry->bytes_per_expert;
if (model.flash_moe_l1_dequant_q8_0_enabled() &&
    entry->quant_type == GGML_TYPE_IQ4_NL) {
    // Q8_0: ceil_div(ne[0], QK8_0) blocks × sizeof(block_q8_0)
    const int64_t ne0 = l2_tensor ? l2_tensor->ne[0] : 0;
    const int64_t n_blocks = (ne0 + QK8_0 - 1) / QK8_0;
    bytes_per_expert = (size_t)n_blocks * sizeof(block_q8_0);
}
layer_l1_bytes += (size_t) l1_slot_count * bytes_per_expert;
```

**Rationale**: `sizeof(block_q8_0)` is a compile-time constant (34 bytes). Since `ne[0]` is always a multiple of `QK8_0` (32) for valid expert tensors, the actual expansion is `34/18 ≈ 1.889×`. The `ceil_div` guards against non-multiple edge cases.

---

### Step 4: Write the `iq4_nl_to_q8_0` CUDA Kernel

**Files**: 
- `ggml/src/ggml-cuda/dequantize.cuh` (device function)
- `ggml/src/ggml-cuda/convert.cu` (host launch wrapper)

**Kernel design** — Fused dequant + quantize, one pass:

```cuda
// DEVICE: dequantize.cuh
// For each block_iq4_nl (18 bytes, 32 values), produce block_q8_0 (34 bytes)
// Use __shared__ memory for the kvalues_iq4nl LUT (16 int8_t values)

static __global__ void iq4_nl_to_q8_0(
    const void * __restrict__ vx,   // block_iq4_nl[]
    void       * __restrict__ vy,   // block_q8_0[]
    const int64_t k                  // total values (must be % QK4_NL == 0)
) {
    const int tid = threadIdx.x;

    // Shared LUT: 16 int8_t values
    __shared__ half d;
    __shared__ int8_t shared_lut[16];  // kvalues_iq4nl
    __shared__ float block_max;

    // Load LUT once per block (16 threads needed)
    if (tid < 16) {
        shared_lut[tid] = kvalues_iq4nl[tid];
    }
    __syncthreads();

    const int64_t ib = blockIdx.x; // block index
    if (ib >= k / QK4_NL) return;

    const block_iq4_nl * x = (const block_iq4_nl *)vx;
    const ggml_half d_iq4 = x[ib].d;

    // Each thread handles 1 value (32 threads per block)
    const int iqs = tid;
    if (iqs >= QK4_NL) return;

    const uint8_t * qs = x[ib].qs;
    const int nibble_idx = iqs / 2;
    const bool hi = (iqs & 1);
    const int idx = hi ? (qs[nibble_idx] >> 4) : (qs[nibble_idx] & 0xf);

    // Dequant IQ4_NL: f32 = d * lut[idx]
    __half d_half = d_iq4;  // might need fp16→fp32 conversion
    float val = __half2float(d_half) * (float)shared_lut[idx];

    // Find block max (warp reduce)
    float abs_val = fabsf(val);
    float amax = warp_reduce_max(abs_val);

    if ((tid & 31) == 0) {
        block_max = amax;
    }
    __syncthreads();

    // Quantize to Q8_0: q = round(val / (amax / 127))
    float d_q8 = block_max / 127.0f;
    int8_t q = (int8_t)roundf(val / d_q8);

    block_q8_0 * y = (block_q8_0 *)vy;
    y[ib].qs[iqs] = q;

    // Thread 0 writes the block scale
    if (iqs == 0) {
        y[ib].d = __float2half(d_q8);
    }
}
```

**Launch configuration**: `<<<n_blocks, 32, 0, stream>>>` where `n_blocks = k / QK4_NL`.

**Host wrapper** (`convert.cu`):
```c
void iq4_nl_to_q8_0_cuda(
    const void * vx, void * vy,
    const int64_t k,
    cudaStream_t stream
) {
    const int64_t n_blocks = k / QK4_NL;
    iq4_nl_to_q8_0<<<n_blocks, 32, 0, stream>>>(vx, vy, k);
}
```

**Design decisions**:
- One thread per output quant (32 threads/block) — maps naturally to QK4_NL=32=QK8_0=32
- Shared memory for LUT avoids redundant global loads across blocks
- Warp reduce for amax within a single warp (32 threads)
- No intermediate f32 buffer allocation — output goes directly to Q8_0 in the L1 tensor

**Alternatives considered**:
1. Two separate kernels (dequant IQ4_NL → f32, then quantize f32 → Q8_0) — simpler but requires an intermediate f32 buffer (32 floats × n_blocks) in VRAM. Rejected: doubles VRAM traffic.
2. Using existing `dequantize_block_iq4_nl` + `quantize_q8_0` — no existing `quantize_q8_0` GPU kernel exists. The only GPU quantize kernel is `quantize_q8_1` which uses a different format (half2 d+s vs half d only). Would need to create `quantize_q8_0` anyway.
3. Fused kernel (selected) — one pass, no intermediates, familiar block dimensions. Best performance and minimal VRAM overhead.

---

### Step 5: Integrate Transform into `l1_upload_expert_bytes()`

**File**: `src/llama-context.cpp`, lines 7146–7177

**What**:
Replace the raw `ggml_backend_tensor_set` copy with a conditional path:

```cpp
install_metrics l1_upload_expert_bytes(
        ggml_tensor * l1_tensor,
        const llama_flash_moe_sidecar_entry * entry,
        int32_t l1_slot,
        ggml_tensor * l2_tensor,
        int32_t l2_slot) {
    install_metrics metrics;
    if (l1_tensor == nullptr || l2_tensor == nullptr || entry == nullptr) {
        return metrics;
    }

    const int64_t t_start = ggml_time_us();
    const size_t l2_bytes = entry->bytes_per_expert;
    const bool needs_dequant = (entry->quant_type == GGML_TYPE_IQ4_NL &&
                                l1_tensor->type == GGML_TYPE_Q8_0);

    const size_t l1_bytes = needs_dequant
        ? ggml_type_size(GGML_TYPE_Q8_0) * (l1_tensor->ne[0] / QK8_0)
        : l2_bytes;

    if (uint8_t * l2_base = tensor_cpu_visible_data(l2_tensor)) {
        const uint8_t * src = l2_base + size_t(l2_slot) * l2_bytes;
        if (needs_dequant) {
            staging.resize(l1_bytes);
            // CPU-side staging copy from host L2
            // Then GPU dequant from staging → l1_tensor
            std::memcpy(staging.data(), src, l2_bytes);
            ggml_backend_tensor_set(l1_tensor, staging.data(),
                size_t(l1_slot) * l1_bytes, l1_bytes);
            // TODO: replace tensor_set with kernel launch
            // iq4_nl_to_q8_0_cuda(staging.data(), l1_tensor_data + l1_slot*l1_bytes,
            //     l1_tensor->ne[0], cuda_stream);
        } else {
            staging.resize(l1_bytes);
            std::memcpy(staging.data(), src, l1_bytes);
            ggml_backend_tensor_set(l1_tensor, staging.data(),
                size_t(l1_slot) * l1_bytes, l1_bytes);
        }
    } else {
        // L2 on GPU path
        staging.resize(l2_bytes);
        ggml_backend_tensor_get(l2_tensor, staging.data(),
            size_t(l2_slot) * l2_bytes, l2_bytes);
        if (needs_dequant) {
            // Launch GPU kernel: IQ4_NL in staging → Q8_0 at L1 slot
            // iq4_nl_to_q8_0_cuda(...)
        } else {
            ggml_backend_tensor_set(l1_tensor, staging.data(),
                size_t(l1_slot) * l1_bytes, l1_bytes);
        }
    }

    metrics.upload_us += ggml_time_us() - t_start;
    metrics.install_us += ggml_time_us() - t_start;
    metrics.bytes = l1_bytes;
    return metrics;
}
```

**Open design question**: This function currently uses `ggml_backend_tensor_set` which is a backend-agnostic copy. The GPU kernel needs a CUDA stream. Options:
1. **Pull the CUDA backend pointer from l1_tensor's buffer, launch kernel directly** — coupling to CUDA but simplest
2. **Add a backend-agnostic `ggml_backend_dequant_upload()` API** — clean but over-engineered for V1
3. **Use ggml compute graph path instead** — create a temporary ggml_cgraph with just the dequant op, compute it. Idiomatic but heavy for a per-expert op.

**Recommendation for V1**: Option 1. Extract the CUDA stream from the L1 tensor's backend buffer and launch directly. Guard with `#ifdef GGML_USE_CUDA`. The Metal path can be added later; for now, Q8_0 dequant caching is CUDA-only and the flag should be ignored/disabled on Metal builds.

---

### Step 6: Update `select_routed_weight_tensor()` — No Change Needed

**File**: `src/llama-context.cpp`, around lines 1351–1380

**What**: This function already returns `state.l1_gate_up_tensor` when `two_level_enabled`. Since we changed the tensor's type during creation, ggml will see `GGML_TYPE_Q8_0` and dispatch `vec_dot_q8_0_q8_1` automatically. **No code change required.**

**Verification**: In the graph dump (`LLAMA_DEBUG=2`), the MoE matmul op should show `src0 type = Q8_0` when L1 hit.

---

### Step 7: Build System Updates

**File**: `ggml/src/ggml-cuda/CMakeLists.txt` (if needed)

**What**: If the new kernel is in a new file (e.g., `iq4_nl_to_q8_0.cu`), add to the CUDA sources list. If placed in `convert.cu` or `dequantize.cuh`, no build changes needed.

---

### Step 8: Testing Strategy

#### Unit Test (developer)
1. Generate known float values → quantize to IQ4_NL on CPU → upload to GPU
2. Run `iq4_nl_to_q8_0` kernel
3. Download Q8_0 output → dequant on CPU → compare against original floats
4. Tolerance: ±1 in Q8_0 quantization error (max ~1/127 ≈ 0.8% relative)

#### Integration Test (slot-bank)
1. Run Qwen3.5-35B-A3B with `--moe-l1-dequant-q8-0 --moe-slot-bank-l1 8 --moe-slot-bank-l2 128 --moe-topk 4 --moe-trace-harness`
2. Verify: no crashes, L1 promotions logged with Q8_0 byte counts, output text coherent
3. Compare output quality (not numerical exact match) vs. baseline IQ4_NL L1 path
4. Compare decode tok/s — expect improvement from Q8_0 matmul vs IQ4_NL matmul

#### Regression
- `--moe-mode slot-bank` without `--moe-l1-dequant-q8-0` must produce identical output to before (no behavior change when flag is off)
- Single-level slot-bank (no L1) unaffected

---

## Risk Assessment

| Risk | Severity | Mitigation |
|------|----------|------------|
| L1 VRAM out of budget | Medium | Guard: check available VRAM before allocating; Q8_0 L1 is ~2× IQ4_NL. Bank=8 → ~9 GB on a typical model. If VRAM insufficient, fall back to L1=IQ4_NL silently. |
| CUDA kernel bug causes silent quantization error | High | Unit test with known-reference comparison. Integration test with perplexity comparison. |
| `bytes_per_expert` mismatch in promotion loop | High | L1 slot offset must use Q8_0 byte stride, not IQ4_NL. Assert l1_bytes matches `ggml_nbytes(l1_tensor) / n_slots` at runtime. |
| Metal path unsupported | Low | Document limitation clearly. Guard with `#ifdef GGML_USE_CUDA`; on Metal the flag is a no-op or warning. |
| Prefill path (`load_into_slot` for prefill scratch) uses different code path | Medium | Audit `install_loads()` and `load_into_slot()` — does the prefill code path also call `l1_upload_expert_bytes()`? Yes, via the same promotion loop (line 7769). But the prefill scratch path at line 7807+ may bypass L1 entirely — verify. |

---

## Verification Checklist (Post-Implementation)

- [ ] `--moe-l1-dequant-q8-0 --help` shows flag
- [ ] With flag OFF: behavior identical to baseline (slot-bank without dequant)
- [ ] With flag ON: L1 tensor type reports `GGML_TYPE_Q8_0` in debug output
- [ ] With flag ON: `l1_upload_expert_bytes` uses Q8_0 byte stride (2× IQ4_NL)
- [ ] With flag ON and CUDA: kernel launches without errors
- [ ] Graph dump shows Q8_0 matmul for L1-hit experts
- [ ] Decode tok/s measured and compared to baseline
- [ ] Output text is coherent (3+ sentences, no garbage tokens)
- [ ] VRAM usage matches expected (within 10%)
- [ ] Multiple consecutive runs produce deterministic output (seed=0, temp=0)

---

## Commit Plan

Break into atomic commits:

1. `feat(cuda): add iq4_nl_to_q8_0 fused dequant kernel` — kernel + host wrapper + build
2. `feat(moe): add --moe-l1-dequant-q8-0 flag plumbing` — CLI, model, params
3. `feat(moe): override L1 tensor type to Q8_0 when dequant enabled` — tensor creation
4. `feat(moe): integrate IQ4_NL→Q8_0 transform in l1_upload_expert_bytes` — call site
5. `test(cuda): add iq4_nl_to_q8_0 correctness test` — unit test

---

## Related Work / References

- Q8_0 matmul dispatch: `mmvq.cu:16` — `case GGML_TYPE_Q8_0: return vec_dot_q8_0_q8_1;`
- IQ4_NL dequant kernel: `convert.cu:437` — `dequantize_block_iq4_nl`
- Q8_1 quantize pattern: `quantize.cu:4-48` — warp_reduce_max, d=amax/127 pattern
- Q8_0 block struct: `ggml-common.h:240-245` — `ggml_half d; int8_t qs[32];`
- IQ4_NL block struct: `ggml-common.h:436-441` — `ggml_half d; uint8_t qs[16];`
- kvalues_iq4nl LUT: `ggml-common.h:1109-1111` — 16 int8_t values
