# Merge Plan: `llamacpp_master/master` → `master`

**Created**: 2026-07-13
**Updated**: 2026-07-13 (Round 3 — 33 issues fixed across 3 agent reviews)
**Status**: DRAFT — DO NOT EXECUTE YET

---

## 0. Revision History

| Round | Agents | Key Changes |
|---|---|---|
| R1 (initial) | none | Deepened shallow clone, found merge base, estimated divergence |
| R2 | Momus + 2x Oracle | Found 11 critical errors — plan's 36 "conflict" files had zero overlap with actual git merge-tree output. Rewrote with actual conflict files, added ggml.h + gguf-py enum resolutions. |
| R3 | Momus + 2x Oracle | Found 33 remaining issues — 13 false positives, 4 missed files, 26 unclassified files, stale SYCL path, server architecture mismatch, API breaks. **This version fixes all 33.** |

---

## 1. Merge Summary

| Metric | Value |
|---|---|
| **Target** | Merge `remotes/llamacpp_master/master` into local `master` |
| **Merge base** | `34080727` — "hip: Avoid compiler bug in RDNA code generation during debug builds on Windows (#20655)" |
| **Fork date** | 2026-03-19 |
| **Commits on master since fork** | 18 (Anemll Flash-MoE / DeepSeek V4 / SSD streaming) |
| **Commits upstream since fork** | 1,547 |
| **Files changed on master** | 154 |
| **Files changed upstream** | 2,365 |
| **Files changed on BOTH sides** | 83 |
| **Files with actual git conflict markers** | **46 files** (verified via `git merge-tree`) |
| **Files auto-merged by git** | 37 — must still be verified for semantic correctness |

---

## 2. Critical Pre-Merge Preconditions

### 2a. Environment

```bash
# Disk: 1,547 commits + 2,365 files + 1,203 new upstream files → ≥10 GB free
git count-objects -vH

# CMake: upstream supports 3.14 to 3.28
cmake --version

# Python: upstream now requires ≥3.10 (Anemll's pyproject said ≥3.8)
python3 --version

# gguf-py installable
pip install -e gguf-py/ 2>&1 | tail -1

# Vendored deps — check for version drift
git diff remotes/llamacpp_master/master -- vendor/ --stat

# Root pyproject.toml — upstream added this with exact pins
python3 -c "import transformers; print(transformers.__version__)" 2>/dev/null
```

### 2b. Benchmark Baseline Recording (BEFORE merge)

```bash
# Record pre-merge baselines to /tmp/pre-merge-baseline.txt
QWEN35=~/Models/Qwen3.5-35B-A3B-UD-IQ2_M.gguf
SIDECAR_QWEN=~/Models/flash/qwen35

# Test 1: Stock decode
build/bin/llama-cli -m $QWEN35 -ub 1 -b 64 -ngl 99 -c 256 --seed 0 --temp 0 \
  -p "What is Apple Neural Engine?" -n 120 2>&1 | grep "llama_print_timings" >> /tmp/pre-merge-baseline.txt

# Test 2: Slot-bank decode
build/bin/llama-cli -m $QWEN35 --moe-mode slot-bank --moe-sidecar $SIDECAR_QWEN \
  --moe-slot-bank 128 --moe-topk 4 --moe-prefetch-temporal --moe-trace-harness --no-warmup \
  -ub 1 -b 64 -ngl 99 -c 256 --seed 0 --temp 0 \
  -p "What is Apple Neural Engine?" -n 120 2>&1 | grep "llama_print_timings" >> /tmp/pre-merge-baseline.txt

# Test 3: DeepSeek V4 SSD streaming (use actual model path)
```

### 2c. ISWA File Rename (BEFORE merge)

Upstream renamed `cohere2-iswa.cpp → cohere2.cpp` (~52%), `gemma2-iswa.cpp → gemma2.cpp` (~50%),
`gemma3n-iswa.cpp → gemma3n.cpp` (~64%). Anemll also creates these `*-iswa.cpp` files at the same paths.
After merge both copies will exist — a path collision git doesn't flag.

Note: Anemll has 10 ISWA files total. Only 3 have upstream path collisions. The other 7
(`gemma4-iswa.cpp`, `llama-iswa.cpp`, `mimo2-iswa.cpp`, `openai-moe-iswa.cpp`, `step35-iswa.cpp`,
and non-model ISWA files) don't exist upstream and are safe.

```bash
git mv src/models/cohere2-iswa.cpp src/models/cohere2-anemll-iswa.cpp
git mv src/models/gemma2-iswa.cpp src/models/gemma2-anemll-iswa.cpp
git mv src/models/gemma3n-iswa.cpp src/models/gemma3n-anemll-iswa.cpp
# Update src/CMakeLists.txt references
git add src/CMakeLists.txt
git commit -m "refactor: rename ISWA model files to avoid upstream path collision"
```

### 2d. Deletion Audit

```bash
git diff --diff-filter=D remotes/llamacpp_master/master...master --name-only
# json-partial.cpp/h, regex-partial.cpp/h — Anemll's CMakeLists.txt lists them,
# but after Tier 1 accept-upstream they won't be compiled. No other Anemll code uses them. SAFE.
```

### 2e. Deprecated API Audit

```bash
git grep -n "llama_new_context_with_model\|llama_load_model_from_file" -- src/ tools/ common/
# If matches: migrate to llama_init_from_model(), llama_model_load_from_file()
```

### 2f. Backup

```bash
git push origin master
git branch master-pre-merge-20260713
git merge-base master remotes/llamacpp_master/master  # must be 34080727
```

---

## 3. Actual Merge Conflicts — 46 Files with Tier Assignments

Every file below produces `<<<<<<< .our` in `git merge-tree`. No false positives.

### Tier 1: Accept Upstream (9 files)

| File | Notes |
|---|---|
| `ggml/src/ggml-cann/ggml-cann.cpp` | ~7 Anemll lines, accept upstream CANN changes |
| `ggml/src/ggml-cpu/arch/x86/quants.c` | ~4 Anemll lines, accept upstream quant additions |
| `ggml/src/ggml-cpu/ggml-cpu.c` | ~68 Anemll lines. Accept upstream; verify Anemll ops survive auto-merge in ggml.c |
| `ggml/src/ggml-cuda/common.cuh` | ~21 Anemll lines. Upstream CUDA refactoring. Anemll's `ggml-cuda-moe-graph.cuh` may depend — verify compilation post-merge |
| `ggml/src/ggml-cuda/convert.cu` | ~67 Anemll lines, accept upstream |
| `ggml/src/ggml-vulkan/ggml-vulkan.cpp` | ~7 Anemll lines, accept upstream |
| `ggml/include/ggml-sycl.h` | **Path**: upstream moved from `ggml/src/ggml-sycl.h` to `ggml/include/ggml-sycl.h` |
| `src/llama-arch.cpp` | ~138 Anemll lines. Accept upstream; Anemll arch additions are in llama-arch.h |
| `src/llama-arch.h` | ~37 Anemll lines. Accept upstream; verify Anemll model architectures survive |

### Tier 2: Preserve Anemll (9 files)

| File | Anemll Δ | Strategy |
|---|---|---|
| `common/speculative.cpp` | +6 (n_batch safety guard) | Keep Anemll. Simple guard. |
| `ggml/src/ggml-cpu/ops.h` | +6 (DSV4 forward decls) | Keep Anemll. Merge both sides' declarations (complementary). |
| `src/llama-memory-hybrid-iswa.cpp` | +905 | Keep Anemll. Core ISWA memory hybrid — upstream changes minor. |
| `src/llama-context.h` | +46/-3 | Keep Anemll. Flash-MoE context extensions. |
| `src/llama-vocab.cpp` | +13 | Keep Anemll. Vocab extensions. |
| `src/models/models.h` | +15 | Keep Anemll. Model architecture registrations. |
| `tools/server/server-task.cpp` | +261/-4 | Keep Anemll. Flash-MoE server task handling. |
| `tools/server/server-task.h` | +14/-6 | Keep Anemll. |
| `src/llama-sampler.cpp` | ~3 | Keep Anemll, VERIFY API. Upstream restructured sampling (chain-based). Post-merge: audit `llama_sampler_chain` usage. |

### Tier 3: Manual Merge (28 files)

| # | File | Severity | Notes |
|---|---|---|---|
| 1 | **`ggml/include/ggml.h`** | **🔴** | Enum: upstream Q1_0=41,Q2_0=42 vs Anemll RESERVED_41=41,F8_E4M3=42. See §4. |
| 2 | **`gguf-py/gguf/constants.py`** | **🔴** | Python enum: both added DEEPSEEK4. Remove Anemll's duplicate. Keep upstream's. Union tensor lists. Verify MINIMAXM2 (no underscore) survives. See §4b. |
| 3 | **`src/llama-context.cpp`** | **🔴** | Anemll ~11,700 lines. Preserve Flash-MoE; accept upstream context changes. |
| 4 | **`src/models/deepseek4.cpp`** | **🔴** | ADD/ADD — both created ~2,000 lines. Keep Anemll's; port Lightning Indexer calls. |
| 5 | **`src/llama.cpp`** | 🔴 | Central file. |
| 6 | **`include/llama.h`** | 🔴 | Public API. Deprecated: `llama_new_context_with_model→llama_init_from_model`, `llama_load_model_from_file→llama_model_load_from_file`. Sampling restructured to chain-based. Migrate Anemll code. |
| 7 | **`CMakeLists.txt`** (root) | 🔴 | Preserve `LLAMA_FLASH_MOE_GPU_BANK`. |
| 8 | **`src/CMakeLists.txt`** | 🔴 | ISWA paths, Flash-MoE sources, tool targets. |
| 9 | **`src/llama-model-loader.cpp`** | 🔴 | **Was missing from prior plans.** Anemll +567 lines. Upstream added `gguf_init_from_file_ptr()`. Touches model loading for every feature. |
| 10 | `ggml/src/ggml.c` | 🟡 | Both added new ops. |
| 11 | `ggml/src/ggml-cuda/ggml-cuda.cu` | 🟡 | Upstream +2,111/-2,174. Anemll ~80. |
| 12-16 | `ggml/src/ggml-metal/ggml-metal-*.{cpp,h,m,metal}` (5 files) | 🟡 | Anemll MoE kernels. Keep Anemll shaders. |
| 17-22 | `src/llama-{model,graph,model,graph,hparams,kv-cache}.{cpp,h}` (6 files) | 🟡 | Core model infrastructure. |
| 23 | `src/models/qwen35moe.cpp` | 🟡 | |
| 24-25 | `tools/server/server-{common,context}.cpp` (2 files) | 🟡 | Anemll server extensions. |
| 26 | `tools/cli/cli.cpp` | 🟡 | Anemll +710 lines (Flash-MoE flags). |
| 27 | `tools/llama-bench/llama-bench.cpp` | 🟡 | |
| 28-30 | `common/{arg,chat,common}.cpp` (3 files) | 🟡 | Anemll arg.cpp +390 lines (parse_nonnegative_k_value, Flash-MoE flags). |

**Count**: 9 + 9 + 28 = **46** ✓

---

## 4. ggml.h Enum Resolution

**Conflict**: Both sides extended `ggml_type` enum:

```
MERGE BASE:   GGML_TYPE_COUNT = 41
UPSTREAM:     GGML_TYPE_Q1_0 = 41, GGML_TYPE_Q2_0 = 42, GGML_TYPE_COUNT = 43
ANEMLL:       GGML_TYPE_RESERVED_41 = 41, GGML_TYPE_F8_E4M3_B128 = 42, GGML_TYPE_COUNT = 43
```

**Resolution**:
```c
GGML_TYPE_Q1_0          = 41,  // upstream
GGML_TYPE_Q2_0          = 42,  // upstream
GGML_TYPE_COUNT         = 43,  // bumped
GGML_TYPE_RESERVED_41   = 44,  // Anemll — moved
GGML_TYPE_F8_E4M3_B128 = 45,  // Anemll — moved
// GGML_TYPE_COUNT updated to 46
```

Verify: `grep -n "GGML_TYPE_" ggml/include/ggml.h | grep "= "` (all unique).

## 4b. gguf-py/gguf/constants.py Resolution

Both Anemll and upstream independently added `MODEL_ARCH.DEEPSEEK4 = auto()`.
Python `auto()` enums reject duplicates → `TypeError` on import.

**Resolution**: Remove Anemll's duplicate `DEEPSEEK4`. Keep upstream's.
Anemll has NO `GTMDENSE` arch (removed — doesn't exist).
Verify `MODEL_ARCH.MINIMAXM2` survives (note: MINIMAXM2, no underscore after MINIMAX).

**Tensor lists**: Both sides have `MODEL_ARCH.DEEPSEEK4: [...]` — take the UNION.
Upstream-only tensors: ATTN_SINKS, ATTN_KV_NORM, ATTN_COMPRESSOR_WKV/WGATE,
INDEXER_COMPRESSOR_WKV/WGATE, HC_HEAD_FN/BASE/SCALE, HC_FFN_FN/SCALE, HC_ATTN_FN.
Anemll-only tensors: OUTPUT_HC_BASE/FN/SCALE, HC_ATTN_BASE/SCALE, HC_FFN_BASE,
ATTN_COMPRESSOR_KV/GATE, INDEXER_COMPRESSOR_KV/GATE, FFN_UP_SHEXP, ATTN_KV_A_NORM.

All tensors from both sides must be present in the unified list.

Verify: `python3 -c "from gguf.constants import MODEL_ARCH; print(MODEL_ARCH.DEEPSEEK4, MODEL_ARCH.MINIMAXM2)"` — must succeed.

---

## 5. Post-Merge Auto-Merge Verification

37 files auto-merged. Verify these critical ones before building:

```bash
git grep "GGML_OP_DSV4_" ggml/include/ggml.h                                    # DSV4 ops survived
git grep "moe-mode\|moe-sidecar\|moe-slot-bank" common/arg.cpp                  # Flash-MoE flags
git grep "flash_moe\|sidecar\|slot.bank" src/llama-model-loader.cpp             # Model loading
git grep "deepseek4\|DSV4" src/models/models.h                                   # Model arch reg
git grep "GGML_COMMON_DECL\|typedef.*ggml" ggml/src/ggml-common.h               # Shared types
git grep -n "llama_new_context_with_model\|llama_load_model_from_file" -- src/ tools/ common/  # Deprecated APIs
```

---

## 6. Server Architecture — Complete Restructure

**Not just a "webui → ui rename."** Upstream completely refactored the server:

- Split `server.cpp` → `main.cpp` + `server-chat.cpp/h` + `server-schema.cpp/h` +
  `server-stream.cpp/h` + `server-tools.cpp/h` (9 NEW source files)
- Moved web UI: `tools/server/webui/` (Anemll's Node.js frontend) deleted upstream;
  replaced with `tools/ui/` (different tech stack)
- `webui/`, `public_simplechat/`, `themes/` will be orphaned after merge

### After merge, before build:

```bash
# Archive orphaned web directories
mkdir -p archive/
test -d tools/server/webui && mv tools/server/webui archive/
test -d tools/server/public_simplechat && mv tools/server/public_simplechat archive/
test -d tools/server/themes && mv tools/server/themes archive/

# Verify new upstream server files exist
ls tools/server/main.cpp tools/server/server-chat.cpp tools/server/server-schema.cpp \
   tools/server/server-stream.cpp tools/server/server-tools.cpp

# Port Anemll's Flash-MoE flags and slot-bank logic into new server source files
# Fix path references (ONLY literal paths, NOT variable names like params.webui):
git grep -l "tools/server/webui/" tools/server/ src/ | xargs sed -i 's|tools/server/webui/|tools/ui/|g'
```

---

## 7. Step-by-Step Execution

### Phase 1: Pre-Merge (15 min)

```bash
# 1. Preconditions
cmake --version && python3 --version

# 2. Benchmark baselines (§2b)

# 3. Fetch
git fetch remotes/llamacpp_master

# 4. ISWA rename (§2c)
git mv src/models/cohere2-iswa.cpp src/models/cohere2-anemll-iswa.cpp
git mv src/models/gemma2-iswa.cpp src/models/gemma2-anemll-iswa.cpp
git mv src/models/gemma3n-iswa.cpp src/models/gemma3n-anemll-iswa.cpp
# Edit src/CMakeLists.txt: replace old names with new names
git add src/CMakeLists.txt
git commit -m "refactor: rename ISWA model files to avoid upstream path collision"

# 5. Deprecated API audit (§2e)
git grep -n "llama_new_context_with_model\|llama_load_model_from_file" -- src/ tools/ common/

# 6. Backup
git branch master-pre-merge-20260713 && git push origin master

# 7. Verify merge base
git merge-base master remotes/llamacpp_master/master  # must be 34080727
```

### Phase 2: Merge (30-60 min)

```bash
# 8. Execute
git merge --no-ff --log remotes/llamacpp_master/master

# 9. Verify conflict count
git diff --name-only --diff-filter=U  # must be 46
```

#### 9a. Tier 1 (accept upstream):
```bash
git checkout --theirs ggml/src/ggml-cann/ggml-cann.cpp ggml/src/ggml-cpu/arch/x86/quants.c \
  ggml/src/ggml-cpu/ggml-cpu.c ggml/src/ggml-cuda/common.cuh ggml/src/ggml-cuda/convert.cu \
  ggml/src/ggml-vulkan/ggml-vulkan.cpp ggml/include/ggml-sycl.h \
  src/llama-arch.cpp src/llama-arch.h
git add ggml/src/ggml-cann/ggml-cann.cpp ggml/src/ggml-cpu/arch/x86/quants.c \
  ggml/src/ggml-cpu/ggml-cpu.c ggml/src/ggml-cuda/common.cuh ggml/src/ggml-cuda/convert.cu \
  ggml/src/ggml-vulkan/ggml-vulkan.cpp ggml/include/ggml-sycl.h \
  src/llama-arch.cpp src/llama-arch.h
```

#### 9b. Tier 2 (keep Anemll):
```bash
git checkout --ours common/speculative.cpp ggml/src/ggml-cpu/ops.h \
  src/llama-memory-hybrid-iswa.cpp src/llama-context.h src/llama-vocab.cpp \
  src/models/models.h tools/server/server-task.cpp tools/server/server-task.h \
  src/llama-sampler.cpp
git add common/speculative.cpp ggml/src/ggml-cpu/ops.h \
  src/llama-memory-hybrid-iswa.cpp src/llama-context.h src/llama-vocab.cpp \
  src/models/models.h tools/server/server-task.cpp tools/server/server-task.h \
  src/llama-sampler.cpp
```

#### 9c. Tier 3 (manual — 28 files, resolve in priority order):

1. `ggml/include/ggml.h` (§4 — enum values first)
2. `gguf-py/gguf/constants.py` (§4b — Python enum)
3. `include/llama.h` (check deprecated APIs)
4. `CMakeLists.txt` + `src/CMakeLists.txt` (§8)
5. `ggml/src/ggml.c`
6. `src/llama.cpp`
7. `src/llama-context.cpp`
8. `src/models/deepseek4.cpp` (ADD/ADD — keep Anemll, port Lightning Indexer)
9. `src/llama-model-loader.cpp` (567 Anemll lines + upstream gguf_init_from_file_ptr)
10. `src/llama-model.cpp`
11-28. Remaining files in any order.

### Phase 3: Post-Merge Fixes (30-60 min)

```bash
# 10. Restore CMake targets (§8)
# In CMakeLists.txt: re-add option(LLAMA_FLASH_MOE_GPU_BANK ...)
# In tools/CMakeLists.txt: re-add add_subdirectory(flashmoe-expert-bench) etc.

# 11. Server restructure (§6)
mkdir -p archive/
test -d tools/server/webui && mv tools/server/webui archive/
test -d tools/server/public_simplechat && mv tools/server/public_simplechat archive/
test -d tools/server/themes && mv tools/server/themes archive/

# 12. conversion/ package check
git grep -n "import.*convert\|from.*convert" tools/flashmoe-sidecar/

# 13. Auto-merge verification (§5)
# Run grep checks from §5.

# 14. AGENTS.md
git checkout master -- AGENTS.md && git add AGENTS.md

# 15. CUDA MoE graph
grep -rn "ggml_cuda_moe_graph" src/ ggml/src/ggml-cuda/
```

### Phase 4: Build (10-20 min)

```bash
# 16. Verify CMake
grep "LLAMA_FLASH_MOE_GPU_BANK" CMakeLists.txt

# 17. Build CUDA
cmake -B build -DGGML_CUDA=ON -DLLAMA_FLASH_MOE_GPU_BANK=ON
cmake --build build --config Release -j

# 18. Build Metal
cmake -B build-metal -DGGML_METAL=ON -DLLAMA_FLASH_MOE_GPU_BANK=ON
cmake --build build-metal --config Release -j

# Common failures: missing LLAMA_FLASH_MOE_GPU_BANK, undefined GGML_OP_DSV4_*,
# duplicate *.cpp from ISWA, sampling API signature mismatches,
# deprecated llama_new_context_with_model/llama_load_model_from_file,
# ggml-cuda-moe-graph.cuh compilation errors
```

### Phase 5: Verify (30-60 min)

```bash
# 19. Unit tests
ctest --test-dir build --output-on-failure

# 20. GGUF Python
python3 -c "from gguf.constants import MODEL_ARCH; print(MODEL_ARCH.DEEPSEEK4, MODEL_ARCH.MINIMAXM2)"

# 21. Smoke tests
QWEN35=~/Models/Qwen3.5-35B-A3B-UD-IQ2_M.gguf
SIDECAR_QWEN=~/Models/flash/qwen35

build/bin/llama-cli -m $QWEN35 -ub 1 -b 64 -ngl 99 -c 256 --seed 0 --temp 0 \
  -p "What is Apple Neural Engine?" -n 20

build/bin/llama-cli -m $QWEN35 --moe-mode slot-bank --moe-sidecar $SIDECAR_QWEN \
  --moe-slot-bank 32 --moe-topk 4 --moe-prefetch-temporal --moe-trace-harness --no-warmup \
  -ub 1 -b 64 -ngl 99 -c 256 --seed 0 --temp 0 \
  -p "What is Apple Neural Engine?" -n 20

build/bin/llama-cli --help | grep "moe-mode\|moe-sidecar\|moe-slot-bank"

# Metal smoke
build-metal/bin/llama-cli -m $QWEN35 -n 10 -p "test" 2>&1 | head -5

# Server startup
build/bin/llama-server -m $QWEN35 --port 18080 &
sleep 5 && curl -s http://localhost:18080/health && echo "OK"
kill %1

# 22. Benchmark regression (compare against /tmp/pre-merge-baseline.txt)
# ≥90% stock, ≥85% slot-bank, ≥80% DeepSeek V4

# 23. Output quality
build/bin/llama-cli -m $QWEN35 --seed 42 --temp 0 \
  -p "Explain Apple Neural Engine" -n 200 2>/dev/null > /tmp/post-merge.txt
# Compare with pre-merge output
```

### Phase 6: Finalize

```bash
# 24. Verify merge parentage
git log --oneline --graph -5

# 25. Commit
git commit -m "merge: sync with upstream llama.cpp master (2026-07-13)

Merge 1,547 upstream commits into Anemll Flash-MoE fork.
Resolved 46 conflict files (9 Tier 1, 9 Tier 2, 28 Tier 3).
Fixed ggml.h enum collision, gguf-py DEEPSEEK4 duplicate.
Renamed ISWA files to avoid upstream path collision.
Restored LLAMA_FLASH_MOE_GPU_BANK. Archived orphaned webui/.
Migrated deprecated llama.h APIs. Kept AGENTS.md."

# 26. Push
git push origin master
```

---

## 8. CMake Preservation Checklist

- [ ] `option(LLAMA_FLASH_MOE_GPU_BANK ...)` in root `CMakeLists.txt`
- [ ] `add_compile_definitions(LLAMA_FLASH_MOE_GPU_BANK)` when ON
- [ ] Flash-MoE sources in `src/CMakeLists.txt`: `llama-kv-cache-iswa.cpp`, `llama-memory-hybrid-iswa.cpp`, `models/*-anemll-iswa.cpp`, `llama-moe-cuda-graph.cpp`
- [ ] Tools in `tools/CMakeLists.txt`: `flashmoe-expert-bench`, `flashmoe-state-probe`
- [ ] Tests in `tests/CMakeLists.txt`: `test-flashmoe-split-repack.cpp`

---

## 9. Risk Assessment

| Risk | Severity | Mitigation |
|---|---|---|
| ggml.h enum collision | Critical | §4 |
| gguf-py DEEPSEEK4 duplicate | Critical | §4b |
| llama.h API deprecations | High | §2e + §5 |
| ISWA path collision | High | §2c |
| CMake targets dropped | High | §8 |
| Server architecture mismatch | High | §6 |
| deepseek4.cpp ADD/ADD | High | Tier 3 #4 |
| CUDA MoE graph breakage | Medium | §3 Tier 1 check |
| Metal runtime errors | Medium | Phase 5 Metal smoke |
| Sampling API migration | Medium | Tier 2 + §5 audit |

---

## 10. Rollback

```bash
# PRIMARY (mid-merge)
git merge --abort

# SECONDARY (committed but broken)
git reset --hard master-pre-merge-20260713

# TERTIARY (origin pushed)
git push origin +master-pre-merge-20260713:master --force
```

---

## 11. Time Estimates

| Phase | Time |
|---|---|
| Tier 1 (9 files) | 5 min |
| Tier 2 (9 files) | 15 min |
| Tier 3 (28 files) | 3-8 hours |
| Pre-merge setup | 15 min |
| Post-merge fixes | 30-60 min |
| Build + compile | 30-60 min |
| Verification | 30-60 min |
| **Total** | **5-12 hours** |

---

## Appendix: Full 46 Conflict Files by Tier

```
# Tier 1 (git checkout --theirs):
ggml/src/ggml-cann/ggml-cann.cpp
ggml/src/ggml-cpu/arch/x86/quants.c
ggml/src/ggml-cpu/ggml-cpu.c
ggml/src/ggml-cuda/common.cuh
ggml/src/ggml-cuda/convert.cu
ggml/src/ggml-vulkan/ggml-vulkan.cpp
ggml/include/ggml-sycl.h
src/llama-arch.cpp
src/llama-arch.h

# Tier 2 (git checkout --ours):
common/speculative.cpp
ggml/src/ggml-cpu/ops.h
src/llama-memory-hybrid-iswa.cpp
src/llama-context.h
src/llama-vocab.cpp
src/models/models.h
tools/server/server-task.cpp
tools/server/server-task.h
src/llama-sampler.cpp

# Tier 3 (manual merge):
ggml/include/ggml.h
gguf-py/gguf/constants.py
src/llama-context.cpp
src/models/deepseek4.cpp
src/llama.cpp
include/llama.h
CMakeLists.txt
src/CMakeLists.txt
src/llama-model-loader.cpp
ggml/src/ggml.c
ggml/src/ggml-cuda/ggml-cuda.cu
ggml/src/ggml-metal/ggml-metal-ops.cpp
ggml/src/ggml-metal/ggml-metal.metal
ggml/src/ggml-metal/ggml-metal-device.cpp
ggml/src/ggml-metal/ggml-metal-device.h
ggml/src/ggml-metal/ggml-metal-device.m
src/llama-model.cpp
src/llama-graph.cpp
src/llama-graph.h
src/llama-model.h
src/llama-hparams.h
src/llama-kv-cache.cpp
src/models/qwen35moe.cpp
tools/server/server-common.cpp
tools/server/server-context.cpp
tools/cli/cli.cpp
tools/llama-bench/llama-bench.cpp
common/arg.cpp
common/chat.cpp
common/common.cpp
```
