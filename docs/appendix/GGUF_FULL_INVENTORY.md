# Excalibur GGUF Model Specification: `Qwen4-35B-A3B` (`UD-Q8_K_XL`)

> **Target Architecture**: `general.architecture = "qwen4exp"` (40-layer hybrid Gated DeltaNet + QSA Sparse GQA MoE with 4-stream Low-Rank Hyper-Connections, Layer-1 20.27 GiB N-Gram PLE, 1-layer NextN/MTP Draft Block, and `qwen3vl_merger` Vision Projector)
>
> **Verification Method**: Every byte count, tensor shape, file offset, metadata value, and struct layout in this specification was programmatically verified against the exact GGUF dumps from `$MODEL_DIR/UD-Q8_K_XL/` and cross-checked against upstream `llama.cpp` (`qwen4exp.cpp`, `llama-model-loader.cpp`, `llama-vocab.cpp`, `ggml.h`, `ggml-common.h`) and legacy reference-runtime split scripts (`qwen4_split_gguf.py`, `qwen4_mtp_rt.py`). Zero figures are estimated.

---

## Executive Highlights for Excalibur Engineering

1. **Despite the `UD-Q8_K_XL` name, there are ZERO K-quants or I-quants in the model.** `general.file_type = 7` (`MOSTLY_Q8_0`). Across all 912 tensors (`shard1` + `shard2`), 31 MTP sidecar tensors, and 334 `mmproj` tensors, **only four `ggml_type` encodings exist**: `Q8_0` (`8`), `BF16` (`30`), `F32` (`0`), and a single 64 KiB `F16` (`1`) tensor (`blk.1.ple_conv1d.weight`). Excalibur needs zero `Q4_K`/`Q6_K`/`Q8_K`/`IQ*` kernels to run `UD-Q8_K_XL` at 100% fidelity.
2. **Canonical 2-Shard Upstream Layout (`shard1` + `shard2`)**:
   - `shard1` (`40,530,169,952` B, `911` tensors) holds **all 40 trunk layers (`blk.0..39`)**, **the in-file MTP draft block (`blk.40.*`, 30 tensors)**, and **all global trunk weights** (`token_embd`, `output`, `output_hc_{norm,down,up}`).
   - `shard2` (`21,760,487,616` B, `1` tensor) holds **only** `per_layer_token_embd.weight` (`Q8_0`, `[128, 160003584]`, `21,760,487,424` B = `20.2660 GiB`) plus a 192-byte GGUF header.
3. **4 Fused Tensor Families in Canonical `shard1`**: Upstream `llama.cpp`/Unsloth converter merges 4 output-row (`ne[1]`) pairs in `shard1` (`hc_attn_down_inject`, `hc_ffn_down_inject`, `attn_qkv_gate`, `ssm_beta_alpha`). Both `llama.cpp` (`llama-model-loader.cpp:778-835`) and legacy splitters (`qwen4_split_gguf.py`) split them via **zero-copy byte-range slices along `ne[1]`**. Excalibur's packer can either slice them directly from `shard1` or execute fused `down+inject` / `qkv+gate` / `beta+alpha` GEMVs directly.
4. **100% Uniform `Q8_0` Routed Experts in Trunk**: All `40` trunk layers store `ffn_gate_exps`, `ffn_up_exps`, and `ffn_down_exps` (unfused, 3 tensors/layer) strictly in `Q8_0`. One single expert `(gate + up + down)` is exactly **`3,342,336` bytes (`3,264.00 KiB` = `3.1875 MiB`)** across every trunk layer (`816.00 MiB`/layer for 256 experts; `31.8750 GiB` total across 40 layers). Note that `blk.40` (MTP) inside `shard1` stores its 256 experts in **`BF16`** (`6.00 MiB`/expert, `1,536.00 MiB` total), which Excalibur's packer can optionally quantize to `Q8_0` (`816.00 MiB`) to save `720.00 MiB`.
5. **Tiny Dense VRAM Footprint (`3.76–4.36 GiB`)**: All dense trunk weights (`blk.0..39` dense + `output_hc_*` + `output.weight`) total **`4,034,925,056` B (`3,848.00 MiB` = `3.7578 GiB`)** when `token_embd.weight` (`515.31 MiB`) is host-gathered from RAM (or **`4.2611 GiB`** with `token_embd` on GPU; **`4.3614 GiB`** also adding `blk.40` MTP dense). On a **16 GiB** GPU (`16,384 MiB`), **`11.64–12.63 GiB`** remains for KV cache (only 10 trunk QSA layers have KV caches!), constant 63.09 MiB recurrent state, and a large VRAM hot-expert cache (**`3,274` production auto-fit hot-expert slots** in M10.4 Tier-512K `--kv int8` with `MtpDrafter` + `0` permanent slot loss under `M8.1-Vision`).

---

## 1. Files, Shards & Artifact Provenance

### 1.1 Exact On-Disk File Inventory (`$MODEL_DIR/UD-Q8_K_XL/`)

Every GGUF file has **zero inter-tensor alignment gaps and zero trailing bytes** (`data_start + sum(tensor_bytes) == file_size` to the exact byte, as every tensor size is an exact multiple of GGUF's 32-byte alignment):

| Tag | Relative Path under `$MODEL_DIR/UD-Q8_K_XL/` | Role & Provenance | Exact File Size (B) | Header + Meta (`data_start`, B) | Tensor Payload (`sum(n_bytes)`, B) | Payload (MiB / GiB) | Tensors | KVs |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`shard1`** | `Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf` | **Canonical Upstream Split 0/2** (Unsloth): Trunk `blk.0..39` + MTP `blk.40` + Globals | `40,530,169,952` | `11,006,560` | `40,519,163,392` | `38,642.09` / `37.7364` | `911` | `70` |
| **`shard2`** | `Qwen4-35B-A3B-UD-Q8_K_XL-00002-of-00002.gguf` | **Canonical Upstream Split 1/2** (Unsloth): `per_layer_token_embd.weight` only | `21,760,487,616` | `192` | `21,760,487,424` | `20,752.42` / `20.2660` | `1` | `3` |
| **`shard1+2`** | *(Logical Combined Canonical Model)* | **Complete `llama.cpp` / Excalibur Canonical Input** | `62,290,657,568` | `11,006,752` | `62,279,650,816` | `59,394.50` / `58.0024` | `912` | `70` |
| **`mmproj`** | `mmproj-BF16.gguf` | **Canonical Vision Projector** (Unsloth `clip` / `qwen3vl_merger`) | `902,822,144` | `19,776` | `902,802,368` | `860.98` / `0.8408` | `334` | `28` |
| **`trunk40`** | `trunk40-UD-Q8_K_XL.gguf` | *Reference-runtime derived* 40-layer unmerged trunk view (`qwen4_split_gguf.py` on `shard1`) | `38,811,802,752` | `11,012,736` | `38,800,790,016` | `37,003.32` / `36.1361` | `1,021` | `66` |
| **`mtpq8`** | `mtp-bf16/mtp-q8_0.gguf` | *Reference-runtime derived* standalone MTP GGUF from base BF16 HF `mtp.*` tensors (`q8_0` experts) | `962,348,928` | `2,944` | `962,345,984` | `917.76` / `0.8963` | `31` | `5` |
| *(`mtp-rt`)* | `mtp-rt/{dense.bin,experts.bin}` | *Reference-runtime derived* raw runtime MTP pack (`69,106,688` B dense + `855,638,016` B experts) | `924,744,704` | *(text manifest)* | `924,744,704` | `881.91` / `0.8612` | *(29+256)* | — |

### 1.2 Which Files `llama.cpp` Loads vs Legacy Splitter Transformations

1. **Canonical Upstream Files (upstream `llama.cpp` & Excalibur Source of Truth)**:
   - `Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf` (`shard1`) + `Qwen4-35B-A3B-UD-Q8_K_XL-00002-of-00002.gguf` (`shard2`) form a standard 2-part GGUF (`split.count = 2`, `split.tensors.count = 912`). Passing `-m ...-00001-of-00002.gguf` to `llama.cpp` automatically discovers shard 2 and loads all 40 trunk layers, the `blk.40` MTP speculative draft head, and the 20.27 GiB PLE table.
   - `mmproj-BF16.gguf` is the standard upstream multimodal vision encoder + projector loaded via `--mmproj`.

2. **Exact Transformation Performed by Legacy `qwen4_split_gguf.py` (`shard1` -> `trunk40`)**:
   The legacy reference runtime could not ingest `llama.cpp`'s 41-block merged-tensor GGUF directly. Running `qwen4_split_gguf.py` on `shard1` (recorded in `trunk40-UD-Q8_K_XL.gguf.prepared.json`) performed four exact transformations:
   - **Stripped `blk.40.*` (MTP)**: Removed all 30 `blk.40.*` tensors (`1,718,373,376` bytes: `40,519,163,392 - 1,718,373,376 = 38,800,790,016` bytes — matching `trunk40`'s exact tensor byte sum!).
   - **Omitted `per_layer_token_embd.weight`**: Kept PLE out of `trunk40`; the legacy reference runtime reads PLE separately via `--ple-gguf ...-00002-of-00002.gguf`.
   - **Rewrote Metadata (`70 -> 66` KVs)**: Changed `qwen4exp.block_count` from `41` to `40`; deleted `qwen4exp.nextn_predict_layers`; truncated `qwen4exp.attention.recurrent_layers` and `qwen4exp.attention.compress_ratios` from 41 elements to 40; and deleted `split.no`, `split.count`, `split.tensors.count`.
   - **Zero-Copy Row-Split 4 Fused 2D Tensor Families along `ne[1]`**: Because `Q8_0` and `BF16` block strictly along `ne[0]`, each row along `ne[1]` is self-contained. Both `qwen4_split_gguf.py` (offline into `trunk40`) and `llama.cpp` (`llama-model-loader.cpp:778-835`, zero-copy in-memory at load time) split:

| Canonical `shard1` Fused Tensor | Layers | Type | Fused Shape `[ne0, ne1]` | First Slice (`rows 0 .. R1-1`) | Second Slice (`rows R1 .. ne1-1`) | Byte Split (`First + Second = Total`) |
| :--- | :---: | :---: | :---: | :--- | :--- | :--- |
| `blk.N.hc_attn_down_inject.weight` | `0..39` (40) | `Q8_0` | `[8192, 260]` | `blk.N.hc_attn_down.weight` `[8192, 256]` | `blk.N.hc_attn_inject.weight` `[8192, 4]` | `2,228,224 + 34,816 = 2,263,040` B |
| `blk.N.hc_ffn_down_inject.weight` | `0..39` (40) | `Q8_0` | `[8192, 260]` | `blk.N.hc_ffn_down.weight` `[8192, 256]` | `blk.N.hc_ffn_inject.weight` `[8192, 4]` | `2,228,224 + 34,816 = 2,263,040` B |
| `blk.N.attn_qkv_gate.weight` | Recurrent (30) | `BF16` | `[2048, 12288]` | `blk.N.attn_qkv.weight` `[2048, 8192]` | `blk.N.attn_gate.weight` `[2048, 4096]` | `33,554,432 + 16,777,216 = 50,331,648` B |
| `blk.N.ssm_beta_alpha.weight` | Recurrent (30) | `Q8_0` | `[2048, 64]` | `blk.N.ssm_beta.weight` `[2048, 32]` | `blk.N.ssm_alpha.weight` `[2048, 32]` | `69,632 + 69,632 = 139,264` B |

   *Note*: Tensor count arithmetic: `911 (shard1) - 30 (blk.40) + 40 + 40 + 30 + 30 = 1,021` tensors in `trunk40`. In `llama.cpp`, `blk.40.hc_{attn,ffn}_down_inject.weight` (`BF16`, `[8192, 260]`, `4,259,840` B) is also split by the same loader rule into `[8192, 256]` (`4,194,304` B) + `[8192, 4]` (`65,536` B).

3. **Critical Provenance Warning on `mtp-bf16/mtp-q8_0.gguf` vs `shard1` `blk.40`**:
   - `mtp-bf16/mtp-q8_0.gguf` (`mtpq8`) records `<runtime>.mtp.source = "Qwen/Qwen3.8-Flash-Next BF16 checkpoint, mtp.* tensors"` — it was exported by the legacy reference runtime from a **separate base BF16 HuggingFace checkpoint** (33 safetensors shards), whereas `shard1` **already includes `blk.40.*`** from the exact same trunk checkpoint!
   - **Recommendation for Excalibur**: Pack `blk.40.*` directly from canonical `shard1` (ignoring `trunk40`, `mtp-bf16`, and `mtp-rt`), and optionally quantize `blk.40.ffn_{gate,up,down}_exps.weight` from `BF16` (`1,536.00 MiB`) to `Q8_0` (`816.00 MiB`) during Excalibur's offline pack step for a higher speculative acceptance rate and `720.00 MiB` lower memory footprint.

---

## 2. Complete GGUF Hyperparameters (`*.kv.txt`)

### 2.1 General, Quantization & Split Metadata (`shard1` & `shard2`)

| GGUF Key | Type | `shard1` Value | `shard2` Value | `trunk40` Value | Notes |
| :--- | :---: | :--- | :--- | :--- | :--- |
| `GGUF.version` | `UINT32` | `3` | `3` | `3` | Little-endian GGUF v3, default 32-byte alignment |
| `GGUF.tensor_count` | `UINT64` | `911` | `1` | `1021` | `911 + 1 = 912` canonical tensors |
| `GGUF.kv_count` | `UINT64` | `70` | `3` | `66` | `shard2` carries only `split.*` KVs |
| `general.architecture` | `STRING` | `"qwen4exp"` | — | `"qwen4exp"` | Maps to `LLM_ARCH_QWEN4EXP` in `llama.cpp` |
| `general.type` | `STRING` | `"model"` | — | `"model"` | Main causal LM |
| `general.name` | `STRING` | `"Qwen4-35B-A3B"` | — | `"Qwen4-35B-A3B"` | ~35B total params (+20.5B PLE table), ~3B active |
| `general.size_label` | `STRING` | `"256x23B"` | — | `"256x23B"` | Unsloth converter MoE size label |
| `general.license` | `STRING` | `"apache-2.0"` | — | `"apache-2.0"` | License |
| `general.quantized_by` | `STRING` | `"Unsloth"` | — | `"Unsloth"` | Quantizer author |
| `general.repo_url` | `STRING` | `"https://huggingface.co/unsloth"` | — | `"https://huggingface.co/unsloth"` | Upstream source |
| `general.tags` | `ARRAY/STRING` | `["unsloth"]` | — | `["unsloth"]` | Model tags |
| `general.sampling.top_k` | `INT32` | `20` | — | `20` | Recommended default `top_k` |
| `general.sampling.top_p` | `FLOAT32` | `0.95` (`0.949999988...`) | — | `0.95` | Recommended default `top_p` |
| `general.sampling.temp` | `FLOAT32` | `1.0` | — | `1.0` | Recommended default temperature |
| `general.quantization_version` | `UINT32` | `2` | — | `2` | GGML quant format version 2 |
| `general.file_type` | `UINT32` | `7` (`MOSTLY_Q8_0`) | — | `7` (`MOSTLY_Q8_0`) | `LlamaFileType.MOSTLY_Q8_0 = 7` |
| `quantize.imatrix.file` | `STRING` | `"Qwen4-35B-A3B-GGUF/imatrix_unsloth.gguf"` | — | *(same)* | Calibration imatrix source |
| `quantize.imatrix.dataset` | `STRING` | `"unsloth_calibration_Qwen4-35B-A3B.txt"` | — | *(same)* | Calibration dataset |
| `quantize.imatrix.entries_count` | `UINT32` | `632` | — | `632` | Imatrix tensor entries |
| `quantize.imatrix.chunks_count` | `UINT32` | `93` | — | `93` | Calibration chunks |
| `split.no` | `UINT16` | `0` | `1` | *(removed)* | 0-indexed shard ID |
| `split.count` | `UINT16` | `2` | `2` | *(removed)* | Total shard count |
| `split.tensors.count` | `INT32` | `912` | `912` | *(removed)* | Total tensors across both shards |

### 2.2 Core `qwen4exp.*` Architectural Hyperparameters

| GGUF Key | Type | Value (`shard1`) | Architectural Meaning & Execution Semantics (`qwen4exp.cpp`) |
| :--- | :---: | :--- | :--- |
| **Trunk & MoE Topology** | | | |
| `qwen4exp.block_count` | `UINT32` | `41` (`40` in `trunk40`) | Total blocks including NextN/MTP (`n_layer_trunk = 41 - 1 = 40`, indices `0..39`; MTP is `blk.40`) |
| `qwen4exp.nextn_predict_layers` | `UINT32` | `1` *(absent in `trunk40`)* | Number of trailing Multi-Token Prediction (NextN) blocks (`blk.40`) |
| `qwen4exp.context_length` | `UINT32` | `1048576` (1M) | Native maximum context length (`1,048,576` tokens) |
| `qwen4exp.embedding_length` | `UINT32` | `2048` | Base hidden dimension `n_embd = 2048` (note: residual stream is `4 × 2048 = 8192` via HC!) |
| *(feed_forward_length)* | — | *(absent)* | Not present: every single layer (`0..40`) is MoE (`256` routed + `1` gated shared expert); zero dense FFN layers |
| `qwen4exp.expert_count` | `UINT32` | `256` | Routed experts per layer (`n_expert = 256`) |
| `qwen4exp.expert_used_count` | `UINT32` | `8` | Top-K active routed experts per token (`n_expert_used = 8`), **softmax** gating, normalized over selected top-8 (`norm_w = true`) |
| `qwen4exp.expert_feed_forward_length` | `UINT32` | `512` | Per-expert SwiGLU intermediate size (`n_ff_exp = 512`) |
| `qwen4exp.expert_shared_feed_forward_length` | `UINT32` | `512` | Shared SwiGLU expert intermediate size (`n_ff_shexp = 512`), gated by `sigmoid(ffn_gate_inp_shexp · x)` |
| **Full-Attention (QSA) & RoPE** | | | |
| `qwen4exp.full_attention_interval` | `UINT32` | `4` | Every 4th trunk layer (`(il + 1) % 4 == 0`: layers `3, 7, 11, ..., 39`) is Full-Attention; others are Recurrent |
| `qwen4exp.attention.recurrent_layers` | `ARRAY/BOOL` | Length `41`: `true` except indices `3,7,11,15,19,23,27,31,35,39,40` (`false`) | Explicit per-layer flag (`true` = GDN Recurrent `30` layers; `false` = QSA Full-Attention `10` trunk + `1` MTP) |
| `qwen4exp.attention.head_count` | `UINT32` | `16` | Query attention heads (`n_head = 16`) |
| `qwen4exp.attention.head_count_kv` | `UINT32` | `2` | KV attention heads (`n_head_kv = 2`, 8:1 GQA ratio) |
| `qwen4exp.attention.key_length` | `UINT32` | `256` | Head dim `d_k = 256` (`n_head * d_k = 4096 = 2 * n_embd`; `n_head_kv * d_k = 512`). Note: `attn_q` projects to `2 * 4096 = 8192` (`[Q_h (256) \| Gate_h (256)]` interleaved per head!), post-gated by `sigmoid(gate)` |
| `qwen4exp.attention.value_length` | `UINT32` | `256` | Head dim `d_v = 256` (`n_head_kv * d_v = 512`) |
| `qwen4exp.attention.layer_norm_rms_epsilon` | `FLOAT32` | `1e-6` (`9.999999974752427e-07`) | RMSNorm $\epsilon$ across all norms (HC norms, Q/K norms, indexer norms, SSM norm, PLE norms, NextN norms). **Important**: Gemma-style `(1 + w)` offsets are **already pre-folded** into all GGUF norm weights! |
| `qwen4exp.rope.dimension_count` | `UINT32` | `64` | Partial rotary dimension (`n_rot = 64` out of `256` Q/K head dims, and `64` out of `128` QSA indexer dims) |
| `qwen4exp.rope.dimension_sections` | `ARRAY/INT32` | `[11, 11, 10, 0]` | IMRoPE / M-RoPE 3D section pairs (`2 * (11 + 11 + 10 + 0) = 64` rotated dims for `[temporal, height, width, 0]`) |
| `qwen4exp.rope.freq_base` | `FLOAT32` | `10000000.0` (`1e7`) | RoPE $\theta = 10,000,000.0$ |
| **QSA Block-Pooled Lightning Indexer** | | | |
| `qwen4exp.attention.indexer.head_count` | `UINT32` | `4` | Indexer query heads (`n_idx_h = 4`; indexer key is 1 shared head, `128` dims) |
| `qwen4exp.attention.indexer.key_length` | `UINT32` | `128` | Indexer head dim (`idx_dim = 128`: `q_proj` is `2048 -> 512`, `k_proj` is `2048 -> 128`) |
| `qwen4exp.attention.indexer.top_k` | `UINT32` | `2048` | Token budget selected by QSA (`2048 / 4 = 512` top pools of 4 cells + incomplete tail of up to `3` cells = up to `2051` cells, padded to `2304` for 256-tile FlashAttention; full causal when visible cells $\le 2048$) |
| `qwen4exp.attention.compress_ratios` | `ARRAY/INT32` | Length `41`: `0` on recurrent (`30`), `4` on QSA (`3,7,...,39,40`) | QSA key-pooling block size `kpool = 4` on every Full-Attention layer (`0` on GDN layers). Raw indexer keys of 4 consecutive tokens are mean-pooled, RMSNormed (`indexer.k_norm`), and IMRoPE-rotated to the block's first member position, then scored by $\frac{1}{\sqrt{128}} \sum_{h=0}^{3} \text{ReLU}(q_h \cdot k_{\text{pool}})$ |
| **Recurrent / Gated DeltaNet (`ssm.*`)** | | | |
| `qwen4exp.ssm.conv_kernel` | `UINT32` | `4` | Causal depthwise 1D conv kernel width `d_conv = 4` (state keeps `3` trailing columns per sequence) |
| `qwen4exp.ssm.state_size` | `UINT32` | `128` | Per-head state dimension `head_k_dim = head_v_dim = 128` |
| `qwen4exp.ssm.group_count` | `UINT32` | `16` | Key/Query head groups `n_k_heads = 16` (`key_dim = 16 * 128 = 2048`) |
| `qwen4exp.ssm.time_step_rank` | `UINT32` | `32` | Value heads `n_v_heads = 32` (`2:1` V-to-QK head repeat; `value_dim = 32 * 128 = 4096`) |
| `qwen4exp.ssm.inner_size` | `UINT32` | `4096` | Total value width `d_inner = 4096` (`conv_dim = 2 * key_dim + value_dim = 8192`). **Crucial difference vs Qwen3.5**: `build_norm_gated` uses **`sigmoid(z)`** (not `silu(z)`) to gate `rms_norm(delta_out, ssm_norm)`! |
| **4-Stream Low-Rank Hyper-Connections (`hyper_connection.*`)** | | | |
| `qwen4exp.hyper_connection.count` | `UINT32` | `4` | Parallel residual streams `hc = 4` (`hc_dim = 4 * 2048 = 8192`; residual tensor shape `[2048, 4, T]`) |
| `qwen4exp.hyper_connection.low_rank` | `UINT32` | `256` | Low-rank bottleneck `hc_lr = 256` replacing pre-attn, pre-FFN, and final output LayerNorms: `xn = rms_norm_per_stream(x) * w_norm`; `lo = silu((w_down · xn) / 4)`; `gate = sigmoid(w_up · lo)`; `mixed = mean_streams(xn * gate)` (`[2048, T]`); `inject = 2 * sigmoid((w_inject · xn) / 4)` (`[4, T]`); `res_new[s] = res[s] + inject[s] * block_out` |
| **Per-Layer N-Gram Hash Embedding (`ple.*`)** | | | |
| `qwen4exp.ple.layers` | `ARRAY/INT32` | `[1]` | **Only Layer 1 (`blk.1`)** executes PLE injection (must be a recurrent layer) |
| `qwen4exp.ple.ngram_size` | `UINT32` | `3` | Hashes 2-grams (`n=2`) and 3-grams (`n=3`), AND sets dilated conv dilation = `3` |
| `qwen4exp.ple.heads_per_ngram` | `UINT32` | `8` | `8` hash heads for 2-grams (`h = 0..7`) + `8` hash heads for 3-grams (`h = 8..15`) = **`16` total heads** |
| `qwen4exp.embedding_length_per_layer_input` | `UINT32` | `128` | Row width `ple_head_dim = 128` (`16 heads * 128 = 2048` concatenated embedding width per token) |
| `qwen4exp.ple.conv_kernel` | `UINT32` | `4` | Depthwise causal dilated 1D conv kernel `K = 4`, dilation `D = 3` (history window = `(4 - 1) * 3 = 9` tokens over `hc_dim = 8192` channels) |
| `qwen4exp.ple.eos_token_id` | `UINT32` | `248044` | `<|endoftext|>` resets predecessor n-gram context (**NOTE**: `248044`, NOT `tokenizer.ggml.eos_token_id = 248046` `<|im_end|>`) |
| `qwen4exp.ple.image_token_id` | `UINT32` | `248056` | `<|image_pad|>` stand-in token ID hashed for vision embedding positions |
| `qwen4exp.ple.layer_multipliers` | `ARRAY/UINT64` | `[23703573157769, 20109073645365, 8052911324071]` | 64-bit unsigned multipliers `[m0, m1, m2]` for `[tok(t), tok(t-1), tok(t-2)]` |
| `qwen4exp.ple.head_offsets` | `ARRAY/UINT64` | `[0, 10000019, 20000098, 30000201, 40000322, 50000461, 60000602, 70000771, 80000960, 90001183, 100001412, 110001659, 120001912, 130002173, 140002444, 150002747]` | Exact starting row in `per_layer_token_embd.weight` for each of the 16 prime-sized hash tables (`offset[h] == sum_{k<h} vocab_size[k]`) |
| `qwen4exp.ple.head_vocab_sizes` | `ARRAY/UINT64` | `[10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189, 10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339]` | 16 distinct primes $\approx 10^7$; sum = `160,003,086` active rows (tensor `ne[1] = 160,003,584`, padded by `498` rows to a multiple of `512`) |

#### Exact Host-Side PLE Hash & Layer-1 Injection Equations (`qwen4exp.cpp:2436-2815`)
For token position $t$ with window $\text{ctx}[0] = \text{tok}(t)$, and for $s \in \{1, 2\}$, $\text{ctx}[s] = \text{tok}(t-s)$ unless any predecessor at distance $\le s$ is missing or equals `248044` (`ple.eos_token_id`), which cuts $\text{ctx}[s]$ (and older) to `248044`:
$$\text{mixed}_n = \bigoplus_{j=0}^{n-1} \left(\text{uint64}(\text{ctx}[j]) \times m_j \pmod{2^{64}}\right), \quad n \in \{2, 3\}$$
$$\text{row}_{h} = \left(\text{mixed}_n \bmod \text{vocab\_size}[h]\right) + \text{offset}[h], \quad h = 8(n-2) + g,\; g \in \{0..7\}$$
Gathering those 16 `Q8_0` rows (`16 × 136 = 2,176` B/token) dequantizes to $e \in \mathbb{R}^{2048}$. At the entry of `blk.1` (before `hc_attn_mix`), given 4-stream residual $H \in \mathbb{R}^{2048 \times 4}$:
1. $v = W_{\text{ple\_value}} e \in \mathbb{R}^{2048}$; $k_s = \text{RMSNorm}( (W_{\text{ple\_key}} e)_s ) \odot \gamma_{\text{norm\_key}, s}$; $q_s = \text{RMSNorm}(H_s) \odot \gamma_{\text{norm\_query}, s}$ for stream $s \in \{0..3\}$.
2. $u_s = \frac{1}{\sqrt{2048}} \langle k_s, q_s \rangle$; signed-sqrt gate $g_s = \sigma\!\left(\text{sgn}(u_s)\sqrt{\max(|u_s|, 10^{-6})}\right)$.
3. $G_s = g_s \cdot v \in \mathbb{R}^{2048}$; $N_s = \text{RMSNorm}(G_s) \odot \gamma_{\text{norm\_conv}, s}$; $C = \text{SiLU}(\text{DilatedCausalConv1D}_{K=4, D=3}(N, W_{\text{ple\_conv1d}}))$; $H \leftarrow H + G + C$.

### 2.3 Tokenizer & Special Tokens (`tokenizer.*`)

| GGUF Key | Type | Value | Implementation Details (`llama-vocab.cpp:2532-2537`) |
| :--- | :---: | :--- | :--- |
| `tokenizer.ggml.model` | `STRING` | `"gpt2"` | Byte-level BPE / Tiktoken vocabulary |
| `tokenizer.ggml.pre` | `STRING` | `"qwen4"` | Maps to `LLAMA_VOCAB_PRE_TYPE_QWEN35` regex **with `ignore_merges = true` and `clean_spaces = false`** (tiktoken rank matching!) |
| `tokenizer.ggml.tokens` | `ARRAY/STRING` | `248,320` entries | `first5 = ["!", "\"", "#", "$", "%"]`; token `188` = `'Ā'` (NUL byte `0x00`) |
| `tokenizer.ggml.token_type` | `ARRAY/INT32` | `248,320` entries | `{1 (NORMAL): 248,044 [0..248043], 3 (CONTROL): 33 [248044..248076], 5 (UNUSED): 243 [248077..248319]}` |
| `tokenizer.ggml.merges` | `ARRAY/STRING` | `247,587` entries | Stored in GGUF, though `qwen4` pre-type sets `ignore_merges = true` |
| `tokenizer.ggml.eos_token_id` | `UINT32` | `248046` | `<|im_end|>` (generation stop token) |
| `tokenizer.ggml.padding_token_id` | `UINT32` | `248044` | `<|endoftext|>` (also `qwen4exp.ple.eos_token_id`) |
| `tokenizer.ggml.add_bos_token` | `BOOL` | `false` | No BOS token prepended |
| `tokenizer.ggml.add_eos_token` | `BOOL` | `false` | No automatic EOS appended |
| `tokenizer.ggml.clean_spaces` | `BOOL` | `false` | Preserve exact spacing on detokenization |
| `tokenizer.chat_template` | `STRING` | `11,373` chars | Prepends `<|im_start|>system\nReasoning effort is set to <xhigh\|high\|low\|off>.<|im_end|>\n`; assistant turns always wrap reasoning in `<think>...</think>` (when `effort == 'off'`, generation prompt emits `<|im_start|>assistant\n<think></think>`) |

- **Pre-tokenizer Regex (`LLAMA_VOCAB_PRE_TYPE_QWEN35`)**:
  ```regex
  (?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
  ```
- **Complete Table of All 33 Control Tokens (`type = 3`, IDs `248044..248076`) & Unused Tail (`type = 5`)**:
  - `248044`: `<|endoftext|>` (Pad / PLE EOS) | `248045`: `<|im_start|>` | `248046`: `<|im_end|>` (EOS)
  - `248047`: `<|object_ref_start|>` | `248048`: `<|object_ref_end|>` | `248049`: `<|box_start|>` | `248050`: `<|box_end|>` | `248051`: `<|quad_start|>` | `248052`: `<|quad_end|>`
  - `248053`: `<|vision_start|>` | `248054`: `<|vision_end|>` | `248055`: `<|vision_pad|>` | `248056`: `<|image_pad|>` (PLE image token) | `248057`: `<|video_pad|>`
  - `248058`: `<tool_call>` | `248059`: `</tool_call>` | `248060`: `<|fim_prefix|>` | `248061`: `<|fim_middle|>` | `248062`: `<|fim_suffix|>` | `248063`: `<|fim_pad|>` | `248064`: `<|repo_name|>` | `248065`: `<|file_sep|>` | `248066`: `<tool_response>` | `248067`: `</tool_response>`
  - `248068`: `<think>` | `248069`: `</think>`
  - `248070`: `<|audio_start|>` | `248071`: `<|audio_end|>` | `248072`: `<tts_pad>` | `248073`: `<tts_text_bos>` | `248074`: `<tts_text_eod>` | `248075`: `<tts_text_bos_single>` | `248076`: `<|audio_pad|>`
  - `248077..248319` (`243` tokens, `type = 5`): `"[PAD248077]"` through `"[PAD248319]"` (pads `n_vocab` to `248,320 = 970 × 256`).

### 2.4 Multimodal Vision Projector (`mmproj.kv.txt`) & Standalone MTP Sidecar (`mtpq8.kv.txt`)

- **`mmproj-BF16.gguf` (28 KVs)**: `general.architecture = "clip"`, `general.type = "mmproj"`, `general.name = "Qwen4-35B-A3B"`, `general.size_label = "447M"`, `general.file_type = 32` (`MOSTLY_BF16`), `clip.has_vision_encoder = true`, `clip.projector_type = "qwen3vl_merger"`, `clip.use_gelu = true`, `clip.vision.block_count = 27`, `clip.vision.embedding_length = 1152`, `clip.vision.feed_forward_length = 4304`, `clip.vision.attention.head_count = 16` (`head_dim = 72`), `clip.vision.attention.layer_norm_epsilon = 1e-6`, `clip.vision.image_size = 768`, `clip.vision.patch_size = 16` (dual conv3d temporal patch weights `v.patch_embd.weight` & `v.patch_embd.weight.1`), `clip.vision.spatial_merge_size = 2` (`2×2` patches merged: `4 × 1152 = 4608 -> 4608 -> 2048`), `clip.vision.projection_dim = 2048`, `clip.vision.image_mean = [0.5, 0.5, 0.5]`, `clip.vision.image_std = [0.5, 0.5, 0.5]`, `clip.vision.is_deepstack_layers = [false × 27]`.
- **`mtp-bf16/mtp-q8_0.gguf` (5 KVs)**: `general.architecture = "qwen4exp-mtp"`, `<runtime>.mtp.source = "Qwen/Qwen3.8-Flash-Next BF16 checkpoint, mtp.* tensors"`, `<runtime>.mtp.source_sha256 = "a5981230...5a536cc1d"`, `<runtime>.mtp.expert_format = "q8_0"`, `<runtime>.mtp.expert_quantizer = "ggml reference"`.

---

## 3. Exact 40-Layer Trunk (+ `blk.40` MTP) Architecture Map

The 40-layer trunk follows a strict **3 : 1 repeating cycle (`[GDN, GDN, GDN, QSA] × 10`)**, with two special cases:
- **Layer `1` (`blk.1`)** is a GDN Recurrent layer augmented with the **6 PLE projection/norm/conv tensors** (`+42,106,880` B).
- **Layer `40` (`blk.40`)** is the **1-layer NextN / MTP speculative draft block**, which uses a **QSA Full-Attention + MoE** block (`compress_ratio = 4`) plus **6 `nextn.*` fusion/head tensors**, with all 256 MTP routed experts stored in `BF16` inside `shard1`.

| Layer Index(es) | Count | Block Variant | `recurrent` | `compress_ratio` | `is_ple` | Tensors (`shard1` / Split) | Dense Bytes / Layer | Routed Expert Bytes / Layer | Total Bytes / Layer |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | ---: | ---: | ---: |
| `0, 2` | `2` | **Recurrent (GDN)** + HC + MoE | `true` | `0` | `false` | `21` / `25` | `88,756,992` (`84.645 MiB`) | `855,638,016` (`816.000 MiB`) | `944,395,008` (`900.645 MiB`) |
| **`1`** | **`1`** | **Recurrent (GDN) + PLE** + HC + MoE | `true` | `0` | **`true`** | **`27` / `31`** | **`130,863,872` (`124.802 MiB`)** | `855,638,016` (`816.000 MiB`) | **`986,501,888` (`940.802 MiB`)** |
| **`3`** | **`1`** | **Full-Attention (QSA)** + HC + MoE | `false` | `4` | `false` | `24` / `26` | `78,527,488` (`74.890 MiB`) | `855,638,016` (`816.000 MiB`) | `934,165,504` (`890.890 MiB`) |
| `4, 5, 6` | `3` | **Recurrent (GDN)** + HC + MoE | `true` | `0` | `false` | `21` / `25` | `88,756,992` (`84.645 MiB`) | `855,638,016` (`816.000 MiB`) | `944,395,008` (`900.645 MiB`) |
| **`7`** | **`1`** | **Full-Attention (QSA)** + HC + MoE | `false` | `4` | `false` | `24` / `26` | `78,527,488` (`74.890 MiB`) | `855,638,016` (`816.000 MiB`) | `934,165,504` (`890.890 MiB`) |
| `8, 9, 10` | `3` | **Recurrent (GDN)** + HC + MoE | `true` | `0` | `false` | `21` / `25` | `88,756,992` (`84.645 MiB`) | `855,638,016` (`816.000 MiB`) | `944,395,008` (`900.645 MiB`) |
| **`11`** | **`1`** | **Full-Attention (QSA)** + HC + MoE | `false` | `4` | `false` | `24` / `26` | `78,527,488` (`74.890 MiB`) | `855,638,016` (`816.000 MiB`) | `934,165,504` (`890.890 MiB`) |
| `12, 13, 14` | `3` | **Recurrent (GDN)** + HC + MoE | `true` | `0` | `false` | `21` / `25` | `88,756,992` (`84.645 MiB`) | `855,638,016` (`816.000 MiB`) | `944,395,008` (`900.645 MiB`) |
| **`15`** | **`1`** | **Full-Attention (QSA)** + HC + MoE | `false` | `4` | `false` | `24` / `26` | `78,527,488` (`74.890 MiB`) | `855,638,016` (`816.000 MiB`) | `934,165,504` (`890.890 MiB`) |
| `16, 17, 18` | `3` | **Recurrent (GDN)** + HC + MoE | `true` | `0` | `false` | `21` / `25` | `88,756,992` (`84.645 MiB`) | `855,638,016` (`816.000 MiB`) | `944,395,008` (`900.645 MiB`) |
| **`19`** | **`1`** | **Full-Attention (QSA)** + HC + MoE | `false` | `4` | `false` | `24` / `26` | `78,527,488` (`74.890 MiB`) | `855,638,016` (`816.000 MiB`) | `934,165,504` (`890.890 MiB`) |
| `20, 21, 22` | `3` | **Recurrent (GDN)** + HC + MoE | `true` | `0` | `false` | `21` / `25` | `88,756,992` (`84.645 MiB`) | `855,638,016` (`816.000 MiB`) | `944,395,008` (`900.645 MiB`) |
| **`23`** | **`1`** | **Full-Attention (QSA)** + HC + MoE | `false` | `4` | `false` | `24` / `26` | `78,527,488` (`74.890 MiB`) | `855,638,016` (`816.000 MiB`) | `934,165,504` (`890.890 MiB`) |
| `24, 25, 26` | `3` | **Recurrent (GDN)** + HC + MoE | `true` | `0` | `false` | `21` / `25` | `88,756,992` (`84.645 MiB`) | `855,638,016` (`816.000 MiB`) | `944,395,008` (`900.645 MiB`) |
| **`27`** | **`1`** | **Full-Attention (QSA)** + HC + MoE | `false` | `4` | `false` | `24` / `26` | `78,527,488` (`74.890 MiB`) | `855,638,016` (`816.000 MiB`) | `934,165,504` (`890.890 MiB`) |
| `28, 29, 30` | `3` | **Recurrent (GDN)** + HC + MoE | `true` | `0` | `false` | `21` / `25` | `88,756,992` (`84.645 MiB`) | `855,638,016` (`816.000 MiB`) | `944,395,008` (`900.645 MiB`) |
| **`31`** | **`1`** | **Full-Attention (QSA)** + HC + MoE | `false` | `4` | `false` | `24` / `26` | `78,527,488` (`74.890 MiB`) | `855,638,016` (`816.000 MiB`) | `934,165,504` (`890.890 MiB`) |
| `32, 33, 34` | `3` | **Recurrent (GDN)** + HC + MoE | `true` | `0` | `false` | `21` / `25` | `88,756,992` (`84.645 MiB`) | `855,638,016` (`816.000 MiB`) | `944,395,008` (`900.645 MiB`) |
| **`35`** | **`1`** | **Full-Attention (QSA)** + HC + MoE | `false` | `4` | `false` | `24` / `26` | `78,527,488` (`74.890 MiB`) | `855,638,016` (`816.000 MiB`) | `934,165,504` (`890.890 MiB`) |
| `36, 37, 38` | `3` | **Recurrent (GDN)** + HC + MoE | `true` | `0` | `false` | `21` / `25` | `88,756,992` (`84.645 MiB`) | `855,638,016` (`816.000 MiB`) | `944,395,008` (`900.645 MiB`) |
| **`39`** | **`1`** | **Full-Attention (QSA)** + HC + MoE | `false` | `4` | `false` | `24` / `26` | `78,527,488` (`74.890 MiB`) | `855,638,016` (`816.000 MiB`) | `934,165,504` (`890.890 MiB`) |
| **Trunk Subtotal** | **`40`** | **30 GDN (1 w/ PLE) + 10 QSA** | `30 T / 10 F` | `30×0, 10×4` | `blk.1` | **`876` / `1,016`** | **`3,490,091,520` (`3,328.41 MiB`)** | **`34,225,520,640` (`32,640.00 MiB`)** | **`37,715,612,160` (`35,968.41 MiB`)** |
| **`40` (MTP)** | **`1`** | **MTP Draft: Full-Attn (QSA) + NextN + BF16 MoE** | `false` | `4` | `false` | **`30` / `32`** | **`107,760,640` (`102.77 MiB`)** | **`1,610,612,736` (`1,536.00 MiB`)** | **`1,718,373,376` (`1,638.77 MiB`)** |

- **Exact Trunk Index Sets**:
  - **30 Recurrent (GDN) Layers**: `{0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, 16, 17, 18, 20, 21, 22, 24, 25, 26, 28, 29, 30, 32, 33, 34, 36, 37, 38}` (`blk.1` also has PLE).
  - **10 Trunk Full-Attention (QSA) Layers**: `{3, 7, 11, 15, 19, 23, 27, 31, 35, 39}` (`+ blk.40` for MTP).

---

## 4. Complete Per-Layer & Global Tensor Specification Tables

> **GGML Shape Convention**: All shapes `[ne0, ne1, ...]` are in **GGML order**, where `ne0` is the contiguous innermost (row) dimension in memory (`nb[0] = type_size` per block of `blck_size` elements along `ne0`). For a 2D weight `[in_dim, out_dim]`, `ggml_mul_mat(W, x)` contracts along `ne0 = in_dim` and produces `ne1 = out_dim` outputs.
>
> **Zero Layer-to-Layer Quant Variance**: Across all 40 trunk layers (`0..39`), every single tensor template uses **one single invariant `ggml_type`** (no mixed-layer quant overrides exist anywhere in `UD-Q8_K_XL`).

### 4.1 Representative Recurrent / Gated DeltaNet Layer (`blk.N`, 30 Layers; + PLE on `blk.1`)

| Canonical `shard1` Tensor Template | Logical Split View(s) (`llama.cpp` / `trunk40`) | Shape `[ne0, ne1, ...]` | Quant (`0..39`) | `n_elements` | Exact Bytes (`n_bytes`) | Role in Computation |
| :--- | :--- | :--- | :---: | ---: | ---: | :--- |
| **Pre-Token-Mixer Hyper-Connection (HC)** | | | | | | |
| `blk.N.hc_attn_norm.weight` | *(same, reshaped `[2048, 4]`)* | `[8192]` | `F32` | `8,192` | `32,768` | Grouped RMSNorm $\gamma$ (`1+w` pre-folded) over 4 streams |
| `blk.N.hc_attn_down_inject.weight` | `hc_attn_down` `[8192, 256]` (`2,228,224` B)<br>`hc_attn_inject` `[8192, 4]` (`34,816` B) | `[8192, 260]` | `Q8_0` | `2,129,920` | `2,263,040` | Rows `0..255`: low-rank down-proj; Rows `256..259`: 4-stream post-inject weights |
| `blk.N.hc_attn_up.weight` | *(same)* | `[256, 8192]` | `BF16` | `2,097,152` | `4,194,304` | Low-rank up-proj `256 -> 8192` before sigmoid stream gate |
| **Gated DeltaNet (GDN) Linear Attention** | | | | | | |
| `blk.N.attn_qkv_gate.weight` | `attn_qkv` `[2048, 8192]` (`33,554,432` B)<br>`attn_gate` `[2048, 4096]` (`16,777,216` B) | `[2048, 12288]` | `BF16` | `25,165,824` | `50,331,648` | Rows `0..8191`: `[Q(2048) \| K(2048) \| V(4096)]`; Rows `8192..12287`: output gate `z(4096)` |
| `blk.N.ssm_beta_alpha.weight` | `ssm_beta` `[2048, 32]` (`69,632` B)<br>`ssm_alpha` `[2048, 32]` (`69,632` B) | `[2048, 64]` | `Q8_0` | `131,072` | `139,264` | Rows `0..31`: $\beta$ (`sigmoid`); Rows `32..63`: $\alpha$ (`softplus(alpha + dt_bias) * ssm_a`) |
| `blk.N.ssm_conv1d.weight` | *(same)* | `[4, 8192]` | `F32` | `32,768` | `131,072` | Causal depthwise 1D conv (`K=4`) over `8192` QKV channels, followed by `SiLU` & Q/K L2-norm |
| `blk.N.ssm_dt.bias` | *(same)* | `[32]` | `F32` | `32` | `128` | Per-V-head $\Delta t$ bias added to $\alpha$ before `softplus` |
| `blk.N.ssm_a` | *(same)* | `[32]` | `F32` | `32` | `128` | Pre-exponentiated $-\exp(A_{\log})$ decay factor per V-head |
| `blk.N.ssm_norm.weight` | *(same)* | `[128]` | `F32` | `128` | `512` | Per-V-head (`128`-dim) RMSNorm weight, gated by **`sigmoid(z)`** |
| `blk.N.ssm_out.weight` | *(same)* | `[4096, 2048]` | `BF16` | `8,388,608` | `16,777,216` | Output projection `4096 -> 2048` into `hc_combine` |
| **Pre-FFN Hyper-Connection (HC)** | | | | | | |
| `blk.N.hc_ffn_norm.weight` | *(same, reshaped `[2048, 4]`)* | `[8192]` | `F32` | `8,192` | `32,768` | Grouped RMSNorm $\gamma$ over 4 streams before MoE |
| `blk.N.hc_ffn_down_inject.weight` | `hc_ffn_down` `[8192, 256]` (`2,228,224` B)<br>`hc_ffn_inject` `[8192, 4]` (`34,816` B) | `[8192, 260]` | `Q8_0` | `2,129,920` | `2,263,040` | Rows `0..255`: low-rank down-proj; Rows `256..259`: 4-stream post-FFN inject |
| `blk.N.hc_ffn_up.weight` | *(same)* | `[256, 8192]` | `BF16` | `2,097,152` | `4,194,304` | Low-rank up-proj `256 -> 8192` |
| **MoE Router + Shared Expert (Dense)** | | | | | | |
| `blk.N.ffn_gate_inp.weight` | *(same; exact BF16 bits stored in F32)* | `[2048, 256]` | `F32` | `524,288` | `2,097,152` | Softmax router over 256 experts (`llama.cpp` loads as `BF16` via `TENSOR_BF16_IF_EXACT`, halving bandwidth to `1.0 MiB`/layer!) |
| `blk.N.ffn_gate_inp_shexp.weight` | *(same)* | `[2048]` | `F32` | `2,048` | `8,192` | Scalar sigmoid gate vector `2048 -> 1` for shared expert |
| `blk.N.ffn_gate_shexp.weight` | *(same)* | `[2048, 512]` | `BF16` | `1,048,576` | `2,097,152` | Shared expert SwiGLU gate projection |
| `blk.N.ffn_up_shexp.weight` | *(same)* | `[2048, 512]` | `BF16` | `1,048,576` | `2,097,152` | Shared expert SwiGLU up projection |
| `blk.N.ffn_down_shexp.weight` | *(same)* | `[512, 2048]` | `BF16` | `1,048,576` | `2,097,152` | Shared expert SwiGLU down projection |
| **Routed Experts (256 Experts, Top-8 Active)** | | | | | | |
| `blk.N.ffn_gate_exps.weight` | *(same, unfused)* | `[2048, 512, 256]` | `Q8_0` | `268,435,456` | `285,212,672` | `1,114,112` B/expert (`1,088 KiB`): SwiGLU gate per expert |
| `blk.N.ffn_up_exps.weight` | *(same, unfused)* | `[2048, 512, 256]` | `Q8_0` | `268,435,456` | `285,212,672` | `1,114,112` B/expert (`1,088 KiB`): SwiGLU up per expert |
| `blk.N.ffn_down_exps.weight` | *(same, unfused)* | `[512, 2048, 256]` | `Q8_0` | `268,435,456` | `285,212,672` | `1,114,112` B/expert (`1,088 KiB`): SwiGLU down per expert |
| **Standard GDN Layer Total (`21` tensors)** | *(25 split tensors)* | — | — | **`842,000,704`** | **`944,395,008`** | **`88,756,992` B (`84.645 MiB`) dense + `855,638,016` B (`816.000 MiB`) experts** |
| **Layer `1` (`blk.1`) PLE Extra Tensors (+6)** | | | | | | |
| `blk.1.ple_key.weight` | *(only in `blk.1`)* | `[2048, 8192]` | `BF16` | `16,777,216` | `33,554,432` | Projects `2048`-dim gathered PLE n-gram vector to 4 streams (`8192`) |
| `blk.1.ple_value.weight` | *(only in `blk.1`)* | `[2048, 2048]` | `BF16` | `4,194,304` | `8,388,608` | Projects `2048`-dim gathered PLE vector to shared `2048`-dim value |
| `blk.1.ple_norm_key.weight` | *(only in `blk.1`, reshaped `[2048, 4]`)* | `[8192]` | `F32` | `8,192` | `32,768` | Grouped 4-stream RMSNorm $\gamma$ for PLE key |
| `blk.1.ple_norm_query.weight` | *(only in `blk.1`, reshaped `[2048, 4]`)* | `[8192]` | `F32` | `8,192` | `32,768` | Grouped 4-stream RMSNorm $\gamma$ for residual query |
| `blk.1.ple_norm_conv.weight` | *(only in `blk.1`, reshaped `[2048, 4]`)* | `[8192]` | `F32` | `8,192` | `32,768` | Grouped 4-stream RMSNorm $\gamma$ before dilated conv |
| `blk.1.ple_conv1d.weight` | *(only in `blk.1`; **sole `F16` tensor!**)* | `[4, 8192]` | **`F16`** | `32,768` | `65,536` | Depthwise causal dilated conv1d (`K=4, D=3`) over `8192` channels |
| **`blk.1` (GDN + PLE) Total (`27` tensors)** | *(31 split tensors)* | — | — | **`863,029,568`** | **`986,501,888`** | **`130,863,872` B (`124.802 MiB`) dense + `855,638,016` B (`816.000 MiB`) experts** |

### 4.2 Representative Full-Attention (QSA) Layer (`blk.N`, 10 Trunk Layers: `3, 7, 11, ..., 39`)

Identical HC (`6` fused / `8` split tensors = `12,980,224` B), MoE Router + Shared Expert (`5` tensors = `8,396,800` B), and Routed Experts (`3` tensors = `855,638,016` B) as above, replacing the 7 GDN tensors with **10 QSA Full-Attention + Indexer tensors** (`57,150,464` B):

| Canonical `shard1` Tensor Template | Shape `[ne0, ne1]` | Quant (`3,7..39`) | `n_elements` | Exact Bytes (`n_bytes`) | Role in Computation |
| :--- | :--- | :---: | ---: | ---: | :--- |
| `blk.N.attn_q.weight` | `[2048, 8192]` | `BF16` | `16,777,216` | `33,554,432` | Interleaved `[Q_h (256) \| Gate_h (256)] × 16` heads! `Q` gets `attn_q_norm` + 64-dim IMRoPE; `Gate` applies `sigmoid(gate)` to attention output before `attn_output` |
| `blk.N.attn_k.weight` | `[2048, 512]` | `BF16` | `1,048,576` | `2,097,152` | `2` KV heads × `256` dims (`attn_k_norm` + 64-dim IMRoPE) |
| `blk.N.attn_v.weight` | `[2048, 512]` | `BF16` | `1,048,576` | `2,097,152` | `2` KV heads × `256` dims |
| `blk.N.attn_output.weight` | `[4096, 2048]` | `BF16` | `8,388,608` | `16,777,216` | Projects gated `16 × 256 = 4096` attention output back to `2048` |
| `blk.N.attn_q_norm.weight` | `[256]` | `F32` | `256` | `1,024` | Per-head (`256`-dim) Q RMSNorm $\gamma$ |
| `blk.N.attn_k_norm.weight` | `[256]` | `F32` | `256` | `1,024` | Per-head (`256`-dim) K RMSNorm $\gamma$ |
| `blk.N.indexer.q_proj.weight` | `[2048, 512]` | `BF16` | `1,048,576` | `2,097,152` | QSA indexer queries: `4` heads × `128` dims (`q_norm` + 64-dim IMRoPE) |
| `blk.N.indexer.k_proj.weight` | `[2048, 128]` | `BF16` | `262,144` | `524,288` | QSA raw indexer key: `1` head × `128` dims (mean-pooled per 4 cells, then `k_norm` + 64-dim IMRoPE at block's first member pos) |
| `blk.N.indexer.q_norm.weight` | `[128]` | `F32` | `128` | `512` | Indexer Q RMSNorm $\gamma$ (`128`-dim) |
| `blk.N.indexer.k_norm.weight` | `[128]` | `F32` | `128` | `512` | Pooled Indexer K RMSNorm $\gamma$ (`128`-dim) |
|*(+ HC `6` + Router/ShExp `5` + Routed Exps `3`)* | *(same as §4.1)* | `Q8_0/BF16/F32` | `817,225,728` | `877,015,040` | `21,377,024` B HC/Router/ShExp + `855,638,016` B `Q8_0` experts |
| **QSA Full-Attn Layer Total (`24` tensors)** | *(26 split tensors)* | — | **`845,799,680`** | **`934,165,504`** | **`78,527,488` B (`74.890 MiB`) dense + `855,638,016` B (`816.000 MiB`) experts** |

### 4.3 Global Tensors (`shard1` + `shard2`, 6 Tensors Total)

> **Important Architectural Note**: There is **NO `output_norm.weight`** in `qwen4exp`. Instead, the 4-stream `[2048, 4, T]` residual leaving `blk.39` passes through a final 3-tensor Hyper-Connection head mixer (`output_hc_{norm,down,up}`, with `w_inject = nullptr`) that collapses the 4 streams to `[2048, T]` immediately before `output.weight`. Also, `output.weight` and `token_embd.weight` are **untied** (distinct weights).

| Tensor Name | Shard | Offset in Shard | Shape `[ne0, ne1]` | Quant | `n_elements` | Exact Bytes (`n_bytes`) | Size (MiB / GiB) | Notes |
| :--- | :---: | ---: | :--- | :---: | ---: | ---: | ---: | :--- |
| `token_embd.weight` | `shard1` | `39,989,825,632` | `[2048, 248320]` | `Q8_0` | `508,559,360` | `540,344,320` | `515.312` / `0.5032` | `2,176` B/row (`64` `Q8_0` blocks/row); host-gatherable for small batches (`nt <= 8`) |
| `output_hc_norm.weight` | `shard1` | `37,395,530,848`* | `[8192]` | `F32` | `8,192` | `32,768` | `0.031` / `0.0000` | Final 4-stream grouped RMSNorm (`[2048, 4]`) |
| `output_hc_down.weight` | `shard1` | `37,391,074,400`* | `[8192, 256]` | `Q8_0` | `2,097,152` | `2,228,224` | `2.125` / `0.0021` | Final HC low-rank down-projection (`Q8_0`, unlike `hc_*_up`) |
| `output_hc_up.weight` | `shard1` | `37,393,302,624`* | `[256, 8192]` | `Q8_0` | `2,097,152` | `2,228,224` | `2.125` / `0.0021` | **Note**: `output_hc_up` is **`Q8_0`** (`2.125 MiB`), whereas `blk.N.hc_*_up` are `BF16` (`4.000 MiB`)! |
| `output.weight` | `shard1` | `39,449,481,312` | `[2048, 248320]` | `Q8_0` | `508,559,360` | `540,344,320` | `515.312` / `0.5032` | Untied LM head (shared with MTP draft graph) |
| `per_layer_token_embd.weight` | **`shard2`** | `192` | `[128, 160003584]` | `Q8_0` | `20,480,458,752` | `21,760,487,424` | `20,752.418` / `20.2660` | `136` B/row (`4` `Q8_0` blocks/row); stays in host RAM (`mmap` / pinned / hugepages), `16` rows (`2,176` B) gathered asynchronously per token while GPU runs `blk.0` |

### 4.4 MTP Draft Block (`blk.40` in `shard1` vs `mtp-q8_0.gguf`)

In `shard1`, `blk.40` is a 30-tensor **QSA Full-Attention + MoE + NextN** block (`qwen4exp.cpp:440-452, 877-1074`). It receives the token embedding $e_{t+1}$ (`token_embd` row of the drafted/next token) and the trunk's pre-final-mixer 4-stream residual $H_t \in \mathbb{R}^{2048 \times 4}$ (`res_hc` after `blk.39`, **before** `output_hc_*`):
- For each stream $s \in \{0..3\}$: $R^{(40)}_s = W_{\text{eh\_proj}} [\text{RMSNorm}(e_{t+1}, \gamma_{\text{enorm}}) \;;\; \text{RMSNorm}(H_{t,s}, \gamma_{\text{hnorm}, s})] \in \mathbb{R}^{2048}$ (executable via split views $W_e e_{\text{norm}} + W_h h_{\text{norm}, s}$ so $W_e e_{\text{norm}}$ is computed once across all 4 streams!).
- Runs standard QSA Full-Attention (`compress_ratio = 4`) + HC + MoE (`256` experts, top-8 + shared expert), outputs updated 4-stream state $H'_{t+1}$ (fed as $H$ to the next draft step in multi-step `--spec K`), collapses via `blk.40.nextn.hc_head_{norm,down,up}`, and projects logits via the trunk's `output.weight`.

**Three Critical `blk.40` Differences vs Trunk QSA Layers (`blk.3..39`) in `shard1`**:
1. **`blk.40` Routed Experts are `BF16`** (`3 × 536,870,912 = 1,610,612,736` B = `1,536.00 MiB`), not `Q8_0` (`816.00 MiB`).
2. **`blk.40.hc_{attn,ffn}_down_inject.weight` are `BF16`** (`4,259,840` B each), not `Q8_0` (`2,263,040` B each), and `blk.40.nextn.hc_head_{down,up}.weight` are `BF16` (`4,194,304` B each).
3. **1D-vs-2D Shape Quirk**: `blk.40.ffn_gate_inp_shexp.weight` has 2D shape **`[2048, 1]`** (`F32`, `8,192` B), whereas `blk.0..39` have 1D shape **`[2048]`** (`F32`, `8,192` B)! Excalibur's loader must accept `[2048]` or `[2048, 1]`.

| `shard1` `blk.40` Tensor (`30` tensors) | Shape `[ne0, ne1, ...]` | Quant (`shard1`) | `shard1` Bytes | Corresponding `mtp-q8_0.gguf` Tensor (`31` tensors) | `mtpq8` Quant & Bytes |
| :--- | :--- | :---: | ---: | :--- | :--- |
| `blk.40.nextn.enorm.weight` | `[2048]` | `F32` | `8,192` | `mtp.pre_fc_norm_embedding.weight` `[2048]` | `F32` (`8,192` B) |
| `blk.40.nextn.hnorm.weight` | `[8192]` | `F32` | `32,768` | `mtp.pre_fc_norm_hidden.weight` `[8192]` | `F32` (`32,768` B) |
| `blk.40.nextn.eh_proj.weight` | `[4096, 2048]` | `BF16` | `16,777,216` | Split along `ne0`: `mtp.fc_embedding.weight` `[2048, 2048]` + `mtp.fc_hidden.weight` `[2048, 2048]` | `BF16` (`2 × 8,388,608` B) |
| `blk.40.nextn.hc_head_norm.weight` | `[8192]` | `F32` | `32,768` | `mtp.hyper_connection_mixer.hc_norm.weight` `[8192]` | `F32` (`32,768` B) |
| `blk.40.nextn.hc_head_down.weight` | `[8192, 256]` | `BF16` | `4,194,304` | `mtp.hyper_connection_mixer.input_mix_weight_down.weight` `[8192, 256]` | `BF16` (`4,194,304` B) |
| `blk.40.nextn.hc_head_up.weight` | `[256, 8192]` | `BF16` | `4,194,304` | `mtp.hyper_connection_mixer.input_mix_weight_up.weight` `[256, 8192]` | `BF16` (`4,194,304` B) |
| `blk.40.hc_{attn,ffn}_norm.weight` (×2) | `[8192]` | `F32` | `2 × 32,768` | `mtp.layers.0.{attn,mlp}_hyper_connection.hc_norm.weight` | `F32` (`2 × 32,768` B) |
| `blk.40.hc_{attn,ffn}_down_inject.weight` (×2) | `[8192, 260]` | `BF16` | `2 × 4,259,840` | Split: `input_mix_weight_down` `[8192, 256]` + `block_inject_weight` `[8192, 4]` (×2) | `BF16` (`2 × (4,194,304 + 65,536)` B) |
| `blk.40.hc_{attn,ffn}_up.weight` (×2) | `[256, 8192]` | `BF16` | `2 × 4,194,304` | `mtp.layers.0.{attn,mlp}_hyper_connection.input_mix_weight_up.weight` | `BF16` (`2 × 4,194,304` B) |
| `blk.40.attn_{q,k,v,output}.weight` (×4) | *(same as §4.2)* | `BF16` | `54,525,952` | `mtp.layers.0.self_attn.{q,k,v,o}_proj.weight` | `BF16` (`54,525,952` B) |
| `blk.40.attn_{q,k}_norm.weight` (×2) | `[256]` | `F32` | `2 × 1,024` | `mtp.layers.0.self_attn.{q,k}_norm.weight` | `F32` (`2 × 1,024` B) |
| `blk.40.indexer.{q,k}_proj.weight` (×2) | `[2048,512]`, `[2048,128]` | `BF16` | `2,621,440` | Fused in `mtpq8`: `mtp.layers.0.self_attn.indexer.index_qk_proj.weight` `[2048, 640]` | `BF16` (`2,621,440` B) |
| `blk.40.indexer.{q,k}_norm.weight` (×2) | `[128]` | `F32` | `2 × 512` | `mtp.layers.0.self_attn.indexer.{q,k}_layernorm.weight` | `F32` (`2 × 512` B) |
| `blk.40.ffn_gate_inp.weight` | `[2048, 256]` | `F32` | `2,097,152` | `mtp.layers.0.mlp.gate.weight` `[2048, 256]` | `BF16` (`1,048,576` B) |
| `blk.40.ffn_gate_inp_shexp.weight` | **`[2048, 1]`** | `F32` | `8,192` | `mtp.layers.0.mlp.shared_expert_gate.weight` `[2048, 1]` | `BF16` (`4,096` B) |
| `blk.40.ffn_{gate,up,down}_shexp.weight` (×3) | `[2048,512]`×2, `[512,2048]` | `BF16` | `3 × 2,097,152` | `mtp.layers.0.mlp.shared_expert.{gate,up,down}_proj.weight` | `BF16` (`3 × 2,097,152` B) |
| `blk.40.ffn_{gate,up,down}_exps.weight` (×3) | `[2048,512,256]`×2, `[512,2048,256]` | **`BF16`** | **`3 × 536,870,912`** | Fused `gate_up_proj` `[2048,1024,256]` (`570,425,344` B) + `down_proj` `[512,2048,256]` (`285,212,672` B) | **`Q8_0` (`855,638,016` B)** |
| **Total MTP Block** | — | — | **`1,718,373,376` B** | `107,760,640` B dense (`106,707,968` B in `mtpq8`) + experts | **`962,345,984` B** |

### 4.5 Vision Encoder & Projector Templates (`mmproj-BF16.gguf`, 334 Tensors, `902,802,368` B)

- **Patch & Position Embeddings + Post-LN (`6` tensors, `F32`, `17,708,544` B)**:
  - `v.patch_embd.weight` & `v.patch_embd.weight.1`: `[16, 16, 3, 1152]` (`F32`, `3,538,944` B each; two temporal conv3d slices) + `v.patch_embd.bias` `[1152]` (`F32`, `4,608` B).
  - `v.position_embd.weight`: `[1152, 2304]` (`F32`, `10,616,832` B; `48 × 48 = 2304` base patch grid for `768×768` @ `16px`).
  - `v.post_ln.weight` & `v.post_ln.bias`: `[1152]` (`F32`, `4,608` B each).
- **27 ViT Blocks (`v.blk.0..26`, `12` tensors/block = `324` tensors, `823,725,504` B)**:
  - Per block (`30,508,352` B): `ln1.{weight,bias}` `[1152]` (`F32`, `2 × 4,608` B), `attn_qkv.weight` `[1152, 3456]` (`BF16`, `7,962,624` B), `attn_qkv.bias` `[3456]` (`F32`, `13,824` B), `attn_out.weight` `[1152, 1152]` (`BF16`, `2,654,208` B), `attn_out.bias` `[1152]` (`F32`, `4,608` B), `ln2.{weight,bias}` `[1152]` (`F32`, `2 × 4,608` B), `ffn_up.weight` `[1152, 4304]` (`BF16`, `9,916,416` B), `ffn_up.bias` `[4304]` (`F32`, `17,216` B), `ffn_down.weight` `[4304, 1152]` (`BF16`, `9,916,416` B), `ffn_down.bias` `[1152]` (`F32`, `4,608` B).
- **Spatial `2×2` Merger MLP (`qwen3vl_merger`, `4` tensors, `61,368,320` B)**:
  - `mm.0.weight` `[4608, 4608]` (`BF16`, `42,467,328` B) + `mm.0.bias` `[4608]` (`F32`, `18,432` B) -> GELU -> `mm.2.weight` `[4608, 2048]` (`BF16`, `18,874,368` B) + `mm.2.bias` `[2048]` (`F32`, `8,192` B).

---

## 5. Exact Quantization Mix & 16 GiB VRAM / RAM Memory Budget

### 5.1 Complete Component & Quantization Byte Breakdown (`shard1 + shard2`)

| Category | Tensors | `Q8_0` Bytes | `BF16` Bytes | `F32` Bytes | `F16` Bytes | Exact Total Bytes | MiB | GiB | % of Model |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **1. Trunk Dense (`blk.0..39` + Globals)** | | | | | | | | | |
| 1a. Recurrent / GDN (`30` layers) | `210` | `4,177,920` | `2,013,265,920` | `3,955,200` | `0` | `2,021,399,040` | `1,927.76` | `1.8826` | `3.25%` |
| 1b. Full-Attn + QSA Indexer (`10` layers) | `100` | `0` | `571,473,920` | `30,720` | `0` | `571,504,640` | `545.03` | `0.5323` | `0.92%` |
| 1c. Hyper-Connections (`40` layers × 2) | `240` | `181,043,200` | `335,544,320` | `2,621,440` | `0` | `519,208,960` | `495.16` | `0.4836` | `0.83%` |
| 1d. Shared Experts + Gate (`40` layers) | `160` | `0` | `251,658,240` | `327,680` | `0` | `251,985,920` | `240.31` | `0.2347` | `0.40%` |
| 1e. MoE Routers `ffn_gate_inp` (`40` layers) | `40` | `0` | `0` *(exact BF16 in F32)* | `83,886,080` | `0` | `83,886,080` | `80.00` | `0.0781` | `0.13%` |
| 1f. Layer-1 PLE Projections/Norms/Conv | `6` | `0` | `41,943,040` | `98,304` | `65,536` | `42,106,880` | `40.16` | `0.0392` | `0.07%` |
| 1g. Final HC Head `output_hc_{norm,down,up}` | `3` | `4,456,448` | `0` | `32,768` | `0` | `4,489,216` | `4.28` | `0.0042` | `0.01%` |
| 1h. LM Head `output.weight` | `1` | `540,344,320` | `0` | `0` | `0` | `540,344,320` | `515.31` | `0.5032` | `0.87%` |
| 1i. Token Embedding `token_embd.weight` | `1` | `540,344,320` | `0` | `0` | `0` | `540,344,320` | `515.31` | `0.5032` | `0.87%` |
| **Subtotal: All Trunk Dense (`1a..1i`)** | **`761`** | **`1,270,366,208`** | **`3,213,885,440`** | **`90,952,192`** | **`65,536`** | **`4,575,269,376`** | **`4,363.32`** | **`4.2611`** | **`7.35%`** |
| *(Subtotal excl. host-gathered `token_embd`)* | *(`760`)* | *(`730,021,888`)* | *(`3,213,885,440`)* | *(`90,952,192`)* | *(`65,536`)* | *(`4,034,925,056`)* | *(`3,848.00`)* | *(`3.7578`)* | *(`6.48%`)* |
| **2. Trunk Routed Experts (`40 × 256`)** | **`120`** | **`34,225,520,640`** | **`0`** | **`0`** | **`0`** | **`34,225,520,640`** | **`32,640.00`** | **`31.8750`** | **`54.95%`** |
| **3. PLE N-Gram Table (`shard2`)** | **`1`** | **`21,760,487,424`** | **`0`** | **`0`** | **`0`** | **`21,760,487,424`** | **`20,752.42`** | **`20.2660`** | **`34.94%`** |
| **4. MTP Block (`blk.40` in `shard1`)** | | | | | | | | | |
| 4a. MTP Dense + `nextn.*` | `27` | `0` | `105,512,960` | `2,247,680` | `0` | `107,760,640` | `102.77` | `0.1004` | `0.17%` |
| 4b. MTP Routed Experts (`256` in `BF16`) | `3` | `0` | `1,610,612,736` | `0` | `0` | `1,610,612,736` | `1,536.00` | `1.5000` | `2.59%` |
| **Grand Total (`shard1 + shard2`)** | **`912`** | **`57,256,374,272`** | **`4,930,011,136`** | **`93,199,872`** | **`65,536`** | **`62,279,650,816`** | **`59,394.50`** | **`58.0024`** | **`100.00%`** |

### 5.2 Routed Expert Geometry & Bandwidth Math

- **Uniformity**: All `120` trunk expert tensors (`blk.0..39.ffn_{gate,up,down}_exps.weight`) are **`Q8_0`**.
- **Single Trunk Expert `(gate + up + down)`**:
  - `gate`: `2048 × 512 = 1,048,576` elems = `32,768` `Q8_0` blocks × `34` B = **`1,114,112` B (`1,088.00 KiB`)**
  - `up`: `2048 × 512 = 1,048,576` elems = **`1,114,112` B (`1,088.00 KiB`)**
  - `down`: `512 × 2048 = 1,048,576` elems = **`1,114,112` B (`1,088.00 KiB`)**
  - **1 Single Expert Total**: **`3,342,336` bytes (`3,264.00 KiB` = `3.1875 MiB`)** (matches the reference runtime's `blob_bytes 3342336`!).
- **Active Expert Footprint per Decode Token (`top_k = 8` per layer)**:
  - Per layer (`8` experts): **`26,738,688` B (`25.50 MiB`)**
  - Across all `40` trunk layers (`320` expert evaluations/token): **`1,069,547,520` B (`1,020.00 MiB` = `0.9961 GiB`)**
  - Including `blk.40` MTP (`8` experts): `+25.50 MiB` if `Q8_0` (or `+48.00 MiB` if kept `BF16`).
- **Full Layer / Full Trunk Expert Pool**:
  - `256` experts in 1 layer: **`855,638,016` B (`816.00 MiB`)**
  - `10,240` experts across `40` layers: **`34,225,520,640` B (`32,640.00 MiB` = `31.8750 GiB`)** (fits completely in 91 GiB host DDR alongside the `20.27 GiB` PLE table: `31.88 + 20.27 = 52.14 GiB`!).

### 5.3 16 GiB (`16,384.00 MiB`) GPU VRAM Budget Analysis

All dense trunk (+ MTP dense) weights fit comfortably inside a 16 GiB GPU (`17,179,869,184` B = `16,384.00 MiB`), occupying **less than 27% of VRAM**:

| Placement Configuration | Dense Weights in VRAM | Remaining VRAM out of `16,384.00 MiB` (`16.0000 GiB`) |
| :--- | ---: | ---: |
| **A. Optimal Hybrid (`token_embd` in RAM, `ffn_gate_inp` cast to `BF16`, Trunk + MTP Dense on GPU)** | **`3,910.77 MiB` (`3.8191 GiB`)** | **`12,473.23 MiB` (`12.1809 GiB`)** |
| **B. Trunk Dense + `output` on GPU (`token_embd` in RAM, `ffn_gate_inp` kept `F32`, no MTP)** | **`3,848.00 MiB` (`3.7578 GiB`)** | **`12,536.00 MiB` (`12.2422 GiB`)** |
| **C. All Trunk Dense + `token_embd` + `output` + MTP Dense on GPU (nothing dense on CPU)** | **`4,466.09 MiB` (`4.3614 GiB`)** | **`11,917.91 MiB` (`11.6386 GiB`)** |

#### State & Cache Costs Subtracted from the `~11.9–12.5 GiB` Remaining VRAM:
1. **Constant $O(1)$ Recurrent + PLE Sequence State (`63.09 MiB` per active sequence in `F32`)**:
   - 30 GDN DeltaNet states (`30 × 32 × 128 × 128 × 4` B): **`60.000 MiB`** (`62,914,560` B)
   - 30 GDN Conv1D history windows (`30 × 3 × 8192 × 4` B): **`2.812 MiB`** (`2,949,120` B)
   - 1 Layer-1 PLE dilated conv window (`9 × 8192 × 4` B): **`0.281 MiB`** (`294,912` B)
2. **Sparse QSA KV Cache + Indexer Cache (ONLY `10` Trunk Layers + `1` MTP Layer = `11` Layers!)**:
   - Because 30 of the 40 trunk layers are recurrent GDN, KV cache is **4× smaller** than a 40-layer attention model (`2 × 256 = 512` K + `512` V dims/layer):
   - **Per Token (`10` trunk / `11` w/ MTP)**:
     - `Q8_0` KV (`1.0625` B/elem): `10,880` B/tok (`10` layers) or `11,968` B/tok (`11` layers) -> **`374.00 MiB` @ 32K**, **`1,496.00 MiB` @ 128K**, **`2,992.00 MiB` @ 256K**, **`5,984.00 MiB` @ 512K**.
     - `FP16/BF16` KV (`2` B/elem): `20,480` B/tok (`10` layers) or `22,528` B/tok (`11` layers) -> **`704.00 MiB` @ 32K**, **`2,816.00 MiB` @ 128K**, **`5,632.00 MiB` @ 256K**.
     - **QSA Indexer Cache (`FP16`)**: Compact layout (`128` raw key/tok + `128` pooled key per 4-tok block = `160` FP16/layer/tok) costs **`110.00 MiB` @ 32K**, **`440.00 MiB` @ 128K**, **`880.00 MiB` @ 256K**, **`1,760.00 MiB` @ 512K** (for 11 layers; `llama.cpp`'s uncompacted `[2×128]` cell layout costs `1.6×` this: `176 MiB` @ 32K, `1,408 MiB` @ 256K).
3. **Resulting Hot Expert Cache Capacity in 16 GiB VRAM** (assuming ~`512 MiB` compute workspace + `224 MiB` driver reserve + `63 MiB` recurrent state = ~`800 MiB` fixed overhead, leaving ~`11,670 MiB` under Config A):
   - **At 32K resident KV (`Q8_0` KV + compact Indexer = `484 MiB`)**: **`~11,186 MiB` (`10.92 GiB`)** available for hot experts = **`~3,509` `Q8_0` experts** (**~85–87 hot experts/layer** out of 256, `34.3%` of all experts VRAM-resident!).
   - **At 128K resident KV (`Q8_0` KV + compact Indexer = `1,936 MiB`)**: **`~9,734 MiB` (`9.51 GiB`)** available = **`~3,053` `Q8_0` experts** (**~74–76 hot experts/layer**, `29.8%`).
   - **At 256K resident KV (`Q8_0` KV + compact Indexer = `3,872 MiB`)**: **`~7,798 MiB` (`7.62 GiB`)** available = **`~2,446` `Q8_0` experts** (**~59–61 hot experts/layer**, `23.9%`).
   - **At 512K full VRAM KV (`Q8_0` KV + compact Indexer = `7,744 MiB`)**: **`~3,926 MiB` (`3.83 GiB`)** available = **`~1,231` `Q8_0` experts** (**~30 hot experts/layer**), or use a tiered 32K VRAM-resident KV + host KV spill to retain ~3,500 hot experts at 512K context.

---

## 6. Exact GGML Block Formats Present (`ggml.h` / `ggml-common.h`)

Across `shard1`, `shard2`, `trunk40`, `mtpq8`, and `mmproj`, **only 4 `enum ggml_type` values** exist (zero super-block K-quants or codebook I-quants are present):

| `ggml_type` Name | Enum ID | `blck_size` (elems) | `type_size` (bytes) | Bits / Weight | Tensor Count (`shard1+2` / `mtpq8` / `mmproj`) | Where Used |
| :--- | :---: | ---: | ---: | ---: | :---: | :--- |
| `GGML_TYPE_F32` | `0` | `1` | `4` | `32.00` | `335` / `9` / `224` | All 1D RMSNorms/LayerNorms, biases, `ssm_a`, `ssm_dt.bias`, `ssm_conv1d`, MoE routers `ffn_gate_inp` (`blk.0..40`), `ffn_gate_inp_shexp`, vision patch/pos embeddings |
| `GGML_TYPE_F16` | `1` | `1` | `2` | `16.00` | `1` / `0` / `0` | **Sole tensor**: `blk.1.ple_conv1d.weight` (`[4, 8192]`, `65,536` B; castable to `F32` `131,072` B at load/pack time!) |
| `GGML_TYPE_Q8_0` | `8` | `32` | `34` | `8.50` | `235` / `2` / `0` | `token_embd`, `output`, `output_hc_{down,up}`, `per_layer_token_embd` (20.27 GiB PLE), all `120` trunk routed expert tensors (`ffn_{gate,up,down}_exps`), `hc_{attn,ffn}_down_inject` (`blk.0..39`), `ssm_beta_alpha` (`30` GDN layers), and `mtpq8` MTP experts |
| `GGML_TYPE_BF16` | `30` | `1` | `2` | `16.00` | `341` / `20` / `110` | All trunk & MTP attention (`attn_{q,k,v,output}`), QSA indexer (`{q,k}_proj`), GDN (`attn_qkv_gate`, `ssm_out`), shared experts (`ffn_{gate,up,down}_shexp`), HC `up` (`hc_{attn,ffn}_up`), `blk.1.ple_{key,value}`, `blk.40` HC/NextN/routed experts, and all 2D `mmproj` ViT/merger weights |

### Exact C Memory Layouts (`ggml.h:371-421`, `ggml-common.h:251-256`)

```c
#include <stdint.h>

// 1. GGML_TYPE_F32 (id = 0): blck_size = 1, type_size = 4 bytes (IEEE 754 binary32, little-endian)
typedef float ggml_fp32_t;

// 2. GGML_TYPE_F16 (id = 1): blck_size = 1, type_size = 2 bytes (IEEE 754-2008 binary16: 1s | 5e (bias 15) | 10m)
//    Used ONLY by blk.1.ple_conv1d.weight ([4, 8192], 65,536 bytes). Can be pre-converted to F32 on pack!
typedef uint16_t ggml_fp16_t;
typedef ggml_fp16_t ggml_half;

// 3. GGML_TYPE_BF16 (id = 30): blck_size = 1, type_size = 2 bytes (bfloat16: 1s | 8e (bias 127) | 7m)
//    Exact dequantization to F32: uint32_t u32 = ((uint32_t)bf16.bits) << 16; memcpy(&f32, &u32, 4);
typedef struct {
    uint16_t bits;
} ggml_bf16_t;

// 4. GGML_TYPE_Q8_0 (id = 8): blck_size = 32 elements (QK8_0), type_size = 34 bytes (8.50 bits/element)
//    NOTE: Natural alignment is 2 bytes (sizeof(ggml_half) == 2); 34 bytes is NOT 4-byte aligned!
//    Consecutive blocks in a row sit at byte offsets 0, 34, 68, 102, ... (16-bit loads for `d`, unaligned or
//    16-bit/byte loads for `qs`, or repack scales & int8 tiles separately in Excalibur's custom pack format!).
//    Exact dequantization for i in 0..31:
//        float x[i] = fp16_to_fp32(block.d) * (float)block.qs[i];
#define QK8_0 32
typedef struct {
    ggml_half d;         // offset 0 (2 bytes): IEEE 754 FP16 block scale (delta)
    int8_t    qs[QK8_0]; // offset 2 (32 bytes): 32 signed 8-bit integer quants in [-127, 127]
} block_q8_0;
_Static_assert(sizeof(block_q8_0) == 34, "block_q8_0 must be exactly 34 bytes");
```

> **Excalibur Packer Takeaway on `block_q8_0` Alignment**: Because `sizeof(block_q8_0) == 34` (`34 % 4 == 2`), raw GGUF `Q8_0` blocks have **2-byte alignment, not 4-byte (`int32` / `int8x4` `__dp4a` / `v_dot4_i32_i8`) alignment** on odd block indices (`offset = 34 * b + 2`). During offline packing from `shard1`/`shard2`, Excalibur can optionally de-interleave each row/tile's `int8_t qs[32]` arrays (32-byte / 128-bit aligned for vectorized `dwordx4` GPU/AVX-512 loads) from the 2-byte `fp16 d` scale array while preserving **100% bit-exact** `fp16_to_fp32(d) * qs[i]` values as `llama.cpp`.
