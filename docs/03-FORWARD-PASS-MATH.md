# 03 — `llama.cpp` Forward-Pass Mathematical & Numerical Reference (`qwen4exp`)

> **Single Source of Truth**: upstream `llama.cpp` (`$LLAMA_CPP_DIR` reference tree) and GGUF metadata/tensor manifests for `Qwen4-35B-A3B-UD-Q8_K_XL` (`shard1` + `shard2`).  
> **Target Engine**: **Excalibur** (from-scratch C++/HIP inference engine, required to match `llama.cpp` numerically).

---

## 1. Architecture Identity, Hyperparameters & Source Map

### 1.1 Architecture String, Enum & Model Subclass

| Property | Exact Value in `Qwen4-35B-A3B-UD-Q8_K_XL` | `llama.cpp` Source Location |
| :--- | :--- | :--- |
| GGUF `general.architecture` | `"qwen4exp"` | `shard1.kv.txt:4` |
| Architecture Enum | `LLM_ARCH_QWEN4EXP` | `src/llama-arch.h:50`, `src/llama-arch.cpp:45` |
| Model Size Subtype | `LLM_TYPE_35B_A3B` (`n_layer() == 40`) | `src/models/qwen4exp.cpp:274-278` |
| Model Class | `struct llama_model_qwen4exp : public llama_model_base` | `src/models/models.h:2578-2720` |
| Model Factory Dispatch | `case LLM_ARCH_QWEN4EXP: return new llama_model_qwen4exp(params);` | `src/llama-model.cpp:339-340` |
| Hparam Loader | `llama_model_qwen4exp::load_arch_hparams(llama_model_loader & ml)` | `src/models/qwen4exp.cpp:119-296` |
| Fused-Tensor Zero-Copy Splitter | `merged_split splits[]` for `LLM_ARCH_QWEN4EXP` | `src/llama-model-loader.cpp:778-834` |
| Tensor Loader | `llama_model_qwen4exp::load_arch_tensors(llama_model_loader & ml)` | `src/models/qwen4exp.cpp:298-453` |
| Trunk Graph Builder | `llama_model_qwen4exp::graph::graph(...)` (`: llm_build_delta_net_base`) | `src/models/qwen4exp.cpp:587-875` |
| MTP Graph Builder | `llama_model_qwen4exp::graph_mtp::graph_mtp(...)` (`LLM_GRAPH_TYPE_DECODER_MTP`) | `src/models/qwen4exp.cpp:455-460, 877-1074` |
| RoPE Type | `LLAMA_ROPE_TYPE_IMROPE` (`GGML_ROPE_TYPE_IMROPE`) | `src/llama-model.cpp:3568-3570` |
| Hybrid + Indexer Memory | `llama_memory_hybrid_idx` (`needs_mem_idx = true`) | `src/llama-model.cpp:2874-2924`, `src/llama-memory-hybrid-idx.h` |
| Recurrent Rollback Support | `llm_arch_supports_rs_rollback(LLM_ARCH_QWEN4EXP) == true` | `src/llama-arch.cpp:1179-1196` |
| HF Converter Reference | `Qwen4ExpTextModel` (`Qwen/Qwen3.8-Flash-Next`) | `conversion/qwen4exp.py:16-222` |

### 1.2 Complete Hyperparameter Table (`shard1.kv.txt`)

All dimensions below follow **GGML dimension convention** `ne = [ne[0], ne[1], ne[2], ne[3]]`, where `ne[0]` is the **contiguous innermost (stride-1) dimension** (so a linear weight projecting `d_in -> d_out` has GGML shape `[d_in, d_out]`, and `ggml_mul_mat(W, X)` computes $W^T X$ producing `[d_out, T]`).

| GGUF Key | `llama_hparams` Field | Value | Notes |
| :--- | :--- | :--- | :--- |
| `qwen4exp.block_count` | `n_layer_all` | `41` | Layers `0..39` = trunk (`n_layer() = 40`); layer `40` = MTP |
| `qwen4exp.nextn_predict_layers` | `n_layer_nextn` | `1` | Single MTP block at `il = 40` |
| `qwen4exp.context_length` | `n_ctx_train` | `1048576` | 1M context |
| `qwen4exp.embedding_length` | `n_embd` | `2048` | Base single-stream hidden dimension $D$ |
| `tokenizer.ggml.tokens` length | `n_vocab` | `248320` | Vocabulary size $V$ |
| `qwen4exp.hyper_connection.count` | `dsv4_hc_mult` ($H_{\text{hc}}$) | `4` | 4 parallel residual streams; `n_embd_out() = 4 * 2048 = 8192` |
| `qwen4exp.hyper_connection.low_rank` | `hc_low_rank` ($R_{\text{hc}}$) | `256` | Low-rank bottleneck in dynamic HC stream gate |
| `qwen4exp.attention.layer_norm_rms_epsilon` | `f_norm_rms_eps` ($\varepsilon$) | `1e-6f` (`9.99999997e-7`) | Used for all RMSNorms and GDN L2 norm |
| `qwen4exp.attention.recurrent_layers` | `is_recr_impl[0..40]` | `[T,T,T,F] x 10 + [F]` | **30 recurrent GDN layers** (`il % 4 != 3`, `il < 40`); **10 trunk QSA full-attn layers** (`3,7,11,15,19,23,27,31,35,39`) + **1 MTP QSA full-attn layer** (`40`) |
| `qwen4exp.attention.head_count` | `n_head` ($H_q$) | `16` | Full-attention query heads |
| `qwen4exp.attention.head_count_kv` | `n_head_kv` ($H_{kv}$) | `2` | Full-attention KV heads (GQA ratio = `16 / 2 = 8`) |
| `qwen4exp.attention.key_length` | `n_embd_head_k` ($d_k$) | `256` | Full-attention Q/K head dim (`16 * 256 = 4096`) |
| `qwen4exp.attention.value_length` | `n_embd_head_v` ($d_v$) | `256` | Full-attention V head dim (`2 * 256 = 512`) |
| `qwen4exp.rope.dimension_count` | `n_rot_full` ($d_{\text{rot}}$) | `64` | Partial RoPE: first 64 of 256 head channels rotated (25%) |
| `qwen4exp.rope.dimension_sections` | `rope_sections` | `[11, 11, 10, 0]` | IMRoPE sections (sum = 32 pairs = 64 channels) |
| `qwen4exp.rope.freq_base` | `rope_freq_base_train` | `10000000.0f` ($10^7$) | Base $\theta$ for both GQA Q/K and QSA Indexer Q/K |
| `qwen4exp.attention.indexer.head_count` | `indexer_n_head` ($H_{\text{idx}}$) | `4` | QSA Lightning Indexer query heads |
| `qwen4exp.attention.indexer.key_length` | `indexer_head_size` ($d_{\text{idx}}$) | `128` | QSA Indexer head dim (`q_proj`: `4*128=512`, `k_proj`: `128`) |
| `qwen4exp.attention.indexer.top_k` | `indexer_top_k` | `2048` | Token budget = `512` pools of 4 tokens (`2048 / 4 = 512`) |
| `qwen4exp.attention.compress_ratios` | `dsv4_compress_ratios` | `4` on QSA layers, `0` on GDN | `indexer_kpool = 4` (`[0,0,0,4] x 10 + [4]`) |
| `qwen4exp.ssm.conv_kernel` | `ssm_d_conv` ($K_{\text{conv}}$) | `4` | GDN short causal conv1d kernel width (history = 3 tokens) |
| `qwen4exp.ssm.state_size` | `ssm_d_state` ($d_s$) | `128` | GDN key head dim = value head dim = state rows/cols (`128`) |
| `qwen4exp.ssm.group_count` | `ssm_n_group` ($H_k^{\text{gdn}}$) | `16` | GDN Q and K head count (`key_dim = 16 * 128 = 2048`) |
| `qwen4exp.ssm.time_step_rank` | `ssm_dt_rank` ($H_v^{\text{gdn}}$) | `32` | GDN V head count (`value_dim = 32 * 128 = 4096`, ratio 2:1) |
| `qwen4exp.ssm.inner_size` | `ssm_d_inner` | `4096` | `32 * 128 = 4096`; `conv_dim = 2*2048 + 4096 = 8192` |
| `qwen4exp.expert_count` | `n_expert` ($E$) | `256` | Routed experts per layer (every layer `0..40` is MoE!) |
| `qwen4exp.expert_used_count` | `n_expert_used` ($K_e$) | `8` | Top-8 experts selected per token |
| `qwen4exp.expert_feed_forward_length` | `n_ff_exp` | `512` | Intermediate SwiGLU width per routed expert |
| `qwen4exp.expert_shared_feed_forward_length` | `n_ff_shexp` | `512` | Intermediate SwiGLU width of the 1 gated shared expert |
| `qwen4exp.ple.layers` | `is_ple_impl` | `[1]` | **Layer 1 ONLY** (`il == 1`, a recurrent GDN layer) |
| `qwen4exp.ple.ngram_size` | `ple_ngram_size` ($N_g$) | `3` | Bigrams ($n=2$) + Trigrams ($n=3$); also PLE conv dilation = `3` |
| `qwen4exp.ple.heads_per_ngram` | `ple_heads_per_ngram` | `8` | `ple_n_heads = (3 - 1) * 8 = 16` total hash heads |
| `qwen4exp.embedding_length_per_layer_input` | `ple_head_dim` | `128` | Row width of `per_layer_token_embd` (`16 * 128 = 2048 = n_embd`) |
| `qwen4exp.ple.conv_kernel` | `ple_conv_kernel` | `4` | Dilated depthwise causal conv kernel (`hist = (4-1)*3 = 9` tokens) |
| `qwen4exp.ple.eos_token_id` | `ple_eos_token_id` | `248044` | **Note**: `248044` (pad/primary EOS), NOT `tokenizer.eos` (`248046`)! |
| `qwen4exp.ple.image_token_id` | `ple_image_token_id` | `248056` | Fallback ID hashed when an input position is an image embedding |
| `qwen4exp.ple.layer_multipliers` | `ple_layer_multipliers[0..2]` | `[23703573157769, 20109073645365, 8052911324071]` | Exact `uint64_t` n-gram hash multipliers |
| `qwen4exp.ple.head_offsets` | `ple_head_offsets[0..15]` | `[0, 10000019, 20000098, ..., 150002747]` | Per-head row offsets into `per_layer_token_embd` (see §2a) |
| `qwen4exp.ple.head_vocab_sizes` | `ple_head_vocab_sizes[0..15]` | `[10000019, 10000079, ..., 10000339]` | Prime modulo bucket sizes per head (sum = `160,003,086`, padded to `160,003,584` rows) |

### 1.3 GGUF File Variants & Loader Zero-Copy Fused Tensor Splitting

Three GGUF artifacts exist in the survey cache; **Excalibur must understand how they relate**:
1. **`shard1` + `shard2` (`Qwen4-35B-A3B-UD-Q8_K_XL`, 41 blocks `blk.0..40`)**: The primary `llama.cpp` GGUF (`split.count = 2`).
   - `shard1` contains 911 tensors: all `blk.0..40` weights, `token_embd.weight`, `output_hc_{norm,down,up}.weight`, and `output.weight`.
   - `shard2` contains 1 tensor: `per_layer_token_embd.weight` (`Q8_0`, `[128, 160003584]`, 21.76 GB).
   - **CRITICAL LOADER RULE (`src/llama-model-loader.cpp:778-834`)**: Because `shard1` was exported with upstream's merged-tensor convention, `llama_model_loader` automatically splits four merged 2D tensors per block along `ne[1]` (contiguous zero-copy byte-offset slices, `offs += ggml_nbytes(first_part)`) before `load_arch_tensors` runs:

| Merged Tensor in `shard1` | Shape `[ne0, ne1]` | Split Part 1 (`first`) | Shape | Split Part 2 (`second`) | Shape |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `blk.{il}.hc_attn_down_inject.weight` | `[8192, 260]` | `blk.{il}.hc_attn_down.weight` | `[8192, 256]` | `blk.{il}.hc_attn_inject.weight` | `[8192, 4]` |
| `blk.{il}.hc_ffn_down_inject.weight` | `[8192, 260]` | `blk.{il}.hc_ffn_down.weight` | `[8192, 256]` | `blk.{il}.hc_ffn_inject.weight` | `[8192, 4]` |
| `blk.{il}.attn_qkv_gate.weight` *(GDN)* | `[2048, 12288]` | `blk.{il}.attn_qkv.weight` | `[2048, 8192]` | `blk.{il}.attn_gate.weight` | `[2048, 4096]` |
| `blk.{il}.ssm_beta_alpha.weight` *(GDN)* | `[2048, 64]` | `blk.{il}.ssm_beta.weight` | `[2048, 32]` | `blk.{il}.ssm_alpha.weight` | `[2048, 32]` |

2. **`trunk40` (`block_count = 40`, `blk.0..39` only)**: Same trunk weights already stored unfused (`hc_attn_down` + `hc_attn_inject`, etc.), without `blk.40` (and needing `shard2` for `per_layer_token_embd.weight`).
3. **`mtpq8` (`general.architecture = "qwen4exp-mtp"`, 31 tensors)**: **NOT** a `llama.cpp` GGUF (`llama-arch.cpp` has no `"qwen4exp-mtp"`). It is a legacy **reference-runtime** MTP file exported directly from `Qwen/Qwen3.8-Flash-Next` raw HF `mtp.*` tensor names (where `fc_embedding` + `fc_hidden` are separate, `index_qk_proj` `[2048, 640]` is unsplit, `gate_up_proj` `[2048, 1024, 256]` is fused, and zero-centered Gemma-style norm gammas may NOT have `+1` pre-folded — verify before ever loading `mtpq8`!). In upstream `llama.cpp`, MTP runs natively from **`blk.40.*` in `shard1`** (or a `--mtp` `qwen4exp` GGUF).

### 1.4 Pre-Folded Weight Transformations Already Baked into `shard1` GGUF

Per `conversion/qwen4exp.py` and `_LinearAttentionVReorderBase` (`conversion/qwen.py`), the GGUF weights in `shard1` **already incorporate**:
1. **`(1 + w)` Norm Gamma Folding**: Every zero-centered norm gamma in HF (`hc_norm`, `ple.norm_{key,query,conv}`, `indexer.{q,k}_layernorm`, `q_norm`, `k_norm`, `enorm`, `hnorm`, `ssm_norm`) already had `+1` added where required during GGUF conversion (`qwen4exp.cpp:491`, `conversion/qwen4exp.py:163-166`). At runtime, **all** RMSNorms simply multiply by `w` (`y = rms_norm(x, eps) * w`), **never** `(1 + w)`.
2. **`ssm_a = -exp(A_log)`**: `blk.{il}.ssm_a` (`F32 [32]`) already stores $-\exp(A_{\text{log}}) < 0$, so runtime computes `gate = softplus(alpha + ssm_dt.bias) * ssm_a` (`qwen4exp.cpp:2189`).
3. **GDN V-Head Interleaved Reordering**: Because $H_v = 32$ and $H_k = 16$ (2 V-heads per K-head), the converter already permuted V-head-indexed dimensions of `attn_qkv` (V portion), `ssm_conv1d` (V portion), `attn_gate`, `ssm_beta`, `ssm_alpha`, `ssm_dt.bias`, `ssm_a`, and `ssm_out` from HF grouped order `[k0_v0, k0_v1, k1_v2, k1_v3, ...]` into **modulo-tiled order** `[k0_v0, k1_v1, ..., k15_v15, k0_v16, k1_v17, ..., k15_v31]` (`src/llama-model.cpp:648-678`). At runtime, V-head `iv1` (`0..31`) pairs with K/Q-head `ik1 = iv1 % 16` (`ops.cpp:11615-11616`), matching `ggml_repeat_4d(q_conv, 128, 32, T, S)` (`qwen4exp.cpp:2271-2272`).
4. **Full-Attention `attn_q.weight` Per-Head `[Q | gate]` Interleaving**: `blk.{il}.attn_q.weight` (`[2048, 8192]`) outputs 16 heads of 512 floats each: `[Q_0 (256), gate_0 (256), Q_1 (256), gate_1 (256), ..., Q_15 (256), gate_15 (256)]` (`qwen4exp.cpp:391, 1908-1933`).

### 1.5 Active vs Inactive Conditional Branches in `qwen4exp.cpp` for `Qwen4-35B-A3B`

When reading `qwen4exp.cpp`, note which branches execute for `Qwen4-35B-A3B` (`type == LLM_TYPE_35B_A3B`):
- **Expert Cache Tail-Skip**: Force-disabled (`GGML_CUDA_MOE_TAIL_SKIP=0`, `qwen4exp.cpp:285-295`): every token evaluates all 8 routed experts.
- **Host Token + Async PLE Gather (`host_embd`)**: Active on GPU decode/verify when `n_tokens <= 8` (`QWEN4EXP_HOST_EMBD_MAX_TOKENS = 8`, since `n_tokens * 8 <= 64`) and both `tok_embd` and `per_layer_tok_embd` reside in host RAM (`qwen4exp.cpp:610-618`). Numerically identical to `ggml_get_rows` (`to_float` dequantization).
- **Pipeline Staging (`stage_il0`, `stage_il1`)**: Inactive on single-GPU (`il0 = 0, il1 = 40, stage_first = true, stage_last = true`).
- **DFlash Drafter Layer Taps (`embeddings_layer_inp`)**: Inactive unless an external DFlash drafter requests intermediate taps (if enabled, `tap_mix == true` for `LLM_TYPE_35B_A3B`, `qwen4exp.cpp:725`).
- **Hadamard KV Rotation (`inp->self_k_rot`, `inp->self_v_rot`)**: Active **only** if runtime KV cache Hadamard rotation is enabled for quantized KV caches; inactive (`nullptr`) for standard `F16`/`BF16` KV cache.
- **Prompt Memory-Slicing Paths** (`LLAMA_PLE_GATE_SLICES=2` for `T >= 2048`, `LLAMA_PLE_MIX=1` for `T > 256`, `LLAMA_GDN_SLICES=2` on Layer 1 for `T >= 8192`, `LLAMA_QSA_ATT_SLICE=4096` for `T > 4096`): Purely memory-footprint optimizations that compute **identical arithmetic** on token slices (`qwen4exp.cpp:1980, 2100, 2638, 2682`).
- **MTP Cut-Head (`model.d2t`)**: Inactive (`d2t == nullptr`) for `shard1`, which uses the full 248,320-row `output.weight`.

---

## 2. Step-by-Step Forward Pass Equations & Tensor Shapes

Throughout Section 2, let $T = \text{n\_tokens}$ be the total tokens in the micro-batch (`ubatch`).
- **Prefill**: $T \in [1, \text{n\_ubatch}]$ (e.g. $T = 512 \dots 9536$), typically $S_{\text{seq}} = 1$ sequence of $T$ tokens, `n_outputs = 1` (only final token needs logits, or $0$ for non-final chunks).
- **Decode / Speculative Verify**: $T = 1$ (standard decode) or $T = K = S + 1$ (verifying $S$ MTP draft tokens + 1 accepted token in one pass, `n_outputs = K`).

---

### 2a. Token Embedding & Layer-1 N-Gram Hash PLE (`per_layer_token_embd`)

#### 1. Input Token Embedding (`qwen4exp.cpp:657-673`)
Given token IDs $x = [x_0, \dots, x_{T-1}] \in \{0, \dots, 248319\}^T$ and `token_embd.weight` $\in \mathbb{R}^{2048 \times 248320}$ (`Q8_0`):
$$\text{inpL}[:, t] = \text{dequant\_f32}(\text{token\_embd.weight}[:, x_t]) \in \mathbb{R}^{2048}, \qquad \text{inpL} \in \mathbb{R}^{2048 \times T} \text{ (F32)}$$
- There is **no** embedding scale multiplier (`hparams.f_embedding_scale == 0.0f`).
- Debug callback tensor name: `"model.input_embed"` (`il = -1`).

#### 2. PLE N-Gram Hash Row Computation (Host-Side, `qwen4exp.cpp:2403-2487`)
PLE is active **only at Layer 1 (`il = 1`)**, which is the second recurrent GDN layer. Before launching (or asynchronously during Layer 0 execution when `host_embd` is true), the host computes $H_{\text{ple}} = 16$ row indices into `per_layer_token_embd.weight` (`Q8_0`, shape `[128, 160003584]`) for each token $t \in [0, T)$:

1. **Context Window Assembly with EOS Reset** ($N_g = 3$, `eos = 248044`, `img_tok = 248056`):
   - For token $t$ in the batch, let $\tau_0 = x_t$ (or `248056` if position $t$ is a raw multimodal image embedding).
   - Fetch the $N_g - 1 = 2$ predecessor tokens $(\tau_{-2}, \tau_{-1})$ of token $t$'s sequence from the attention KV cache metadata (`mctx->get_prev_tokens`), including predecessors earlier in the **same** `ubatch`. Missing predecessors (before sequence start) are `LLAMA_TOKEN_NULL` ($-1$).
   - Build $\text{ctx}[0..2]$ walking backwards $s = 1, 2$ (`qwen4exp.cpp:2440-2448`):
     $$\text{ctx}[0] = \tau_0, \qquad \text{cut}_0 = \text{false}$$
     $$\text{For } s = 1, 2: \quad \text{cut}_s = \text{cut}_{s-1} \lor (\tau_{-s} < 0) \lor (\tau_{-s} == 248044), \qquad \text{ctx}[s] = \begin{cases} 248044 & \text{if } \text{cut}_s \\ \tau_{-s} & \text{otherwise} \end{cases}$$
     *(Crucial subtlety: if the current token itself is EOS, $\text{ctx}[0] = 248044$ does **not** cut $\text{ctx}[1], \text{ctx}[2]$; only an EOS strictly earlier in the window resets itself and older predecessors to `248044`!)*

2. **64-Bit Unsigned XOR-Multiply Hash** (`qwen4exp.cpp:2450-2461`):
   With `uint64_t` multipliers $M = [23703573157769,\; 20109073645365,\; 8052911324071]$ (wrapping mod $2^{64}$):
   - **Bigram ($n = 2$, heads $h \in \{0, \dots, 7\}$)**:
     $$\text{mixed}_2 = (\text{uint64}(\text{ctx}[0]) \cdot M_0) \oplus (\text{uint64}(\text{ctx}[1]) \cdot M_1)$$
   - **Trigram ($n = 3$, heads $h \in \{8, \dots, 15\}$)**:
     $$\text{mixed}_3 = (\text{uint64}(\text{ctx}[0]) \cdot M_0) \oplus (\text{uint64}(\text{ctx}[1]) \cdot M_1) \oplus (\text{uint64}(\text{ctx}[2]) \cdot M_2)$$
   - **Row Index for Head $h \in \{0, \dots, 15\}$** (let $n = 2 + \lfloor h / 8 \rfloor$):
     $$\text{idx}[t \cdot 16 + h] = \text{int32}\!\left((\text{mixed}_n \bmod V_{\text{ple}}[h]) + O_{\text{ple}}[h]\right)$$
     where exact `head_offsets` $O_{\text{ple}}$ and `head_vocab_sizes` $V_{\text{ple}}$ from `shard1.kv.txt:52-53` are:
     - $O_{\text{ple}} = [0,\; 10000019,\; 20000098,\; 30000201,\; 40000322,\; 50000461,\; 60000602,\; 70000771,\; 80000960,\; 90001183,\; 100001412,\; 110001659,\; 120001912,\; 130002173,\; 140002444,\; 150002747]$
     - $V_{\text{ple}} = [10000019,\; 10000079,\; 10000103,\; 10000121,\; 10000139,\; 10000141,\; 10000169,\; 10000189,\; 10000223,\; 10000229,\; 10000247,\; 10000253,\; 10000261,\; 10000271,\; 10000303,\; 10000339]$

3. **Gather & Flatten (`qwen4exp.cpp:2598-2609`)**:
   Gather `16 * T` rows of width `128` (`Q8_0 -> F32`) and reshape so head $h = 0 \dots 15$ are concatenated contiguously per token:
   $$E_{\text{ple}}[:, t] = \text{concat}_{h=0}^{15}\!\left(\text{dequant\_f32}(\text{per\_layer\_token\_embd}[:, \text{idx}[t \cdot 16 + h]])\right) \in \mathbb{R}^{2048}, \qquad E_{\text{ple}} \in \mathbb{R}^{2048 \times T}$$

#### 3. Layer-1 PLE Injection Module (`build_ple`, `qwen4exp.cpp:742-756, 2612-2815`)
Entered **at the very start of Layer `il = 1`**, **before** `blk.1.hc_attn_*`, transforming the 4-stream residual $H_{\text{in}} = \text{res\_hc} \in \mathbb{R}^{2048 \times 4 \times T}$ into $H_{\text{out}} \in \mathbb{R}^{2048 \times 4 \times T}$:

| Tensor (`blk.1.*`) | GGUF Type | Loaded Shape | Role |
| :--- | :--- | :--- | :--- |
| `blk.1.ple_value.weight` | `BF16` | `[2048, 2048]` | Projects $E_{\text{ple}}$ to shared per-token value |
| `blk.1.ple_key.weight` | `BF16` | `[2048, 8192]` | Projects $E_{\text{ple}}$ to 4-stream key (`[2048, 4, T]`) |
| `blk.1.ple_norm_key.weight` | `F32` | `[2048, 4]` *(reshaped from `[8192]`)* | Grouped RMSNorm gamma for PLE key |
| `blk.1.ple_norm_query.weight` | `F32` | `[2048, 4]` *(reshaped from `[8192]`)* | Grouped RMSNorm gamma for $H_{\text{in}}$ query |
| `blk.1.ple_norm_conv.weight` | `F32` | `[2048, 4]` *(reshaped from `[8192]`)* | Grouped RMSNorm gamma before dilated conv |
| `blk.1.ple_conv1d.weight` | `F16` *(cast to `F32`)* | `[4, 8192]` | Depthwise causal conv1d kernel ($K=4$, dilation $=3$) |

Exact elementwise equations for token $t \in [0, T)$ and HC stream $c \in \{0, 1, 2, 3\}$:
1. **Value & Per-Stream Key-Query Dot Product**:
   $$v_t = W_{\text{ple\_value}}^T E_{\text{ple}}[:, t] \in \mathbb{R}^{2048}$$
   $$k_{\text{raw}}[:, c, t] = \text{reshape}_{[2048, 4]}\!\left(W_{\text{ple\_key}}^T E_{\text{ple}}[:, t]\right)[:, c] \in \mathbb{R}^{2048}$$
   $$\hat{k}[:, c, t] = \text{RMSNorm}_{2048}(k_{\text{raw}}[:, c, t], \varepsilon) \odot \gamma_{\text{ple\_norm\_key}}[:, c]$$
   $$\hat{q}[:, c, t] = \text{RMSNorm}_{2048}(H_{\text{in}}[:, c, t], \varepsilon) \odot \gamma_{\text{ple\_norm\_query}}[:, c]$$
   $$s_{c, t} = \frac{1}{\sqrt{2048}} \sum_{e=0}^{2047} \hat{k}[e, c, t] \cdot \hat{q}[e, c, t] \in \mathbb{R} \qquad (\text{shape } [1, 4, T])$$
2. **Signed Square-Root Sigmoid Gate (`qwen4exp.cpp:2666-2670`)**:
   $$g_{c, t} = \sigma\!\left(\text{sgn}(s_{c, t}) \cdot \sqrt{\max(|s_{c, t}|, 10^{-6})}\right), \qquad \sigma(z) = \frac{1}{1 + e^{-z}}, \quad \text{sgn}(0) = 0$$
3. **Broadcast Value Gating & Pre-Conv Grouped RMSNorm**:
   $$\text{gated}[e, c, t] = v_t[e] \cdot g_{c, t} \in \mathbb{R}^{2048 \times 4 \times T}$$
   $$u[:, c, t] = \text{RMSNorm}_{2048}(\text{gated}[:, c, t], \varepsilon) \odot \gamma_{\text{ple\_norm\_conv}}[:, c] \in \mathbb{R}^{2048 \times 4 \times T}$$
   Flatten streams $u_{\text{flat}}[e + 2048 c, t] = u[e, c, t] \in \mathbb{R}^{8192 \times T}$.
4. **Dilated Depthwise Causal Conv1d ($K = 4$, $\text{dilation} = N_g = 3$, History $= (4-1)\times 3 = 9$ tokens) + SiLU (`qwen4exp.cpp:2757-2812`, `ops.cpp:10230-10369`)**:
   - Prepend the sequence's 9-token PLE conv history $P_{\text{state}} \in \mathbb{R}^{9 \times 8192 \times S_{\text{seq}}}$ (`cache_ple_r_l1`) along the time axis to form $\tilde{u}$ of length $9 + T_{\text{seq}}$, and write the new trailing 9-token window(s) back to `cache_ple_r_l1` (across `1 + n_rs_seq` rollback slots; see §2h).
   - For channel $m = e + 2048 c \in [0, 8192)$ and sequence token index $t$:
     $$\text{conv}[m, t] = \sum_{k=0}^{3} \tilde{u}[t + 3k,\; m] \cdot \text{float}(W_{\text{ple\_conv1d}}[k, m])$$
     *(Note tap ordering: $k=0$ multiplies $\tilde{u}[t]$ which is $t - 9$ relative to current position $t + 9$, and $k=3$ multiplies $\tilde{u}[t + 9] = u_{\text{flat}}[m, t]$, i.e., current token! Products are summed strictly in order $k = 0, 1, 2, 3$ in FP32 with FMA contraction disabled in `ops.cpp:10228`.)*
   - Apply SiLU: $\text{conv\_out}[m, t] = \frac{\text{conv}[m, t]}{1 + \exp(-\text{conv}[m, t])}$, reshaped to $[2048, 4, T]$.
5. **Two-Term Residual Addition (`qwen4exp.cpp:2814`, `ops.cpp:10364-10365`)**:
   $$H_{\text{out}}[e, c, t] = H_{\text{in}}[e, c, t] + \left(\text{gated}[e, c, t] + \text{conv\_out}[e, c, t]\right)$$
   *(Notice **both** the un-normed `gated` value and `conv_out` are summed first, then added to `hidden`!)*

---

### 2b. Hyper-Connections (`hc_*`)

`qwen4exp` has **no traditional pre-attn / pre-ffn / output RMSNorms**. Instead, it maintains $H_{\text{hc}} = 4$ parallel residual streams $\text{res\_hc} \in \mathbb{R}^{2048 \times 4 \times T}$ throughout the entire network (`qwen4exp.cpp:476-585`).

#### 1. Stream Initialization (`qwen4exp.cpp:685-701`)
Before Layer 0, `inpL` $\in \mathbb{R}^{2048 \times T}$ is replicated identically across all 4 streams:
$$\text{res\_hc}[e, c, t] = \text{inpL}[e, t] \quad \forall c \in \{0, 1, 2, 3\}, \qquad \text{res\_hc} \in \mathbb{R}^{2048 \times 4 \times T}$$

#### 2. Pre-Sublayer Mixing & Scatter-Weight Computation (`build_hc_mix`, `qwen4exp.cpp:478-555`)
Used in 3 places: (i) before attention/GDN (`hc_attn_*`), (ii) before MoE (`hc_ffn_*`), and (iii) as the final head norm/collapse (`output_hc_*` on trunk, `nextn.hc_head_*` on MTP, where `w_inject = nullptr`).

Given input streams $X \in \mathbb{R}^{2048 \times 4 \times T}$, norm gamma $W_{\text{norm}} \in \mathbb{R}^{2048 \times 4}$ (`F32`), low-rank down weight $W_{\text{down}} \in \mathbb{R}^{8192 \times 256}$ (`Q8_0` in trunk, `BF16` in `blk.40`), low-rank up weight $W_{\text{up}} \in \mathbb{R}^{256 \times 8192}$ (`BF16` in layers, `Q8_0` in `output_hc_up`), and optional inject weight $W_{\text{inject}} \in \mathbb{R}^{8192 \times 4}$ (`Q8_0` in trunk, `BF16` in `blk.40`):

1. **Per-Stream Grouped RMSNorm**:
   $$X_{\text{norm}}[:, c, t] = \text{RMSNorm}_{2048}(X[:, c, t], \varepsilon) \odot W_{\text{norm}}[:, c] \in \mathbb{R}^{2048 \times 4 \times T}$$
   Flatten streams to $X_{\text{flat}} \in \mathbb{R}^{8192 \times T}$ where $X_{\text{flat}}[e + 2048 c, t] = X_{\text{norm}}[e, c, t]$.
2. **Post-Sublayer Scatter Weights (`inject`, omitted for final head mixer)**:
   $$\text{inject}[:, t] = W_{\text{inject}}^T X_{\text{flat}}[:, t] \in \mathbb{R}^{4 \times T}$$
3. **Low-Rank Dynamic Gate (note $\frac{1}{4}$ scaling BEFORE SiLU!)**:
   $$\text{lo}[:, t] = \text{SiLU}\!\left(\frac{1}{4} \cdot \left(W_{\text{down}}^T X_{\text{flat}}[:, t]\right)\right) \in \mathbb{R}^{256 \times T}$$
   $$\text{gate}[:, t] = W_{\text{up}}^T \text{lo}[:, t] \in \mathbb{R}^{8192 \times T}$$
   *(Decode precision note, `qwen4exp.cpp:505-526`: when $T \le 8$, `llama.cpp` sets `src1` precision of $W_{\text{inject}}^T X_{\text{flat}}$ and $W_{\text{down}}^T X_{\text{flat}}$ to `F16` instead of dynamic `Q8_1` quantization, and sets `src1` precision of $W_{\text{up}}^T \text{lo}$ to `F32`; for $T > 8$ it uses default backend GEMM.)*
4. **Elementwise Sigmoid Gate & Mean Stream Collapse (`ops.cpp:11932-11951`)**:
   Reshaping $\text{gate}$ to $[2048, 4, T]$:
   $$\text{mixed}[e, t] = \frac{1}{4} \sum_{c=0}^{3} X_{\text{norm}}[e, c, t] \cdot \sigma(\text{gate}[e, c, t]) \in \mathbb{R}^{2048 \times T}$$

#### 3. Post-Sublayer Residual Writeback (`build_hc_combine`, `qwen4exp.cpp:557-585`)
Given `residual` $X \in \mathbb{R}^{2048 \times 4 \times T}$, sublayer output $B \in \mathbb{R}^{2048 \times T}$, and `inject` $\in \mathbb{R}^{4 \times T}$:
1. **Centered Scatter Weights (note $\frac{1}{4}$ inside $\sigma$ and $2\times$ outside, so $\text{inject}=0 \implies w=1$!)**:
   $$w_{c, t} = 2.0 \cdot \sigma\!\left(\frac{1}{4} \cdot \text{inject}[c, t]\right) \in (0, 2), \qquad w \in \mathbb{R}^{1 \times 4 \times T}$$
2. **Identity-Stream Residual Update (`comb == nullptr` in `ggml_dsv4_hc_post`, `ops.cpp:12024-12044`)**:
   $$X_{\text{next}}[e, c, t] = X[e, c, t] + B[e, t] \cdot w_{c, t} \in \mathbb{R}^{2048 \times 4 \times T}$$
   *(Unlike DeepSeek-V4, `qwen4exp` does **not** use a $4 \times 4$ Sinkhorn cross-stream transition matrix `comb`; each stream $c$ retains its own residual plus $w_{c,t} B[:, t]$.)*

---

### 2c. Recurrent / Linear Attention Layers (Gated DeltaNet, 30 Layers)

Active on all 30 layers `il < 40` with `il % 4 != 3` (`0,1,2, 4,5,6, ..., 36,37,38`).  
Input: `cur` $\in \mathbb{R}^{2048 \times T}$ (where $T = T_{\text{seq}} \cdot S_{\text{seq}}$ for $S_{\text{seq}}$ equal-length sequences in the `ubatch`).

#### 1. Layer Tensors (`qwen4exp.cpp:372-378, 404-413`)

| Tensor (`blk.{il}.*`, after loader split) | GGUF Type | Shape `[ne0, ne1]` | Description |
| :--- | :--- | :--- | :--- |
| `attn_qkv.weight` *(from `attn_qkv_gate`)* | `BF16` | `[2048, 8192]` | Projects `cur` to `[Q (2048) \| K (2048) \| V (4096)]` |
| `attn_gate.weight` *(from `attn_qkv_gate`)* | `BF16` | `[2048, 4096]` | Projects `cur` to output gate $z$ (`[128, 32, T]`) |
| `ssm_beta.weight` *(from `ssm_beta_alpha`)* | `Q8_0` | `[2048, 32]` | Projects `cur` to writing strength logits $\tilde{\beta}$ |
| `ssm_alpha.weight` *(from `ssm_beta_alpha`)* | `Q8_0` | `[2048, 32]` | Projects `cur` to decay time-step logits $\tilde{\alpha}$ |
| `ssm_dt.bias` | `F32` | `[32]` | Additive bias on $\tilde{\alpha}$ before `softplus` |
| `ssm_a` | `F32` | `[32]` | Precomputed $-\exp(A_{\text{log}}) < 0$ multiplier |
| `ssm_conv1d.weight` | `F32` | `[4, 8192]` | Depthwise causal conv1d kernel ($K_{\text{conv}} = 4$) |
| `ssm_norm.weight` | `F32` | `[128]` | Per-head RMSNorm gamma (shared across 32 V-heads) |
| `ssm_out.weight` | `BF16` | `[4096, 2048]` | Output projection back to $D = 2048$ |

#### 2. Input Projections & Gate Precomputation (`qwen4exp.cpp:1076-1090, 2154-2193`)
1. **QKV & Output Gate Projections**:
   $$\text{qkv\_mixed} = W_{\text{qkv}}^T \text{cur} \in \mathbb{R}^{8192 \times T_{\text{seq}} \times S_{\text{seq}}}, \qquad z = W_{\text{gate}}^T \text{cur} \in \mathbb{R}^{4096 \times T}$$
2. **Writing Strength $\beta \in (0, 1)$**:
   $$\beta = \sigma\!\left(W_{\beta}^T \text{cur}\right) \in \mathbb{R}^{1 \times 32 \times T_{\text{seq}} \times S_{\text{seq}}}$$
3. **Log-Decay Gate $g \le 0$ (`unary-ops.cpp:80-82`)**:
   $$\alpha_{\text{sp}} = \text{softplus}\!\left(W_{\alpha}^T \text{cur} + b_{\text{dt}}\right), \qquad \text{softplus}(x) = \begin{cases} x & x > 20.0\text{f} \\ \ln(1.0\text{f} + e^x) & x \le 20.0\text{f} \end{cases}$$
   $$g = \alpha_{\text{sp}} \odot \text{ssm\_a} \in \mathbb{R}^{1 \times 32 \times T_{\text{seq}} \times S_{\text{seq}}}$$

#### 3. Short Causal Conv1d + SiLU + Head Split + L2 Norm (`qwen4exp.cpp:2197-2277`)
1. **Causal Conv1d (`ops.cpp:10155-10206`)**:
   - Read 3-token conv history $R_{\text{state}} \in \mathbb{R}^{3 \times 8192 \times S_{\text{seq}}}$ from `cache_r_l{il}`, concatenate with transposed `qkv_mixed` ($\mathbb{R}^{T_{\text{seq}} \times 8192 \times S_{\text{seq}}}$) along `ne[0]` to get `conv_input` $\in \mathbb{R}^{(3 + T_{\text{seq}}) \times 8192 \times S_{\text{seq}}}$, and update `cache_r_l{il}` rollback slots `0..n_rs_seq` with trailing 3-token windows (`build_conv_state_at`, `qwen4exp.cpp:2509-2571`).
   - Depthwise causal convolution + SiLU for channel $c \in [0, 8192)$ and token $t \in [0, T_{\text{seq}})$:
     $$\text{conv\_raw}[c, t, s] = \sum_{k=0}^{3} \text{conv\_input}[t + k,\; c,\; s] \cdot W_{\text{conv1d}}[k, c] \quad (\text{FP32 sum}), \qquad \text{conv\_silu} = \text{SiLU}(\text{conv\_raw})$$
2. **Q / K / V Split**:
   Slice `conv_silu[:, t, s]` ($\mathbb{R}^{8192}$) along channel dim:
   - $q_{\text{conv}}$: bytes/elements `[0 .. 2047]` $\to$ reshaped `[128, 16, T_seq, S_seq]`
   - $k_{\text{conv}}$: elements `[2048 .. 4095]` $\to$ reshaped `[128, 16, T_seq, S_seq]`
   - $v$: elements `[4096 .. 8191]` $\to$ reshaped `[128, 32, T_seq, S_seq]`
3. **Per-Head L2 Normalization of $q_{\text{conv}}$ and $k_{\text{conv}}$ (`build_gdn_l2_norm`, `src/models/models.h:16-20`)**:
   **CRITICAL**: `llama.cpp` does **not** use `ggml_l2_norm` ($\max(\|x\|_2, \varepsilon)$). It uses `ggml_scale(ggml_rms_norm(x, eps / 128), 1 / sqrt(128))` with $\varepsilon = 10^{-6}$:
   $$\hat{q}[:, h_k, t, s] = \frac{q_{\text{conv}}[:, h_k, t, s]}{\sqrt{\frac{1}{128}\sum_{i=0}^{127} q_{\text{conv}}[i, h_k, t, s]^2 + \frac{10^{-6}}{128}}} \cdot \frac{1}{\sqrt{128}} \;=\; \frac{q_{\text{conv}}[:, h_k, t, s]}{\sqrt{\sum_{i=0}^{127} q_{\text{conv}}[i, h_k, t, s]^2 + 10^{-6}}}$$
   and identically for $\hat{k}[:, h_k, t, s]$ ($h_k \in \{0, \dots, 15\}$).
4. **Head Broadcast ($16 \to 32$)**:
   Because V-heads were modulo-permuted by the converter (§1.4), V-head $h \in \{0, \dots, 31\}$ uses key/query head $h_k = h \bmod 16$:
   $$q[:, h, t, s] = \hat{q}[:, h \bmod 16, t, s], \qquad k[:, h, t, s] = \hat{k}[:, h \bmod 16, t, s]$$

#### 4. Gated DeltaNet Recurrence & CPU Reference (`ops.cpp:11500-11690`, `delta-net-base.cpp:16-447`)
- **State Tensor Shape & Memory Layout**: For each sequence $s$ and V-head $h \in \{0, \dots, 31\}$, the recurrent matrix state has GGML shape `[128, 128, 32, S_seq]` (`524,288` `F32` floats = `2 MiB` per sequence per layer).
- **Transposed Storage Convention (`ops.cpp:11653-11654`)**: In flat memory for `(h, s)`, index `j * 128 + i` (`i = ne[0]` contiguous, `j = ne[1]`) stores $S_{i, j}$ where **$i \in [0, 128)$ indexes the key/query dimension** and **$j \in [0, 128)$ indexes the value dimension**! Thus `row j` (`&s_mem[j * 128]`, length 128 contiguous floats) corresponds to value component $v_j$ across all 128 key components $k_0 \dots k_{127}$.

For each `(h, s)` independently, iterating sequentially over $t = 0, \dots, T_{\text{seq}} - 1$ (`ggml_gdn_state_step`, `ops.cpp:11500-11520` + `11668-11673`):
1. **Exponential State Decay** (`kda == false` since `g->ne[0] == 1`):
   $$\gamma_t = \exp(g_{0, h, t, s}) \in (0, 1], \qquad S_{i, j} \leftarrow \gamma_t \cdot S_{i, j} \quad \forall i, j \in [0, 128)$$
2. **Associative Memory Read & Error Delta**:
   $$\text{For } j = 0 \dots 127: \quad \hat{v}_j = \sum_{i=0}^{127} S_{i, j} \, k[i, h_k, t, s], \qquad \delta_j = \beta_{0, h, t, s} \cdot \left(v[j, h, t, s] - \hat{v}_j\right)$$
3. **Rank-1 State Update**:
   $$\text{For } j = 0 \dots 127, \; i = 0 \dots 127: \quad S_{i, j} \leftarrow S_{i, j} + k[i, h_k, t, s] \cdot \delta_j$$
4. **Scaled Query Readout** ($\text{scale} = 1 / \sqrt{128} = 0.0883883476\text{f}$):
   $$\text{For } j = 0 \dots 127: \quad o[j, h, t, s] = \frac{1}{\sqrt{128}} \sum_{i=0}^{127} S_{i, j} \, q[i, h_k, t, s]$$

*(Note: When `cparams.fused_gdn_ch` is false during prefill $T_{\text{seq}} > 1$, `build_delta_net_chunking` in `delta-net-base.cpp:16-287` computes the exact algebraically equivalent WY chunk-parallel form with chunk size `CS = 64` using lower-triangular decay masks and `ggml_solve_tri`. On GPU/CPU with `fused_gdn_ar = true` and `fused_gdn_ch = true`, `ggml_gated_delta_net` executes directly.)*

#### 5. Sigmoid-Gated RMSNorm & Output Projection (`qwen4exp.cpp:1092-1102, 2294-2305`)
**CRITICAL QWEN4 DIFFERENCE (`qwen4exp.cpp:1097`)**: Unlike Qwen3.5 / Qwen3Next which use `SiLU(z)` in `RMSNormGated`, **`qwen4exp` uses `sigmoid(z)`**:
$$o_{\text{gated}}[:, h, t, s] = \left(\text{RMSNorm}_{128}(o[:, h, t, s], \varepsilon) \odot \gamma_{\text{ssm\_norm}}\right) \odot \sigma\!\left(z[:, h, t, s]\right) \in \mathbb{R}^{128 \times 32 \times T_{\text{seq}} \times S_{\text{seq}}}$$
Flatten `[128, 32, T_seq, S_seq]` to $o_{\text{flat}} \in \mathbb{R}^{4096 \times T}$ and project:
$$\text{attn\_out} = W_{\text{ssm\_out}}^T o_{\text{flat}} \in \mathbb{R}^{2048 \times T}$$

---

### 2d. Full-Attention Layers: QSA (Qwen Sparse Attention) + Gated GQA (10 Trunk Layers + MTP)

Active on trunk layers `il in {3, 7, 11, 15, 19, 23, 27, 31, 35, 39}` and MTP layer `il = 40`.  
Every full-attention layer in `Qwen4-35B-A3B` has `compress_ratio = 4` (`kpool = 4`), enabling **QSA (Qwen Sparse Attention)**: a parameter-light 4-head Lightning Indexer over 4-token pooled key blocks that selects up to `512` complete blocks (`2048` cells) plus the incomplete sequence tail (`<= 3` cells) for GQA attention.

#### 1. Layer Tensors (`qwen4exp.cpp:390-403`)

| Tensor (`blk.{il}.*`) | GGUF Type | Shape `[ne0, ne1]` | Description |
| :--- | :--- | :--- | :--- |
| `attn_q.weight` | `BF16` | `[2048, 8192]` | Interleaved `[Q_h (256) \| gate_h (256)]` for 16 heads |
| `attn_k.weight` | `BF16` | `[2048, 512]` | 2 KV heads $\times$ 256 head dim |
| `attn_v.weight` | `BF16` | `[2048, 512]` | 2 KV heads $\times$ 256 head dim |
| `attn_output.weight` | `BF16` | `[4096, 2048]` | Output projection $16 \times 256 \to 2048$ |
| `attn_q_norm.weight` | `F32` | `[256]` | Per-head Q RMSNorm gamma |
| `attn_k_norm.weight` | `F32` | `[256]` | Per-head K RMSNorm gamma |
| `indexer.q_proj.weight` | `BF16` | `[2048, 512]` | QSA indexer query projection ($4 \times 128$) |
| `indexer.k_proj.weight` | `BF16` | `[2048, 128]` | QSA indexer single-head key projection ($1 \times 128$) |
| `indexer.q_norm.weight` | `F32` | `[128]` | QSA indexer query RMSNorm gamma |
| `indexer.k_norm.weight` | `F32` | `[128]` | QSA indexer pooled-key RMSNorm gamma |

#### 2. Partial Interleaved M-RoPE (`GGML_ROPE_TYPE_IMROPE`, `ops.cpp:6408-6496, 6626-6651`)
Applied identically (with $d_{\text{rot}} = 64$, `sections = [11, 11, 10, 0]`, $\theta_{\text{base}} = 10^7$, no YaRN/linear scaling: `freq_scale = 1, ext_factor = -1, attn_factor = 1`) to:
- GQA `Qcur` (`[256, 16, T]`, first 64 of 256 channels rotated, channels `64..255` copied unchanged),
- GQA `Kcur` (`[256, 2, T]`, first 64 of 256 channels rotated, channels `64..255` copied unchanged),
- Indexer `q_idx` (`[128, 4, T]`, first 64 of 128 channels rotated, channels `64..127` copied unchanged),
- Indexer `pooled_k` (`[128, 1, N_new]`, rotated at each block's **first member's** M-RoPE position!).

**Exact Rotation Formula**:
For pair index $m \in \{0, 1, \dots, 31\}$ (since $d_{\text{rot}} / 2 = 32$ pairs):
- Base inverse frequency:
  $$\omega_m = 10000000.0^{-2m / 64} = \left(10^7\right)^{-m / 32}$$
- 4D M-RoPE position vector for token $t$ is $(p_t, p_h, p_w, p_e) \in \mathbb{Z}^4$ (`inp_pos` has length $4T$: `[p_t[0..T-1], p_h[0..T-1], p_w[0..T-1], p_e[0..T-1]]`):
  - **Interleaved sector selection** (`is_imrope == true`, `sect_dims = 11 + 11 + 10 + 0 = 32`, `sector = m % 32 = m`):
    $$p(m) = \begin{cases} p_t & \text{if } m \bmod 3 == 0 \text{ and } m < 33 \quad (m \in \{0,3,6,9,12,15,18,21,24,27,30\}: 11 \text{ pairs}) \\ p_h & \text{if } m \bmod 3 == 1 \text{ and } m < 33 \quad (m \in \{1,4,7,10,13,16,19,22,25,28,31\}: 11 \text{ pairs}) \\ p_w & \text{if } m \bmod 3 == 2 \text{ and } m < 30 \quad (m \in \{2,5,8,11,14,17,20,23,26,29\}: 10 \text{ pairs}) \end{cases}$$
  - **For all text-only tokens**: $p_t = p_h = p_w = p_e = \text{pos}_t$, so $p(m) \equiv \text{pos}_t$ for all $m \in \{0, \dots, 31\}$!
- **NeoX Half-Split Pair Offset (`n_offset = n_dims / 2 = 32`, `ops.cpp:6628-6629, 6480-6495`)**:
  With $\phi_m = p(m) \cdot \omega_m$:
  $$\begin{bmatrix} y[m] \\ y[m + 32] \end{bmatrix} = \begin{bmatrix} \cos \phi_m & -\sin \phi_m \\ \sin \phi_m & \cos \phi_m \end{bmatrix} \begin{bmatrix} x[m] \\ x[m + 32] \end{bmatrix} \quad (m = 0 \dots 31), \qquad y[d] = x[d] \;\; \forall d \in [64, D_{\text{head}})$$

#### 3. QSA Block-Sparse Indexer (`build_qsa_sel`, `qwen4exp.cpp:1326-1692`, `ops.cpp:12770-13222`)
The indexer cache (`mem_idx`) mirrors the main attention KV cache cell-for-cell (`n_kv` cells). Each cell $c$ stores **256 values** (`2 * idx_dim`, normally `F16` or `F32` matching KV cache):
- `[0 .. 127]`: token $c$'s **raw** indexer key $k_{\text{raw}}$ (un-normed, un-rotated!),
- `[128 .. 255]`: if cell $c$ is the representative (4th/last member, `r % 4 == 3`) of a complete 4-token block, that block's **pooled, normed, rotated** indexer key $k_{\text{pool}}$.

Step-by-step per `ubatch`:
1. **Raw Key Write**:
   $$k_{\text{raw}} = W_{\text{idx\_k}}^T \text{cur} \in \mathbb{R}^{128 \times T}$$
   Write `[k_raw ; 0_{128}]` into `mem_idx` at `k_idxs[0..T-1]`.
2. **Block Pooling (`kpool = 4`, Sequence-Order Grouping `indexer_kpool_by_order = true`)**:
   - Visible tokens of a sequence in cache/rank order $r = 0, 1, \dots, L - 1$ are partitioned into $N_{\text{pool\_real}} = \lfloor L / 4 \rfloor$ complete 4-token blocks $B_p = (c_{4p}, c_{4p+1}, c_{4p+2}, c_{4p+3})$ for $p = 0, \dots, N_{\text{pool\_real}} - 1$, plus an incomplete tail of $L \bmod 4 \in \{0, 1, 2, 3\}$ cells.
   - For every block $p$ newly completed (or dirtied) by this `ubatch`:
     $$\bar{k}_p = \frac{1}{4} \sum_{r=0}^{3} k_{\text{raw}}(c_{4p + r}) \in \mathbb{R}^{128}$$
     $$k_{\text{pool}}(p) = \text{IMRoPE}_{64}\!\left(\text{RMSNorm}_{128}(\bar{k}_p, \varepsilon) \odot \gamma_{\text{idx\_k\_norm}},\; \text{pos}(c_{4p})\right) \in \mathbb{R}^{128}$$
     *(Notice pooling happens **before** RMSNorm and IMRoPE, and IMRoPE uses the M-RoPE position of the block's **first** member $c_{4p}$!)* Scatter $k_{\text{pool}}(p)$ into `[128..255]` of representative cell $c_{4p+3}$.
3. **Short-Context Fast Path ($N_{\text{pool\_real}} \le 512$, i.e. context length $L \le 2051$ tokens)**:
   When `min(n_pool, 512) == n_pool` (and not using fixed-size CUDA graph capture), **every** complete block + tail is within the 2048+3 budget. `build_qsa_sel` skips `indexer.q_proj` and Lightning Indexer completely and returns `sel.all = true` (or standard causal mask), executing **exact dense causal GQA attention** while keeping `mem_idx` populated for when $L > 2051$.
4. **Long-Context Selection ($L > 2051$, `n_top_pool = 512`)**:
   - Compute 4-head indexer query:
     $$q_{\text{idx}} = \text{IMRoPE}_{64}\!\left(\text{RMSNorm}_{128}\!\left(\text{reshape}_{[128, 4, T]}(W_{\text{idx\_q}}^T \text{cur}), \varepsilon\right) \odot \gamma_{\text{idx\_q\_norm}},\; \text{inp\_pos}\right) \in \mathbb{R}^{128 \times 4 \times T}$$
   - **Rectified Multi-Head Score (`ggml_lightning_indexer`, `ops.cpp:12805-12813, 12892-12906`)**:
     For query token $t$ (with sequence rank $\text{rank}_t$ and position $\text{pos}_t$) and complete pool $p$ (whose 4th member has rank $\text{end}_p = 4p + 3$):
     $$\text{score}(t, p) = \begin{cases} \displaystyle \frac{1}{\sqrt{128}} \sum_{h=0}^{3} \max\!\left(0,\; \langle q_{\text{idx}}[:, h, t],\; k_{\text{pool}}(p) \rangle\right) & \text{if } 0 \le \text{end}_p \le \text{rank}_t \\ -\infty & \text{otherwise} \end{cases}$$
   - **Top-512 Pool Selection + Incomplete Tail**:
     Select the top $512$ pools $P_{\text{top}}(t)$ with highest $\text{score}(t, p)$ (ties broken toward smaller pool index $p$; pools with $-\infty$ are excluded from attention via `mask_sel` / `QSA_SELECT`).
     Expand selected pools to their $512 \times 4 = 2048$ member cells $\{c_{4p+r} : p \in P_{\text{top}}(t), r \in \{0,1,2,3\}\}$ and append the query's incomplete tail cells (the $0 \dots 3$ cells after the last complete pool visible to token $t$, or all cells from the last complete pool before the ubatch up to $t$).
     Apply standard causal mask on the selected cells: cell $c$ is visible to query $t$ iff $0 \le \text{pos}(c) \le \text{pos}_t$ (additive mask $0.0$ if visible, $-\infty$ otherwise).

#### 4. Main GQA Self-Attention & Sigmoid Output Gate (`qwen4exp.cpp:1901-1975`)
1. **Q + Gate, K, V Projections**:
   $$Q_{\text{full}} = W_q^T \text{cur} \in \mathbb{R}^{8192 \times T}, \qquad K_{\text{raw}} = W_k^T \text{cur} \in \mathbb{R}^{512 \times T}, \qquad V = \text{reshape}_{[256, 2, T]}(W_v^T \text{cur})$$
   De-interleave $Q_{\text{full}}$ per head $h \in \{0, \dots, 15\}$ (stride `512` floats between heads):
   $$Q_{\text{raw}}[:, h, t] = Q_{\text{full}}[512 h \dots 512 h + 255,\; t], \qquad \text{gate}_{\text{attn}}[256 h \dots 256 h + 255,\; t] = Q_{\text{full}}[512 h + 256 \dots 512 h + 511,\; t]$$
2. **QK RMSNorm + Partial IMRoPE**:
   $$Q[:, h, t] = \text{IMRoPE}_{64}\!\left(\text{RMSNorm}_{256}(Q_{\text{raw}}[:, h, t], \varepsilon) \odot \gamma_{\text{q\_norm}},\; \text{inp\_pos}_t\right) \in \mathbb{R}^{256 \times 16 \times T}$$
   $$K[:, h_{kv}, t] = \text{IMRoPE}_{64}\!\left(\text{RMSNorm}_{256}(K_{\text{raw}}[256 h_{kv} \dots 256 h_{kv} + 255, t], \varepsilon) \odot \gamma_{\text{k\_norm}},\; \text{inp\_pos}_t\right) \in \mathbb{R}^{256 \times 2 \times T}$$
   Append $(K, V)$ into the layer's KV cache at `k_idxs` / `v_idxs`.
3. **Scaled Dot-Product GQA over QSA-Selected Cells** (`kq_scale` $= 1 / \sqrt{256} = 0.0625\text{f}$, GQA group size $= 8$, so query head $h \in [0, 16)$ reads KV head $h_{kv} = \lfloor h / 8 \rfloor \in \{0, 1\}$):
   For query $t$, head $h$, over the visible QSA-selected cell set $\mathcal{C}(t)$ (`ops.cpp:13128-13156`):
   $$a_{t, h, c} = \frac{\langle Q[:, h, t],\; K_{\text{cache}}[:, \lfloor h/8 \rfloor, c] \rangle}{16.0}, \qquad p_{t, h, c} = \frac{\exp(a_{t, h, c} - \max_{c' \in \mathcal{C}(t)} a_{t, h, c'})}{\sum_{c' \in \mathcal{C}(t)} \exp(a_{t, h, c'} - \max_{c'' \in \mathcal{C}(t)} a_{t, h, c''})}$$
   $$O_{\text{pre}}[256 h \dots 256 h + 255,\; t] = \sum_{c \in \mathcal{C}(t)} p_{t, h, c} \, V_{\text{cache}}[:, \lfloor h/8 \rfloor, c] \in \mathbb{R}^{4096 \times T}$$
   *(Note: There is **no** sliding window, **no** attention sinks, and **no** attention logit soft-capping.)*
4. **Sigmoid Gate & Output Projection (`qwen4exp.cpp:1965-1972`)**:
   $$O_{\text{gated}} = O_{\text{pre}} \odot \sigma(\text{gate}_{\text{attn}}) \in \mathbb{R}^{4096 \times T}$$
   $$\text{attn\_out} = W_o^T O_{\text{gated}} \in \mathbb{R}^{2048 \times T}$$

---

### 2e. MoE + Gated Shared Expert FFN (`build_layer_ffn`, All 41 Blocks `0..40`)

Every block `il = 0..39` (trunk) and `il = 40` (MTP) uses an identical **256-expert top-8 SwiGLU MoE + 1 sigmoid-gated SwiGLU Shared Expert** (`qwen4exp.cpp:426-434, 2308-2364`; `src/llama-graph.cpp:2221-2620`).  
Input: `cur` $\in \mathbb{R}^{2048 \times T}$ (output of `hc_ffn_*` `build_hc_mix`).

#### 1. Layer Tensors

| Tensor (`blk.{il}.*`) | GGUF Type (`blk.0..39` / `blk.40`) | Shape `[ne0, ne1, ne2]` | Description |
| :--- | :--- | :--- | :--- |
| `ffn_gate_inp.weight` | `F32` *(loaded as `BF16` via `TENSOR_BF16_IF_EXACT`)* | `[2048, 256]` | Router linear projection ($2048 \to 256$, no bias) |
| `ffn_gate_exps.weight` | `Q8_0` / `BF16` (`blk.40`) | `[2048, 512, 256]` | 256 routed experts' SwiGLU gate projections |
| `ffn_up_exps.weight` | `Q8_0` / `BF16` (`blk.40`) | `[2048, 512, 256]` | 256 routed experts' SwiGLU up projections |
| `ffn_down_exps.weight` | `Q8_0` / `BF16` (`blk.40`) | `[512, 2048, 256]` | 256 routed experts' SwiGLU down projections |
| `ffn_gate_inp_shexp.weight` | `F32` | `[2048]` *(or `[2048, 1]` in `blk.40`)* | Shared expert scalar sigmoid gate vector |
| `ffn_gate_shexp.weight` | `BF16` | `[2048, 512]` | Shared expert SwiGLU gate projection |
| `ffn_up_shexp.weight` | `BF16` | `[2048, 512]` | Shared expert SwiGLU up projection |
| `ffn_down_shexp.weight` | `BF16` | `[512, 2048]` | Shared expert SwiGLU down projection |

#### 2. Routed MoE Computation (`n_expert = 256`, `n_expert_used = 8`, `norm_w = true`, `w_scale = 0.0f`)
For each token $t \in [0, T)$ with vector $x = \text{cur}[:, t] \in \mathbb{R}^{2048}$:
1. **Router Logits & Full-256 Softmax** (`LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX`, no router bias, no `exp_probs_b`, no group routing):
   $$\ell_t = W_{\text{gate\_inp}}^T x \in \mathbb{R}^{256}, \qquad p_t[e] = \frac{\exp(\ell_t[e] - \max_{e'} \ell_t[e'])}{\sum_{e'=0}^{255} \exp(\ell_t[e'] - \max_{e''} \ell_t[e''])} \quad (e = 0 \dots 255)$$
2. **Top-8 Selection & Probability Renormalization (`llama-graph.cpp:2337-2380`)**:
   - Select indices $\mathcal{E}_t = (e_0, \dots, e_7)$ of the 8 largest entries of $p_t$ (`ggml_argsort_top_k`).
   - Gather raw weights $\tilde{w}_r = p_t[e_r]$ for $r = 0 \dots 7$, and **renormalize** with `FP16_MIN_NORMAL` clamp (`6.103515625e-5f` $= 2^{-14}$):
     $$w_{\text{sum}} = \max\!\left(\sum_{r=0}^{7} \tilde{w}_r,\; 6.103515625 \times 10^{-5}\right), \qquad w_r = \frac{\tilde{w}_r}{w_{\text{sum}}} \quad (r = 0 \dots 7)$$
   - **Post-norm scale**: `hparams.expert_weights_scale == 0.0f`, so `if (w_scale != 0.0f && w_scale != 1.0f)` is **skipped** (effective scale $= 1.0$).
3. **Routed Expert SwiGLU & Weighted Reduction** (`swiglu_clamp_exp == 0`, so unclamped standard SwiGLU):
   $$\text{For } r = 0 \dots 7: \quad h_r = \text{SiLU}\!\left(W_{\text{gate\_exps}}[e_r]^T x\right) \odot \left(W_{\text{up\_exps}}[e_r]^T x\right) \in \mathbb{R}^{512}$$
   $$y_r = W_{\text{down\_exps}}[e_r]^T h_r \in \mathbb{R}^{2048}, \qquad \text{moe\_out}[:, t] = \sum_{r=0}^{7} w_r \, y_r \in \mathbb{R}^{2048}$$

#### 3. Sigmoid-Gated Shared Expert & Final Summation (`qwen4exp.cpp:2316-2363`)
1. **Shared Expert SwiGLU**:
   $$y_{\text{sh}}[:, t] = W_{\text{down\_shexp}}^T \left[\text{SiLU}\!\left(W_{\text{gate\_shexp}}^T x\right) \odot \left(W_{\text{up\_shexp}}^T x\right)\right] \in \mathbb{R}^{2048}$$
2. **Per-Token Scalar Sigmoid Gate**:
   $$g_{\text{sh}, t} = \sigma\!\left(\langle w_{\text{gate\_inp\_shexp}},\; x \rangle\right) \in (0, 1), \qquad \text{ffn\_shexp\_gated}[:, t] = g_{\text{sh}, t} \cdot y_{\text{sh}}[:, t]$$
3. **Final FFN Output**:
   $$\text{ffn\_out}[:, t] = \text{moe\_out}[:, t] + \text{ffn\_shexp\_gated}[:, t] \in \mathbb{R}^{2048}$$
   Followed immediately by `res_hc = build_hc_combine(res_hc, ffn_out, inject_ffn, il)` (§2b.3).

---

### 2f. Trunk Output Cropping, MTP Hidden Export, Final HC Head Mixer & LM Head

After Layer `il = 39` completes its FFN `build_hc_combine` (`qwen4exp.cpp:851-875`):
1. **MTP Hidden State Export (`t_h_nextn`)**:
   **Before** applying the final head mixer, the 4-stream trunk residual $\text{res\_hc} \in \mathbb{R}^{2048 \times 4 \times T}$ is flattened per token to:
   $$h_{\text{nextn}} = \text{reshape}_{[8192, T]}(\text{res\_hc}) \in \mathbb{R}^{8192 \times T} \text{ (F32)}$$
   *(Note: When MTP is inactive and only $T_{\text{out}} < T$ tokens request logits via `inp_out_ids`, `crop_before_nextn` crops `res_hc` at Layer 39 to $T_{\text{out}}$ rows; when MTP needs `t_h_nextn` for all tokens in the ubatch, `crop_after_nextn` crops `res_hc` to `inp_out_ids` **after** saving `t_h_nextn`!)*
2. **Final HC Head Mixer (Replaces `output_norm`, `qwen4exp.cpp:323-328, 862-868`)**:
   There is **no** `output_norm.weight`. The final stream collapse + normalization is a standard `build_hc_mix` call with `w_inject = nullptr`:
   - `output_hc_norm.weight`: `F32 [2048, 4]` (reshaped from `[8192]`)
   - `output_hc_down.weight`: `Q8_0 [8192, 256]`
   - `output_hc_up.weight`: `Q8_0 [256, 8192]`
   $$\text{cur} = \text{build\_hc\_mix}\!\left(\text{res\_hc}_{\text{out}},\; W_{\text{output\_hc\_norm}},\; W_{\text{output\_hc\_down}},\; W_{\text{output\_hc\_up}},\; \text{nullptr}\right) \in \mathbb{R}^{2048 \times T_{\text{out}}}$$
3. **Untied LM Head (`qwen4exp.cpp:338-342, 870-874`)**:
   With `output.weight` (`Q8_0 [2048, 248320]`, **not** tied to `token_embd.weight`):
   $$\text{logits} = W_{\text{output}}^T \text{cur} \in \mathbb{R}^{248320 \times T_{\text{out}}} \text{ (F32)}$$
   There is **no** final logit soft-capping or scaling.

---

### 2g. Multi-Token Prediction (MTP: `blk.40` / `graph_mtp`)

#### 1. Native `llama.cpp` Support (`blk.40` vs `mtpq8`)
- Upstream `llama.cpp` natively loads `blk.40.*` directly from `shard1` (`n_layer = 40`, `n_layer_all = 41`, `n_layer_nextn = 1`) and executes it in a dedicated MTP context (`cparams.ctx_type = LLAMA_CONTEXT_TYPE_MTP` $\to$ `LLM_GRAPH_TYPE_DECODER_MTP`, sharing the loaded `llama_model` weights, including `token_embd.weight` and `output.weight`, with `n_rs_seq = 0` and only 1 QSA KV+indexer layer at `il = 40`; `src/llama-model.cpp:2901-2907`, `common/common.cpp:1346-1356`).
- `blk.40` is a **full-attention QSA + MoE layer** (`is_recr(40) == false`, `is_ple(40) == false`, `compress_ratio[40] == 4`) with 6 extra `nextn.*` tensors (`30` tensors total in `shard1` after splitting `hc_{attn,ffn}_down_inject`):

| `blk.40` Tensor in `shard1` | Type | Loaded Shape | Mapping from HF / `mtpq8` (`mtp.*`) |
| :--- | :--- | :--- | :--- |
| `blk.40.nextn.enorm.weight` | `F32` | `[2048]` | `mtp.pre_fc_norm_embedding.weight` *(+1 folded)* |
| `blk.40.nextn.hnorm.weight` | `F32` | `[2048, 4]` *(from `[8192]`)* | `mtp.pre_fc_norm_hidden.weight` *(+1 folded)* |
| `blk.40.nextn.eh_proj.weight` | `BF16` | `[4096, 2048]` | `concat([mtp.fc_embedding.weight, mtp.fc_hidden.weight], dim=ne0)` |
| `blk.40.nextn.hc_head_norm.weight` | `F32` | `[2048, 4]` *(from `[8192]`)* | `mtp.hyper_connection_mixer.hc_norm.weight` *(+1 folded)* |
| `blk.40.nextn.hc_head_down.weight` | `BF16` | `[8192, 256]` | `mtp.hyper_connection_mixer.input_mix_weight_down.weight` |
| `blk.40.nextn.hc_head_up.weight` | `BF16` | `[256, 8192]` | `mtp.hyper_connection_mixer.input_mix_weight_up.weight` |
| `blk.40.{hc_attn_*, attn_*, indexer.*, hc_ffn_*, ffn_*}` | `BF16`/`F32` | Same as `blk.3` (§2d, §2e) | `mtp.layers.0.*` *(Note: `shard1` stores `blk.40.ffn_*_exps` as `BF16`; `mtpq8` quantized them to `Q8_0`)* |

#### 2. Exact MTP Forward Pass Equations (`graph_mtp`, `qwen4exp.cpp:877-1074`)
For a batch of $T$ MTP input positions with token IDs $x = [x_0, \dots, x_{T-1}]$ (e.g. $x_{t+1}$ at position $t+1$), M-RoPE positions `inp_pos`, and previous-position **4-stream flattened hidden states** $H_{\text{prev}} \in \mathbb{R}^{8192 \times T}$ (e.g. $h_t \in \mathbb{R}^{8192}$ paired with token $x_{t+1}$ at position $t+1$!):

1. **Token Embedding & `enorm`**:
   $$e[:, t] = \text{dequant\_f32}(\text{token\_embd.weight}[:, x_t]) \in \mathbb{R}^{2048 \times T}$$
   $$\hat{e}[:, t] = \text{RMSNorm}_{2048}(e[:, t], \varepsilon) \odot \gamma_{\text{nextn.enorm}} \in \mathbb{R}^{2048 \times T}$$
2. **Per-Stream `hnorm` on the 8192-Wide Hidden Input (`qwen4exp.cpp:970`)**:
   Reshape $H_{\text{prev}}$ to $[2048, 4, T]$ and apply grouped RMSNorm **independently per stream $c \in \{0, 1, 2, 3\}$**:
   $$\hat{h}[:, c, t] = \text{RMSNorm}_{2048}\!\left(H_{\text{prev}}[2048 c \dots 2048 c + 2047,\; t],\; \varepsilon\right) \odot \gamma_{\text{nextn.hnorm}}[:, c] \in \mathbb{R}^{2048 \times 4 \times T}$$
3. **Per-Stream Fusion Projection (`nextn.eh_proj`, `[4096, 2048]`, `qwen4exp.cpp:973-1003`)**:
   - **Concatenation order (`ggml_concat(..., dim=0)`)**: `e_norm` occupies indices **`[0 .. 2047]`** (first 2048 elements, identical across all 4 streams $c=0..3$) and `h_norm[:, c, t]` occupies indices **`[2048 .. 4095]`** (second 2048 elements, distinct per stream $c$):
     $$\text{res\_hc}[:, c, t] = W_{\text{eh\_proj}}^T \begin{bmatrix} \hat{e}[:, t] \\ \hat{h}[:, c, t] \end{bmatrix} \;=\; W_e^T \hat{e}[:, t] + W_h^T \hat{h}[:, c, t] \in \mathbb{R}^{2048 \times 4 \times T}$$
     *(For $T \le 8$, `llama.cpp` runs `ggml_concat` + single `mul_mat`; for $T > 8$ with `LLAMA_MTP_PF & 2` (default `3`), it splits $W_{\text{eh\_proj}} = [W_e \mid W_h]$ into $W_e^T \hat{e}$ ($T$ cols) + $W_h^T \hat{h}$ ($4T$ cols) to save 40% FLOPs, differing only by 1 FP32 addition rounding.)*
4. **MTP Block Sublayers (`il = 40`, `qwen4exp.cpp:1005-1029`)**:
   - Pre-attention HC mix: $\text{cur}, \text{inject}_a = \text{build\_hc\_mix}(\text{res\_hc}, \text{blk.40.hc\_attn\_*})$
   - *(Prefill KV-only shortcut: if `n_outputs == 0` and $T > 8$, `build_layer_attn(..., kv_only=true)` writes `blk.40` K, V, and QSA indexer keys/pools into `ctx_dft`'s cache and returns immediately!)*
   - Full QSA GQA attention (writing/reading `ctx_dft`'s own `il = 40` KV + indexer cache): $\text{cur} = \text{build\_layer\_attn}(\text{cur}, \text{inp\_pos}, 40)$
   - Post-attention HC combine: $\text{res\_hc} = \text{build\_hc\_combine}(\text{res\_hc}, \text{cur}, \text{inject}_a)$
   - *(Early output crop: if `inp_out_ids` selects $T_{\text{out}} < T$ output rows, e.g. catch-up rows with `output = false`, `res_hc` is cropped to $T_{\text{out}}$ rows **before** the MoE FFN so catch-up tokens skip the 256-expert MoE!)*
   - Pre-FFN HC mix $\to$ `build_layer_ffn(cur, 40)` (§2e) $\to$ post-FFN HC combine $\to \text{res\_hc} \in \mathbb{R}^{2048 \times 4 \times T_{\text{out}}}$.
5. **Chained Hidden State Export & MTP Head Mixer + Shared LM Head (`qwen4exp.cpp:1030-1074`)**:
   - Export $h_{\text{nextn}}^{\text{mtp}} = \text{reshape}_{[8192, T_{\text{out}}]}(\text{res\_hc})$ (`F32`) for multi-step MTP self-chaining.
   - Collapse streams using **`blk.40.nextn.hc_head_{norm,down,up}`** (NOT trunk's `output_hc_*`!):
     $$\text{cur} = \text{build\_hc\_mix}\!\left(\text{res\_hc},\; W_{\text{nextn.hc\_head\_norm}},\; W_{\text{nextn.hc\_head\_down}},\; W_{\text{nextn.hc\_head\_up}},\; \text{nullptr}\right) \in \mathbb{R}^{2048 \times T_{\text{out}}}$$
   - Project to vocabulary logits using the **shared trunk `output.weight`**:
     $$\text{logits}_{\text{mtp}} = W_{\text{output}}^T \text{cur} \in \mathbb{R}^{248320 \times T_{\text{out}}}$$

#### 3. Multi-Step Chained Drafting ($t+1 \dots t+S$), Verification & KV Refresh (`common/speculative.cpp:2515-3070`)
Suppose positions $0 \dots t$ are verified in `ctx_tgt`, `pending_h` holds $h_t^{\text{tgt}} \in \mathbb{R}^{8192}$, and $x_{t+1}$ was just sampled from `ctx_tgt` at position $t$:
1. **Prefill Alignment**: During prompt prefill of tokens $[x_0, \dots, x_t]$, `ctx_tgt` produces $h_0^{\text{tgt}}, \dots, h_t^{\text{tgt}}$. `ctx_dft` processes tokens $[x_1, \dots, x_t]$ at positions $[1, \dots, t]$ paired with **right-shifted** target hidden vectors $[h_0^{\text{tgt}}, \dots, h_{t-1}^{\text{tgt}}]$ (`kv_only = true`), leaving $h_t^{\text{tgt}}$ in `pending_h`.
2. **Chained Drafting of $S$ Speculative Tokens $\hat{x}_{t+2}, \dots, \hat{x}_{t+1+S}$**:
   - **Step $i = 0$**: Evaluate `graph_mtp` on `(tok = x_{t+1}, pos = t+1, h = h_t^tgt)` (prepend any deferred accepted catch-up tuples with `output = false`, see Step 4 below). Sample $\hat{x}_{t+2}$ from $\text{logits}_{\text{mtp}}$ and read $h_{t+1}^{\text{mtp}}$ from `graph_mtp`'s `t_h_nextn`.
   - **Step $i = 1, \dots, S - 1$**: Evaluate `graph_mtp` on `(tok = \hat{x}_{t+1+i}, pos = t+1+i, h = h_{t+i}^mtp)` — feeding **MTP's own `t_h_nextn` output** from step $i - 1$! Sample $\hat{x}_{t+2+i}$ and advance `ctx_dft`'s `blk.40` KV + indexer cache to position $t+1+i$.
3. **Target Verification Batch ($K = S + 1$ tokens)**:
   - `ctx_tgt` runs a single forward pass on $[x_{t+1}, \hat{x}_{t+2}, \dots, \hat{x}_{t+1+S}]$ at positions $[t+1, \dots, t+1+S]$ (`n_outputs = S + 1`), producing target logits $[248320, S+1]$ and true target hidden states $h_{t+1}^{\text{tgt}}, \dots, h_{t+1+S}^{\text{tgt}} \in \mathbb{R}^{8192}$.
   - Verify draft tokens against target logits: suppose $a \in [0, S]$ draft tokens are accepted ($a + 1$ tokens accepted including $x_{t+1}$, plus bonus/resampled token $x_{t+2+a}$ from row $a$ of target logits). Number of rejected tokens is $R = S - a$.
4. **Rollback & Deferred True-$h$ MTP KV Refresh**:
   - **Target rollback** (when $R > 0$): `llama_memory_seq_rm(mem_tgt, seq_id, t + 2 + a, -1)` evicts KV + QSA indexer cells at positions $\ge t + 2 + a$ and rolls back all 30 recurrent layers by $R$ tokens (§2h).
   - **MTP KV correction** (`speculative.cpp:2520-2553, 3058-3065`): Because `draft()` steps $i \ge 1$ wrote `ctx_dft` KV cells at positions $t+2 \dots t+1+S$ using self-chained $h^{\text{mtp}}$ instead of true $h^{\text{tgt}}$, `ctx_dft` calls `seq_rm(mem_dft, seq_id, t + 1, -1)` to drop all cells from $t+1$ onward, updates `pending_h` $= h_{t+1+a}^{\text{tgt}}$, and queues the $a + 1$ accepted tuples $(x_{t+1}, t+1, h_t^{\text{tgt}}), \dots, (x_{t+1+a}, t+1+a, h_{t+a}^{\text{tgt}})$ with `output = false` into `defer_tok`/`defer_h` so they are batch-decoded alongside $(x_{t+2+a}, t+2+a, h_{t+1+a}^{\text{tgt}})$ (`output = true`) in step $i = 0$ of the next `draft()` round!

---

### 2h. Memory & State Management (`llama-memory-hybrid-idx` + `llama-memory-recurrent`)

#### 1. Complete Per-Sequence State & Cache Inventory (`n_seq_max = 1`)

| Buffer | Layers | Dtype | Per-Layer Shape (1 seq, no rollback planes) | Per-Layer Size | Total Across Model (`1 seq`) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Trunk GQA KV Cache** (`K` + `V`) | 10 layers (`3,7,...,39`) | `F16` / `BF16` *(configurable)* | `K: [256, 2, L_ctx]`, `V: [256, 2, L_ctx]` (`2 KB / tok / layer`) | `2048 B × L_ctx` | `20.0 KiB / tok` (`640 MiB` @ `32k`) |
| **Trunk QSA Indexer Cache** (`mem_idx`) | 10 layers (`3,7,...,39`) | Matches `type_k` (`F16`/`BF16`) | `[256, 1, L_ctx]` (`raw[128] \| pooled[128]`, `512 B / tok / layer`) | `512 B × L_ctx` | `5.0 KiB / tok` (`160 MiB` @ `32k`) |
| **MTP GQA KV + Indexer Cache** (`ctx_dft`) | 1 layer (`40`) | `F16` / `BF16` | `K,V: [256, 2, L_ctx]` + `Idx: [256, 1, L_ctx]` | `2560 B × L_ctx` | `2.5 KiB / tok` (`80 MiB` @ `32k`) |
| **GDN Conv1d State** (`cache_r_l{il}`) | 30 layers (`il % 4 != 3`) | **`F32`** | `3 × 8192 = 24,576` floats $\times (1 + n_{\text{rs}})$ | `96 KiB × (1 + n_rs)` | `2.8125 MiB × (1 + n_rs)` (`16.88 MiB` @ `n_rs=5`) |
| **PLE Dilated Conv1d State** (`cache_ple_r_l1`) | 1 layer (`il = 1` ONLY) | **`F32`** | `9 × 8192 = 73,728` floats $\times (1 + n_{\text{rs}})$ | `288 KiB × (1 + n_rs)` | `0.28125 MiB × (1 + n_rs)` (`1.69 MiB` @ `n_rs=5`) |
| **GDN Matrix State $S$** (`cache_s_l{il}`) | 30 layers (`il % 4 != 3`) | **`F32`** | `128 × 128 × 32 = 524,288` floats *(see rollback modes below)* | **`2.00 MiB`** *(committed)* | **`60.00 MiB`** *(replay mode)* or `60 MiB × (1 + n_rs)` |
| **GDN Replay Stash** (`cache_gdn_stash_l{il}`) | 30 layers *(when `gdn_replay` on)* | **`F32`** | `6208 × 2(n_rs + 1)` floats (`k[2048]\|v[4096]\|g[32]\|b[32]`) | `24.25 KiB × 2(n_rs + 1)` | `8.53 MiB` @ `n_rs = 5` (`gdn_w = 6`) |

#### 2. Speculative Rollback of Recurrent States (`src/llama-memory-recurrent.cpp:78-132, 201-274`)
When verifying $K = S + 1$ tokens with up to $S \le n_{\text{rs\_seq}}$ draft tokens that may be rejected, `llama.cpp` uses **two complementary mechanisms**:

1. **Multi-Slot Trailing History for Small Conv Buffers (`cache_r_l{il}` and `cache_ple_r_l1`, `qwen4exp.cpp:2546-2568`)**:
   - Allocated with `(1 + n_rs_seq)` slots per sequence cell.
   - At the end of every forward pass, for each `slot` $r \in \{0, 1, \dots, n_{\text{rs\_seq}}\}$, `build_conv_state_at` copies the window of length `state_cols` (`3` for GDN conv, `9` for PLE conv) ending **`r` tokens before the end of the ubatch** (`s_idx = max(0, conv_input->ne[0] - state_cols - r)`).
   - Thus `slot = 0` holds the state after all $K$ tokens; `slot = R` holds the exact conv history as if the last $R$ rejected tokens had **never been evaluated**!
   - *(Chunked-prefill invariant, `llama-memory-recurrent.cpp:520-523`: `split_equal` forces the final `n_rs_seq + 1` tokens of a sequence to stay inside the same `ubatch` so all rollback slots are populated consistently.)*

2. **GDN Matrix State $S$ Rollback — Deferred-Commit Replay (`gdn_replay`, Default for `qwen4exp`) vs Snapshot Planes**:
   - **Mode A — Snapshot Planes (`LLAMA_GDN_REPLAY=0` or `n_seq_max > 1`, `delta-net-base.cpp:570-612`, `ops.cpp:11677-11684`)**:
     `cache_s_l{il}` allocates `(1 + n_rs_seq)` full `2 MiB` planes per layer (`360 MiB` total for `n_rs_seq = 5`). During the verify pass of $K$ tokens, after processing token $t \in [0, K)$, if `target_slot = K - 1 - t < 1 + n_rs_seq`, `ggml_gated_delta_net` writes a snapshot of $S$ into plane `target_slot`. When $R$ tokens are rejected, `seq_rm` sets `rs_idx[seq_id] = R`, so the next pass gathers its initial $S$ from plane $R$ (and conv histories from `slot = R`), then resets `rs_idx = 0`.
   - **Mode B — Deferred-Commit Input Replay (`gdn_replay == true`, Default when `n_rs_seq > 0 && n_seq_max == 1`, `llama-memory-recurrent.cpp:78-86, 201-212, 261-271`, `ops.cpp:11568-11688`)**:
     Saves `300 MiB` of VRAM and `300 MiB` of HBM write bandwidth per verify step! `cache_s_l{il}` stores **only 1 committed plane** (`60 MiB` total across 30 layers) holding $S$ **prior** to the last small decode/verify window ($T \le g_{\text{w}} = n_{\text{rs\_seq}} + 1$), while `cache_gdn_stash_l{il}` (double-buffered ping-pong `[6208, 2 * gdn_w]`) stashes each window token's post-L2-norm `k` (`2048`), `v` (`4096`), `g` (`32`), and `beta` (`32`) (`6208` floats/token).
     - When `seq_rm` rejects $R \le \text{replay\_n}$ tokens, it simply sets `rs_idx = R` (for `r_l` and `p_l` conv slots) and **decrements `replay_n -= R`**!
     - On the next forward pass, `ggml_gated_delta_net` first replays the `n_prefix = replay_n` surviving accepted tokens from the previous ping-pong half of `st_l` onto $S_{\text{committed}}$, writes that newly committed state back to `cache_s_l{il}`, and then evaluates & stashes the new window into the opposite ping-pong half of `st_l`!

---

## 3. Numerical, Quantization & Differential Verification Reference

### 3.1 Exact Weight Quantization Profile of `Qwen4-35B-A3B-UD-Q8_K_XL` (`shard1` + `shard2`)

Despite the `"UD-Q8_K_XL"` label, **zero super-block K-quants (`Q4_K`, `Q6_K`, `Q8_K`) exist anywhere in `shard1` or `shard2`**. Every tensor in the 912-tensor checkpoint uses one of **four** formats:
- **`F32` (335 tensors)**: All RMSNorm gammas (`hc_*_norm`, `output_hc_norm`, `attn_{q,k}_norm`, `indexer.{q,k}_norm`, `ssm_norm`, `ple_norm_*`, `nextn.{enorm,hnorm,hc_head_norm}`), `ffn_gate_inp.weight` *(losslessly narrowed to `BF16` at load if lower 16 mantissa bits are all zero, `TENSOR_BF16_IF_EXACT`)*, `ffn_gate_inp_shexp.weight`, `ssm_a`, `ssm_dt.bias`, `ssm_conv1d.weight`.
- **`BF16` (341 tensors)**: All full-attention projections (`attn_{q,k,v,output}`, `indexer.{q,k}_proj`), all linear-attention `attn_qkv_gate` (`attn_qkv`, `attn_gate`) and `ssm_out`, all `hc_{attn,ffn}_up`, all shared experts (`ffn_{gate,up,down}_shexp`), `blk.1.ple_{key,value}`, and **all** non-F32 tensors in `blk.40` (including `blk.40.ffn_{gate,up,down}_exps` and `blk.40.nextn.eh_proj`).
- **`F16` (1 tensor)**: `blk.1.ple_conv1d.weight` (`[4, 8192]`, explicitly cast to `F32` before multiplication).
- **`Q8_0` (235 tensors)**: `token_embd.weight`, `output.weight`, `per_layer_token_embd.weight` (`shard2`), `output_hc_{down,up}.weight`, and for `blk.0..39`: `ffn_{gate,up,down}_exps.weight`, `hc_{attn,ffn}_down_inject.weight`, and `ssm_beta_alpha.weight`.

### 3.2 `Q8_0` / `Q8_1` Block Layouts & Dot-Product Accumulation Rules

#### 1. Block Structs (`ggml/src/ggml-common.h:251-270`, Block Size `QK = 32`)
```c
typedef struct {
    ggml_half d;       // FP16 scale factor delta (2 bytes)
    int8_t    qs[32];  // 32 signed 8-bit quants (32 bytes) -> 34 bytes / block
} block_q8_0;

typedef struct {
    ggml_half d;       // FP16 scale factor delta = amax / 127.0f (rounded to FP16)
    ggml_half s;       // FP16 block sum = d * sum_{j=0..31} qs[j] (unused by Q8_0 dot, 0-offset)
    int8_t    qs[32];  // 32 signed 8-bit quants -> 36 bytes / block
} block_q8_1;
```
- **`Q8_0` Row Dequantization (`to_float`, used for `token_embd` & `per_layer_token_embd` `get_rows`)**:
  For block $b = \lfloor i / 32 \rfloor$, lane $j = i \bmod 32$: `x_f32[i] = fp16_to_fp32(blk[b].d) * (float) blk[b].qs[j]`.
- **Dynamic Activation Quantization (`F32 -> Q8_0` on CPU, `F32 -> Q8_1` on HIP/CUDA `quantize.cu:85-100`)**:
  For each 32-float block $x_{0..31}$:
  $$\text{amax} = \max_{0 \le j < 32} |x_j|, \qquad d_{\text{f32}} = \frac{\text{amax}}{127.0\text{f}}, \qquad q_j = \begin{cases} 0 & \text{amax} == 0 \\ \text{int8}\!\left(\text{roundf}(x_j / d_{\text{f32}})\right) & \text{amax} > 0 \end{cases}, \qquad d_{\text{f16}} = \text{fp32\_to\_fp16}(d_{\text{f32}})$$

#### 2. `Q8_0` Matrix-Vector / Matrix-Matrix Accumulation Order
For inner dimension $K$ ($N_b = K / 32$ blocks):
- **CPU (`ggml_vec_dot_q8_0_q8_0`, `quants.c:451-479`) & HIP/CUDA (`vec_dot_q8_0_q8_1`, `vecdotq.cuh:266-278, 910-925`)**:
  Within each 32-element block $b \in [0, N_b)$, integer products accumulate **exactly in `int32`** (via `__dp4a` on HIP/CUDA), then scale in **`F32`** by the product of the two `FP16->FP32` block scales, and accumulate across blocks in **`F32`**:
  $$\text{sumi}_b = \sum_{j=0}^{31} \text{int32}(w_b.\text{qs}[j]) \cdot \text{int32}(x_b.\text{qs}[j]) \in [-32 \cdot 127^2,\; 32 \cdot 127^2]$$
  $$\text{dot} = \sum_{b=0}^{N_b - 1} \left(\text{fp16\_to\_fp32}(w_b.d) \cdot \text{fp16\_to\_fp32}(x_b.d)\right) \cdot \text{float}(\text{sumi}_b) \quad (\text{FP32 accumulator})$$
- **`hc_*` Decode Exception (`qwen4exp.cpp:505-526`)**: When $T \le 8$, `hc_{attn,ffn}_down` (`Q8_0`), `hc_{attn,ffn}_inject` (`Q8_0`), and `output_hc_down` (`Q8_0`) set `ggml_prec_set_src(mm, GGML_PREC_F16, 1)` so HIP/CUDA does **not** quantize `xn` to `Q8_1` (dequantizing/multiplying against `F16` activations with `F32` accumulation instead), and `w_up` sets `GGML_PREC_F32` on `lo` (`[256, T]`)!
- **`BF16` Weights × `F32` Activations**:
  - CPU (`ggml_vec_dot_bf16`, `vec.cpp:139-262`): converts `F32` activations to `BF16` and accumulates `BF16 × BF16` products in `F32` SIMD accumulators.
  - HIP/CUDA: GEMV (`T` small) multiplies `BF16` weights against `F32` activations directly in `F32` registers (warp-reduced in `F32`); batched GEMM (`hipBLAS` / MFMA / WMMA) converts `F32` activations to `BF16` and accumulates matrix tiles in **`F32`** (`computeType = HIPBLAS_COMPUTE_32F`), outputting **`F32`** tensors between all graph ops.
- **`RMSNorm` Variance Reduction (`ops.cpp:4245-4253`)**:
  - CPU accumulates $\sum_{i=0}^{D-1} x_i^2$ in `ggml_float` (`double`), then casts `mean = (float)(sum / D)` and computes `scale = 1.0f / sqrtf(mean + eps)` in `F32`.
  - HIP/CUDA accumulates $\sum x_i^2$ in **`F32`** (`float`) warp shuffle reductions, then `rsqrtf(sum / D + eps)` in `F32`. All intermediate graph activations (`res_hc`, `cur`, `Qcur`, `Kcur`, `Vcur`, `qkv_mixed`, `state`, `logits`) are **`F32`** (except KV cache casts to `F16` inside `build_attn_qsa`).

---

### 3.3 `cb_eval` Graph Tensor Hooking for Layer-by-Layer Differential Verification

#### 1. How `llama.cpp` Names & Hooks Every Intermediate Tensor
In `src/llama-context.cpp:274, 2180, 4268-4274`, passing `llama_context_params::cb_eval` (or `--eval-callback` / custom test harness) registers a callback invoked by `ggml_backend_sched` immediately before (`ask == true`, return `true` to observe) and immediately after (`ask == false`, copy tensor data via `ggml_backend_tensor_get(t, host_buf, 0, ggml_nbytes(t))`) executing any node.  
Every `cb(cur, name, il)` call in `qwen4exp.cpp` assigns the exact `ggml_tensor::name`:
- If `il >= 0`: **`"<name>-<il>"`** (e.g. `"hc_mixed-0"`, `"ple_gate-1"`, `"Qcur_normed-3"`, `"ffn_out-39"`, `"mtp_eh_proj-40"`).
- If `il == -1`: **`"<name>"`** (e.g. `"model.input_embed"`, `"hc_init"`, `"h_nextn"`, `"result_norm"`, `"result_output"`).

> **Note on Fused Ops**: To dump every fine-grained intermediate tensor in `llama.cpp` without backend kernel fusion hiding internal nodes, run the `llama.cpp` reference dump with `-fa off` (or keep `-fa on` and set `LLAMA_PLE_MIX=0 LLAMA_QSA_DECODE=0 LLAMA_LI_TOPK=0` / disable fused HC if inspecting pre-collapse HC gates).

#### 2. Complete Ordered Checkpoint Tensor Map per Forward Pass

| Stage | Tensor Name (`ggml_get_name(t)`) | Shape (GGML `[ne0, ne1, ne2, ne3]`) | Meaning |
| :--- | :--- | :--- | :--- |
| **Input** | `model.input_embed` | `[2048, T]` | Dequantized token embeddings `inpL` |
| **Input** | `ple_embd` *(if non-host PLE)* | `[2048, T]` | Gathered 16-head Layer-1 PLE n-gram rows |
| **Input** | `hc_init` | `[2048, 4, T]` | Initial 4-stream residual (`4` copies of `inpL`) |
| **PLE (`il = 1` only)** | `ple_gate-1` | `[1, 4, T]` | Signed-sqrt sigmoid gate per stream |
| **PLE (`il = 1` only)** | `ple_gated_value-1` / `ple_conv_out-1` *(or `ple_mix-1`)* | `[2048, 4, T]` | Gated PLE value & dilated conv SiLU output (or fused output) |
| **Pre-Attn HC (`0..40`)** | `hc_norm-{il}` *(1st)* | `[8192, T]` | Grouped RMSNorm $\times$ `hc_attn_norm` |
| **Pre-Attn HC (`0..40`)** | `hc_inject-{il}` *(1st)*, `hc_gate-{il}` *(1st)* | `[4, T]`, `[8192, T]` | Scatter logits & low-rank up-projected gate |
| **Pre-Attn HC (`0..40`)** | `hc_mixed-{il}` *(1st)* | `[2048, T]` | Collapsed `[2048, T]` input to GDN or QSA |
| **GDN (`il % 4 != 3`)** | `linear_attn_qkv_mixed-{il}`, `z-{il}` | `[8192, T_seq, S]`, `[4096, T]` | Raw `wqkv` and `wqkv_gate` projections |
| **GDN (`il % 4 != 3`)** | `beta_sigmoid-{il}`, `a_softplus-{il}`, `gate-{il}` | `[1, 32, T_seq, S]` | $\beta = \sigma(\dots)$, $\text{softplus}(\alpha + b_{dt})$, $g = \text{sp} \cdot \text{ssm\_a}$ |
| **GDN (`il % 4 != 3`)** | `conv_output_raw-{il}`, `conv_output_silu-{il}` | `[8192, T_seq, S]` | Causal `conv1d` output before & after SiLU |
| **GDN (`il % 4 != 3`)** | `state_predelta-{il}`, `q_conv_predelta-{il}`, `k_conv_predelta-{il}` | `[128,128,32,S]`, `[128,16..32,T_seq,S]` | Incoming $S$ state & L2-normed $q, k$ |
| **GDN (`il % 4 != 3`)** | `attn_output-{il}`, `final_output-{il}`, `linear_attn_out-{il}` | `[128,32,T_seq,S]`, `[4096,T]`, `[2048,T]` | Delta-rule readout, sigmoid-gated RMSNorm, `ssm_out` output |
| **QSA (`3,7,..,39,40`)** | `indexer_k_raw-{il}`, `indexer_pool_k_new-{il}`, `indexer_q-{il}` | `[128,T]`, `[128,N_new]`, `[128,4,T]` | QSA indexer raw keys, newly pooled+normed+IMRoPE keys, normed+IMRoPE queries |
| **QSA (`3,7,..,39,40`)** | `indexer_score-{il}`, `indexer_top_k-{il}`, `indexer_rows-{il}` | `[N_pool,T]`, `[512,T]`, `[N_sel,T]` | Lightning indexer pool scores, top-512 pools, selected KV cells |
| **QSA (`3,7,..,39,40`)** | `Qcur_full-{il}`, `Qcur_normed-{il}`, `Kcur_normed-{il}` | `[8192,T]`, `[256,16,T]`, `[256,2,T]` | Interleaved `[Q\|gate]`, QK after RMSNorm (pre-RoPE) |
| **QSA (`3,7,..,39,40`)** | `Qcur-{il}`, `Kcur-{il}`, `Vcur-{il}`, `gate_reshaped-{il}` | `[256,16,T]`, `[256,2,T]`, `[256,2,T]`, `[4096,T]` | Post-IMRoPE Q/K, V, and contiguous attention gate |
| **QSA (`3,7,..,39,40`)** | `kqv_out-{il}` / `attn_pregate-{il}`, `attn_gated-{il}`, `attn_output-{il}` | `[4096,T]`, `[4096,T]`, `[2048,T]` | Raw GQA output, after $\odot \sigma(\text{gate})$, and after `wo` |
| **Post-Attn HC** | `hc_combine-{il}` *(1st)* | `[2048, 4, T]` | 4-stream residual after attention/GDN writeback |
| **Pre-FFN HC** | `hc_mixed-{il}` *(2nd)* | `[2048, T]` | Collapsed `[2048, T]` input to MoE + Shared Expert |
| **MoE + Shared (`0..40`)** | `ffn_shexp-{il}`, `shared_expert_gate_sigmoid-{il}`, `ffn_shexp_gated-{il}` | `[2048,T]`, `[1,T]`, `[2048,T]` | Shared expert SwiGLU, scalar sigmoid gate, gated output |
| **MoE + Shared (`0..40`)** | `ffn_moe_logits-{il}`, `ffn_moe_probs-{il}`, `ffn_moe_topk-{il}`, `ffn_moe_weights_norm-{il}` | `[256,T]`, `[256,T]`, `[8,T]`, `[8,T]` | Router logits, softmax, top-8 IDs, renormalized weights |
| **MoE + Shared (`0..40`)** | `ffn_moe_out-{il}`, `ffn_out-{il}` | `[2048, T]`, `[2048, T]` | Routed MoE sum and `moe_out + ffn_shexp_gated` |
| **Layer End (`0..39`)** | `l_last-{il}` *(alias of 2nd `hc_combine-{il}`)* | `[2048, 4, T]` | **Canonical end-of-layer 4-stream residual** |
| **Trunk Head** | `h_nextn`, `result_norm`, `result_output` | `[8192,T]`, `[2048,T_out]`, `[248320,T_out]` | Pre-head-mix MTP tap, `output_hc_*` output, final logits |
| **MTP (`il = 40`)** | `mtp_tok_embd-40`, `mtp_enorm-40`, `mtp_hnorm-40`, `mtp_eh_proj-40` | `[2048,T]`, `[2048,4,T]`, `[2048,4,T]`, `[2048,4,T]` | MTP token embd, normed embd, per-stream normed $h$, initial 4-stream `res_hc` |
| **MTP (`il = 40`)** | `h_nextn-40`, `result_norm`, `result_output` | `[8192,T_out]`, `[2048,T_out]`, `[248320,T_out]` | Self-chained MTP 4-stream $h$, `nextn.hc_head_*` output, MTP draft logits |
