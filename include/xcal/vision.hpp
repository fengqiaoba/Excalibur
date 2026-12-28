#pragma once

#include <hip/hip_runtime_api.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "xcal/types.hpp"

namespace xcal {

// ============================================================================
// Vision Mode & Qwen4-35B-A3B mmproj Constants (M8.1-Vision Stage 2A)
// ============================================================================

enum class VisionMode : uint8_t {
    kOff = 0,      // Vision disabled (0 B host/device overhead)
    kDynamic = 1,  // Host-resident mmproj weights + zero-resident transient VRAM borrow
};

const char* vision_mode_name(VisionMode mode) noexcept;
bool parse_vision_mode_str(const std::string& s, VisionMode* out) noexcept;

// Qwen4 special token IDs verified from Qwen4-35B-A3B GGUF vocabulary
inline constexpr int32_t kQwen4VisionStartTokenId = 248053;  // <|vision_start|>
inline constexpr int32_t kQwen4VisionEndTokenId = 248054;    // <|vision_end|>
inline constexpr int32_t kQwen4VisionPadTokenId = 248055;    // <|vision_pad|>
inline constexpr int32_t kQwen4ImagePadTokenId = 248056;     // <|image_pad|> (also ple.image_token_id)

// Safety bounds for HTTP/memory image decoding (prevent OOM / decompression bombs / int overflow)
inline constexpr uint32_t kVisionMaxImagesPerRequest = 8U;
inline constexpr std::size_t kVisionMaxHttpImageBytes = 16ULL * 1024ULL * 1024ULL;
inline constexpr std::size_t kVisionMaxDecodeInputBytes = 64ULL * 1024ULL * 1024ULL;
inline constexpr uint32_t kVisionMaxImageDimension = 16384U;
inline constexpr uint64_t kVisionMaxImagePixels = 64ULL * 1024ULL * 1024ULL;

struct VisionModelHparams {
    std::string projector_type;
    uint32_t patch_size = 16;
    uint32_t spatial_merge_size = 2;
    uint32_t image_size = 768;
    uint32_t n_embd = 1152;
    uint32_t n_ff = 4304;
    uint32_t n_layers = 27;
    uint32_t n_heads = 16;
    uint32_t projection_dim = 2048;
    uint32_t pos_grid_side = 48;  // sqrt(v.position_embd.weight.ne[1]) = 48
    float layer_norm_eps = 1e-6f;
    bool use_gelu = true;
    std::array<float, 3> image_mean{0.5f, 0.5f, 0.5f};
    std::array<float, 3> image_std{0.5f, 0.5f, 0.5f};
    uint32_t min_image_tokens = 8;
    uint32_t max_image_tokens = 4096;

    uint32_t d_head() const noexcept { return (n_heads > 0U) ? (n_embd / n_heads) : 0U; }
    uint32_t align_size() const noexcept { return patch_size * spatial_merge_size; }
    uint32_t min_pixels() const noexcept {
        return min_image_tokens * align_size() * align_size();
    }
    uint32_t max_pixels() const noexcept {
        return max_image_tokens * align_size() * align_size();
    }
};

// Decoded RGB image buffer (row-major uint8_t [height, width, 3])
struct VisionRgbImage {
    uint32_t width = 0;
    uint32_t height = 0;
    std::vector<uint8_t> rgb;

    bool valid() const noexcept {
        return width > 0U && height > 0U &&
               rgb.size() == static_cast<std::size_t>(width) * height * 3U;
    }
};

// Encoded visual tokens ready for Prefill injection + 2D IMRoPE coordinates
struct VisionEncodedImage {
    uint32_t resized_width = 0;
    uint32_t resized_height = 0;
    uint32_t grid_x = 0;    // Merged visual token grid width  (resized_width  / 32)
    uint32_t grid_y = 0;    // Merged visual token grid height (resized_height / 32)
    uint32_t n_tokens = 0;  // grid_x * grid_y
    uint32_t proj_dim = 0;  // 2048
    std::vector<float> embeddings;  // [n_tokens, proj_dim] FP32
    double preprocess_ms = 0.0;
    double encode_ms = 0.0;
    double refill_ms = 0.0;
    uint32_t borrowed_vram_slots = 0;
    std::size_t peak_vram_bytes = 0;

    uint32_t mrope_pos_advance() const noexcept {
        return (grid_x > grid_y) ? grid_x : grid_y;
    }
};

// Describes one image span inside a flat multimodal prompt token sequence:
// tokens[start_index .. start_index + n_tokens - 1] are `<|image_pad|>` (248056)
// whose embeddings are replaced by `embeddings` ([n_tokens, 2048] FP32) and whose
// 2D IMRoPE positions are computed from `(grid_x, grid_y)`.
struct MultimodalImageSpan {
    uint32_t start_index = 0;
    uint32_t grid_x = 0;
    uint32_t grid_y = 0;
    uint32_t n_tokens = 0;
    const float* embeddings = nullptr;  // [n_tokens, 2048] FP32
};

// Prepared multimodal prompt with expanded <|vision_start|> + N*<|image_pad|> + <|vision_end|>,
// per-token 4D IMRoPE coordinates [n_tokens * 4] (token-major {t, h, w, e}), and trailing
// rope_pos_delta = n_tokens - logical_end_pos for subsequent decode/MTP steps.
struct MultimodalPromptPlan {
    std::vector<int32_t> tokens;
    std::vector<int32_t> pos_4d;  // [tokens.size() * 4], token-major {t, h, w, e}
    std::vector<MultimodalImageSpan> image_spans;
    int32_t rope_pos_delta = 0;   // kv_cell_pos - rope_pos after prompt
    uint32_t logical_end_pos = 0;
};

// ============================================================================
// Image Decode & Preprocessing Utilities (Callable directly by Stage 2B HTTP)
// ============================================================================

bool vision_probe_image_memory(const uint8_t* data,
                               std::size_t size,
                               uint32_t* out_width,
                               uint32_t* out_height,
                               std::string* err_out = nullptr);

bool vision_decode_image_memory(const uint8_t* data,
                                std::size_t size,
                                VisionRgbImage* out,
                                std::string* err_out = nullptr);

bool vision_decode_image_file(const std::string& path,
                              VisionRgbImage* out,
                              std::string* err_out = nullptr);

// Qwen4 smart-resize target dimensions (matches upstream llama.cpp mtmd_image_preprocessor_dyn_size)
std::pair<uint32_t, uint32_t> vision_smart_resize_dims(uint32_t src_w,
                                                       uint32_t src_h,
                                                       const VisionModelHparams& hp) noexcept;

// Pillow-compatible bicubic resize (a = -0.5, 22-bit fixed point, matches upstream llama.cpp bit-for-bit)
bool vision_resize_bicubic_pillow(const VisionRgbImage& src,
                                  uint32_t dst_w,
                                  uint32_t dst_h,
                                  VisionRgbImage* out,
                                  std::string* err_out = nullptr);

// Builds expanded token list + 4D IMRoPE positions from interleaved text chunks and encoded images.
// `text_chunks.size()` must equal `images.size() + 1`:
//   text_chunks[0], <|vision_start|>, N0 * <|image_pad|>, <|vision_end|>, text_chunks[1], ...
bool build_multimodal_prompt_plan(const std::vector<std::vector<int32_t>>& text_chunks,
                                  const std::vector<const VisionEncodedImage*>& images,
                                  uint32_t start_logical_pos,
                                  MultimodalPromptPlan* out_plan,
                                  std::string* err_out = nullptr);

// ============================================================================
// Host-Resident mmproj VisionEncoder (0 B Permanent VRAM in Dynamic Mode)
// ============================================================================

class VisionEncoder {
public:
    VisionEncoder();
    ~VisionEncoder();

    VisionEncoder(const VisionEncoder&) = delete;
    VisionEncoder& operator=(const VisionEncoder&) = delete;

    // Loads mmproj GGUF weights into ordinary pageable Host RAM (0 B VRAM, 0 B GTT).
    bool load_mmproj_gguf(const std::string& mmproj_path,
                          std::string* err_out = nullptr);
    void release() noexcept;

    bool is_loaded() const noexcept;
    const VisionModelHparams& hparams() const noexcept;
    std::size_t host_weight_bytes() const noexcept;
    const std::string& mmproj_path() const noexcept;

    // Computes exact transient VRAM workspace bytes required for an image of size (src_w, src_h).
    std::size_t required_vram_bytes_for_image(uint32_t src_w, uint32_t src_h) const noexcept;

    // Encodes an RGB image using caller-supplied transient VRAM slice [d_vram_base, d_vram_bytes)
    // (borrowed from ExpertCache tail slots by Engine) and optional pinned bounce buffer
    // (shared_dma_ring_host_base) so zero hipMalloc and zero extra GTT occur.
    // Optional `copy_stream` enables per-layer H2D/compute overlap on dedicated SDMA stream.
    bool encode_rgb_on_borrowed_vram(const VisionRgbImage& rgb,
                                     void* d_vram_base,
                                     std::size_t d_vram_bytes,
                                     void* h_pinned_bounce,
                                     std::size_t h_pinned_bounce_bytes,
                                     hipStream_t stream,
                                     VisionEncodedImage* out,
                                     std::string* err_out = nullptr,
                                     hipStream_t copy_stream = nullptr) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// ============================================================================
// Low-Level GPU ViT Kernels (src/hip/vision_vit.hip, all ScratchSize == 0)
// ============================================================================

namespace vision_hip {

// Out[M, N] = X[M, K] * W[N, K]^T + bias[N], optional GELU or residual add.
// epilogue_mode: 0 = bias only, 1 = gelu(x + bias), 2 = residual + x + bias
hipError_t gemm_f32_bf16_gpu(const float* d_x,
                             const bf16_t* d_w_bf16,
                             const float* d_bias,
                             const float* d_residual,
                             float* d_out,
                             uint32_t M,
                             uint32_t N,
                             uint32_t K,
                             int epilogue_mode,
                             hipStream_t stream) noexcept;

hipError_t gemm_f32_f32_gpu(const float* d_x,
                            const float* d_w_f32,
                            const float* d_bias,
                            float* d_out,
                            uint32_t M,
                            uint32_t N,
                            uint32_t K,
                            hipStream_t stream) noexcept;

// Adds bilinear-interpolated (align_corners=true) learned 2D position embeddings
// in Qwen3VL/Qwen4 2x2 spatial-merge order.
hipError_t add_pos_emb_bilinear_gpu(float* d_x,
                                    const float* d_pos_table,
                                    uint32_t grid_side,
                                    uint32_t gx,
                                    uint32_t gy,
                                    uint32_t merge_size,
                                    uint32_t n_embd,
                                    hipStream_t stream) noexcept;

// Standard LayerNorm over last dim D with weight & bias.
hipError_t layernorm_f32_gpu(const float* d_x,
                             const float* d_w,
                             const float* d_b,
                             float* d_out,
                             uint32_t n_tokens,
                             uint32_t D,
                             float eps,
                             hipStream_t stream) noexcept;

// Applies GGML_ROPE_TYPE_VISION 2D M-RoPE in-place to Q and K inside d_qkv [N, 3 * n_embd].
hipError_t apply_vision_rope_2d_gpu(float* d_qkv,
                                    const int32_t* d_pos_y,
                                    const int32_t* d_pos_x,
                                    uint32_t n_tokens,
                                    uint32_t n_heads,
                                    uint32_t d_head,
                                    float freq_base,
                                    hipStream_t stream) noexcept;

// Full bidirectional online-softmax FlashAttention-2 for ViT (d_head == 72, O(N) VRAM).
hipError_t vision_attn_fa2_d72_gpu(const float* d_qkv,
                                   float* d_out,
                                   uint32_t n_tokens,
                                   uint32_t n_heads,
                                   hipStream_t stream) noexcept;

}  // namespace vision_hip

}  // namespace xcal
