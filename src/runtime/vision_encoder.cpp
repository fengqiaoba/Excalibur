#include "xcal/vision.hpp"

#include <dlfcn.h>
#include <hip/hip_runtime_api.h>
#include <sys/mman.h>

#include <algorithm>
#include <array>
#include <cstdlib>
#include <cfenv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wall"
#pragma GCC diagnostic ignored "-Wextra"
#pragma GCC diagnostic ignored "-Wpedantic"
#pragma GCC diagnostic ignored "-Wunused-function"
#pragma GCC diagnostic ignored "-Wsign-compare"
#pragma GCC diagnostic ignored "-Wmissing-field-initializers"
#endif
#define STB_IMAGE_IMPLEMENTATION
#define STBI_NO_STDIO
#include "../../third_party/stb/stb_image.h"
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic pop
#endif

namespace xcal {

namespace {

bool set_err(std::string* err_out, const std::string& msg) {
    if (err_out != nullptr) {
        *err_out = msg;
    }
    return false;
}

std::size_t align_up(std::size_t v, std::size_t a) noexcept {
    return (v + (a - 1U)) & ~(a - 1U);
}

// ============================================================================
// Minimal Self-Contained GGUF v2/v3 Reader (for mmproj-BF16.gguf -> Host RAM)
// ============================================================================

enum GgufValType : uint32_t {
    GGUF_T_UINT8 = 0,
    GGUF_T_INT8 = 1,
    GGUF_T_UINT16 = 2,
    GGUF_T_INT16 = 3,
    GGUF_T_UINT32 = 4,
    GGUF_T_INT32 = 5,
    GGUF_T_FLOAT32 = 6,
    GGUF_T_BOOL = 7,
    GGUF_T_STRING = 8,
    GGUF_T_ARRAY = 9,
    GGUF_T_UINT64 = 10,
    GGUF_T_INT64 = 11,
    GGUF_T_FLOAT64 = 12,
};

enum GgmlTensorType : uint32_t {
    GGML_T_F32 = 0,
    GGML_T_F16 = 1,
    GGML_T_BF16 = 30,
};

struct GgufTensorMeta {
    std::string name;
    std::vector<uint64_t> dims;
    uint32_t type = 0;
    uint64_t offset = 0;

    uint64_t nelements() const noexcept {
        if (dims.empty()) return 0;
        uint64_t n = 1;
        for (uint64_t d : dims) n *= d;
        return n;
    }
};

struct GgufStreamReader {
    std::ifstream ifs;
    uint64_t pos = 0;

    bool open(const std::string& path) {
        ifs.open(path, std::ios::binary);
        pos = 0;
        return ifs.is_open();
    }

    bool read_bytes(void* dst, std::size_t n) {
        if (n == 0U) return true;
        ifs.read(static_cast<char*>(dst), static_cast<std::streamsize>(n));
        if (!ifs) return false;
        pos += n;
        return true;
    }

    template <typename T>
    bool read_pod(T* out) {
        return read_bytes(out, sizeof(T));
    }

    bool read_str(std::string* out) {
        uint64_t len = 0;
        if (!read_pod(&len) || len > (1ULL << 26)) return false;
        out->resize(static_cast<std::size_t>(len));
        if (len > 0U && !read_bytes(out->data(), static_cast<std::size_t>(len))) return false;
        return true;
    }

    bool skip_val(uint32_t vt) {
        switch (vt) {
            case GGUF_T_UINT8: case GGUF_T_INT8: case GGUF_T_BOOL: {
                uint8_t x = 0; return read_pod(&x);
            }
            case GGUF_T_UINT16: case GGUF_T_INT16: {
                uint16_t x = 0; return read_pod(&x);
            }
            case GGUF_T_UINT32: case GGUF_T_INT32: case GGUF_T_FLOAT32: {
                uint32_t x = 0; return read_pod(&x);
            }
            case GGUF_T_UINT64: case GGUF_T_INT64: case GGUF_T_FLOAT64: {
                uint64_t x = 0; return read_pod(&x);
            }
            case GGUF_T_STRING: {
                std::string s; return read_str(&s);
            }
            case GGUF_T_ARRAY: {
                uint32_t at = 0;
                uint64_t al = 0;
                if (!read_pod(&at) || !read_pod(&al)) return false;
                for (uint64_t i = 0; i < al; ++i) {
                    if (!skip_val(at)) return false;
                }
                return true;
            }
            default:
                return false;
        }
    }
};

bool read_gguf_u32_any(GgufStreamReader& r, uint32_t vt, uint32_t* out) {
    if (vt == GGUF_T_UINT32) {
        return r.read_pod(out);
    }
    if (vt == GGUF_T_INT32) {
        int32_t v = 0;
        if (!r.read_pod(&v) || v < 0) return false;
        *out = static_cast<uint32_t>(v);
        return true;
    }
    if (vt == GGUF_T_UINT64) {
        uint64_t v = 0;
        if (!r.read_pod(&v)) return false;
        *out = static_cast<uint32_t>(v);
        return true;
    }
    return false;
}

bool read_gguf_f32_any(GgufStreamReader& r, uint32_t vt, float* out) {
    if (vt == GGUF_T_FLOAT32) {
        return r.read_pod(out);
    }
    if (vt == GGUF_T_FLOAT64) {
        double v = 0.0;
        if (!r.read_pod(&v)) return false;
        *out = static_cast<float>(v);
        return true;
    }
    return false;
}

uint16_t host_f32_to_bf16_rne(float v) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    if ((u & 0x7fffffffU) > 0x7f800000U) {
        return static_cast<uint16_t>((u >> 16U) | 0x0040U);
    }
    const uint32_t lsb = (u >> 16U) & 1U;
    u += 0x7fffU + lsb;
    return static_cast<uint16_t>(u >> 16U);
}

float host_bf16_to_f32(uint16_t bits) noexcept {
    const uint32_t u = static_cast<uint32_t>(bits) << 16U;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

}  // namespace

// ============================================================================
// Mode Helpers & Image Decode / Smart-Resize / Pillow Bicubic
// ============================================================================

const char* vision_mode_name(VisionMode mode) noexcept {
    switch (mode) {
        case VisionMode::kOff:     return "off";
        case VisionMode::kDynamic: return "dynamic";
    }
    return "unknown";
}

bool parse_vision_mode_str(const std::string& s, VisionMode* out) noexcept {
    if (out == nullptr) return false;
    if (s == "off" || s == "none" || s == "disabled" || s == "0") {
        *out = VisionMode::kOff;
        return true;
    }
    if (s == "dynamic" || s == "on" || s == "1") {
        *out = VisionMode::kDynamic;
        return true;
    }
    return false;
}

namespace {

struct LibWebpApi {
    using GetInfoFn = int (*)(const uint8_t* data, std::size_t data_size, int* width, int* height);
    using DecodeRgbIntoFn = uint8_t* (*)(const uint8_t* data,
                                         std::size_t data_size,
                                         uint8_t* output_buffer,
                                         std::size_t output_buffer_size,
                                         int output_stride);
    void* handle = nullptr;
    GetInfoFn get_info = nullptr;
    DecodeRgbIntoFn decode_rgb_into = nullptr;
    bool loaded = false;
};

const LibWebpApi& get_libwebp_api() noexcept {
    static LibWebpApi api{};
    static std::once_flag once;
    std::call_once(once, []() {
        const char* candidates[] = {
            "libwebp.so.7",
            "/usr/lib/x86_64-linux-gnu/libwebp.so.7",
            "libwebp.so",
        };
        for (const char* soname : candidates) {
            void* h = ::dlopen(soname, RTLD_LAZY | RTLD_LOCAL);
            if (h == nullptr) continue;
            auto fn_info = reinterpret_cast<LibWebpApi::GetInfoFn>(::dlsym(h, "WebPGetInfo"));
            auto fn_dec = reinterpret_cast<LibWebpApi::DecodeRgbIntoFn>(::dlsym(h, "WebPDecodeRGBInto"));
            if (fn_info != nullptr && fn_dec != nullptr) {
                api.handle = h;
                api.get_info = fn_info;
                api.decode_rgb_into = fn_dec;
                api.loaded = true;
                return;
            }
            ::dlclose(h);
        }
    });
    return api;
}

bool is_webp_magic(const uint8_t* data, std::size_t size) noexcept {
    return (size >= 12U &&
            data[0] == 0x52U && data[1] == 0x49U && data[2] == 0x46U && data[3] == 0x46U &&
            data[8] == 0x57U && data[9] == 0x45U && data[10] == 0x42U && data[11] == 0x50U);
}

bool validate_decoded_image_dims(int w, int h, std::string* err_out) {
    if (w <= 0 || h <= 0) {
        return set_err(err_out, "vision_decode_image_memory: invalid non-positive image dimensions");
    }
    const uint64_t uw = static_cast<uint64_t>(w);
    const uint64_t uh = static_cast<uint64_t>(h);
    if (uw > kVisionMaxImageDimension || uh > kVisionMaxImageDimension) {
        return set_err(err_out, "vision_decode_image_memory: image dimensions exceed limit (" +
                                    std::to_string(w) + "x" + std::to_string(h) + " > " +
                                    std::to_string(kVisionMaxImageDimension) + ")");
    }
    if (uw * uh > kVisionMaxImagePixels) {
        return set_err(err_out, "vision_decode_image_memory: image pixel count exceeds limit (" +
                                    std::to_string(w) + "x" + std::to_string(h) + ")");
    }
    return true;
}

bool is_png_magic(const uint8_t* data, std::size_t size) noexcept {
    return size >= 8U && data[0] == 0x89U && data[1] == 0x50U && data[2] == 0x4EU &&
           data[3] == 0x47U && data[4] == 0x0DU && data[5] == 0x0AU && data[6] == 0x1AU &&
           data[7] == 0x0AU;
}

bool is_jpeg_magic(const uint8_t* data, std::size_t size) noexcept {
    return size >= 3U && data[0] == 0xFFU && data[1] == 0xD8U && data[2] == 0xFFU;
}

// stb_image stores failure strings in a global non-thread-local pointer (`stbi__g_failure_reason`);
// serialize stbi calls + failure-reason queries with a lightweight mutex.
std::mutex& stbi_global_mutex() noexcept {
    static std::mutex mu;
    return mu;
}

}  // namespace

bool vision_probe_image_memory(const uint8_t* data,
                               std::size_t size,
                               uint32_t* out_width,
                               uint32_t* out_height,
                               std::string* err_out) {
    if (data == nullptr || size == 0U || out_width == nullptr || out_height == nullptr) {
        return set_err(err_out, "vision_probe_image_memory: invalid arguments");
    }
    *out_width = 0U;
    *out_height = 0U;
    if (size > kVisionMaxDecodeInputBytes ||
        size > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        return set_err(err_out, "vision_probe_image_memory: image buffer too large");
    }

    if (is_webp_magic(data, size)) {
        const LibWebpApi& webp = get_libwebp_api();
        if (!webp.loaded) {
            return set_err(err_out, "vision_probe_image_memory: libwebp runtime library unavailable");
        }
        int w = 0;
        int h = 0;
        if (webp.get_info(data, size, &w, &h) == 0) {
            return set_err(err_out, "vision_probe_image_memory: invalid or corrupted WebP header");
        }
        if (!validate_decoded_image_dims(w, h, err_out)) {
            return false;
        }
        const std::size_t stride = static_cast<std::size_t>(w) * 3U;
        if (stride > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
            return set_err(err_out, "vision_probe_image_memory: WebP row stride overflow");
        }
        *out_width = static_cast<uint32_t>(w);
        *out_height = static_cast<uint32_t>(h);
        return true;
    }

    if (!is_png_magic(data, size) && !is_jpeg_magic(data, size)) {
        return set_err(err_out, "vision_probe_image_memory: unsupported image magic header");
    }

    int info_w = 0;
    int info_h = 0;
    int info_comp = 0;
    bool info_ok = false;
    std::string stbi_err;
    {
        std::lock_guard<std::mutex> lk(stbi_global_mutex());
        info_ok = (stbi_info_from_memory(data, static_cast<int>(size), &info_w, &info_h, &info_comp) != 0);
        if (!info_ok) {
            const char* reason = stbi_failure_reason();
            stbi_err = (reason != nullptr) ? reason : "unsupported or corrupted image";
        }
    }
    if (!info_ok) {
        return set_err(err_out, "stbi_info_from_memory failed: " + stbi_err);
    }
    if (!validate_decoded_image_dims(info_w, info_h, err_out)) {
        return false;
    }
    *out_width = static_cast<uint32_t>(info_w);
    *out_height = static_cast<uint32_t>(info_h);
    return true;
}

bool vision_decode_image_memory(const uint8_t* data,
                                std::size_t size,
                                VisionRgbImage* out,
                                std::string* err_out) {
    if (data == nullptr || size == 0U || out == nullptr) {
        return set_err(err_out, "vision_decode_image_memory: invalid arguments");
    }
    if (size > kVisionMaxDecodeInputBytes ||
        size > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        return set_err(err_out, "vision_decode_image_memory: image buffer too large");
    }

    if (is_webp_magic(data, size)) {
        const LibWebpApi& webp = get_libwebp_api();
        if (!webp.loaded) {
            return set_err(err_out, "vision_decode_image_memory: libwebp runtime library unavailable");
        }
        int w = 0;
        int h = 0;
        if (webp.get_info(data, size, &w, &h) == 0) {
            return set_err(err_out, "vision_decode_image_memory: invalid or corrupted WebP header");
        }
        if (!validate_decoded_image_dims(w, h, err_out)) {
            return false;
        }
        const std::size_t stride = static_cast<std::size_t>(w) * 3U;
        if (stride > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
            return set_err(err_out, "vision_decode_image_memory: WebP row stride overflow");
        }
        const std::size_t nbytes = stride * static_cast<std::size_t>(h);
        out->width = static_cast<uint32_t>(w);
        out->height = static_cast<uint32_t>(h);
        out->rgb.resize(nbytes);
        if (webp.decode_rgb_into(data, size, out->rgb.data(), nbytes, static_cast<int>(stride)) == nullptr) {
            out->width = 0U;
            out->height = 0U;
            out->rgb.clear();
            return set_err(err_out, "vision_decode_image_memory: WebPDecodeRGBInto failed (corrupted WebP)");
        }
        return true;
    }

    int info_w = 0;
    int info_h = 0;
    int info_comp = 0;
    bool info_ok = false;
    std::string stbi_err;
    {
        std::lock_guard<std::mutex> lk(stbi_global_mutex());
        info_ok = (stbi_info_from_memory(data, static_cast<int>(size), &info_w, &info_h, &info_comp) != 0);
        if (!info_ok) {
            const char* reason = stbi_failure_reason();
            stbi_err = (reason != nullptr) ? reason : "unsupported or corrupted image";
        }
    }
    if (!info_ok) {
        return set_err(err_out, "stbi_info_from_memory failed: " + stbi_err);
    }
    if (!validate_decoded_image_dims(info_w, info_h, err_out)) {
        return false;
    }

    int w = 0;
    int h = 0;
    int comp = 0;
    unsigned char* pixels = nullptr;
    {
        std::lock_guard<std::mutex> lk(stbi_global_mutex());
        pixels = stbi_load_from_memory(data, static_cast<int>(size), &w, &h, &comp, 3);
        if (pixels == nullptr || w <= 0 || h <= 0) {
            const char* reason = stbi_failure_reason();
            stbi_err = (reason != nullptr) ? reason : "unknown error";
        }
    }
    if (pixels == nullptr || w <= 0 || h <= 0) {
        if (pixels != nullptr) {
            stbi_image_free(pixels);
        }
        return set_err(err_out, "stbi_load_from_memory failed: " + stbi_err);
    }
    if (!validate_decoded_image_dims(w, h, err_out)) {
        stbi_image_free(pixels);
        return false;
    }
    out->width = static_cast<uint32_t>(w);
    out->height = static_cast<uint32_t>(h);
    const std::size_t nbytes = static_cast<std::size_t>(w) * static_cast<std::size_t>(h) * 3U;
    out->rgb.assign(pixels, pixels + nbytes);
    stbi_image_free(pixels);
    return true;
}

bool vision_decode_image_file(const std::string& path,
                              VisionRgbImage* out,
                              std::string* err_out) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs.is_open()) {
        return set_err(err_out, "vision_decode_image_file: cannot open " + path);
    }
    const std::streamsize sz = ifs.tellg();
    if (sz <= 0) {
        return set_err(err_out, "vision_decode_image_file: empty file " + path);
    }
    std::vector<uint8_t> buf(static_cast<std::size_t>(sz));
    ifs.seekg(0, std::ios::beg);
    if (!ifs.read(reinterpret_cast<char*>(buf.data()), sz)) {
        return set_err(err_out, "vision_decode_image_file: read error " + path);
    }
    return vision_decode_image_memory(buf.data(), buf.size(), out, err_out);
}

std::pair<uint32_t, uint32_t> vision_smart_resize_dims(uint32_t src_w,
                                                       uint32_t src_h,
                                                       const VisionModelHparams& hp) noexcept {
    const int align = static_cast<int>(hp.align_size());
    const int width = static_cast<int>(src_w);
    const int height = static_cast<int>(src_h);
    if (width <= 0 || height <= 0 || align <= 0) {
        return {0U, 0U};
    }

    const int prev_round = std::fegetround();
    std::fesetround(FE_TONEAREST);

    const int64_t align64 = static_cast<int64_t>(align);
    auto round_by_factor = [align64](float x) -> int64_t {
        const float q = x / static_cast<float>(align64);
        return static_cast<int64_t>(std::nearbyint(q)) * align64;
    };
    auto ceil_by_factor = [align64](float x) -> int64_t {
        return static_cast<int64_t>(std::ceil(x / static_cast<float>(align64))) * align64;
    };
    auto floor_by_factor = [align64](float x) -> int64_t {
        return static_cast<int64_t>(std::floor(x / static_cast<float>(align64))) * align64;
    };

    int64_t w_bar = std::max(align64, round_by_factor(static_cast<float>(width)));
    int64_t h_bar = std::max(align64, round_by_factor(static_cast<float>(height)));

    const int64_t max_px = static_cast<int64_t>(hp.max_pixels());
    const int64_t min_px = static_cast<int64_t>(hp.min_pixels());
    const int64_t raw_px = static_cast<int64_t>(height) * static_cast<int64_t>(width);
    if (max_px > 0 && h_bar * w_bar > max_px) {
        if (raw_px > max_px) {
            const float beta = std::sqrt(static_cast<float>(height) * static_cast<float>(width) /
                                         static_cast<float>(max_px));
            h_bar = std::max(align64, floor_by_factor(static_cast<float>(height) / beta));
            w_bar = std::max(align64, floor_by_factor(static_cast<float>(width) / beta));
        }
    } else if (min_px > 0 && h_bar * w_bar < min_px) {
        const float beta = std::sqrt(static_cast<float>(min_px) /
                                     (static_cast<float>(height) * static_cast<float>(width)));
        h_bar = std::max(align64, ceil_by_factor(static_cast<float>(height) * beta));
        w_bar = std::max(align64, ceil_by_factor(static_cast<float>(width) * beta));
    }

    // Strict post-condition clamp: extreme aspect ratios (e.g. 16384x1 or clamping
    // one dimension up to `align`) must never exceed `hp.max_image_tokens`.
    if (max_px > 0 && h_bar * w_bar > max_px) {
        if (w_bar >= h_bar) {
            const int64_t cap_w = std::max(align64, (max_px / h_bar / align64) * align64);
            w_bar = std::min(w_bar, cap_w);
        } else {
            const int64_t cap_h = std::max(align64, (max_px / w_bar / align64) * align64);
            h_bar = std::min(h_bar, cap_h);
        }
        while (h_bar * w_bar > max_px) {
            if (w_bar >= h_bar && w_bar > align64) {
                w_bar -= align64;
            } else if (h_bar > align64) {
                h_bar -= align64;
            } else {
                break;
            }
        }
    }

    std::fesetround(prev_round);
    return {static_cast<uint32_t>(w_bar), static_cast<uint32_t>(h_bar)};
}

bool vision_resize_bicubic_pillow(const VisionRgbImage& src,
                                  uint32_t dst_w,
                                  uint32_t dst_h,
                                  VisionRgbImage* out,
                                  std::string* err_out) {
    if (!src.valid() || dst_w == 0U || dst_h == 0U || out == nullptr) {
        return set_err(err_out, "vision_resize_bicubic_pillow: invalid arguments");
    }
    if (src.width == dst_w && src.height == dst_h) {
        *out = src;
        return true;
    }

    // Exact match to Pillow / upstream llama.cpp mtmd-image.cpp resize_pillow(RESIZE_ALGO_BICUBIC)
    constexpr int kPrecBits = 32 - 8 - 2;  // 22 fractional bits
    constexpr double kSupport = 2.0;

    auto bicubic_filter = [](double x) -> double {
        if (x < 0.0) x = -x;
        constexpr double a = -0.5;
        if (x < 1.0) return ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0;
        if (x < 2.0) return (((x - 5.0) * x + 8.0) * x - 4.0) * a;
        return 0.0;
    };

    auto clip8 = [](int32_t v) -> uint8_t {
        if (v < 0) return 0U;
        if (v > 255) return 255U;
        return static_cast<uint8_t>(v);
    };

    auto precompute = [&](int in_sz, int out_sz,
                          std::vector<int>& bounds, std::vector<int32_t>& weights) -> int {
        const double scale = static_cast<double>(in_sz) / static_cast<double>(out_sz);
        const double filterscale = (scale < 1.0) ? 1.0 : scale;
        const double support = kSupport * filterscale;
        const int ksize = static_cast<int>(std::ceil(support)) * 2 + 1;

        std::vector<double> pre(static_cast<std::size_t>(out_sz) * static_cast<std::size_t>(ksize), 0.0);
        bounds.resize(static_cast<std::size_t>(out_sz) * 2U);

        for (int xx = 0; xx < out_sz; ++xx) {
            const double center = (xx + 0.5) * scale;
            const double ss = 1.0 / filterscale;
            int xmin = static_cast<int>(center - support + 0.5);
            if (xmin < 0) xmin = 0;
            int xmax = static_cast<int>(center + support + 0.5);
            if (xmax > in_sz) xmax = in_sz;
            xmax -= xmin;

            double ww = 0.0;
            for (int x = 0; x < xmax; ++x) {
                const double w = bicubic_filter((x + xmin - center + 0.5) * ss);
                pre[static_cast<std::size_t>(xx) * static_cast<std::size_t>(ksize) + static_cast<std::size_t>(x)] = w;
                ww += w;
            }
            if (ww != 0.0) {
                for (int x = 0; x < xmax; ++x) {
                    pre[static_cast<std::size_t>(xx) * static_cast<std::size_t>(ksize) + static_cast<std::size_t>(x)] /= ww;
                }
            }
            bounds[static_cast<std::size_t>(xx) * 2U + 0U] = xmin;
            bounds[static_cast<std::size_t>(xx) * 2U + 1U] = xmax;
        }

        weights.resize(pre.size());
        const double fxp_scale = std::ldexp(1.0, kPrecBits);
        for (std::size_t i = 0; i < pre.size(); ++i) {
            const double rounded = pre[i] * fxp_scale + (pre[i] < 0.0 ? -0.5 : 0.5);
            weights[i] = static_cast<int32_t>(rounded);
        }
        return ksize;
    };

    const int in_w = static_cast<int>(src.width);
    const int in_h = static_cast<int>(src.height);
    const int out_w = static_cast<int>(dst_w);
    const int out_h = static_cast<int>(dst_h);

    std::vector<uint8_t> horiz;
    const uint8_t* v_src = src.rgb.data();
    int v_w = in_w;
    if (in_w != out_w) {
        std::vector<int> bounds;
        std::vector<int32_t> weights;
        const int ksize = precompute(in_w, out_w, bounds, weights);
        horiz.resize(static_cast<std::size_t>(out_w) * static_cast<std::size_t>(in_h) * 3U);
        for (int yy = 0; yy < in_h; ++yy) {
            const uint8_t* src_row = src.rgb.data() + static_cast<std::size_t>(yy) * static_cast<std::size_t>(in_w) * 3U;
            uint8_t* dst_row = horiz.data() + static_cast<std::size_t>(yy) * static_cast<std::size_t>(out_w) * 3U;
            for (int xx = 0; xx < out_w; ++xx) {
                const int xmin = bounds[static_cast<std::size_t>(xx) * 2U + 0U];
                const int xcnt = bounds[static_cast<std::size_t>(xx) * 2U + 1U];
                const int32_t* k = weights.data() + static_cast<std::size_t>(xx) * static_cast<std::size_t>(ksize);
                const uint8_t* p = src_row + static_cast<std::size_t>(xmin) * 3U;
                int32_t s0 = 1 << (kPrecBits - 1);
                int32_t s1 = 1 << (kPrecBits - 1);
                int32_t s2 = 1 << (kPrecBits - 1);
                for (int x = 0; x < xcnt; ++x) {
                    s0 += static_cast<int32_t>(p[0]) * k[x];
                    s1 += static_cast<int32_t>(p[1]) * k[x];
                    s2 += static_cast<int32_t>(p[2]) * k[x];
                    p += 3;
                }
                dst_row[static_cast<std::size_t>(xx) * 3U + 0U] = clip8(s0 >> kPrecBits);
                dst_row[static_cast<std::size_t>(xx) * 3U + 1U] = clip8(s1 >> kPrecBits);
                dst_row[static_cast<std::size_t>(xx) * 3U + 2U] = clip8(s2 >> kPrecBits);
            }
        }
        v_src = horiz.data();
        v_w = out_w;
    }

    out->width = dst_w;
    out->height = dst_h;
    if (in_h == out_h) {
        out->rgb.assign(v_src, v_src + static_cast<std::size_t>(out_w) * static_cast<std::size_t>(out_h) * 3U);
        return true;
    }

    std::vector<int> bounds;
    std::vector<int32_t> weights;
    const int ksize = precompute(in_h, out_h, bounds, weights);
    const std::size_t row_elems = static_cast<std::size_t>(v_w) * 3U;
    out->rgb.resize(row_elems * static_cast<std::size_t>(out_h));
    std::vector<int32_t> acc(row_elems);

    for (int yy = 0; yy < out_h; ++yy) {
        const int ymin = bounds[static_cast<std::size_t>(yy) * 2U + 0U];
        const int ycnt = bounds[static_cast<std::size_t>(yy) * 2U + 1U];
        const int32_t* k = weights.data() + static_cast<std::size_t>(yy) * static_cast<std::size_t>(ksize);
        std::fill(acc.begin(), acc.end(), 1 << (kPrecBits - 1));
        for (int y = 0; y < ycnt; ++y) {
            const uint8_t* srow = v_src + static_cast<std::size_t>(ymin + y) * row_elems;
            const int32_t w = k[y];
            for (std::size_t i = 0; i < row_elems; ++i) {
                acc[i] += static_cast<int32_t>(srow[i]) * w;
            }
        }
        uint8_t* drow = out->rgb.data() + static_cast<std::size_t>(yy) * row_elems;
        for (std::size_t i = 0; i < row_elems; ++i) {
            drow[i] = clip8(acc[i] >> kPrecBits);
        }
    }
    return true;
}

bool build_multimodal_prompt_plan(const std::vector<std::vector<int32_t>>& text_chunks,
                                  const std::vector<const VisionEncodedImage*>& images,
                                  uint32_t start_logical_pos,
                                  MultimodalPromptPlan* out_plan,
                                  std::string* err_out) {
    if (out_plan == nullptr) {
        return set_err(err_out, "build_multimodal_prompt_plan: null out_plan");
    }
    if (text_chunks.size() != images.size() + 1U) {
        return set_err(err_out, "build_multimodal_prompt_plan: text_chunks.size() must be images.size() + 1");
    }

    out_plan->tokens.clear();
    out_plan->pos_4d.clear();
    out_plan->image_spans.clear();

    int32_t cur_pos = static_cast<int32_t>(start_logical_pos);
    auto push_text_tok = [&](int32_t tok) {
        out_plan->tokens.push_back(tok);
        out_plan->pos_4d.push_back(cur_pos);
        out_plan->pos_4d.push_back(cur_pos);
        out_plan->pos_4d.push_back(cur_pos);
        out_plan->pos_4d.push_back(cur_pos);
        ++cur_pos;
    };

    for (std::size_t i = 0; i < text_chunks.size(); ++i) {
        for (int32_t tok : text_chunks[i]) {
            push_text_tok(tok);
        }
        if (i < images.size()) {
            const VisionEncodedImage* img = images[i];
            if (img == nullptr || img->n_tokens == 0U ||
                img->n_tokens != img->grid_x * img->grid_y ||
                img->embeddings.size() != static_cast<std::size_t>(img->n_tokens) * img->proj_dim) {
                return set_err(err_out, "build_multimodal_prompt_plan: invalid encoded image");
            }
            push_text_tok(kQwen4VisionStartTokenId);

            MultimodalImageSpan span{};
            span.start_index = static_cast<uint32_t>(out_plan->tokens.size());
            span.grid_x = img->grid_x;
            span.grid_y = img->grid_y;
            span.n_tokens = img->n_tokens;
            span.embeddings = img->embeddings.data();
            out_plan->image_spans.push_back(span);

            for (uint32_t k = 0; k < img->n_tokens; ++k) {
                const int32_t py = static_cast<int32_t>(k / img->grid_x);
                const int32_t px = static_cast<int32_t>(k % img->grid_x);
                out_plan->tokens.push_back(kQwen4ImagePadTokenId);
                out_plan->pos_4d.push_back(cur_pos);       // T
                out_plan->pos_4d.push_back(cur_pos + py);  // H (y)
                out_plan->pos_4d.push_back(cur_pos + px);  // W (x)
                out_plan->pos_4d.push_back(0);             // E
            }
            cur_pos += static_cast<int32_t>(img->mrope_pos_advance());

            push_text_tok(kQwen4VisionEndTokenId);
        }
    }

    out_plan->logical_end_pos = static_cast<uint32_t>(cur_pos);
    const int32_t physical_end = static_cast<int32_t>(start_logical_pos) +
                                 static_cast<int32_t>(out_plan->tokens.size());
    out_plan->rope_pos_delta = physical_end - cur_pos;
    return true;
}

// ============================================================================
// VisionEncoder::Impl (Host-Resident Weights + Transient Borrowed-VRAM Forward)
// ============================================================================

struct VisionLayerLayout {
    std::size_t off_ln1_w = 0;
    std::size_t off_ln1_b = 0;
    std::size_t off_qkv_w = 0;
    std::size_t off_qkv_b = 0;
    std::size_t off_attn_out_w = 0;
    std::size_t off_attn_out_b = 0;
    std::size_t off_ln2_w = 0;
    std::size_t off_ln2_b = 0;
    std::size_t off_ffn_up_w = 0;
    std::size_t off_ffn_up_b = 0;
    std::size_t off_ffn_down_w = 0;
    std::size_t off_ffn_down_b = 0;
    std::size_t total_bytes = 0;
};

struct VisionPatchLayout {
    std::size_t off_patch_w = 0;
    std::size_t off_patch_b = 0;
    std::size_t off_pos_emb = 0;
    std::size_t total_bytes = 0;
};

struct VisionMergerLayout {
    std::size_t off_post_ln_w = 0;
    std::size_t off_post_ln_b = 0;
    std::size_t off_mm0_w = 0;
    std::size_t off_mm0_b = 0;
    std::size_t off_mm2_w = 0;
    std::size_t off_mm2_b = 0;
    std::size_t total_bytes = 0;
};

// Ordinary pageable Host RAM buffer aligned to 2 MiB with MADV_HUGEPAGE (THP) hint:
// 0 static HugePages, 0 permanent GTT, full ~27.6 GB/s ROCm 10.2 SDMA H2D throughput.
struct ThpHostBuffer {
    uint8_t* ptr = nullptr;
    std::size_t size_bytes = 0;

    ThpHostBuffer() = default;
    ~ThpHostBuffer() { reset(); }

    ThpHostBuffer(const ThpHostBuffer&) = delete;
    ThpHostBuffer& operator=(const ThpHostBuffer&) = delete;

    ThpHostBuffer(ThpHostBuffer&& o) noexcept : ptr(o.ptr), size_bytes(o.size_bytes) {
        o.ptr = nullptr;
        o.size_bytes = 0;
    }
    ThpHostBuffer& operator=(ThpHostBuffer&& o) noexcept {
        if (this != &o) {
            reset();
            ptr = o.ptr;
            size_bytes = o.size_bytes;
            o.ptr = nullptr;
            o.size_bytes = 0;
        }
        return *this;
    }

    void reset() noexcept {
        if (ptr != nullptr) {
            std::free(ptr);
            ptr = nullptr;
        }
        size_bytes = 0;
    }

    bool allocate_zero(std::size_t bytes) noexcept {
        reset();
        if (bytes == 0U) return true;
        constexpr std::size_t kThpAlign = 2ULL * 1024U * 1024U;
        const std::size_t alloc_sz = align_up(bytes, kThpAlign);
        void* raw = nullptr;
        if (::posix_memalign(&raw, kThpAlign, alloc_sz) != 0 || raw == nullptr) {
            return false;
        }
        (void)::madvise(raw, alloc_sz, MADV_HUGEPAGE);
        std::memset(raw, 0, bytes);
        ptr = static_cast<uint8_t*>(raw);
        size_bytes = bytes;
        return true;
    }

    uint8_t* data() noexcept { return ptr; }
    const uint8_t* data() const noexcept { return ptr; }
    std::size_t size() const noexcept { return size_bytes; }
};

struct VisionEncoder::Impl {
    bool loaded = false;
    std::string path;
    VisionModelHparams hp{};
    std::size_t host_bytes = 0;

    VisionPatchLayout patch_lay{};
    VisionLayerLayout layer_lay{};
    VisionMergerLayout merger_lay{};

    ThpHostBuffer patch_blob;
    std::vector<ThpHostBuffer> layer_blobs;
    ThpHostBuffer merger_blob;

    void compute_layouts() {
        const std::size_t D = hp.n_embd;
        const std::size_t F = hp.n_ff;
        const std::size_t P = hp.projection_dim;
        const std::size_t patch_k = 3U * hp.patch_size * hp.patch_size;
        const std::size_t pos_n = static_cast<std::size_t>(hp.pos_grid_side) * hp.pos_grid_side;
        const std::size_t merge_d = D * hp.spatial_merge_size * hp.spatial_merge_size;

        auto alloc = [](std::size_t& cur, std::size_t bytes) -> std::size_t {
            cur = align_up(cur, 256U);
            const std::size_t off = cur;
            cur += bytes;
            return off;
        };

        std::size_t cur = 0;
        patch_lay.off_patch_w = alloc(cur, D * patch_k * sizeof(float));
        patch_lay.off_patch_b = alloc(cur, D * sizeof(float));
        patch_lay.off_pos_emb = alloc(cur, pos_n * D * sizeof(float));
        patch_lay.total_bytes = align_up(cur, 256U);

        cur = 0;
        layer_lay.off_ln1_w = alloc(cur, D * sizeof(float));
        layer_lay.off_ln1_b = alloc(cur, D * sizeof(float));
        layer_lay.off_qkv_w = alloc(cur, (3U * D) * D * sizeof(bf16_t));
        layer_lay.off_qkv_b = alloc(cur, (3U * D) * sizeof(float));
        layer_lay.off_attn_out_w = alloc(cur, D * D * sizeof(bf16_t));
        layer_lay.off_attn_out_b = alloc(cur, D * sizeof(float));
        layer_lay.off_ln2_w = alloc(cur, D * sizeof(float));
        layer_lay.off_ln2_b = alloc(cur, D * sizeof(float));
        layer_lay.off_ffn_up_w = alloc(cur, F * D * sizeof(bf16_t));
        layer_lay.off_ffn_up_b = alloc(cur, F * sizeof(float));
        layer_lay.off_ffn_down_w = alloc(cur, D * F * sizeof(bf16_t));
        layer_lay.off_ffn_down_b = alloc(cur, D * sizeof(float));
        layer_lay.total_bytes = align_up(cur, 256U);

        cur = 0;
        merger_lay.off_post_ln_w = alloc(cur, D * sizeof(float));
        merger_lay.off_post_ln_b = alloc(cur, D * sizeof(float));
        merger_lay.off_mm0_w = alloc(cur, merge_d * merge_d * sizeof(bf16_t));
        merger_lay.off_mm0_b = alloc(cur, merge_d * sizeof(float));
        merger_lay.off_mm2_w = alloc(cur, P * merge_d * sizeof(bf16_t));
        merger_lay.off_mm2_b = alloc(cur, P * sizeof(float));
        merger_lay.total_bytes = align_up(cur, 256U);
    }

    std::size_t weight_slab_bytes() const noexcept {
        return std::max({patch_lay.total_bytes,
                         2U * layer_lay.total_bytes,
                         merger_lay.total_bytes});
    }

    std::size_t required_vram_for_patches(uint32_t n_patches) const noexcept {
        const std::size_t N = n_patches;
        const std::size_t m2 = static_cast<std::size_t>(hp.spatial_merge_size) * hp.spatial_merge_size;
        const std::size_t Nm = N / m2;
        const std::size_t D = hp.n_embd;
        const std::size_t F = hp.n_ff;
        const std::size_t P = hp.projection_dim;
        const std::size_t patch_k = 3U * hp.patch_size * hp.patch_size;
        const std::size_t merge_d = D * m2;
        const std::size_t mlp_chunk = std::min<std::size_t>(N, 2048U);

        std::size_t cur = 0;
        auto bump = [&](std::size_t bytes) {
            cur = align_up(cur, 256U) + bytes;
        };
        // d_x: max(N*D, Nm*P) floats
        bump(std::max(N * D, Nm * P) * sizeof(float));
        // d_cur: N*D floats (also holds reshaped [Nm, merge_d] since N*D == Nm*merge_d)
        bump(N * D * sizeof(float));
        // d_pos_y, d_pos_x
        bump(N * sizeof(int32_t));
        bump(N * sizeof(int32_t));
        // d_mid: union of patches[N, patch_k], qkv[N, 3*D], mlp[mlp_chunk, F], merger[Nm, merge_d]
        const std::size_t mid_elems = std::max({
            N * patch_k,
            N * 3U * D,
            mlp_chunk * F,
            Nm * merge_d,
        });
        bump(mid_elems * sizeof(float));
        // d_w_slab
        bump(weight_slab_bytes());
        return align_up(cur, 4096U);
    }
};

VisionEncoder::VisionEncoder() : impl_(std::make_unique<Impl>()) {}
VisionEncoder::~VisionEncoder() = default;

void VisionEncoder::release() noexcept {
    if (impl_) {
        impl_->loaded = false;
        impl_->path.clear();
        impl_->host_bytes = 0;
        impl_->patch_blob.reset();
        impl_->layer_blobs.clear();
        impl_->layer_blobs.shrink_to_fit();
        impl_->merger_blob.reset();
    }
}

bool VisionEncoder::is_loaded() const noexcept { return impl_ && impl_->loaded; }
const VisionModelHparams& VisionEncoder::hparams() const noexcept { return impl_->hp; }
std::size_t VisionEncoder::host_weight_bytes() const noexcept { return impl_ ? impl_->host_bytes : 0U; }
const std::string& VisionEncoder::mmproj_path() const noexcept { return impl_->path; }

std::size_t VisionEncoder::required_vram_bytes_for_image(uint32_t src_w, uint32_t src_h) const noexcept {
    if (!is_loaded()) return 0U;
    const auto [rw, rh] = vision_smart_resize_dims(src_w, src_h, impl_->hp);
    if (rw == 0U || rh == 0U) return 0U;
    const uint32_t n_patches = (rw / impl_->hp.patch_size) * (rh / impl_->hp.patch_size);
    return impl_->required_vram_for_patches(n_patches);
}

bool VisionEncoder::load_mmproj_gguf(const std::string& mmproj_path,
                                     std::string* err_out) {
    release();

    GgufStreamReader r;
    if (!r.open(mmproj_path)) {
        return set_err(err_out, "VisionEncoder: cannot open mmproj file " + mmproj_path);
    }

    char magic[4]{};
    uint32_t version = 0;
    uint64_t n_tensors = 0;
    uint64_t n_kv = 0;
    if (!r.read_bytes(magic, 4) || std::memcmp(magic, "GGUF", 4) != 0 ||
        !r.read_pod(&version) || (version != 2U && version != 3U) ||
        !r.read_pod(&n_tensors) || !r.read_pod(&n_kv)) {
        return set_err(err_out, "VisionEncoder: invalid GGUF header in " + mmproj_path);
    }

    VisionModelHparams hp{};
    uint32_t alignment = 32U;
    bool has_deepstack = false;

    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string key;
        uint32_t vt = 0;
        if (!r.read_str(&key) || !r.read_pod(&vt)) {
            return set_err(err_out, "VisionEncoder: corrupt GGUF KV entry");
        }
        if (key == "general.alignment") {
            if (!read_gguf_u32_any(r, vt, &alignment) || alignment == 0U) {
                return set_err(err_out, "VisionEncoder: invalid general.alignment");
            }
        } else if (key == "clip.projector_type" && vt == GGUF_T_STRING) {
            if (!r.read_str(&hp.projector_type)) return set_err(err_out, "VisionEncoder: bad projector_type");
        } else if (key == "clip.vision.projection_dim") {
            if (!read_gguf_u32_any(r, vt, &hp.projection_dim)) return set_err(err_out, "VisionEncoder: bad projection_dim");
        } else if (key == "clip.vision.image_size") {
            if (!read_gguf_u32_any(r, vt, &hp.image_size)) return set_err(err_out, "VisionEncoder: bad image_size");
        } else if (key == "clip.vision.patch_size") {
            if (!read_gguf_u32_any(r, vt, &hp.patch_size)) return set_err(err_out, "VisionEncoder: bad patch_size");
        } else if (key == "clip.vision.embedding_length") {
            if (!read_gguf_u32_any(r, vt, &hp.n_embd)) return set_err(err_out, "VisionEncoder: bad embedding_length");
        } else if (key == "clip.vision.feed_forward_length") {
            if (!read_gguf_u32_any(r, vt, &hp.n_ff)) return set_err(err_out, "VisionEncoder: bad feed_forward_length");
        } else if (key == "clip.vision.block_count") {
            if (!read_gguf_u32_any(r, vt, &hp.n_layers)) return set_err(err_out, "VisionEncoder: bad block_count");
        } else if (key == "clip.vision.attention.head_count") {
            if (!read_gguf_u32_any(r, vt, &hp.n_heads)) return set_err(err_out, "VisionEncoder: bad head_count");
        } else if (key == "clip.vision.spatial_merge_size") {
            if (!read_gguf_u32_any(r, vt, &hp.spatial_merge_size)) return set_err(err_out, "VisionEncoder: bad spatial_merge_size");
        } else if (key == "clip.vision.attention.layer_norm_epsilon") {
            if (!read_gguf_f32_any(r, vt, &hp.layer_norm_eps)) return set_err(err_out, "VisionEncoder: bad layer_norm_eps");
        } else if (key == "clip.use_gelu" && vt == GGUF_T_BOOL) {
            uint8_t b = 0;
            if (!r.read_pod(&b)) return set_err(err_out, "VisionEncoder: bad use_gelu");
            hp.use_gelu = (b != 0U);
        } else if ((key == "clip.vision.image_mean" || key == "clip.vision.image_std") && vt == GGUF_T_ARRAY) {
            uint32_t at = 0;
            uint64_t al = 0;
            if (!r.read_pod(&at) || !r.read_pod(&al) || al != 3U) {
                return set_err(err_out, "VisionEncoder: bad image_mean/std array");
            }
            auto& dst = (key == "clip.vision.image_mean") ? hp.image_mean : hp.image_std;
            for (int c = 0; c < 3; ++c) {
                if (!read_gguf_f32_any(r, at, &dst[c])) {
                    return set_err(err_out, "VisionEncoder: bad image_mean/std element");
                }
            }
        } else if (key == "clip.vision.is_deepstack_layers" && vt == GGUF_T_ARRAY) {
            uint32_t at = 0;
            uint64_t al = 0;
            if (!r.read_pod(&at) || !r.read_pod(&al)) {
                return set_err(err_out, "VisionEncoder: bad is_deepstack_layers");
            }
            for (uint64_t k = 0; k < al; ++k) {
                if (at == GGUF_T_BOOL || at == GGUF_T_UINT8) {
                    uint8_t v = 0;
                    if (!r.read_pod(&v)) return set_err(err_out, "VisionEncoder: bad deepstack elem");
                    if (v != 0U) has_deepstack = true;
                } else {
                    if (!r.skip_val(at)) return set_err(err_out, "VisionEncoder: bad deepstack skip");
                }
            }
        } else {
            if (!r.skip_val(vt)) {
                return set_err(err_out, "VisionEncoder: failed skipping KV " + key);
            }
        }
    }

    if (hp.projector_type != "qwen3vl_merger") {
        return set_err(err_out, "VisionEncoder: unsupported projector_type [" + hp.projector_type + "] (expected qwen3vl_merger)");
    }
    if (has_deepstack) {
        return set_err(err_out, "VisionEncoder: deepstack layers not supported in Stage 2A");
    }
    if (hp.d_head() != 72U || hp.spatial_merge_size != 2U || !hp.use_gelu) {
        return set_err(err_out, "VisionEncoder: unexpected Qwen4 ViT hparams (need d_head=72, merge=2, gelu)");
    }

    std::unordered_map<std::string, GgufTensorMeta> metas;
    metas.reserve(static_cast<std::size_t>(n_tensors) * 2U);
    for (uint64_t i = 0; i < n_tensors; ++i) {
        GgufTensorMeta tm{};
        uint32_t nd = 0;
        if (!r.read_str(&tm.name) || !r.read_pod(&nd) || nd == 0U || nd > 4U) {
            return set_err(err_out, "VisionEncoder: corrupt tensor metadata");
        }
        tm.dims.resize(nd);
        for (uint32_t d = 0; d < nd; ++d) {
            if (!r.read_pod(&tm.dims[d])) return set_err(err_out, "VisionEncoder: bad tensor dim");
        }
        if (!r.read_pod(&tm.type) || !r.read_pod(&tm.offset)) {
            return set_err(err_out, "VisionEncoder: bad tensor type/offset");
        }
        metas.emplace(tm.name, std::move(tm));
    }

    const uint64_t data_base = align_up(r.pos, alignment);

    // Derive pos_grid_side from v.position_embd.weight dims [n_embd, side*side]
    auto it_pos = metas.find("v.position_embd.weight");
    if (it_pos == metas.end() || it_pos->second.dims.size() != 2U ||
        it_pos->second.dims[0] != hp.n_embd) {
        return set_err(err_out, "VisionEncoder: missing or invalid v.position_embd.weight");
    }
    const uint64_t pos_n = it_pos->second.dims[1];
    const uint32_t side = static_cast<uint32_t>(std::lround(std::sqrt(static_cast<double>(pos_n))));
    if (static_cast<uint64_t>(side) * side != pos_n) {
        return set_err(err_out, "VisionEncoder: non-square position_embd table");
    }
    hp.pos_grid_side = side;

    impl_->hp = hp;
    impl_->compute_layouts();

    auto read_tensor_as_f32 = [&](const std::string& name, float* dst, uint64_t expected_elems) -> bool {
        auto it = metas.find(name);
        if (it == metas.end()) {
            return set_err(err_out, "VisionEncoder: missing tensor " + name);
        }
        const auto& tm = it->second;
        if (tm.nelements() != expected_elems) {
            return set_err(err_out, "VisionEncoder: element mismatch for " + name);
        }
        r.ifs.seekg(static_cast<std::streamoff>(data_base + tm.offset), std::ios::beg);
        if (!r.ifs) return set_err(err_out, "VisionEncoder: seek failed for " + name);
        if (tm.type == GGML_T_F32) {
            if (!r.ifs.read(reinterpret_cast<char*>(dst),
                            static_cast<std::streamsize>(expected_elems * sizeof(float)))) {
                return set_err(err_out, "VisionEncoder: read F32 failed for " + name);
            }
            return true;
        }
        if (tm.type == GGML_T_BF16) {
            std::vector<uint16_t> tmp(static_cast<std::size_t>(expected_elems));
            if (!r.ifs.read(reinterpret_cast<char*>(tmp.data()),
                            static_cast<std::streamsize>(expected_elems * sizeof(uint16_t)))) {
                return set_err(err_out, "VisionEncoder: read BF16->F32 failed for " + name);
            }
            for (uint64_t k = 0; k < expected_elems; ++k) {
                dst[k] = host_bf16_to_f32(tmp[k]);
            }
            return true;
        }
        if (tm.type == GGML_T_F16) {
            std::vector<uint16_t> tmp(static_cast<std::size_t>(expected_elems));
            if (!r.ifs.read(reinterpret_cast<char*>(tmp.data()),
                            static_cast<std::streamsize>(expected_elems * sizeof(uint16_t)))) {
                return set_err(err_out, "VisionEncoder: read F16->F32 failed for " + name);
            }
            for (uint64_t k = 0; k < expected_elems; ++k) {
                dst[k] = fp16_t{tmp[k]}.to_f32();
            }
            return true;
        }
        return set_err(err_out, "VisionEncoder: unsupported tensor type for " + name);
    };

    auto read_tensor_as_bf16 = [&](const std::string& name, bf16_t* dst, uint64_t expected_elems) -> bool {
        auto it = metas.find(name);
        if (it == metas.end()) {
            return set_err(err_out, "VisionEncoder: missing tensor " + name);
        }
        const auto& tm = it->second;
        if (tm.nelements() != expected_elems) {
            return set_err(err_out, "VisionEncoder: element mismatch for " + name);
        }
        r.ifs.seekg(static_cast<std::streamoff>(data_base + tm.offset), std::ios::beg);
        if (!r.ifs) return set_err(err_out, "VisionEncoder: seek failed for " + name);
        if (tm.type == GGML_T_BF16) {
            if (!r.ifs.read(reinterpret_cast<char*>(dst),
                            static_cast<std::streamsize>(expected_elems * sizeof(bf16_t)))) {
                return set_err(err_out, "VisionEncoder: read BF16 failed for " + name);
            }
            return true;
        }
        if (tm.type == GGML_T_F32) {
            std::vector<float> tmp(static_cast<std::size_t>(expected_elems));
            if (!r.ifs.read(reinterpret_cast<char*>(tmp.data()),
                            static_cast<std::streamsize>(expected_elems * sizeof(float)))) {
                return set_err(err_out, "VisionEncoder: read F32->BF16 failed for " + name);
            }
            for (uint64_t k = 0; k < expected_elems; ++k) {
                dst[k].bits = host_f32_to_bf16_rne(tmp[k]);
            }
            return true;
        }
        if (tm.type == GGML_T_F16) {
            std::vector<uint16_t> tmp(static_cast<std::size_t>(expected_elems));
            if (!r.ifs.read(reinterpret_cast<char*>(tmp.data()),
                            static_cast<std::streamsize>(expected_elems * sizeof(uint16_t)))) {
                return set_err(err_out, "VisionEncoder: read F16->BF16 failed for " + name);
            }
            for (uint64_t k = 0; k < expected_elems; ++k) {
                dst[k].bits = host_f32_to_bf16_rne(fp16_t{tmp[k]}.to_f32());
            }
            return true;
        }
        return set_err(err_out, "VisionEncoder: unsupported tensor type for " + name);
    };

    const uint64_t D = hp.n_embd;
    const uint64_t F = hp.n_ff;
    const uint64_t P = hp.projection_dim;
    const uint64_t patch_k = 3ULL * hp.patch_size * hp.patch_size;
    const uint64_t merge_d = D * hp.spatial_merge_size * hp.spatial_merge_size;

    // 1. Patch & Pos blob (sum temporal merge pair patch_embd.weight + patch_embd.weight.1)
    if (!impl_->patch_blob.allocate_zero(impl_->patch_lay.total_bytes)) {
        release();
        return set_err(err_out, "VisionEncoder: failed allocating patch_blob");
    }
    auto* pw0 = reinterpret_cast<float*>(impl_->patch_blob.data() + impl_->patch_lay.off_patch_w);
    if (!read_tensor_as_f32("v.patch_embd.weight", pw0, D * patch_k)) {
        release();
        return false;
    }
    if (metas.find("v.patch_embd.weight.1") != metas.end()) {
        std::vector<float> pw1(static_cast<std::size_t>(D * patch_k));
        if (!read_tensor_as_f32("v.patch_embd.weight.1", pw1.data(), D * patch_k)) {
            release();
            return false;
        }
        for (std::size_t k = 0; k < pw1.size(); ++k) {
            pw0[k] += pw1[k];
        }
    }
    if (!read_tensor_as_f32("v.patch_embd.bias",
                            reinterpret_cast<float*>(impl_->patch_blob.data() + impl_->patch_lay.off_patch_b),
                            D) ||
        !read_tensor_as_f32("v.position_embd.weight",
                            reinterpret_cast<float*>(impl_->patch_blob.data() + impl_->patch_lay.off_pos_emb),
                            pos_n * D)) {
        release();
        return false;
    }

    // 2. 27 ViT layer blobs (ordinary pageable THP-aligned Host RAM)
    impl_->layer_blobs.clear();
    impl_->layer_blobs.resize(hp.n_layers);
    for (uint32_t il = 0; il < hp.n_layers; ++il) {
        auto& blob = impl_->layer_blobs[il];
        if (!blob.allocate_zero(impl_->layer_lay.total_bytes)) {
            release();
            return set_err(err_out, "VisionEncoder: failed allocating layer_blob");
        }
        const std::string pfx = "v.blk." + std::to_string(il) + ".";
        const auto& L = impl_->layer_lay;
        const bool ok =
            read_tensor_as_f32(pfx + "ln1.weight", reinterpret_cast<float*>(blob.data() + L.off_ln1_w), D) &&
            read_tensor_as_f32(pfx + "ln1.bias", reinterpret_cast<float*>(blob.data() + L.off_ln1_b), D) &&
            read_tensor_as_bf16(pfx + "attn_qkv.weight", reinterpret_cast<bf16_t*>(blob.data() + L.off_qkv_w), 3ULL * D * D) &&
            read_tensor_as_f32(pfx + "attn_qkv.bias", reinterpret_cast<float*>(blob.data() + L.off_qkv_b), 3ULL * D) &&
            read_tensor_as_bf16(pfx + "attn_out.weight", reinterpret_cast<bf16_t*>(blob.data() + L.off_attn_out_w), D * D) &&
            read_tensor_as_f32(pfx + "attn_out.bias", reinterpret_cast<float*>(blob.data() + L.off_attn_out_b), D) &&
            read_tensor_as_f32(pfx + "ln2.weight", reinterpret_cast<float*>(blob.data() + L.off_ln2_w), D) &&
            read_tensor_as_f32(pfx + "ln2.bias", reinterpret_cast<float*>(blob.data() + L.off_ln2_b), D) &&
            read_tensor_as_bf16(pfx + "ffn_up.weight", reinterpret_cast<bf16_t*>(blob.data() + L.off_ffn_up_w), F * D) &&
            read_tensor_as_f32(pfx + "ffn_up.bias", reinterpret_cast<float*>(blob.data() + L.off_ffn_up_b), F) &&
            read_tensor_as_bf16(pfx + "ffn_down.weight", reinterpret_cast<bf16_t*>(blob.data() + L.off_ffn_down_w), D * F) &&
            read_tensor_as_f32(pfx + "ffn_down.bias", reinterpret_cast<float*>(blob.data() + L.off_ffn_down_b), D);
        if (!ok) {
            release();
            return false;
        }
    }

    // 3. Post-LN & Merger blob
    if (!impl_->merger_blob.allocate_zero(impl_->merger_lay.total_bytes)) {
        release();
        return set_err(err_out, "VisionEncoder: failed allocating merger_blob");
    }
    const auto& M = impl_->merger_lay;
    if (!read_tensor_as_f32("v.post_ln.weight", reinterpret_cast<float*>(impl_->merger_blob.data() + M.off_post_ln_w), D) ||
        !read_tensor_as_f32("v.post_ln.bias", reinterpret_cast<float*>(impl_->merger_blob.data() + M.off_post_ln_b), D) ||
        !read_tensor_as_bf16("mm.0.weight", reinterpret_cast<bf16_t*>(impl_->merger_blob.data() + M.off_mm0_w), merge_d * merge_d) ||
        !read_tensor_as_f32("mm.0.bias", reinterpret_cast<float*>(impl_->merger_blob.data() + M.off_mm0_b), merge_d) ||
        !read_tensor_as_bf16("mm.2.weight", reinterpret_cast<bf16_t*>(impl_->merger_blob.data() + M.off_mm2_w), P * merge_d) ||
        !read_tensor_as_f32("mm.2.bias", reinterpret_cast<float*>(impl_->merger_blob.data() + M.off_mm2_b), P)) {
        release();
        return false;
    }

    impl_->host_bytes = impl_->patch_blob.size() + impl_->merger_blob.size();
    for (const auto& b : impl_->layer_blobs) {
        impl_->host_bytes += b.size();
    }
    impl_->path = mmproj_path;
    impl_->loaded = true;
    return true;
}

bool VisionEncoder::encode_rgb_on_borrowed_vram(const VisionRgbImage& rgb,
                                                void* d_vram_base,
                                                std::size_t d_vram_bytes,
                                                void* h_pinned_bounce,
                                                std::size_t h_pinned_bounce_bytes,
                                                hipStream_t stream,
                                                VisionEncodedImage* out,
                                                std::string* err_out,
                                                hipStream_t copy_stream) const {
    if (!is_loaded()) {
        return set_err(err_out, "VisionEncoder: mmproj not loaded");
    }
    if (!rgb.valid() || d_vram_base == nullptr || out == nullptr) {
        return set_err(err_out, "VisionEncoder::encode_rgb_on_borrowed_vram: invalid arguments");
    }

    const auto t_pre0 = std::chrono::steady_clock::now();
    const auto& hp = impl_->hp;
    const auto [rw, rh] = vision_smart_resize_dims(rgb.width, rgb.height, hp);
    if (rw == 0U || rh == 0U || (rw % hp.align_size()) != 0U || (rh % hp.align_size()) != 0U) {
        return set_err(err_out, "VisionEncoder: invalid resized dimensions");
    }

    VisionRgbImage resized{};
    if (!vision_resize_bicubic_pillow(rgb, rw, rh, &resized, err_out)) {
        return false;
    }

    const uint32_t gx = rw / hp.patch_size;
    const uint32_t gy = rh / hp.patch_size;
    const uint32_t ms = hp.spatial_merge_size;
    const uint32_t pw = gx / ms;
    const uint32_t ph = gy / ms;
    const uint32_t N = gx * gy;
    const uint32_t Nm = pw * ph;
    const uint32_t patch_k = 3U * hp.patch_size * hp.patch_size;

    const std::size_t req_vram = impl_->required_vram_for_patches(N);
    if (d_vram_bytes < req_vram) {
        return set_err(err_out, "VisionEncoder: borrowed VRAM too small (" +
                                    std::to_string(d_vram_bytes) + " < " + std::to_string(req_vram) + ")");
    }

    // Extract normalized patches in Qwen3VL 2x2 merge-block order [N, 3, 16, 16] + 2D pos_y/pos_x
    std::vector<float> h_patches(static_cast<std::size_t>(N) * patch_k);
    std::vector<int32_t> h_pos_y(N);
    std::vector<int32_t> h_pos_x(N);

    const float inv255 = 1.0f / 255.0f;
    const float inv_std[3] = {1.0f / hp.image_std[0], 1.0f / hp.image_std[1], 1.0f / hp.image_std[2]};
    uint32_t ptr = 0U;
    for (uint32_t ty = 0; ty < ph; ++ty) {
        for (uint32_t tx = 0; tx < pw; ++tx) {
            for (uint32_t dy = 0; dy < ms; ++dy) {
                for (uint32_t dx = 0; dx < ms; ++dx) {
                    const uint32_t py = ty * ms + dy;
                    const uint32_t px = tx * ms + dx;
                    h_pos_y[ptr] = static_cast<int32_t>(py);
                    h_pos_x[ptr] = static_cast<int32_t>(px);

                    float* dst_p = h_patches.data() + static_cast<std::size_t>(ptr) * patch_k;
                    for (uint32_t c = 0; c < 3U; ++c) {
                        const float mean_c = hp.image_mean[c];
                        const float istd_c = inv_std[c];
                        for (uint32_t ky = 0; ky < hp.patch_size; ++ky) {
                            const uint32_t iy = py * hp.patch_size + ky;
                            const uint8_t* row = resized.rgb.data() +
                                                 (static_cast<std::size_t>(iy) * rw +
                                                  static_cast<std::size_t>(px) * hp.patch_size) * 3U;
                            float* dst_row = dst_p + (static_cast<std::size_t>(c) * hp.patch_size + ky) * hp.patch_size;
                            for (uint32_t kx = 0; kx < hp.patch_size; ++kx) {
                                const float v = static_cast<float>(row[kx * 3U + c]) * inv255;
                                dst_row[kx] = (v - mean_c) * istd_c;
                            }
                        }
                    }
                    ++ptr;
                }
            }
        }
    }
    const auto t_pre1 = std::chrono::steady_clock::now();

    // Carve transient VRAM buffers from borrowed slice (ZERO hipMalloc!)
    auto* vram_base = static_cast<uint8_t*>(d_vram_base);
    std::size_t vcur = 0;
    auto valloc = [&](std::size_t bytes) -> uint8_t* {
        vcur = align_up(vcur, 256U);
        uint8_t* p = vram_base + vcur;
        vcur += bytes;
        return p;
    };

    const uint32_t D = hp.n_embd;
    const uint32_t F = hp.n_ff;
    const uint32_t P = hp.projection_dim;
    const uint32_t merge_d = D * ms * ms;
    const uint32_t mlp_chunk = std::min<uint32_t>(N, 2048U);

    auto* d_x = reinterpret_cast<float*>(valloc(std::max<std::size_t>(static_cast<std::size_t>(N) * D, static_cast<std::size_t>(Nm) * P) * sizeof(float)));
    auto* d_cur = reinterpret_cast<float*>(valloc(static_cast<std::size_t>(N) * D * sizeof(float)));
    auto* d_pos_y = reinterpret_cast<int32_t*>(valloc(static_cast<std::size_t>(N) * sizeof(int32_t)));
    auto* d_pos_x = reinterpret_cast<int32_t*>(valloc(static_cast<std::size_t>(N) * sizeof(int32_t)));
    const std::size_t mid_elems = std::max<std::size_t>({
        static_cast<std::size_t>(N) * patch_k,
        static_cast<std::size_t>(N) * 3U * D,
        static_cast<std::size_t>(mlp_chunk) * F,
        static_cast<std::size_t>(Nm) * merge_d,
    });
    auto* d_mid = reinterpret_cast<float*>(valloc(mid_elems * sizeof(float)));
    uint8_t* d_w_slab = valloc(impl_->weight_slab_bytes());

    auto check_hip = [&](hipError_t e, const char* what) -> bool {
        if (e != hipSuccess) {
            return set_err(err_out, std::string("VisionEncoder HIP error (") + what + "): " + hipGetErrorString(e));
        }
        return true;
    };

    const hipStream_t xfer_stream = (copy_stream != nullptr) ? copy_stream : stream;

    struct StreamEventsGuard {
        hipStream_t comp = nullptr;
        hipStream_t xfer = nullptr;
        hipEvent_t ev_slab_ready[2]{nullptr, nullptr};
        hipEvent_t ev_slab_free[2]{nullptr, nullptr};
        bool ok = false;

        bool init(hipStream_t c, hipStream_t x) noexcept {
            comp = c;
            xfer = x;
            hipEvent_t* all[4] = {
                &ev_slab_ready[0], &ev_slab_ready[1],
                &ev_slab_free[0], &ev_slab_free[1],
            };
            for (hipEvent_t* ev : all) {
                if (hipEventCreateWithFlags(ev, hipEventDisableTiming) != hipSuccess) {
                    return false;
                }
            }
            ok = true;
            return true;
        }

        ~StreamEventsGuard() {
            if (xfer != nullptr && xfer != comp) {
                (void)hipStreamSynchronize(xfer);
            }
            if (comp != nullptr) {
                (void)hipStreamSynchronize(comp);
            }
            hipEvent_t* all[4] = {
                &ev_slab_ready[0], &ev_slab_ready[1],
                &ev_slab_free[0], &ev_slab_free[1],
            };
            for (hipEvent_t* ev : all) {
                if (*ev != nullptr) {
                    (void)hipEventDestroy(*ev);
                    *ev = nullptr;
                }
            }
        }
    } evg;

    if (!evg.init(stream, xfer_stream)) {
        return set_err(err_out, "VisionEncoder: failed creating HIP stream sync events");
    }

    // Small dynamic inputs (pos_y/pos_x/patches): stage via shared_dma_ring_
    auto bounced_h2d_small = [&](void* d_dst, const void* h_src, std::size_t nbytes, const char* label) -> bool {
        if (nbytes == 0U) return true;
        if (h_pinned_bounce == nullptr || h_pinned_bounce_bytes == 0U) {
            return check_hip(hipMemcpyAsync(d_dst, h_src, nbytes, hipMemcpyHostToDevice, xfer_stream), label) &&
                   check_hip(hipStreamSynchronize(xfer_stream), label);
        }
        auto* dst_b = static_cast<uint8_t*>(d_dst);
        const auto* src_b = static_cast<const uint8_t*>(h_src);
        std::size_t off = 0;
        while (off < nbytes) {
            const std::size_t step = std::min(h_pinned_bounce_bytes, nbytes - off);
            std::memcpy(h_pinned_bounce, src_b + off, step);
            if (!check_hip(hipMemcpyAsync(dst_b + off, h_pinned_bounce, step,
                                          hipMemcpyHostToDevice, xfer_stream), label) ||
                !check_hip(hipStreamSynchronize(xfer_stream), label)) {
                return false;
            }
            off += step;
        }
        return true;
    };

    // Immutable THP weight blobs: direct ROCm 10.2 SDMA H2D (~27.6 GB/s, 0 extra GTT, 0 CPU copy)
    auto direct_weight_h2d = [&](void* d_dst, const void* h_src, std::size_t nbytes, const char* label) -> bool {
        if (nbytes == 0U) return true;
        return check_hip(hipMemcpyAsync(d_dst, h_src, nbytes, hipMemcpyHostToDevice, xfer_stream), label);
    };

    auto bounced_d2h = [&](void* h_dst, const void* d_src, std::size_t nbytes, const char* label) -> bool {
        if (nbytes == 0U) return true;
        if (h_pinned_bounce == nullptr || h_pinned_bounce_bytes == 0U) {
            return check_hip(hipMemcpyAsync(h_dst, d_src, nbytes, hipMemcpyDeviceToHost, stream), label) &&
                   check_hip(hipStreamSynchronize(stream), label);
        }
        auto* dst_b = static_cast<uint8_t*>(h_dst);
        const auto* src_b = static_cast<const uint8_t*>(d_src);
        std::size_t off = 0;
        while (off < nbytes) {
            const std::size_t step = std::min(h_pinned_bounce_bytes, nbytes - off);
            if (!check_hip(hipMemcpyAsync(h_pinned_bounce, src_b + off, step, hipMemcpyDeviceToHost, stream), label) ||
                !check_hip(hipStreamSynchronize(stream), label)) {
                return false;
            }
            std::memcpy(dst_b + off, h_pinned_bounce, step);
            off += step;
        }
        return true;
    };

    const auto t_enc0 = std::chrono::steady_clock::now();

    uint8_t* slab_ptr[2] = {
        d_w_slab,
        d_w_slab + impl_->layer_lay.total_bytes,
    };

    // 1. Upload pos_y/pos_x, patches, and patch+pos_emb weights -> PatchEmbed + Bilinear PosEmb
    if (!bounced_h2d_small(d_pos_y, h_pos_y.data(), h_pos_y.size() * sizeof(int32_t), "h2d(pos_y)") ||
        !bounced_h2d_small(d_pos_x, h_pos_x.data(), h_pos_x.size() * sizeof(int32_t), "h2d(pos_x)") ||
        !bounced_h2d_small(d_mid, h_patches.data(), h_patches.size() * sizeof(float), "h2d(patches)") ||
        !direct_weight_h2d(slab_ptr[0], impl_->patch_blob.data(), impl_->patch_blob.size(), "h2d(patch_blob)") ||
        !check_hip(hipEventRecord(evg.ev_slab_ready[0], xfer_stream), "rec_patch_ready") ||
        !check_hip(hipStreamWaitEvent(stream, evg.ev_slab_ready[0], 0), "wait_patch_ready")) {
        return false;
    }

    const auto& PL = impl_->patch_lay;
    if (!check_hip(vision_hip::gemm_f32_f32_gpu(
                       d_mid,
                       reinterpret_cast<const float*>(slab_ptr[0] + PL.off_patch_w),
                       reinterpret_cast<const float*>(slab_ptr[0] + PL.off_patch_b),
                       d_x, N, D, patch_k, stream),
                   "patch_embed_gemm") ||
        !check_hip(vision_hip::add_pos_emb_bilinear_gpu(
                       d_x,
                       reinterpret_cast<const float*>(slab_ptr[0] + PL.off_pos_emb),
                       hp.pos_grid_side, gx, gy, ms, D, stream),
                   "add_pos_emb_bilinear") ||
        !check_hip(hipEventRecord(evg.ev_slab_free[0], stream), "rec_patch_free")) {
        return false;
    }

    // 2. 27 ViT Transformer Blocks — ping-pong double-buffered VRAM weight slabs
    //    Layer L+1 H2D on xfer_stream overlaps 100% with Layer L GPU compute on stream!
    const auto& LL = impl_->layer_lay;
    int cur_s = 0;
    const bool overlap_layer0 =
        (hp.n_layers > 0U) && (impl_->patch_lay.total_bytes <= impl_->layer_lay.total_bytes);
    if (hp.n_layers > 0U) {
        if (overlap_layer0) {
            cur_s = 1;
            if (!direct_weight_h2d(slab_ptr[1], impl_->layer_blobs[0].data(),
                                   impl_->layer_blobs[0].size(), "h2d(vit_layer0)") ||
                !check_hip(hipEventRecord(evg.ev_slab_ready[1], xfer_stream), "rec_l0_ready")) {
                return false;
            }
        } else {
            cur_s = 0;
            if (!check_hip(hipStreamWaitEvent(xfer_stream, evg.ev_slab_free[0], 0), "wait_patch_free") ||
                !direct_weight_h2d(slab_ptr[0], impl_->layer_blobs[0].data(),
                                   impl_->layer_blobs[0].size(), "h2d(vit_layer0)") ||
                !check_hip(hipEventRecord(evg.ev_slab_ready[0], xfer_stream), "rec_l0_ready")) {
                return false;
            }
        }
    }

    for (uint32_t il = 0; il < hp.n_layers; ++il) {
        const int nxt_s = cur_s ^ 1;
        uint8_t* d_cur_slab = slab_ptr[cur_s];

        if (!check_hip(hipStreamWaitEvent(stream, evg.ev_slab_ready[cur_s], 0), "wait_layer_ready")) {
            return false;
        }

        const auto* d_ln1_w = reinterpret_cast<const float*>(d_cur_slab + LL.off_ln1_w);
        const auto* d_ln1_b = reinterpret_cast<const float*>(d_cur_slab + LL.off_ln1_b);
        const auto* d_qkv_w = reinterpret_cast<const bf16_t*>(d_cur_slab + LL.off_qkv_w);
        const auto* d_qkv_b = reinterpret_cast<const float*>(d_cur_slab + LL.off_qkv_b);
        const auto* d_ao_w = reinterpret_cast<const bf16_t*>(d_cur_slab + LL.off_attn_out_w);
        const auto* d_ao_b = reinterpret_cast<const float*>(d_cur_slab + LL.off_attn_out_b);
        const auto* d_ln2_w = reinterpret_cast<const float*>(d_cur_slab + LL.off_ln2_w);
        const auto* d_ln2_b = reinterpret_cast<const float*>(d_cur_slab + LL.off_ln2_b);
        const auto* d_up_w = reinterpret_cast<const bf16_t*>(d_cur_slab + LL.off_ffn_up_w);
        const auto* d_up_b = reinterpret_cast<const float*>(d_cur_slab + LL.off_ffn_up_b);
        const auto* d_dn_w = reinterpret_cast<const bf16_t*>(d_cur_slab + LL.off_ffn_down_w);
        const auto* d_dn_b = reinterpret_cast<const float*>(d_cur_slab + LL.off_ffn_down_b);

        if (!check_hip(vision_hip::layernorm_f32_gpu(d_x, d_ln1_w, d_ln1_b, d_cur, N, D, hp.layer_norm_eps, stream), "vit_ln1") ||
            !check_hip(vision_hip::gemm_f32_bf16_gpu(d_cur, d_qkv_w, d_qkv_b, nullptr, d_mid, N, 3U * D, D, 0, stream), "vit_qkv") ||
            !check_hip(vision_hip::apply_vision_rope_2d_gpu(d_mid, d_pos_y, d_pos_x, N, hp.n_heads, hp.d_head(), 10000.0f, stream), "vit_rope2d") ||
            !check_hip(vision_hip::vision_attn_fa2_d72_gpu(d_mid, d_cur, N, hp.n_heads, stream), "vit_attn") ||
            !check_hip(vision_hip::gemm_f32_bf16_gpu(d_cur, d_ao_w, d_ao_b, nullptr, d_x, N, D, D, 2, stream), "vit_attn_out") ||
            !check_hip(vision_hip::layernorm_f32_gpu(d_x, d_ln2_w, d_ln2_b, d_cur, N, D, hp.layer_norm_eps, stream), "vit_ln2")) {
            return false;
        }

        for (uint32_t m0 = 0U; m0 < N; m0 += mlp_chunk) {
            const uint32_t cm = std::min<uint32_t>(mlp_chunk, N - m0);
            const float* cur_c = d_cur + static_cast<std::size_t>(m0) * D;
            float* x_c = d_x + static_cast<std::size_t>(m0) * D;
            if (!check_hip(vision_hip::gemm_f32_bf16_gpu(cur_c, d_up_w, d_up_b, nullptr, d_mid, cm, F, D, 1, stream), "vit_ffn_up") ||
                !check_hip(vision_hip::gemm_f32_bf16_gpu(d_mid, d_dn_w, d_dn_b, nullptr, x_c, cm, D, F, 2, stream), "vit_ffn_down")) {
                return false;
            }
        }

        if (!check_hip(hipEventRecord(evg.ev_slab_free[cur_s], stream), "rec_layer_free")) {
            return false;
        }

        // Concurrently stream layer il + 1 into slab_ptr[nxt_s] while GPU runs layer il
        if (il + 1U < hp.n_layers) {
            if (il >= 1U || overlap_layer0) {
                if (!check_hip(hipStreamWaitEvent(xfer_stream, evg.ev_slab_free[nxt_s], 0), "wait_nxt_slab_free")) {
                    return false;
                }
            }
            if (!direct_weight_h2d(slab_ptr[nxt_s], impl_->layer_blobs[il + 1U].data(),
                                   impl_->layer_blobs[il + 1U].size(), "h2d(vit_layer)") ||
                !check_hip(hipEventRecord(evg.ev_slab_ready[nxt_s], xfer_stream), "rec_nxt_layer_ready")) {
                return false;
            }
        }
        cur_s = nxt_s;
    }

    // 3. Post-LayerNorm + 2x2 Spatial Merger MLP (mm.0 -> GELU -> mm.2)
    //    Wait for the last layer to finish using d_w_slab before uploading full merger_blob
    const int last_used_s = (hp.n_layers > 0U) ? (cur_s ^ 1) : 0;
    if (!check_hip(hipStreamWaitEvent(xfer_stream, evg.ev_slab_free[last_used_s], 0), "wait_before_merger_h2d") ||
        !direct_weight_h2d(d_w_slab, impl_->merger_blob.data(), impl_->merger_blob.size(), "h2d(merger_blob)") ||
        !check_hip(hipEventRecord(evg.ev_slab_ready[0], xfer_stream), "rec_merger_ready") ||
        !check_hip(hipStreamWaitEvent(stream, evg.ev_slab_ready[0], 0), "wait_merger_ready")) {
        return false;
    }

    const auto& ML = impl_->merger_lay;
    if (!check_hip(vision_hip::layernorm_f32_gpu(
                       d_x,
                       reinterpret_cast<const float*>(d_w_slab + ML.off_post_ln_w),
                       reinterpret_cast<const float*>(d_w_slab + ML.off_post_ln_b),
                       d_cur, N, D, hp.layer_norm_eps, stream),
                   "vit_post_ln") ||
        !check_hip(vision_hip::gemm_f32_bf16_gpu(
                       d_cur,
                       reinterpret_cast<const bf16_t*>(d_w_slab + ML.off_mm0_w),
                       reinterpret_cast<const float*>(d_w_slab + ML.off_mm0_b),
                       nullptr, d_mid, Nm, merge_d, merge_d, 1, stream),
                   "vit_merger_mm0") ||
        !check_hip(vision_hip::gemm_f32_bf16_gpu(
                       d_mid,
                       reinterpret_cast<const bf16_t*>(d_w_slab + ML.off_mm2_w),
                       reinterpret_cast<const float*>(d_w_slab + ML.off_mm2_b),
                       nullptr, d_x, Nm, P, merge_d, 0, stream),
                   "vit_merger_mm2")) {
        return false;
    }

    out->resized_width = rw;
    out->resized_height = rh;
    out->grid_x = pw;
    out->grid_y = ph;
    out->n_tokens = Nm;
    out->proj_dim = P;
    out->embeddings.resize(static_cast<std::size_t>(Nm) * P);
    out->peak_vram_bytes = req_vram;

    if (!bounced_d2h(out->embeddings.data(), d_x, out->embeddings.size() * sizeof(float), "d2h(vision_embd)")) {
        return false;
    }

    const auto t_enc1 = std::chrono::steady_clock::now();
    out->preprocess_ms = std::chrono::duration<double, std::milli>(t_pre1 - t_pre0).count();
    out->encode_ms = std::chrono::duration<double, std::milli>(t_enc1 - t_enc0).count();
    return true;
}

}  // namespace xcal
