#pragma once

#include "ggml.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace xcal_ref {

struct TensorRecord {
    std::string logical_name;
    std::string filename;
    std::string dtype;      // "<f4", "<i4", "<i8"
    std::string ggml_type;  // original ggml type name
    int64_t ggml_ne[4]{1, 1, 1, 1};
    std::vector<int64_t> npy_shape;
    int64_t n_elem = 0;
    double min_val = 0.0;
    double max_val = 0.0;
    double l2_norm = 0.0;
    bool has_nonfinite = false;
    int occurrence = 0;
};

inline std::string json_escape(const std::string & s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (static_cast<unsigned char>(c) < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned char>(c));
                    out += buf;
                } else {
                    out += c;
                }
        }
    }
    return out;
}

inline std::string sanitize_filename(const std::string & name) {
    std::string out;
    out.reserve(name.size());
    for (char c : name) {
        if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
            (c >= '0' && c <= '9') || c == '.' || c == '-' || c == '_') {
            out.push_back(c);
        } else if (c == '#') {
            out += "__occ";
        } else {
            out.push_back('_');
        }
    }
    return out;
}

inline std::vector<int64_t> ggml_to_npy_shape(const int64_t ne[4]) {
    int last_gt1 = 0;
    for (int d = 0; d < 4; ++d) {
        if (ne[d] > 1) {
            last_gt1 = d;
        }
    }
    std::vector<int64_t> shape;
    for (int d = last_gt1; d >= 0; --d) {
        shape.push_back(ne[d]);
    }
    if (shape.empty()) {
        shape.push_back(1);
    }
    return shape;
}

inline bool write_npy_file(
        const std::filesystem::path & path,
        const std::string & descr,
        const std::vector<int64_t> & shape,
        const void * data,
        size_t n_bytes) {
    std::ostringstream hdr;
    hdr << "{'descr': '" << descr << "', 'fortran_order': False, 'shape': (";
    for (size_t i = 0; i < shape.size(); ++i) {
        hdr << shape[i];
        if (shape.size() == 1 || i + 1 < shape.size()) {
            hdr << ", ";
        }
    }
    hdr << "), }";
    std::string dict = hdr.str();

    // NPY v1.0 preamble is 10 bytes: 6 magic + 2 version + 2 uint16 header_len
    const size_t raw_len = 10 + dict.size() + 1; // +1 for '\n'
    const size_t padded_total = (raw_len + 63) & ~size_t(63);
    const size_t pad_spaces = padded_total - raw_len;
    dict.append(pad_spaces, ' ');
    dict.push_back('\n');

    const uint16_t hlen = static_cast<uint16_t>(dict.size());
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) {
        return false;
    }
    const uint8_t magic[8] = {0x93, 'N', 'U', 'M', 'P', 'Y', 0x01, 0x00};
    f.write(reinterpret_cast<const char *>(magic), 8);
    f.write(reinterpret_cast<const char *>(&hlen), 2);
    f.write(dict.data(), static_cast<std::streamsize>(dict.size()));
    if (n_bytes > 0) {
        f.write(reinterpret_cast<const char *>(data), static_cast<std::streamsize>(n_bytes));
    }
    return static_cast<bool>(f);
}

inline bool dump_ggml_tensor(
        const ggml_tensor * t,
        const std::filesystem::path & dir,
        const std::string & logical_name,
        int occurrence,
        std::vector<uint8_t> & scratch_raw,
        TensorRecord & out_rec) {
    if (!t || !t->data) {
        return false;
    }
    ggml_backend_buffer_t buf = t->view_src ? t->view_src->buffer : t->buffer;
    if (!buf) {
        return false;
    }

    const ggml_type tp = t->type;
    const bool is_float = (tp == GGML_TYPE_F32 || tp == GGML_TYPE_F16 || tp == GGML_TYPE_BF16);
    const bool is_i32 = (tp == GGML_TYPE_I32 || tp == GGML_TYPE_I16 || tp == GGML_TYPE_I8);
    const bool is_i64 = (tp == GGML_TYPE_I64);
    if (!is_float && !is_i32 && !is_i64) {
        return false;
    }

    const size_t span_bytes = ggml_nbytes(t);
    scratch_raw.resize(span_bytes);
    if (ggml_backend_buffer_is_host(buf)) {
        std::memcpy(scratch_raw.data(), t->data, span_bytes);
    } else {
        ggml_backend_tensor_get(t, scratch_raw.data(), 0, span_bytes);
    }

    const int64_t ne0 = t->ne[0], ne1 = t->ne[1], ne2 = t->ne[2], ne3 = t->ne[3];
    const int64_t n_elem = ne0 * ne1 * ne2 * ne3;
    const size_t nb0 = t->nb[0], nb1 = t->nb[1], nb2 = t->nb[2], nb3 = t->nb[3];

    out_rec = TensorRecord{};
    out_rec.logical_name = logical_name;
    out_rec.filename = sanitize_filename(logical_name) + ".npy";
    out_rec.ggml_type = ggml_type_name(tp);
    for (int d = 0; d < 4; ++d) {
        out_rec.ggml_ne[d] = t->ne[d];
    }
    out_rec.npy_shape = ggml_to_npy_shape(t->ne);
    out_rec.n_elem = n_elem;
    out_rec.occurrence = occurrence;

    const auto out_path = dir / out_rec.filename;

    if (is_float) {
        out_rec.dtype = "<f4";
        std::vector<float> dense(static_cast<size_t>(n_elem));
        double min_v = 0.0, max_v = 0.0, sum_sq = 0.0;
        bool nonfinite = false;

        if (tp == GGML_TYPE_F32 && ggml_is_contiguous(t) && span_bytes >= static_cast<size_t>(n_elem) * sizeof(float)) {
            std::memcpy(dense.data(), scratch_raw.data(), static_cast<size_t>(n_elem) * sizeof(float));
        } else {
            size_t idx = 0;
            for (int64_t i3 = 0; i3 < ne3; ++i3) {
                for (int64_t i2 = 0; i2 < ne2; ++i2) {
                    for (int64_t i1 = 0; i1 < ne1; ++i1) {
                        const size_t row_off = static_cast<size_t>(i3) * nb3 +
                                               static_cast<size_t>(i2) * nb2 +
                                               static_cast<size_t>(i1) * nb1;
                        for (int64_t i0 = 0; i0 < ne0; ++i0) {
                            const size_t off = row_off + static_cast<size_t>(i0) * nb0;
                            float v = 0.0f;
                            if (tp == GGML_TYPE_F32) {
                                std::memcpy(&v, scratch_raw.data() + off, sizeof(float));
                            } else if (tp == GGML_TYPE_F16) {
                                ggml_fp16_t h;
                                std::memcpy(&h, scratch_raw.data() + off, sizeof(h));
                                v = ggml_fp16_to_fp32(h);
                            } else {
                                ggml_bf16_t b;
                                std::memcpy(&b, scratch_raw.data() + off, sizeof(b));
                                v = ggml_bf16_to_fp32(b);
                            }
                            dense[idx++] = v;
                        }
                    }
                }
            }
        }

        for (int64_t i = 0; i < n_elem; ++i) {
            const float v = dense[static_cast<size_t>(i)];
            if (!std::isfinite(v)) {
                nonfinite = true;
            } else {
                const double dv = static_cast<double>(v);
                if (i == 0 || dv < min_v) min_v = dv;
                if (i == 0 || dv > max_v) max_v = dv;
                sum_sq += dv * dv;
            }
        }
        out_rec.min_val = min_v;
        out_rec.max_val = max_v;
        out_rec.l2_norm = std::sqrt(sum_sq);
        out_rec.has_nonfinite = nonfinite;
        return write_npy_file(out_path, "<f4", out_rec.npy_shape, dense.data(), dense.size() * sizeof(float));
    }

    if (is_i32) {
        out_rec.dtype = "<i4";
        std::vector<int32_t> dense(static_cast<size_t>(n_elem));
        double min_v = 0.0, max_v = 0.0, sum_sq = 0.0;
        size_t idx = 0;
        for (int64_t i3 = 0; i3 < ne3; ++i3) {
            for (int64_t i2 = 0; i2 < ne2; ++i2) {
                for (int64_t i1 = 0; i1 < ne1; ++i1) {
                    const size_t row_off = static_cast<size_t>(i3) * nb3 +
                                           static_cast<size_t>(i2) * nb2 +
                                           static_cast<size_t>(i1) * nb1;
                    for (int64_t i0 = 0; i0 < ne0; ++i0) {
                        const size_t off = row_off + static_cast<size_t>(i0) * nb0;
                        int32_t v = 0;
                        if (tp == GGML_TYPE_I32) {
                            std::memcpy(&v, scratch_raw.data() + off, sizeof(int32_t));
                        } else if (tp == GGML_TYPE_I16) {
                            int16_t s;
                            std::memcpy(&s, scratch_raw.data() + off, sizeof(s));
                            v = s;
                        } else {
                            int8_t s;
                            std::memcpy(&s, scratch_raw.data() + off, sizeof(s));
                            v = s;
                        }
                        const double dv = static_cast<double>(v);
                        if (idx == 0 || dv < min_v) min_v = dv;
                        if (idx == 0 || dv > max_v) max_v = dv;
                        sum_sq += dv * dv;
                        dense[idx++] = v;
                    }
                }
            }
        }
        out_rec.min_val = min_v;
        out_rec.max_val = max_v;
        out_rec.l2_norm = std::sqrt(sum_sq);
        return write_npy_file(out_path, "<i4", out_rec.npy_shape, dense.data(), dense.size() * sizeof(int32_t));
    }

    // GGML_TYPE_I64
    out_rec.dtype = "<i8";
    std::vector<int64_t> dense(static_cast<size_t>(n_elem));
    double min_v = 0.0, max_v = 0.0, sum_sq = 0.0;
    size_t idx = 0;
    for (int64_t i3 = 0; i3 < ne3; ++i3) {
        for (int64_t i2 = 0; i2 < ne2; ++i2) {
            for (int64_t i1 = 0; i1 < ne1; ++i1) {
                const size_t row_off = static_cast<size_t>(i3) * nb3 +
                                       static_cast<size_t>(i2) * nb2 +
                                       static_cast<size_t>(i1) * nb1;
                for (int64_t i0 = 0; i0 < ne0; ++i0) {
                    const size_t off = row_off + static_cast<size_t>(i0) * nb0;
                    int64_t v = 0;
                    std::memcpy(&v, scratch_raw.data() + off, sizeof(int64_t));
                    const double dv = static_cast<double>(v);
                    if (idx == 0 || dv < min_v) min_v = dv;
                    if (idx == 0 || dv > max_v) max_v = dv;
                    sum_sq += dv * dv;
                    dense[idx++] = v;
                }
            }
        }
    }
    out_rec.min_val = min_v;
    out_rec.max_val = max_v;
    out_rec.l2_norm = std::sqrt(sum_sq);
    return write_npy_file(out_path, "<i8", out_rec.npy_shape, dense.data(), dense.size() * sizeof(int64_t));
}

inline bool write_case_manifest(
        const std::filesystem::path & case_dir,
        const std::string & case_name,
        const std::string & description,
        const std::vector<int32_t> & input_tokens,
        int32_t n_kv_before,
        int32_t n_kv_after,
        const std::vector<TensorRecord> & records) {
    std::ofstream f(case_dir / "manifest.json", std::ios::trunc);
    if (!f) {
        return false;
    }
    f << std::setprecision(9);
    f << "{\n";
    f << "  \"case_name\": \"" << json_escape(case_name) << "\",\n";
    f << "  \"description\": \"" << json_escape(description) << "\",\n";
    f << "  \"n_tokens_in\": " << input_tokens.size() << ",\n";
    f << "  \"n_kv_before\": " << n_kv_before << ",\n";
    f << "  \"n_kv_after\": " << n_kv_after << ",\n";
    f << "  \"input_tokens\": [";
    for (size_t i = 0; i < input_tokens.size(); ++i) {
        if (i) f << ", ";
        f << input_tokens[i];
    }
    f << "],\n";
    f << "  \"tensors\": {\n";
    for (size_t i = 0; i < records.size(); ++i) {
        const auto & r = records[i];
        f << "    \"" << json_escape(r.logical_name) << "\": {"
          << "\"file\": \"" << json_escape(r.filename) << "\", "
          << "\"dtype\": \"" << r.dtype << "\", "
          << "\"ggml_type\": \"" << r.ggml_type << "\", "
          << "\"ggml_ne\": [" << r.ggml_ne[0] << ", " << r.ggml_ne[1] << ", " << r.ggml_ne[2] << ", " << r.ggml_ne[3] << "], "
          << "\"npy_shape\": [";
        for (size_t j = 0; j < r.npy_shape.size(); ++j) {
            if (j) f << ", ";
            f << r.npy_shape[j];
        }
        f << "], "
          << "\"n_elem\": " << r.n_elem << ", "
          << "\"min\": " << r.min_val << ", "
          << "\"max\": " << r.max_val << ", "
          << "\"l2_norm\": " << r.l2_norm << ", "
          << "\"has_nonfinite\": " << (r.has_nonfinite ? "true" : "false") << ", "
          << "\"occurrence\": " << r.occurrence
          << "}";
        if (i + 1 < records.size()) f << ",";
        f << "\n";
    }
    f << "  }\n";
    f << "}\n";
    return static_cast<bool>(f);
}

} // namespace xcal_ref
