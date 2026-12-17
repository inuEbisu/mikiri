#include "mikiri/core/model.hpp"
#include "mikiri/core/json_lite.hpp"

#include <cmath>
#include <cstring>
#include <fstream>
#include <filesystem>
#include <limits>
#include <stdexcept>

namespace mikiri {
namespace {

inline float bf16_to_f32_scalar(uint16_t bits) {
    uint32_t u = static_cast<uint32_t>(bits) << 16;
    float out = 0.0f;
    std::memcpy(&out, &u, sizeof(float));
    return out;
}

inline size_t dtype_bytes(DType dt) {
    return dt == DType::F32 ? 4 : 2;
}

DType parse_tensor_dtype(const std::string& tag) {
    if (tag == "F32") return DType::F32;
    if (tag == "BF16") return DType::BF16;
    throw std::runtime_error("mikiri: unsupported tensor dtype '" + tag + "'");
}

DType parse_manifest_matrix_dtype(const std::string& tag) {
    if (tag == "fp32") return DType::F32;
    if (tag == "bf16") return DType::BF16;
    throw std::runtime_error("mikiri: unsupported matrix_dtype '" + tag + "'");
}

void validate_finite(const std::string& name, const TensorView& tv) {
    const int64_t n = tv.numel();
    if (tv.dtype == DType::F32) {
        const float* ptr = tv.f32();
        for (int64_t i = 0; i < n; ++i) {
            if (!std::isfinite(ptr[i])) {
                throw std::runtime_error("mikiri: non-finite F32 weight in " + name);
            }
        }
    } else {
        const uint16_t* ptr = tv.bf16();
        for (int64_t i = 0; i < n; ++i) {
            if ((ptr[i] & 0x7F80u) == 0x7F80u) {
                throw std::runtime_error("mikiri: non-finite BF16 weight in " + name);
            }
        }
    }
}

TensorView require_tensor(
    const std::unordered_map<std::string, TensorView>& map,
    const std::string& name,
    DType expected_dtype,
    std::initializer_list<int64_t> expected_shape
) {
    auto it = map.find(name);
    if (it == map.end()) {
        throw std::runtime_error("mikiri: missing required tensor '" + name + "'");
    }
    const TensorView& tv = it->second;
    if (tv.dtype != expected_dtype) {
        throw std::runtime_error("mikiri: wrong dtype for tensor '" + name + "'");
    }
    std::vector<int64_t> exp(expected_shape);
    if (tv.shape != exp) {
        throw std::runtime_error("mikiri: wrong shape for tensor '" + name + "'");
    }
    validate_finite(name, tv);
    return tv;
}

TensorView optional_tensor(
    const std::unordered_map<std::string, TensorView>& map,
    const std::string& name,
    DType expected_dtype,
    std::initializer_list<int64_t> expected_shape
) {
    auto it = map.find(name);
    if (it == map.end()) return TensorView{};
    return require_tensor(map, name, expected_dtype, expected_shape);
}

std::vector<float> build_inv_freq(int32_t dim, float base) {
    const int32_t half = dim / 2;
    std::vector<float> out(static_cast<size_t>(half));
    for (int32_t i = 0; i < half; ++i) {
        out[static_cast<size_t>(i)] = static_cast<float>(
            1.0 / std::pow(static_cast<double>(base), static_cast<double>(i) / static_cast<double>(half))
        );
    }
    return out;
}

}  // namespace

std::shared_ptr<const MikiriModel> MikiriModel::load_file(const std::string& path) {
    std::ifstream file(std::filesystem::u8path(path), std::ios::binary | std::ios::ate);
    if (!file) throw std::runtime_error("mikiri: failed to open model file '" + path + "'");
    const std::streamsize size = file.tellg();
    if (size < 8) throw std::runtime_error("mikiri: truncated model file '" + path + "'");
    std::vector<uint8_t> buf(static_cast<size_t>(size));
    file.seekg(0, std::ios::beg);
    if (!file.read(reinterpret_cast<char*>(buf.data()), size)) {
        throw std::runtime_error("mikiri: failed reading model file '" + path + "'");
    }
    return load_bytes(std::move(buf));
}

std::shared_ptr<const MikiriModel> MikiriModel::load_bytes(const uint8_t* data, size_t size) {
    if (!data || size < 8) throw std::runtime_error("mikiri: truncated model buffer");
    std::vector<uint8_t> copy(data, data + size);
    return load_bytes(std::move(copy));
}

std::shared_ptr<const MikiriModel> MikiriModel::load_bytes(std::vector<uint8_t>&& buffer) {
    if (buffer.size() < 8) throw std::runtime_error("mikiri: truncated model buffer");
    std::shared_ptr<MikiriModel> model(new MikiriModel());
    model->storage_ = std::move(buffer);
    model->parse_and_validate();
    Sha256 hash;
    hash.update(model->storage_.data(), model->storage_.size());
    model->identity_ = hash.digest();
    return model;
}

void MikiriModel::parse_and_validate() {
    uint64_t header_len = 0;
    std::memcpy(&header_len, storage_.data(), sizeof(uint64_t));
    if (header_len == 0 || header_len > storage_.size() - 8) {
        throw std::runtime_error("mikiri: invalid safetensors header length");
    }
    const size_t data_start = 8 + static_cast<size_t>(header_len);
    const size_t payload_size = storage_.size() - data_start;

    std::string_view header_sv(reinterpret_cast<const char*>(storage_.data() + 8), static_cast<size_t>(header_len));
    JsonValue header = parse_json(header_sv);
    if (!header.is_object()) throw std::runtime_error("mikiri: safetensors header must be a JSON object");

    if (!header.has("__metadata__")) throw std::runtime_error("mikiri: missing __metadata__");
    const JsonValue& meta = header.at("__metadata__");
    if (!meta.has("mikiri")) throw std::runtime_error("mikiri: missing __metadata__.mikiri");
    JsonValue m = parse_json(meta.at("mikiri").as_string("mikiri metadata"));

    manifest_.schema = m.at("schema").as_string("schema");
    if (manifest_.schema != "mikiri_v1") {
        throw std::runtime_error("mikiri: unsupported schema '" + manifest_.schema + "'");
    }
    manifest_.release = m.at("release").as_string("release");
    manifest_.game = m.at("game").as_string("game");
    manifest_.encoding = m.at("encoding").as_string("encoding");
    manifest_.matrix_dtype = parse_manifest_matrix_dtype(m.at("matrix_dtype").as_string("matrix_dtype"));

    const JsonValue& a = m.at("actor");
    ActorSpec& as = manifest_.actor;
    as.layers = a.at("layers").as_i32("actor.layers");
    as.width = a.at("width").as_i32("actor.width");
    as.temporal_heads = a.at("temporal_heads").as_i32("actor.temporal_heads");
    as.temporal_kv_heads = a.at("temporal_kv_heads").as_i32("actor.temporal_kv_heads");
    as.temporal_head_dim = a.at("temporal_head_dim").as_i32("actor.temporal_head_dim");
    as.spatial_heads = a.at("spatial_heads").as_i32("actor.spatial_heads");
    as.spatial_head_dim = a.at("spatial_head_dim").as_i32("actor.spatial_head_dim");
    as.ffn_width = a.at("ffn_width").as_i32("actor.ffn_width");
    as.window = a.at("window").as_i32("actor.window");
    as.keys = a.at("keys").as_i32("actor.keys");
    as.tile_keys = a.at("tile_keys").as_i32("actor.tile_keys");
    as.slots = a.at("slots").as_i32("actor.slots");
    as.cell_vocab = a.at("cell_vocab").as_i32("actor.cell_vocab");
    as.tile_families = a.at("tile_families").as_i32("actor.tile_families");
    as.global_actions = a.at("global_actions").as_i32("actor.global_actions");
    as.actions = a.at("actions").as_i32("actor.actions");
    as.rms_eps = static_cast<float>(a.at("rms_eps").as_double("actor.rms_eps"));
    as.rope_base = static_cast<float>(a.at("rope_base").as_double("actor.rope_base"));

    if (as.layers <= 0 || as.width <= 0 || (as.width % 2) != 0 || as.temporal_heads <= 0 ||
        as.temporal_kv_heads <= 0 || (as.temporal_heads % as.temporal_kv_heads) != 0 ||
        as.temporal_head_dim <= 0 || (as.temporal_head_dim % 2) != 0 || as.spatial_heads <= 0 ||
        as.spatial_head_dim <= 0 || as.ffn_width <= 0 || as.window <= 0 || as.keys <= 0 ||
        as.tile_keys <= 0 || as.tile_keys >= as.keys || as.slots <= 0 || as.cell_vocab <= 0 ||
        as.tile_families <= 0 || as.global_actions <= 0 ||
        !std::isfinite(as.rms_eps) || !(as.rms_eps > 0.0f) ||
        !std::isfinite(as.rope_base) || !(as.rope_base > 0.0f) ||
        static_cast<int64_t>(as.tile_keys) * static_cast<int64_t>(as.tile_families) +
                static_cast<int64_t>(as.global_actions) !=
            static_cast<int64_t>(as.actions)) {
        throw std::runtime_error("mikiri: invalid actor geometry in manifest");
    }

    const JsonValue& r = m.at("riichi");
    RiichiSpec& rs = manifest_.riichi;
    rs.players = r.at("players").as_i32("riichi.players");
    for (const auto& item : r.at("tile_types").as_array("riichi.tile_types")) {
        rs.tile_types.push_back(item.as_i32("riichi.tile_types[]"));
    }
    for (const auto& item : r.at("red_tile_rows").as_array("riichi.red_tile_rows")) {
        rs.red_tile_rows.push_back(item.as_i32("riichi.red_tile_rows[]"));
    }
    rs.physical_tiles = r.at("physical_tiles").as_i32("riichi.physical_tiles");
    rs.has_chi = r.at("has_chi").as_bool("riichi.has_chi");
    rs.has_kita = r.at("has_kita").as_bool("riichi.has_kita");
    rs.reward_fields = r.at("reward_fields").as_i32("riichi.reward_fields");
    if (rs.players < 2 || rs.reward_fields < 0 ||
        static_cast<int32_t>(rs.tile_types.size()) != as.tile_keys ||
        static_cast<int32_t>(rs.tile_types.size() + rs.red_tile_rows.size()) != rs.physical_tiles) {
        throw std::runtime_error("mikiri: inconsistent riichi tile layout in manifest");
    }
    for (int32_t row : rs.red_tile_rows) {
        if (row < 0 || row >= as.tile_keys) {
            throw std::runtime_error("mikiri: red_tile_rows index out of range [0, actor.tile_keys)");
        }
    }

    // Validate the exact supported Riichi 4P / 3P profile contract so the fixed encoder/projection
    // layout can never overrun manifest-sized observation or action buffers.
    const bool is_4p_profile = (manifest_.game == "riichi_4p" && manifest_.encoding == "riichi-4p-2612");
    const bool is_3p_profile = (manifest_.game == "riichi_3p" && manifest_.encoding == "riichi-3p-2612");
    if (!is_4p_profile && !is_3p_profile) {
        throw std::runtime_error(
            "mikiri: unsupported game/encoding profile '" + manifest_.game + "' / '" + manifest_.encoding + "'"
        );
    }
    const int32_t exp_players = is_3p_profile ? 3 : 4;
    const int32_t exp_keys = is_3p_profile ? 31 : 39;
    const int32_t exp_tile_keys = is_3p_profile ? 27 : 34;
    const int32_t exp_slots = is_3p_profile ? 60 : 72;
    const int32_t exp_cell_vocab = is_3p_profile ? 1265 : 1451;
    const int32_t exp_tile_families = is_3p_profile ? 15 : 20;
    const int32_t exp_global_actions = 4;
    const int32_t exp_actions = exp_tile_keys * exp_tile_families + exp_global_actions;
    const int32_t exp_physical_tiles = is_3p_profile ? 29 : 37;
    const std::vector<int32_t> exp_red_rows = is_3p_profile ? std::vector<int32_t>{6, 15}
                                                            : std::vector<int32_t>{4, 13, 22};
    if (rs.players != exp_players || as.keys != exp_keys || as.tile_keys != exp_tile_keys ||
        as.slots != exp_slots || as.cell_vocab != exp_cell_vocab || as.tile_families != exp_tile_families ||
        as.global_actions != exp_global_actions || as.actions != exp_actions ||
        rs.physical_tiles != exp_physical_tiles || rs.red_tile_rows != exp_red_rows ||
        rs.has_chi != !is_3p_profile || rs.has_kita != is_3p_profile ||
        rs.reward_fields != exp_players) {
        throw std::runtime_error(
            "mikiri: manifest geometry does not match fixed " + manifest_.encoding + " profile"
        );
    }

    if (m.has("outcome") && !m.at("outcome").is_null()) {
        const JsonValue& o = m.at("outcome");
        OutcomeSpec& os = manifest_.outcome;
        os.present = true;
        os.width = o.at("width").as_i32("outcome.width");
        os.ffn_width = o.at("ffn_width").as_i32("outcome.ffn_width");
        os.ffn_kind = o.at("ffn_kind").as_string("outcome.ffn_kind");
        os.qk_norm = o.at("qk_norm").as_bool("outcome.qk_norm");
        os.ending_classes = o.at("ending_classes").as_i32("outcome.ending_classes");
        os.opponents = o.at("opponents").as_i32("outcome.opponents");
        os.tile_danger_classes = o.at("tile_danger_classes").as_i32("outcome.tile_danger_classes");
        os.value_bins = o.at("value_bins").as_i32("outcome.value_bins");
        const auto& support = o.at("value_support").as_array("outcome.value_support");
        if (support.size() != 2) throw std::runtime_error("mikiri: expected two value support endpoints");
        os.value_min = static_cast<float>(support[0].as_double("outcome.value_support"));
        os.value_max = static_cast<float>(support[1].as_double("outcome.value_support"));
        os.temperature_unit = static_cast<float>(o.at("temperature_unit").as_double("outcome.temperature_unit"));
        if (os.value_bins < 2 || !(os.value_min < os.value_max) || !(os.temperature_unit > 0) ||
            o.at("temperature_outputs").as_i32("outcome.temperature_outputs") != 1 ||
            os.width <= 0 || (os.width % 2) != 0 || os.ffn_width <= 0 ||
            (os.ffn_kind != "swiglu" && os.ffn_kind != "relu2") ||
            os.ending_classes <= 0 || os.opponents != rs.players - 1 || os.tile_danger_classes <= 0) {
            throw std::runtime_error("mikiri: invalid outcome decoder manifest");
        }
    }

    // Parse all tensor directory entries.
    for (const auto& kv : header.as_object()) {
        if (kv.first == "__metadata__") continue;
        const JsonValue& entry = kv.second;
        TensorView tv;
        tv.dtype = parse_tensor_dtype(entry.at("dtype").as_string("tensor.dtype"));
        int64_t numel = 1;
        for (const auto& dim_val : entry.at("shape").as_array("tensor.shape")) {
            int64_t d = dim_val.as_i64("tensor.shape[]");
            if (d < 0) throw std::runtime_error("mikiri: negative tensor dimension");
            if (d > 0 && numel > std::numeric_limits<int64_t>::max() / d) {
                throw std::runtime_error("mikiri: tensor numel overflow for " + kv.first);
            }
            tv.shape.push_back(d);
            numel *= d;
        }
        const auto& offs = entry.at("data_offsets").as_array("tensor.data_offsets");
        if (offs.size() != 2) throw std::runtime_error("mikiri: data_offsets must have 2 elements");
        int64_t begin = offs[0].as_i64("data_offsets[0]");
        int64_t end = offs[1].as_i64("data_offsets[1]");
        if (begin < 0 || end < begin || static_cast<size_t>(end) > payload_size) {
            throw std::runtime_error("mikiri: data_offsets out of bounds for " + kv.first);
        }
        const size_t elem_size = dtype_bytes(tv.dtype);
        if (static_cast<uint64_t>(numel) > std::numeric_limits<size_t>::max() / elem_size) {
            throw std::runtime_error("mikiri: tensor byte size overflow for " + kv.first);
        }
        size_t expected_bytes = static_cast<size_t>(numel) * elem_size;
        if (static_cast<size_t>(end - begin) != expected_bytes) {
            throw std::runtime_error("mikiri: byte length mismatch for " + kv.first);
        }
        tv.data = storage_.data() + data_start + static_cast<size_t>(begin);
        tv.nbytes = expected_bytes;
        tensors_.emplace(kv.first, std::move(tv));
    }

    // Bind and validate all required actor tensors.
    const DType md = manifest_.matrix_dtype;
    actor_embed_cell = require_tensor(tensors_, "actor.embed.cell", DType::F32, {as.cell_vocab, as.width});
    actor_embed_key = require_tensor(tensors_, "actor.embed.key", DType::F32, {as.keys, as.width});
    actor_blocks.resize(static_cast<size_t>(as.layers));
    const int64_t t_q = as.temporal_q_dim();
    const int64_t t_kv = as.temporal_kv_dim();
    const int64_t s_d = as.spatial_dim();
    for (int32_t i = 0; i < as.layers; ++i) {
        const std::string p = "actor.blocks." + std::to_string(i) + ".";
        ActorBlockWeights& b = actor_blocks[static_cast<size_t>(i)];
        b.pre_spatial_qkv = require_tensor(tensors_, p + "pre_spatial.qkv.weight", md, {3 * s_d, as.width});
        b.pre_spatial_output = require_tensor(tensors_, p + "pre_spatial.output.weight", md, {as.width, s_d});
        b.pre_spatial_q_norm = require_tensor(tensors_, p + "pre_spatial.q_norm", DType::F32, {as.spatial_head_dim});
        b.pre_spatial_k_norm = require_tensor(tensors_, p + "pre_spatial.k_norm", DType::F32, {as.spatial_head_dim});
        b.pre_ffn_up = require_tensor(tensors_, p + "pre_ffn.up.weight", md, {as.ffn_width, as.width});
        b.pre_ffn_down = require_tensor(tensors_, p + "pre_ffn.down.weight", md, {as.width, as.ffn_width});
        b.temporal_qkv = require_tensor(tensors_, p + "temporal.qkv.weight", md, {t_q + 2 * t_kv, as.width});
        b.temporal_output = require_tensor(tensors_, p + "temporal.output.weight", md, {as.width, t_q});
        b.temporal_q_norm = require_tensor(tensors_, p + "temporal.q_norm", DType::F32, {as.temporal_head_dim});
        b.temporal_k_norm = require_tensor(tensors_, p + "temporal.k_norm", DType::F32, {as.temporal_head_dim});
        b.mid_ffn_up = require_tensor(tensors_, p + "mid_ffn.up.weight", md, {as.ffn_width, as.width});
        b.mid_ffn_down = require_tensor(tensors_, p + "mid_ffn.down.weight", md, {as.width, as.ffn_width});
        b.post_spatial_qkv = require_tensor(tensors_, p + "post_spatial.qkv.weight", md, {3 * s_d, as.width});
        b.post_spatial_output = require_tensor(tensors_, p + "post_spatial.output.weight", md, {as.width, s_d});
        b.post_spatial_q_norm = require_tensor(tensors_, p + "post_spatial.q_norm", DType::F32, {as.spatial_head_dim});
        b.post_spatial_k_norm = require_tensor(tensors_, p + "post_spatial.k_norm", DType::F32, {as.spatial_head_dim});
        b.post_ffn_up = require_tensor(tensors_, p + "post_ffn.up.weight", md, {as.ffn_width, as.width});
        b.post_ffn_down = require_tensor(tensors_, p + "post_ffn.down.weight", md, {as.width, as.ffn_width});
    }
    actor_output_norm = require_tensor(tensors_, "actor.output_norm", DType::F32, {as.width});
    actor_readout_tile_w = require_tensor(tensors_, "actor.readout.tile.weight", md, {as.tile_families, as.width});
    actor_readout_tile_b = require_tensor(tensors_, "actor.readout.tile.bias", DType::F32, {as.tile_families});
    actor_readout_global_w = require_tensor(tensors_, "actor.readout.global.weight", md, {as.global_actions, as.width});
    actor_readout_global_b = require_tensor(tensors_, "actor.readout.global.bias", DType::F32, {as.global_actions});

    actor_entry_inv_freq = build_inv_freq(as.width, as.rope_base);
    temporal_rope_inv_freq = build_inv_freq(as.temporal_head_dim, as.rope_base);

    // Bind and validate optional outcome decoder tensors.
    if (manifest_.outcome.present) {
        const OutcomeSpec& os = manifest_.outcome;
        outcome_embed_cell = require_tensor(tensors_, "outcome.embed.cell", DType::F32, {as.cell_vocab, os.width});
        outcome_embed_key = require_tensor(tensors_, "outcome.embed.key", DType::F32, {as.keys, os.width});
        outcome_blocks.resize(static_cast<size_t>(as.layers));
        for (int32_t i = 0; i < as.layers; ++i) {
            const std::string p = "outcome.blocks." + std::to_string(i) + ".";
            OutcomeBlockWeights& b = outcome_blocks[static_cast<size_t>(i)];
            b.temporal_query = require_tensor(tensors_, p + "temporal.query.weight", md, {t_q, os.width});
            b.temporal_output = require_tensor(tensors_, p + "temporal.output.weight", md, {os.width, t_q});
            b.spatial_query = require_tensor(tensors_, p + "spatial.query.weight", md, {s_d, os.width});
            b.spatial_output = require_tensor(tensors_, p + "spatial.output.weight", md, {os.width, s_d});
            if (os.qk_norm) {
                b.temporal_q_norm = require_tensor(tensors_, p + "temporal.q_norm", DType::F32, {as.temporal_head_dim});
                b.spatial_q_norm = require_tensor(tensors_, p + "spatial.q_norm", DType::F32, {as.spatial_head_dim});
            }
            if (os.ffn_kind == "swiglu") {
                b.ffn_gate_value = require_tensor(tensors_, p + "ffn.gate_value.weight", md, {2 * os.ffn_width, os.width});
                b.ffn_gate_value_bias = optional_tensor(tensors_, p + "ffn.gate_value.bias", DType::F32, {2 * os.ffn_width});
                b.ffn_output = require_tensor(tensors_, p + "ffn.output.weight", md, {os.width, os.ffn_width});
                b.ffn_output_bias = optional_tensor(tensors_, p + "ffn.output.bias", DType::F32, {os.width});
            } else {
                b.ffn_up = require_tensor(tensors_, p + "ffn.up.weight", md, {os.ffn_width, os.width});
                b.ffn_down = require_tensor(tensors_, p + "ffn.down.weight", md, {os.width, os.ffn_width});
            }
        }
        outcome_output_norm = require_tensor(tensors_, "outcome.output_norm", DType::F32, {os.width});
        outcome_readout_tile_w = require_tensor(
            tensors_, "outcome.readout.tile.weight", md, {as.tile_families * os.ending_classes, os.width});
        outcome_readout_tile_b = require_tensor(
            tensors_, "outcome.readout.tile.bias", DType::F32, {as.tile_families * os.ending_classes});
        outcome_readout_global_w = require_tensor(
            tensors_, "outcome.readout.global.weight", md, {as.global_actions * os.ending_classes, os.width});
        outcome_readout_global_b = require_tensor(
            tensors_, "outcome.readout.global.bias", DType::F32, {as.global_actions * os.ending_classes});
        const int64_t ot = static_cast<int64_t>(os.opponents) * os.tile_danger_classes;
        outcome_tile_danger_w = require_tensor(tensors_, "outcome.tile_danger.weight", md, {2 * ot, os.width});
        outcome_tile_danger_b = require_tensor(tensors_, "outcome.tile_danger.bias", DType::F32, {2 * ot});
        outcome_value_w = require_tensor(tensors_, "outcome.value.weight", md, {os.value_bins, os.width});
        outcome_value_b = require_tensor(tensors_, "outcome.value.bias", DType::F32, {os.value_bins});
        outcome_temperature_w = require_tensor(tensors_, "outcome.temperature.weight", md, {1, os.width});
        outcome_temperature_b = require_tensor(tensors_, "outcome.temperature.bias", DType::F32, {1});
        outcome_entry_inv_freq = build_inv_freq(os.width, as.rope_base);
    }

#if defined(MIKIRI_USE_ACCELERATE)
    // Pre-unpack BF16 2D matrix weights into model-owned FP32 storage once at load time
    // so Apple Accelerate cblas_sgemm runs lock-free with zero global state or leaks.
    if (md == DType::BF16) {
        std::vector<TensorView*> bf16_weights;
        bf16_weights.reserve(actor_blocks.size() * 12 + outcome_blocks.size() * 6 + 7);
        auto collect = [&](TensorView& tv) {
            if (tv.dtype == DType::BF16 && tv.data != nullptr && tv.shape.size() == 2) {
                bf16_weights.push_back(&tv);
            }
        };
        for (ActorBlockWeights& b : actor_blocks) {
            collect(b.pre_spatial_qkv);
            collect(b.pre_spatial_output);
            collect(b.pre_ffn_up);
            collect(b.pre_ffn_down);
            collect(b.temporal_qkv);
            collect(b.temporal_output);
            collect(b.mid_ffn_up);
            collect(b.mid_ffn_down);
            collect(b.post_spatial_qkv);
            collect(b.post_spatial_output);
            collect(b.post_ffn_up);
            collect(b.post_ffn_down);
        }
        collect(actor_readout_tile_w);
        collect(actor_readout_global_w);
        if (manifest_.outcome.present) {
            for (OutcomeBlockWeights& b : outcome_blocks) {
                collect(b.temporal_query);
                collect(b.temporal_output);
                collect(b.spatial_query);
                collect(b.spatial_output);
                if (manifest_.outcome.ffn_kind == "swiglu") {
                    collect(b.ffn_gate_value);
                    collect(b.ffn_output);
                } else {
                    collect(b.ffn_up);
                    collect(b.ffn_down);
                }
            }
            collect(outcome_readout_tile_w);
            collect(outcome_readout_global_w);
            collect(outcome_tile_danger_w);
            collect(outcome_value_w);
            collect(outcome_temperature_w);
        }

        constexpr size_t kAlignFloats = 16;  // 64-byte alignment per weight matrix
        size_t total_floats = 0;
        for (const TensorView* tv : bf16_weights) {
            const size_t n = static_cast<size_t>(tv->numel());
            if (n > std::numeric_limits<size_t>::max() - (kAlignFloats - 1)) {
                throw std::runtime_error("mikiri: unpacked BF16 storage size overflow");
            }
            const size_t aligned = (n + (kAlignFloats - 1)) & ~(kAlignFloats - 1);
            if (aligned > std::numeric_limits<size_t>::max() - total_floats) {
                throw std::runtime_error("mikiri: unpacked BF16 storage size overflow");
            }
            total_floats += aligned;
        }
        accel_f32_storage_.resize(total_floats);
        float* dst = accel_f32_storage_.data();
        for (TensorView* tv : bf16_weights) {
            const size_t n = static_cast<size_t>(tv->numel());
            const size_t aligned = (n + (kAlignFloats - 1)) & ~(kAlignFloats - 1);
            const uint8_t* src = tv->data;
            for (size_t i = 0; i < n; ++i) {
                uint16_t bits = 0;
                std::memcpy(&bits, src + i * sizeof(uint16_t), sizeof(bits));
                dst[i] = bf16_to_f32_scalar(bits);
            }
            tv->f32_unpacked = dst;
            dst += aligned;
        }
    }
#endif
}

}  // namespace mikiri
