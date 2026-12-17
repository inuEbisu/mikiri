// Mikiri v1 immutable model weight owner and contract validator.
#pragma once

#include "mikiri/core/sha256.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace mikiri {

enum class DType { F32, BF16 };

struct ActorSpec {
    int32_t layers = 0;
    int32_t width = 0;
    int32_t temporal_heads = 0;
    int32_t temporal_kv_heads = 0;
    int32_t temporal_head_dim = 0;
    int32_t spatial_heads = 0;
    int32_t spatial_head_dim = 0;
    int32_t ffn_width = 0;
    int32_t window = 0;
    int32_t keys = 0;
    int32_t tile_keys = 0;
    int32_t slots = 0;
    int32_t cell_vocab = 0;
    int32_t tile_families = 0;
    int32_t global_actions = 0;
    int32_t actions = 0;
    float rms_eps = 1.0e-6f;
    float rope_base = 10000.0f;

    int32_t temporal_q_dim() const { return temporal_heads * temporal_head_dim; }
    int32_t temporal_kv_dim() const { return temporal_kv_heads * temporal_head_dim; }
    int32_t spatial_dim() const { return spatial_heads * spatial_head_dim; }
    int32_t ring_capacity() const { return window - 1; }
    int32_t kv_streams() const { return keys * temporal_kv_heads; }
};

struct RiichiSpec {
    int32_t players = 0;
    std::vector<int32_t> tile_types;
    std::vector<int32_t> red_tile_rows;
    int32_t physical_tiles = 0;
    bool has_chi = false;
    bool has_kita = false;
    int32_t reward_fields = 0;
};

struct OutcomeSpec {
    bool present = false;
    int32_t width = 0;
    int32_t ffn_width = 0;
    std::string ffn_kind;  // "swiglu" or "relu2"
    bool qk_norm = false;
    int32_t ending_classes = 0;
    int32_t opponents = 0;
    int32_t tile_danger_classes = 0;
    int32_t value_bins = 0;
    float value_min = 0;
    float value_max = 0;
    float temperature_unit = 0;
};

struct MikiriManifest {
    std::string schema;
    std::string release;
    std::string game;
    std::string encoding;
    DType matrix_dtype = DType::BF16;
    ActorSpec actor;
    RiichiSpec riichi;
    OutcomeSpec outcome;
};

struct TensorView {
    DType dtype = DType::F32;
    std::vector<int64_t> shape;
    const uint8_t* data = nullptr;
    size_t nbytes = 0;
#if defined(MIKIRI_USE_ACCELERATE)
    const float* f32_unpacked = nullptr;
#endif

    int64_t numel() const {
        int64_t n = 1;
        for (int64_t d : shape) n *= d;
        return n;
    }
    const float* f32() const { return reinterpret_cast<const float*>(data); }
    const uint16_t* bf16() const { return reinterpret_cast<const uint16_t*>(data); }
};

struct ActorBlockWeights {
    TensorView pre_spatial_qkv;
    TensorView pre_spatial_output;
    TensorView pre_spatial_q_norm;
    TensorView pre_spatial_k_norm;
    TensorView pre_ffn_up;
    TensorView pre_ffn_down;
    TensorView temporal_qkv;
    TensorView temporal_output;
    TensorView temporal_q_norm;
    TensorView temporal_k_norm;
    TensorView mid_ffn_up;
    TensorView mid_ffn_down;
    TensorView post_spatial_qkv;
    TensorView post_spatial_output;
    TensorView post_spatial_q_norm;
    TensorView post_spatial_k_norm;
    TensorView post_ffn_up;
    TensorView post_ffn_down;
};

struct OutcomeBlockWeights {
    TensorView temporal_query;
    TensorView temporal_output;
    TensorView spatial_query;
    TensorView spatial_output;
    TensorView temporal_q_norm;  // populated iff outcome.qk_norm
    TensorView spatial_q_norm;   // populated iff outcome.qk_norm
    // SwiGLU weights (present iff ffn_kind == "swiglu")
    TensorView ffn_gate_value;
    TensorView ffn_gate_value_bias;  // optional (.data == nullptr if absent)
    TensorView ffn_output;
    TensorView ffn_output_bias;      // optional
    // ReLU^2 weights (present iff ffn_kind == "relu2")
    TensorView ffn_up;
    TensorView ffn_down;
};

// Immutable, thread-safe weight owner shared across all concurrent runners/sessions.
class MikiriModel {
public:
    static std::shared_ptr<const MikiriModel> load_file(const std::string& path);
    static std::shared_ptr<const MikiriModel> load_bytes(std::vector<uint8_t>&& buffer);
    static std::shared_ptr<const MikiriModel> load_bytes(const uint8_t* data, size_t size);

    const Sha256::Digest& identity() const { return identity_; }
    const MikiriManifest& manifest() const { return manifest_; }
    const ActorSpec& actor() const { return manifest_.actor; }
    const RiichiSpec& riichi() const { return manifest_.riichi; }
    const OutcomeSpec& outcome() const { return manifest_.outcome; }
    bool has_outcome() const { return manifest_.outcome.present; }
    DType matrix_dtype() const { return manifest_.matrix_dtype; }

    // Pre-resolved typed views for zero-lookup hot path.
    TensorView actor_embed_cell;
    TensorView actor_embed_key;
    std::vector<ActorBlockWeights> actor_blocks;
    TensorView actor_output_norm;
    TensorView actor_readout_tile_w;
    TensorView actor_readout_tile_b;
    TensorView actor_readout_global_w;
    TensorView actor_readout_global_b;

    TensorView outcome_embed_cell;
    TensorView outcome_embed_key;
    std::vector<OutcomeBlockWeights> outcome_blocks;
    TensorView outcome_output_norm;
    TensorView outcome_readout_tile_w;
    TensorView outcome_readout_tile_b;
    TensorView outcome_readout_global_w;
    TensorView outcome_readout_global_b;
    TensorView outcome_tile_danger_w;
    TensorView outcome_tile_danger_b;
    TensorView outcome_value_w;
    TensorView outcome_value_b;
    TensorView outcome_temperature_w;
    TensorView outcome_temperature_b;

    // Precomputed rotary inverse frequencies.
    std::vector<float> actor_entry_inv_freq;
    std::vector<float> temporal_rope_inv_freq;
    std::vector<float> outcome_entry_inv_freq;

private:
    MikiriModel() = default;
    void parse_and_validate();

    std::vector<uint8_t> storage_;
#if defined(MIKIRI_USE_ACCELERATE)
    std::vector<float> accel_f32_storage_;
#endif
    Sha256::Digest identity_;
    MikiriManifest manifest_;
    std::unordered_map<std::string, TensorView> tensors_;
};

}  // namespace mikiri
