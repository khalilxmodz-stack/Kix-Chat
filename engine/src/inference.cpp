#include "kix/inference.h"

#include "kix/tokenizer.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <stdexcept>
#include <utility>

namespace kix {
namespace {

constexpr std::uint32_t kFormatVersion = 1;
constexpr std::uint32_t kEndianMarker = 0x01020304;
constexpr std::uint64_t kMaxFileBytes = 1024ULL * 1024ULL * 1024ULL;
constexpr std::uint32_t kMaxVocabulary = 256;
constexpr std::uint32_t kMaxBlockSize = 2048;
constexpr std::uint32_t kMaxLayers = 32;
constexpr std::uint32_t kMaxHeads = 32;
constexpr std::uint32_t kMaxEmbedding = 2048;
constexpr std::uint32_t kMaxTensorCount = 512;
constexpr float kInvSqrt2 = 0.7071067811865475f;

bool read_u16(std::istream& in, std::uint16_t& value) {
    unsigned char b[2]{};
    if (!in.read(reinterpret_cast<char*>(b), 2)) return false;
    value = static_cast<std::uint16_t>(b[0]) |
            (static_cast<std::uint16_t>(b[1]) << 8U);
    return true;
}

bool read_u32(std::istream& in, std::uint32_t& value) {
    unsigned char b[4]{};
    if (!in.read(reinterpret_cast<char*>(b), 4)) return false;
    value = static_cast<std::uint32_t>(b[0]) |
            (static_cast<std::uint32_t>(b[1]) << 8U) |
            (static_cast<std::uint32_t>(b[2]) << 16U) |
            (static_cast<std::uint32_t>(b[3]) << 24U);
    return true;
}

bool read_u64(std::istream& in, std::uint64_t& value) {
    unsigned char b[8]{};
    if (!in.read(reinterpret_cast<char*>(b), 8)) return false;
    value = 0;
    for (unsigned int i = 0; i < 8; ++i) {
        value |= static_cast<std::uint64_t>(b[i]) << (8U * i);
    }
    return true;
}

std::uint64_t fnv1a64(const unsigned char* data, std::size_t size) {
    std::uint64_t hash = 14695981039346656037ULL;
    for (std::size_t i = 0; i < size; ++i) {
        hash ^= data[i];
        hash *= 1099511628211ULL;
    }
    return hash;
}

std::uint64_t element_count(const std::vector<std::uint32_t>& shape) {
    if (shape.empty() || shape.size() > 2) {
        throw std::runtime_error("tensor rank must be 1 or 2");
    }
    std::uint64_t count = 1;
    for (const auto dim : shape) {
        if (dim == 0 || count > kMaxFileBytes / dim) {
            throw std::runtime_error("invalid tensor dimensions");
        }
        count *= dim;
    }
    return count;
}

std::map<std::string, std::vector<std::uint32_t>> expected_tensors(
    const ModelConfig& c) {
    std::map<std::string, std::vector<std::uint32_t>> expected;
    const auto e = c.n_embd;
    const auto ff = 4U * e;
    expected["token_embedding.weight"] = {c.vocab_size, e};
    expected["position_embedding.weight"] = {c.block_size, e};
    expected["final_norm.weight"] = {e};
    expected["final_norm.bias"] = {e};

    for (std::uint32_t layer = 0; layer < c.n_layer; ++layer) {
        const auto prefix = "blocks." + std::to_string(layer) + ".";
        expected[prefix + "ln_attention.weight"] = {e};
        expected[prefix + "ln_attention.bias"] = {e};
        expected[prefix + "attention.qkv.weight"] = {3U * e, e};
        expected[prefix + "attention.qkv.bias"] = {3U * e};
        expected[prefix + "attention.projection.weight"] = {e, e};
        expected[prefix + "attention.projection.bias"] = {e};
        expected[prefix + "ln_feed_forward.weight"] = {e};
        expected[prefix + "ln_feed_forward.bias"] = {e};
        expected[prefix + "feed_forward.network.0.weight"] = {ff, e};
        expected[prefix + "feed_forward.network.0.bias"] = {ff};
        expected[prefix + "feed_forward.network.2.weight"] = {e, ff};
        expected[prefix + "feed_forward.network.2.bias"] = {e};
    }
    return expected;
}

void layer_norm(
    std::vector<float>& x,
    std::size_t sequence,
    std::size_t width,
    const std::vector<float>& weight,
    const std::vector<float>& bias) {
    constexpr float epsilon = 1.0e-5f;
    for (std::size_t row = 0; row < sequence; ++row) {
        float mean = 0.0f;
        for (std::size_t col = 0; col < width; ++col) mean += x[row * width + col];
        mean /= static_cast<float>(width);

        float variance = 0.0f;
        for (std::size_t col = 0; col < width; ++col) {
            const float delta = x[row * width + col] - mean;
            variance += delta * delta;
        }
        variance /= static_cast<float>(width);
        const float inv_std = 1.0f / std::sqrt(variance + epsilon);
        for (std::size_t col = 0; col < width; ++col) {
            x[row * width + col] =
                (x[row * width + col] - mean) * inv_std * weight[col] + bias[col];
        }
    }
}

template <typename WeightStorage>
std::vector<float> linear(
    const std::vector<float>& input,
    std::size_t rows,
    std::size_t in_features,
    std::size_t out_features,
    const WeightStorage& weights,
    const std::vector<float>& bias) {
    std::vector<float> output(rows * out_features, 0.0f);
    for (std::size_t row = 0; row < rows; ++row) {
        const float* x = input.data() + row * in_features;
        float* y = output.data() + row * out_features;
        for (std::size_t out = 0; out < out_features; ++out) {
            float sum = bias.empty() ? 0.0f : bias[out];
            for (std::size_t in = 0; in < in_features; ++in) {
                sum += weights.value_at(out * in_features + in) * x[in];
            }
            y[out] = sum;
        }
    }
    return output;
}

}  // namespace

bool InferenceEngine::load_model(const std::string& path, std::string* error) {
    loaded_ = false;
    tensors_.clear();
    config_ = {};

    auto fail = [&](const std::string& message) {
        if (error) *error = message;
        tensors_.clear();
        loaded_ = false;
        return false;
    };

    try {
        const std::filesystem::path model_path(path);
        if (!std::filesystem::is_regular_file(model_path)) {
            return fail("Model file does not exist");
        }
        const auto file_size = std::filesystem::file_size(model_path);
        if (file_size < 36 || file_size > kMaxFileBytes) {
            return fail("Model file size is outside supported limits");
        }

        std::ifstream in(model_path, std::ios::binary);
        if (!in) return fail("Cannot open model file");

        char magic[4]{};
        if (!in.read(magic, 4) || magic[0] != 'K' || magic[1] != 'I' ||
            magic[2] != 'X' || (magic[3] != 'M' && magic[3] != 'Q')) {
            return fail("Invalid KIX model signature");
        }
        const bool quantized_format = magic[3] == 'Q';

        std::uint32_t version = 0, endian = 0, tensor_count = 0;
        if (!read_u32(in, version) || !read_u32(in, endian) ||
            !read_u32(in, config_.vocab_size) || !read_u32(in, config_.block_size) ||
            !read_u32(in, config_.n_layer) || !read_u32(in, config_.n_head) ||
            !read_u32(in, config_.n_embd) || !read_u32(in, tensor_count)) {
            return fail("Truncated KIX model header");
        }
        if (version != kFormatVersion || endian != kEndianMarker) {
            return fail("Unsupported KIX model version or byte order");
        }
        if (config_.vocab_size != kMaxVocabulary ||
            config_.block_size == 0 || config_.block_size > kMaxBlockSize ||
            config_.n_layer == 0 || config_.n_layer > kMaxLayers ||
            config_.n_head == 0 || config_.n_head > kMaxHeads ||
            config_.n_embd == 0 || config_.n_embd > kMaxEmbedding ||
            config_.n_embd % config_.n_head != 0 ||
            tensor_count > kMaxTensorCount) {
            return fail("KIX model dimensions are invalid or too large");
        }

        const auto expected = expected_tensors(config_);
        if (tensor_count != expected.size()) {
            return fail("KIX model tensor count does not match architecture");
        }

        std::map<std::string, Tensor> loaded;
        for (std::uint32_t index = 0; index < tensor_count; ++index) {
            std::uint16_t name_length = 0;
            if (!read_u16(in, name_length) || name_length == 0 || name_length > 160) {
                return fail("Invalid tensor name length");
            }
            std::string name(name_length, '\0');
            if (!in.read(name.data(), name_length)) return fail("Truncated tensor name");

            std::uint32_t rank = 0;
            if (!read_u32(in, rank) || rank == 0 || rank > 2) {
                return fail("Invalid tensor rank");
            }
            Tensor tensor_value;
            tensor_value.shape.resize(rank);
            for (auto& dim : tensor_value.shape) {
                if (!read_u32(in, dim)) return fail("Truncated tensor shape");
            }
            std::uint32_t dtype = 0;
            std::uint64_t byte_count = 0, checksum = 0;
            if (!read_u32(in, dtype) || !read_u64(in, byte_count) ||
                !read_u64(in, checksum)) {
                return fail("Truncated tensor descriptor");
            }
            const auto count = element_count(tensor_value.shape);
            tensor_value.dtype = dtype;
            if (dtype == 2 || dtype == 3) {
                if (!quantized_format || tensor_value.shape.size() != 2) {
                    return fail("Quantized tensor type is not valid for this model");
                }
                std::uint32_t scale_bits = 0;
                if (!read_u32(in, scale_bits)) return fail("Truncated quantization scale");
                std::memcpy(&tensor_value.scale, &scale_bits, sizeof(float));
                if (!std::isfinite(tensor_value.scale) || tensor_value.scale <= 0.0f) {
                    return fail("Invalid quantization scale");
                }
            } else if (dtype != 1) {
                return fail("Tensor data type is unsupported");
            }
            const std::uint64_t expected_bytes = dtype == 1 ? count * sizeof(float) :
                (dtype == 2 ? count : ((count + 1U) / 2U));
            const auto position = in.tellg();
            if (position < 0) return fail("Invalid tensor stream position");
            const auto offset = static_cast<std::uint64_t>(position);
            if ((dtype != 1 && !quantized_format) || byte_count != expected_bytes ||
                byte_count > kMaxFileBytes || offset > file_size ||
                byte_count > file_size - offset) {
                return fail("Tensor data size or type is invalid");
            }
            const auto expected_it = expected.find(name);
            if (expected_it == expected.end() || expected_it->second != tensor_value.shape ||
                loaded.find(name) != loaded.end()) {
                return fail("Unknown, duplicate, or incorrectly shaped tensor: " + name);
            }

            std::vector<unsigned char> raw(static_cast<std::size_t>(byte_count));
            if (!in.read(reinterpret_cast<char*>(raw.data()),
                         static_cast<std::streamsize>(raw.size()))) {
                return fail("Truncated tensor payload: " + name);
            }
            if (fnv1a64(raw.data(), raw.size()) != checksum) {
                return fail("Tensor checksum mismatch: " + name);
            }

            if (dtype == 1) {
                tensor_value.values.resize(static_cast<std::size_t>(count));
                for (std::size_t i = 0; i < tensor_value.values.size(); ++i) {
                    const std::uint32_t bits =
                        static_cast<std::uint32_t>(raw[i * 4]) |
                        (static_cast<std::uint32_t>(raw[i * 4 + 1]) << 8U) |
                        (static_cast<std::uint32_t>(raw[i * 4 + 2]) << 16U) |
                        (static_cast<std::uint32_t>(raw[i * 4 + 3]) << 24U);
                    float value = 0.0f;
                    static_assert(sizeof(float) == sizeof(std::uint32_t), "32-bit float required");
                    std::memcpy(&value, &bits, sizeof(value));
                    if (!std::isfinite(value)) return fail("Non-finite model weight: " + name);
                    tensor_value.values[i] = value;
                }
            } else {
                if (dtype == 2) {
                    for (const auto value : raw) {
                        if (value == 128U) return fail("Invalid INT8 value: " + name);
                    }
                } else if (dtype == 3) {
                    if ((count % 2U) != 0U && (raw.back() & 0xF0U) != 0U) {
                        return fail("Invalid INT4 padding nibble: " + name);
                    }
                    for (const auto value : raw) {
                        if ((value & 0x0FU) == 8U || (value >> 4U) == 8U) {
                            return fail("Invalid INT4 value: " + name);
                        }
                    }
                }
                tensor_value.quantized = std::move(raw);
            }
            loaded.emplace(std::move(name), std::move(tensor_value));
        }

        const auto final_position = in.tellg();
        if (final_position < 0 ||
            static_cast<std::uint64_t>(final_position) != file_size ||
            loaded.size() != expected.size()) {
            return fail("KIX model has missing tensors or trailing data");
        }
        tensors_ = std::move(loaded);
        loaded_ = true;
        if (error) error->clear();
        return true;
    } catch (const std::exception& exception) {
        return fail(std::string("Model load failed: ") + exception.what());
    }
}

bool InferenceEngine::is_loaded() const noexcept { return loaded_; }

const ModelConfig& InferenceEngine::config() const noexcept { return config_; }

const InferenceEngine::Tensor& InferenceEngine::tensor(const std::string& name) const {
    const auto found = tensors_.find(name);
    if (found == tensors_.end()) throw std::runtime_error("Missing tensor: " + name);
    return found->second;
}

std::vector<float> InferenceEngine::forward_last(
    const std::vector<std::int32_t>& token_ids) const {
    const auto sequence = token_ids.size();
    const auto width = static_cast<std::size_t>(config_.n_embd);
    const auto heads = static_cast<std::size_t>(config_.n_head);
    const auto head_dim = width / heads;
    if (sequence == 0 || sequence > config_.block_size) {
        throw std::runtime_error("Input context exceeds model limits");
    }

    const auto& token_embedding = tensor("token_embedding.weight");
    const auto& position_embedding = tensor("position_embedding.weight");
    std::vector<float> x(sequence * width);
    for (std::size_t t = 0; t < sequence; ++t) {
        const auto token = static_cast<std::size_t>(token_ids[t]);
        if (token >= config_.vocab_size) throw std::runtime_error("Invalid token ID");
        for (std::size_t d = 0; d < width; ++d) {
            x[t * width + d] = token_embedding.value_at(token * width + d) +
                               position_embedding.value_at(t * width + d);
        }
    }

    for (std::uint32_t layer = 0; layer < config_.n_layer; ++layer) {
        const auto prefix = "blocks." + std::to_string(layer) + ".";
        auto normalized = x;
        layer_norm(normalized, sequence, width,
                   tensor(prefix + "ln_attention.weight").values,
                   tensor(prefix + "ln_attention.bias").values);
        auto qkv = linear(normalized, sequence, width, 3U * width,
                          tensor(prefix + "attention.qkv.weight"),
                          tensor(prefix + "attention.qkv.bias").values);

        std::vector<float> attended(sequence * width, 0.0f);
        for (std::size_t h = 0; h < heads; ++h) {
            const auto base = h * head_dim;
            for (std::size_t t = 0; t < sequence; ++t) {
                std::vector<float> scores(t + 1);
                float max_score = -std::numeric_limits<float>::infinity();
                for (std::size_t source = 0; source <= t; ++source) {
                    float score = 0.0f;
                    for (std::size_t d = 0; d < head_dim; ++d) {
                        const float q = qkv[t * (3U * width) + base + d];
                        const float k = qkv[source * (3U * width) + width + base + d];
                        score += q * k;
                    }
                    score /= std::sqrt(static_cast<float>(head_dim));
                    scores[source] = score;
                    max_score = std::max(max_score, score);
                }
                float denominator = 0.0f;
                for (auto& score : scores) {
                    score = std::exp(score - max_score);
                    denominator += score;
                }
                if (denominator <= 0.0f || !std::isfinite(denominator)) {
                    throw std::runtime_error("Attention normalization failed");
                }
                for (std::size_t source = 0; source <= t; ++source) {
                    const float probability = scores[source] / denominator;
                    for (std::size_t d = 0; d < head_dim; ++d) {
                        const float value =
                            qkv[source * (3U * width) + (2U * width) + base + d];
                        attended[t * width + base + d] += probability * value;
                    }
                }
            }
        }

        auto projected = linear(attended, sequence, width, width,
                                tensor(prefix + "attention.projection.weight"),
                                tensor(prefix + "attention.projection.bias").values);
        for (std::size_t i = 0; i < x.size(); ++i) x[i] += projected[i];

        normalized = x;
        layer_norm(normalized, sequence, width,
                   tensor(prefix + "ln_feed_forward.weight").values,
                   tensor(prefix + "ln_feed_forward.bias").values);
        const auto ff_width = 4U * width;
        auto hidden = linear(
            normalized, sequence, width, ff_width,
            tensor(prefix + "feed_forward.network.0.weight"),
            tensor(prefix + "feed_forward.network.0.bias").values);
        for (auto& value : hidden) {
            value = 0.5f * value * (1.0f + std::erf(value * kInvSqrt2));
        }
        auto feed_forward = linear(
            hidden, sequence, ff_width, width,
            tensor(prefix + "feed_forward.network.2.weight"),
            tensor(prefix + "feed_forward.network.2.bias").values);
        for (std::size_t i = 0; i < x.size(); ++i) x[i] += feed_forward[i];
    }

    layer_norm(x, sequence, width,
               tensor("final_norm.weight").values,
               tensor("final_norm.bias").values);

    // Python ties language_head.weight to token_embedding.weight.
    std::vector<float> logits(config_.vocab_size, 0.0f);
    const auto last = (sequence - 1) * width;
    for (std::size_t token = 0; token < config_.vocab_size; ++token) {
        float sum = 0.0f;
        for (std::size_t d = 0; d < width; ++d) {
            sum += token_embedding.value_at(token * width + d) * x[last + d];
        }
        logits[token] = sum;
    }
    return logits;
}


std::vector<float> InferenceEngine::forward_cached(
    std::int32_t token_id,
    std::size_t position,
    std::vector<LayerKVCache>& cache) const {
    if (position >= config_.block_size) {
        throw std::runtime_error("KV cache position exceeds model context");
    }
    if (token_id < 0 || static_cast<std::uint32_t>(token_id) >= config_.vocab_size) {
        throw std::runtime_error("Invalid token ID");
    }
    const auto width = static_cast<std::size_t>(config_.n_embd);
    const auto heads = static_cast<std::size_t>(config_.n_head);
    const auto head_dim = width / heads;
    if (cache.size() != config_.n_layer) {
        throw std::runtime_error("KV cache layer count mismatch");
    }

    const auto& token_embedding = tensor("token_embedding.weight");
    const auto& position_embedding = tensor("position_embedding.weight");
    std::vector<float> x(width);
    const auto token = static_cast<std::size_t>(token_id);
    for (std::size_t d = 0; d < width; ++d) {
        x[d] = token_embedding.value_at(token * width + d) +
               position_embedding.value_at(position * width + d);
    }

    for (std::uint32_t layer = 0; layer < config_.n_layer; ++layer) {
        const auto prefix = "blocks." + std::to_string(layer) + ".";
        auto normalized = x;
        layer_norm(normalized, 1, width,
                   tensor(prefix + "ln_attention.weight").values,
                   tensor(prefix + "ln_attention.bias").values);
        const auto qkv = linear(
            normalized, 1, width, 3U * width,
            tensor(prefix + "attention.qkv.weight"),
            tensor(prefix + "attention.qkv.bias").values);

        auto& layer_cache = cache[layer];
        const auto cache_size = static_cast<std::size_t>(config_.block_size) * width;
        if (layer_cache.keys.empty()) {
            layer_cache.keys.assign(cache_size, 0.0f);
            layer_cache.values.assign(cache_size, 0.0f);
        }
        if (layer_cache.keys.size() != cache_size ||
            layer_cache.values.size() != cache_size) {
            throw std::runtime_error("KV cache has an invalid allocation size");
        }
        for (std::size_t d = 0; d < width; ++d) {
            layer_cache.keys[position * width + d] = qkv[width + d];
            layer_cache.values[position * width + d] = qkv[2U * width + d];
        }

        std::vector<float> attended(width, 0.0f);
        for (std::size_t h = 0; h < heads; ++h) {
            const auto base = h * head_dim;
            std::vector<float> scores(position + 1);
            float max_score = -std::numeric_limits<float>::infinity();
            for (std::size_t source = 0; source <= position; ++source) {
                float score = 0.0f;
                for (std::size_t d = 0; d < head_dim; ++d) {
                    score += qkv[base + d] *
                             layer_cache.keys[source * width + base + d];
                }
                score /= std::sqrt(static_cast<float>(head_dim));
                scores[source] = score;
                max_score = std::max(max_score, score);
            }
            float denominator = 0.0f;
            for (auto& score : scores) {
                score = std::exp(score - max_score);
                denominator += score;
            }
            if (denominator <= 0.0f || !std::isfinite(denominator)) {
                throw std::runtime_error("KV attention normalization failed");
            }
            for (std::size_t source = 0; source <= position; ++source) {
                const float probability = scores[source] / denominator;
                for (std::size_t d = 0; d < head_dim; ++d) {
                    attended[base + d] += probability *
                        layer_cache.values[source * width + base + d];
                }
            }
        }

        auto projected = linear(
            attended, 1, width, width,
            tensor(prefix + "attention.projection.weight"),
            tensor(prefix + "attention.projection.bias").values);
        for (std::size_t d = 0; d < width; ++d) x[d] += projected[d];

        normalized = x;
        layer_norm(normalized, 1, width,
                   tensor(prefix + "ln_feed_forward.weight").values,
                   tensor(prefix + "ln_feed_forward.bias").values);
        const auto ff_width = 4U * width;
        auto hidden = linear(
            normalized, 1, width, ff_width,
            tensor(prefix + "feed_forward.network.0.weight"),
            tensor(prefix + "feed_forward.network.0.bias").values);
        for (auto& value : hidden) {
            value = 0.5f * value * (1.0f + std::erf(value * kInvSqrt2));
        }
        const auto feed_forward = linear(
            hidden, 1, ff_width, width,
            tensor(prefix + "feed_forward.network.2.weight"),
            tensor(prefix + "feed_forward.network.2.bias").values);
        for (std::size_t d = 0; d < width; ++d) x[d] += feed_forward[d];
    }

    layer_norm(x, 1, width,
               tensor("final_norm.weight").values,
               tensor("final_norm.bias").values);
    std::vector<float> logits(config_.vocab_size, 0.0f);
    for (std::size_t output = 0; output < config_.vocab_size; ++output) {
        float sum = 0.0f;
        for (std::size_t d = 0; d < width; ++d) {
            sum += token_embedding.value_at(output * width + d) * x[d];
        }
        logits[output] = sum;
    }
    return logits;
}

std::string InferenceEngine::generate(
    const std::string& prompt,
    std::uint32_t max_new_tokens) {
    if (!loaded_) throw std::runtime_error("Load a KIX model before generating text");
    if (max_new_tokens > 256) throw std::runtime_error("Generation limit is 256 tokens");

    ByteTokenizer tokenizer;
    auto tokens = tokenizer.encode(prompt);
    if (tokens.empty()) tokens.push_back(static_cast<std::int32_t>(' '));
    if (tokens.size() > config_.block_size) {
        tokens.erase(tokens.begin(), tokens.end() - config_.block_size);
    }

    std::vector<std::int32_t> generated;
    generated.reserve(max_new_tokens);
    std::vector<LayerKVCache> cache(config_.n_layer);
    std::size_t cached_tokens = 0;

    for (std::uint32_t step = 0; step < max_new_tokens; ++step) {
        std::vector<float> logits;
        // Prefill the prompt once; subsequent tokens only append one K/V row
        // per layer instead of recomputing the entire context.
        while (cached_tokens < tokens.size()) {
            logits = forward_cached(tokens[cached_tokens], cached_tokens, cache);
            ++cached_tokens;
        }
        const auto next = static_cast<std::int32_t>(
            std::distance(logits.begin(), std::max_element(logits.begin(), logits.end())));
        generated.push_back(next);
        tokens.push_back(next);

        if (tokens.size() > config_.block_size) {
            // The model uses learned absolute positions. When the context slides,
            // rebuild the cache with positions [0, block_size) for exact semantics.
            tokens.erase(tokens.begin());
            cache.assign(config_.n_layer, LayerKVCache{});
            cached_tokens = 0;
        }
    }
    return tokenizer.decode(generated);
}

}  // namespace kix
