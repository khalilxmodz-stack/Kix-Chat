#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace kix {

struct ModelConfig {
    std::uint32_t vocab_size = 0;
    std::uint32_t block_size = 0;
    std::uint32_t n_layer = 0;
    std::uint32_t n_head = 0;
    std::uint32_t n_embd = 0;
};

class InferenceEngine {
public:
    bool load_model(const std::string& path, std::string* error = nullptr);
    bool is_loaded() const noexcept;
    const ModelConfig& config() const noexcept;

    // Greedy next-byte generation with a per-request, per-layer KV cache.
    // Cache memory is released when generate() returns.
    std::string generate(const std::string& prompt, std::uint32_t max_new_tokens);

private:
    struct Tensor {
        std::vector<std::uint32_t> shape;
        std::vector<float> values;
        std::vector<unsigned char> quantized;
        std::uint32_t dtype = 1;
        float scale = 1.0f;

        float value_at(std::size_t index) const {
            if (dtype == 1) return values.at(index);
            if (dtype == 2) {
                const unsigned int raw = quantized.at(index);
                const int signed_value = raw >= 128U ? static_cast<int>(raw) - 256
                                                     : static_cast<int>(raw);
                return static_cast<float>(signed_value) * scale;
            }
            if (dtype == 3) {
                const unsigned int packed = quantized.at(index / 2);
                const unsigned int nibble = (index % 2 == 0)
                    ? (packed & 0x0FU) : ((packed >> 4U) & 0x0FU);
                const int signed_value = nibble >= 8U
                    ? static_cast<int>(nibble) - 16 : static_cast<int>(nibble);
                return static_cast<float>(signed_value) * scale;
            }
            throw std::runtime_error("Unsupported tensor storage type");
        }
    };
    struct LayerKVCache {
        std::vector<float> keys;
        std::vector<float> values;
    };

    ModelConfig config_{};
    std::map<std::string, Tensor> tensors_;
    bool loaded_ = false;

    const Tensor& tensor(const std::string& name) const;
    std::vector<float> forward_last(const std::vector<std::int32_t>& tokens) const;
    std::vector<float> forward_cached(
        std::int32_t token,
        std::size_t position,
        std::vector<LayerKVCache>& cache) const;
};

}  // namespace kix
