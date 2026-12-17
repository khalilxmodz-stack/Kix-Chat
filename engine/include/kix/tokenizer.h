#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace kix {

/**
 * Bootstrap tokenizer shared with training/byte_tokenizer.py.
 *
 * Each UTF-8 byte maps to one token ID in [0, 255]. This is deliberately
 * simple and lossless; it is not the final compact subword tokenizer.
 */
class ByteTokenizer {
public:
    static constexpr std::int32_t vocabulary_size = 256;

    std::vector<std::int32_t> encode(const std::string& utf8) const;
    std::string decode(const std::vector<std::int32_t>& tokens) const;
};

}  // namespace kix
