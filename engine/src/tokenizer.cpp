#include "kix/tokenizer.h"

#include <stdexcept>

namespace kix {

std::vector<std::int32_t> ByteTokenizer::encode(const std::string& utf8) const {
    std::vector<std::int32_t> tokens;
    tokens.reserve(utf8.size());

    for (const unsigned char byte : utf8) {
        tokens.push_back(static_cast<std::int32_t>(byte));
    }

    return tokens;
}

std::string ByteTokenizer::decode(const std::vector<std::int32_t>& tokens) const {
    std::string result;
    result.reserve(tokens.size());

    for (const std::int32_t token : tokens) {
        if (token < 0 || token >= vocabulary_size) {
            throw std::out_of_range("Kix byte token must be in the range [0, 255]");
        }
        result.push_back(static_cast<char>(static_cast<unsigned char>(token)));
    }

    return result;
}

}  // namespace kix
