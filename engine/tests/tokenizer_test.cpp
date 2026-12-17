#include "kix/tokenizer.h"

#include <cassert>
#include <stdexcept>
#include <string>
#include <vector>

int main() {
    const kix::ByteTokenizer tokenizer;
    const std::string sample = "Kix Chat - مرحبا بالعالم";

    const auto encoded = tokenizer.encode(sample);
    assert(!encoded.empty());
    assert(tokenizer.decode(encoded) == sample);
    assert(kix::ByteTokenizer::vocabulary_size == 256);

    bool rejected_invalid_token = false;
    try {
        (void)tokenizer.decode(std::vector<std::int32_t>{256});
    } catch (const std::out_of_range&) {
        rejected_invalid_token = true;
    }
    assert(rejected_invalid_token);

    return 0;
}
