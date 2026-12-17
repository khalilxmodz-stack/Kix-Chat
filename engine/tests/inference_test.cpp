#include "kix/inference.h"

#include <cassert>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {
void write_u16(std::ostream& out, std::uint16_t value) {
    const unsigned char b[] = {
        static_cast<unsigned char>(value & 0xFFU),
        static_cast<unsigned char>((value >> 8U) & 0xFFU)
    };
    out.write(reinterpret_cast<const char*>(b), sizeof(b));
}

void write_u32(std::ostream& out, std::uint32_t value) {
    unsigned char b[4]{};
    for (unsigned int i = 0; i < 4; ++i) b[i] = static_cast<unsigned char>(value >> (i * 8U));
    out.write(reinterpret_cast<const char*>(b), sizeof(b));
}

void write_u64(std::ostream& out, std::uint64_t value) {
    unsigned char b[8]{};
    for (unsigned int i = 0; i < 8; ++i) b[i] = static_cast<unsigned char>(value >> (i * 8U));
    out.write(reinterpret_cast<const char*>(b), sizeof(b));
}

std::uint64_t fnv1a64(const std::vector<unsigned char>& bytes) {
    std::uint64_t hash = 14695981039346656037ULL;
    for (unsigned char byte : bytes) {
        hash ^= byte;
        hash *= 1099511628211ULL;
    }
    return hash;
}

void write_fixture(const std::filesystem::path& path) {
    const std::uint32_t vocab = 256, block = 4, layers = 1, heads = 1, width = 4;
    using Spec = std::pair<std::string, std::vector<std::uint32_t>>;
    std::vector<Spec> specs = {
        {"token_embedding.weight", {vocab, width}},
        {"position_embedding.weight", {block, width}},
        {"final_norm.weight", {width}},
        {"final_norm.bias", {width}},
        {"blocks.0.ln_attention.weight", {width}},
        {"blocks.0.ln_attention.bias", {width}},
        {"blocks.0.attention.qkv.weight", {3 * width, width}},
        {"blocks.0.attention.qkv.bias", {3 * width}},
        {"blocks.0.attention.projection.weight", {width, width}},
        {"blocks.0.attention.projection.bias", {width}},
        {"blocks.0.ln_feed_forward.weight", {width}},
        {"blocks.0.ln_feed_forward.bias", {width}},
        {"blocks.0.feed_forward.network.0.weight", {4 * width, width}},
        {"blocks.0.feed_forward.network.0.bias", {4 * width}},
        {"blocks.0.feed_forward.network.2.weight", {width, 4 * width}},
        {"blocks.0.feed_forward.network.2.bias", {width}},
    };

    std::ofstream out(path, std::ios::binary);
    assert(out);
    out.write("KIXM", 4);
    write_u32(out, 1);
    write_u32(out, 0x01020304);
    write_u32(out, vocab);
    write_u32(out, block);
    write_u32(out, layers);
    write_u32(out, heads);
    write_u32(out, width);
    write_u32(out, static_cast<std::uint32_t>(specs.size()));

    for (const auto& spec : specs) {
        write_u16(out, static_cast<std::uint16_t>(spec.first.size()));
        out.write(spec.first.data(), static_cast<std::streamsize>(spec.first.size()));
        write_u32(out, static_cast<std::uint32_t>(spec.second.size()));
        std::uint64_t elements = 1;
        for (const auto dimension : spec.second) {
            write_u32(out, dimension);
            elements *= dimension;
        }
        std::vector<unsigned char> payload(static_cast<std::size_t>(elements * 4U), 0);
        write_u32(out, 1);
        write_u64(out, payload.size());
        write_u64(out, fnv1a64(payload));
        out.write(reinterpret_cast<const char*>(payload.data()),
                  static_cast<std::streamsize>(payload.size()));
    }
}

}  // namespace

int main() {
    const auto good = std::filesystem::temp_directory_path() / "kix-inference-test.kix";
    const auto bad = std::filesystem::temp_directory_path() / "kix-inference-bad.kix";
    write_fixture(good);

    kix::InferenceEngine engine;
    std::string error;
    assert(!engine.is_loaded());
    assert(engine.load_model(good.string(), &error));
    assert(engine.is_loaded());
    assert(engine.config().vocab_size == 256);
    assert(engine.config().block_size == 4);

    const auto generated = engine.generate("Hi", 2);
    assert(generated.size() == 2);
    assert(static_cast<unsigned char>(generated[0]) == 0);
    assert(static_cast<unsigned char>(generated[1]) == 0);

    bool rejected_long_generation = false;
    try {
        (void)engine.generate("prompt", 257);
    } catch (const std::runtime_error&) {
        rejected_long_generation = true;
    }
    assert(rejected_long_generation);

    {
        std::ofstream out(bad, std::ios::binary);
        out.write("KIXM", 4);
    }
    assert(!engine.load_model(bad.string(), &error));
    assert(!engine.is_loaded());
    assert(!error.empty());

    std::filesystem::remove(good);
    std::filesystem::remove(bad);
    return 0;
}
