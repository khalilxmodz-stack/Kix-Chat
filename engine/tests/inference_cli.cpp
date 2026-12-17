#include "kix/inference.h"

#include <cstdint>
#include <exception>
#include <iomanip>
#include <iostream>
#include <string>

int main(int argc, char** argv) {
    if (argc != 4) {
        std::cerr << "usage: kix_infer_cli MODEL_PATH PROMPT MAX_NEW_TOKENS\n";
        return 2;
    }

    try {
        const auto max_new_tokens = static_cast<std::uint32_t>(std::stoul(argv[3]));
        kix::InferenceEngine engine;
        std::string error;
        if (!engine.load_model(argv[1], &error)) {
            std::cerr << error << '\n';
            return 3;
        }
        const std::string generated = engine.generate(argv[2], max_new_tokens);
        std::cout << std::hex << std::setfill('0');
        for (const unsigned char byte : generated) {
            std::cout << std::setw(2) << static_cast<unsigned int>(byte);
        }
        std::cout << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 4;
    }
}
