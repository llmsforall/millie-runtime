#include "ios/Generate.hpp"

#include <iostream>

int main(int argc, char **argv) {
    @autoreleasepool {
        if (argc != 6) {
            std::cerr << "Usage: millie-run-streaming MODEL ASSETS_ROOT REQUEST SCRATCH REPORT\n";
            return 2;
        }
        try {
            const std::filesystem::path report(argv[5]);
            if (std::filesystem::exists(report)) {
                throw std::runtime_error("Generation report already exists");
            }
            auto request = nm::json(argv[3]);
            if (!request.contains("stream_attention")) request["stream_attention"] = true;
            auto result = millie_apple::generate(argv[1], argv[2], argv[4], request);
            std::ofstream output(report);
            output << result.dump(2) << '\n';
            if (!output) {
                throw std::runtime_error("Could not write generation report");
            }
            return 0;
        } catch (const std::exception &error) {
            std::cerr << error.what() << '\n';
            return 1;
        }
    }
}
