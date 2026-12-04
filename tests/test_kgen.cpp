// Kernel generator checks without a GPU: the MLP library for the 27B shapes, de-duplication, and rejection of shapes
// the templates do not cover. `test_kgen --dump DIR H I` writes the generated sources for comparison.
#include "kgen.hpp"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <set>
#include <string>

static int fails = 0;
#define EXPECT(c)                                                              \
    do {                                                                       \
        if (!(c)) {                                                            \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
            ++fails;                                                           \
        }                                                                      \
    } while (0)

static size_t count(const std::string& s, const std::string& sub) {
    size_t n = 0;
    for (size_t p = s.find(sub); p != std::string::npos; p = s.find(sub, p + 1)) ++n;
    return n;
}

int main(int argc, char** argv) {
    if (argc == 5 && std::string(argv[1]) == "--dump") {
        const std::string d = argv[2];
        const uint32_t H = static_cast<uint32_t>(std::atoi(argv[3])), I = static_cast<uint32_t>(std::atoi(argv[4]));
        std::ofstream(d + "/mlp8.metal") << kgen::ref_mlp8(H, I);
        std::ofstream(d + "/gemv.metal") << kgen::ref_gemv(H, I);
        std::ofstream(d + "/tiled.metal") << kgen::ref_tiled(H, I);
        std::ofstream(d + "/nb.metal") << kgen::ref_nb(H, I);
        const kgen::Library lib = kgen::mlp_library(H, I);
        std::ofstream(d + "/mlp_library.metal") << lib.source;
        std::printf("dumped %zu kernels, %zu lines\n", lib.kernels.size(), count(lib.source, "\n"));
        return 0;
    }

    const kgen::Library lib = kgen::mlp_library(5120, 17408);
    EXPECT(!lib.source.empty());
    EXPECT(lib.kernels.size() == 23);
    const std::set<std::string> uniq(lib.kernels.begin(), lib.kernels.end());
    EXPECT(uniq.size() == lib.kernels.size());
    for (const auto& k : lib.kernels) EXPECT(count(lib.source, "kernel void " + k + "(") == 1);
    EXPECT(count(lib.source, "#include <metal_stdlib>") == 1);
    EXPECT(lib.source.find('$') == std::string::npos);

    std::string why;
    EXPECT(kgen::mlp_library(256, 1024, &why).source.empty() && !why.empty());
    EXPECT(kgen::mlp_library(5120, 3072, &why).source.empty());

    if (fails == 0) std::printf("test_kgen: ok (%zu kernels, %zu lines)\n", lib.kernels.size(), count(lib.source, "\n"));
    return fails == 0 ? 0 : 1;
}
