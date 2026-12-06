// Helpers shared by the kernel generator's template files (src/kgen/kgen*.cpp). Internal to the generator.
#pragma once

#include <cstdint>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace kgen::util {

inline std::string str(const std::string& s) { return s; }
inline std::string str(const char* s) { return s; }
template <class T, class = std::enable_if_t<std::is_integral_v<T>>>
inline std::string str(T v) { return std::to_string(v); }

// Fills each '$' in fmt with the next argument (Metal source never contains '$').
template <class... A>
std::string F(const char* fmt, const A&... a) {
    const std::string args[] = {str(a)..., std::string()};
    std::string out;
    size_t i = 0;
    for (const char* c = fmt; *c; ++c) {
        if (*c == '$') out += args[i++];
        else out += *c;
    }
    return out;
}

inline std::string join(const std::vector<std::string>& v, const char* sep) {
    std::string out;
    for (size_t i = 0; i < v.size(); ++i) {
        if (i) out += sep;
        out += v[i];
    }
    return out;
}

inline void check(bool ok, const char* what) {
    if (!ok) throw std::invalid_argument(std::string("kgen: shape constraint failed: ") + what);
}

inline void replace_once(std::string& s, const std::string& a, const std::string& b) {
    const size_t p = s.find(a);
    if (p == std::string::npos || s.find(a, p + 1) != std::string::npos) throw std::logic_error("kgen: replace target not unique: " + a);
    s.replace(p, a.size(), b);
}

inline constexpr const char* U = "#pragma clang loop unroll(full)";

inline std::string wargs(uint32_t NW) {
    std::string s;
    for (uint32_t w = 0; w < NW; ++w)
        s += F("const device uchar* W$ [[buffer($)]], const device uchar* S$ [[buffer($)]], const device uchar* B$ [[buffer($)]], ",
               w, 3 * w, w, 3 * w + 1, w, 3 * w + 2);
    return s;
}

}  // namespace kgen::util
