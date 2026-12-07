#import <Foundation/Foundation.h>
#include <CoreFoundation/CoreFoundation.h>

#include "tokenizer.hpp"
#include "json.hpp"
#include "safetensors.hpp"
#include "../text/unicode_nfc.hpp"

#include <algorithm>
#include <atomic>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <malloc/malloc.h>
#include <mutex>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace mi {

using namespace mi::text_detail;

namespace {

inline size_t next_pow2(size_t n) {
    size_t p = 64;
    while (p < n) p <<= 1;
    return p;
}

// Streaming JSON scanner for tokenizer.json. It builds no document tree, so the vocab and merges
// are read without allocating a Json node per entry.
struct StreamCursor {
    const char* p;
    const char* end;

    void skip_ws() {
        while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) ++p;
    }

    uint32_t parse_hex4() {
        if (end - p < 4) throw std::runtime_error("tokenizer.json: truncated \\u escape");
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            char c = *p++;
            v <<= 4;
            if (c >= '0' && c <= '9') v |= static_cast<uint32_t>(c - '0');
            else if (c >= 'a' && c <= 'f') v |= static_cast<uint32_t>(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') v |= static_cast<uint32_t>(c - 'A' + 10);
            else throw std::runtime_error("tokenizer.json: invalid \\u hex");
        }
        return v;
    }

    static void append_utf8(std::string& out, uint32_t cp) {
        if (cp <= 0x7Fu) {
            out.push_back(static_cast<char>(cp));
        } else if (cp <= 0x7FFu) {
            out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else if (cp <= 0xFFFFu) {
            out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else {
            out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        }
    }

    void parse_string_into(std::string& out) {
        out.clear();
        if (p >= end || *p != '"') throw std::runtime_error("tokenizer.json: expected '\"'");
        ++p;
        const char* seg = p;
        while (p < end) {
            unsigned char c = static_cast<unsigned char>(*p);
            if (c == '"') {
                if (p > seg) out.append(seg, static_cast<size_t>(p - seg));
                ++p;
                return;
            }
            if (c == '\\') {
                if (p > seg) out.append(seg, static_cast<size_t>(p - seg));
                ++p;
                if (p >= end) throw std::runtime_error("tokenizer.json: truncated escape");
                char esc = *p++;
                switch (esc) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        uint32_t cp = parse_hex4();
                        if (cp >= 0xD800u && cp <= 0xDBFFu) {
                            if (end - p >= 6 && p[0] == '\\' && p[1] == 'u') {
                                const char* saved_p = p;
                                p += 2;
                                uint32_t lo = parse_hex4();
                                if (lo >= 0xDC00u && lo <= 0xDFFFu) {
                                    cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
                                } else {
                                    // High surrogate, then a non-low \uXXXX: rewind so that escape is parsed next.
                                    p = saved_p;
                                    cp = 0xFFFDu;
                                }
                            } else {
                                cp = 0xFFFDu;
                            }
                        } else if (cp >= 0xDC00u && cp <= 0xDFFFu) {
                            cp = 0xFFFDu;
                        }
                        append_utf8(out, cp);
                        break;
                    }
                    default: throw std::runtime_error("tokenizer.json: bad escape");
                }
                seg = p;
            } else {
                ++p;
            }
        }
        throw std::runtime_error("tokenizer.json: unterminated string");
    }

    void skip_string() {
        if (p >= end || *p != '"') throw std::runtime_error("tokenizer.json: expected '\"'");
        ++p;
        while (p < end) {
            char c = *p++;
            if (c == '"') return;
            if (c == '\\') {
                if (p >= end) throw std::runtime_error("tokenizer.json: truncated escape");
                ++p;
            }
        }
        throw std::runtime_error("tokenizer.json: unterminated string");
    }

    int64_t parse_int64() {
        skip_ws();
        bool neg = false;
        if (p < end && *p == '-') { neg = true; ++p; }
        if (p >= end || *p < '0' || *p > '9') throw std::runtime_error("tokenizer.json: expected integer");
        uint64_t v = 0;
        const uint64_t limit = neg ? (static_cast<uint64_t>(INT64_MAX) + 1ull)
                                   : static_cast<uint64_t>(INT64_MAX);
        while (p < end && *p >= '0' && *p <= '9') {
            const uint64_t d = static_cast<uint64_t>(*p - '0');
            if (v > (limit - d) / 10ull) {
                throw std::runtime_error("tokenizer.json: integer overflow");
            }
            v = v * 10ull + d;
            ++p;
        }
        if (neg) {
            if (v == static_cast<uint64_t>(INT64_MAX) + 1ull) return INT64_MIN;
            return -static_cast<int64_t>(v);
        }
        return static_cast<int64_t>(v);
    }

    std::string_view skip_value(int depth = 0) {
        if (depth > 128) throw std::runtime_error("tokenizer.json: max nesting depth exceeded");
        skip_ws();
        if (p >= end) throw std::runtime_error("tokenizer.json: unexpected EOF");
        const char* start = p;
        char c = *p;
        if (c == '"') {
            skip_string();
        } else if (c == '{' || c == '[') {
            char close_ch = (c == '{') ? '}' : ']';
            ++p;
            int nest = 1;
            while (p < end && nest > 0) {
                char ch = *p;
                if (ch == '"') {
                    skip_string();
                } else if (ch == '{' || ch == '[') {
                    if (++nest > 128) throw std::runtime_error("tokenizer.json: max nesting depth exceeded");
                    ++p;
                } else if (ch == '}' || ch == ']') {
                    --nest;
                    ++p;
                } else {
                    ++p;
                }
            }
            if (nest != 0 || *(p - 1) != close_ch) {
                throw std::runtime_error("tokenizer.json: unmatched bracket");
            }
        } else {
            while (p < end && *p != ',' && *p != '}' && *p != ']' &&
                   *p != ' ' && *p != '\t' && *p != '\n' && *p != '\r') {
                ++p;
            }
            if (p == start) {
                throw std::runtime_error("tokenizer.json: unexpected token");
            }
        }
        return std::string_view(start, static_cast<size_t>(p - start));
    }
};

struct TokMmapFile {
    void* ptr = MAP_FAILED;
    size_t len = 0;
    TokMmapFile(const TokMmapFile&) = delete;
    TokMmapFile& operator=(const TokMmapFile&) = delete;
    explicit TokMmapFile(const std::string& path) {
        int fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) throw std::runtime_error("Cannot open tokenizer: " + path);
        struct stat st{};
        constexpr off_t kMaxTokJsonBytes = 512LL * 1024LL * 1024LL;
        if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size <= 0 || st.st_size > kMaxTokJsonBytes) {
            ::close(fd);
            throw std::runtime_error("Invalid tokenizer file: " + path);
        }
        len = static_cast<size_t>(st.st_size);
        ptr = mmap(nullptr, len, PROT_READ, MAP_SHARED, fd, 0);
        if (ptr == MAP_FAILED) ptr = mmap(nullptr, len, PROT_READ, MAP_PRIVATE, fd, 0);
        ::close(fd);
        if (ptr == MAP_FAILED) throw std::runtime_error("mmap failed for " + path);
    }
    ~TokMmapFile() {
        if (ptr && ptr != MAP_FAILED && len > 0) munmap(ptr, len);
    }
    std::string_view view() const { return std::string_view(static_cast<const char*>(ptr), len); }
};

std::atomic<uint64_t> g_next_tokenizer_instance_id{1};


using namespace mi::text_detail;

} // namespace

static void append_cp_utf8(std::string& out, uint32_t cp) {
    if (cp <= 0x7F) {
        out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FF) {
        out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp <= 0xFFFF) {
        out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
        out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
}

Tokenizer::~Tokenizer() {
    if (regex_handle_) {
        CFRelease(regex_handle_);
        regex_handle_ = nullptr;
    }
}

void Tokenizer::init_byte_level_tables() {
    bool is_direct[256] = {};
    for (int b = 33; b <= 126; ++b) is_direct[b] = true;
    for (int b = 161; b <= 172; ++b) is_direct[b] = true;
    for (int b = 174; b <= 255; ++b) is_direct[b] = true;

    for (int i = 0; i < 512; ++i) cp_to_byte_[i] = -1;
    for (int i = 0; i < 256; ++i) byte_to_id_[i] = -1;

    uint32_t n = 0;
    for (int b = 0; b < 256; ++b) {
        uint32_t cp = is_direct[b] ? static_cast<uint32_t>(b) : (256u + n++);
        std::string u8;
        append_cp_utf8(u8, cp);
        byte_to_utf8_[b] = std::move(u8);
        if (cp < 512u) cp_to_byte_[cp] = static_cast<int16_t>(b);
    }
}

std::string_view Tokenizer::token_sv(int id) const {
    if (id < 0 || id >= static_cast<int>(id_to_span_.size())) return {};
    const TokenSpan s = id_to_span_[static_cast<size_t>(id)];
    if (s.off == UINT32_MAX || s.len == 0) return {};
    return std::string_view(vocab_arena_.data() + s.off, s.len);
}

int Tokenizer::find_token_id(std::string_view sv) const {
    if (tok_ht_ids_.empty()) return -1;
    size_t slot = static_cast<size_t>(hash_sv_fnv1a(sv)) & tok_ht_mask_;
    while (true) {
        int32_t id = tok_ht_ids_[slot];
        if (id < 0) return -1;
        if (token_sv(id) == sv) return id;
        slot = (slot + 1u) & tok_ht_mask_;
    }
}

uint64_t Tokenizer::find_merge(uint64_t key) const {
    if (merge_ht_.empty()) return UINT64_MAX;
    size_t slot = static_cast<size_t>(hash_u64_mix(key)) & merge_ht_mask_;
    while (true) {
        const MergeSlot& e = merge_ht_[slot];
        if (e.key == UINT64_MAX) return UINT64_MAX;
        if (e.key == key) {
            return (static_cast<uint64_t>(static_cast<uint32_t>(e.rank)) << 32) |
                   static_cast<uint32_t>(e.merged_id);
        }
        slot = (slot + 1u) & merge_ht_mask_;
    }
}

void Tokenizer::load(const std::string& model_dir, const std::string& arch) {
    if (regex_handle_) {
        CFRelease(regex_handle_);
        regex_handle_ = nullptr;
    }
    arch_ = arch;
    use_nfc_ = false;
    qwen_has_reasoning_effort_ = (arch != "qwen35");
    qwen_preserve_thinking_ = (arch != "qwen35");
    fast_pretok_ = FastPreTok::NONE;
    instance_id_ = g_next_tokenizer_instance_id.fetch_add(1u, std::memory_order_relaxed);
    ensure_uni16_tables();
    vocab_arena_.clear();
    id_to_span_.clear();
    tok_ht_ids_.clear();
    tok_ht_mask_ = 0;
    merge_ht_.clear();
    merge_ht_mask_ = 0;
    added_to_id_.clear();
    added_tokens_sorted_.clear();
    for (auto& b : added_by_first_byte_) b.clear();
    std::memset(added_first_byte_, 0, sizeof(added_first_byte_));
    special_ids_.clear();
    added_ids_.clear();
    init_byte_level_tables();

    std::string tok_path = model_dir + "/tokenizer.json";
    {
        std::ifstream tf(tok_path, std::ios::binary);
        if (!tf) {
            std::string compat_path = model_dir + "/tokenizer-compat/tokenizer.json";
            std::ifstream cf(compat_path, std::ios::binary);
            if (cf) tok_path = std::move(compat_path);
        }
    }
    TokMmapFile mm(tok_path);
    std::string_view src = mm.view();

    // 1. Scan the top level and record where the metadata, vocab and merges values lie in the mapped file.
    std::string_view norm_sv, pretok_sv, added_sv, vocab_sv, merges_sv;
    {
        StreamCursor cur{src.data(), src.data() + src.size()};
        cur.skip_ws();
        if (cur.p >= cur.end || *cur.p != '{') {
            throw std::runtime_error("tokenizer.json: root must be a JSON object");
        }
        ++cur.p;
        std::string key;
        while (true) {
            cur.skip_ws();
            if (cur.p >= cur.end) throw std::runtime_error("tokenizer.json: unexpected EOF in root object");
            if (*cur.p == '}') { ++cur.p; break; }
            cur.parse_string_into(key);
            cur.skip_ws();
            if (cur.p >= cur.end || *cur.p != ':') throw std::runtime_error("tokenizer.json: expected ':'");
            ++cur.p;
            cur.skip_ws();
            if (key == "normalizer") {
                norm_sv = cur.skip_value();
            } else if (key == "pre_tokenizer") {
                pretok_sv = cur.skip_value();
            } else if (key == "added_tokens") {
                added_sv = cur.skip_value();
            } else if (key == "model") {
                if (cur.p >= cur.end || *cur.p != '{') throw std::runtime_error("tokenizer.json: model must be an object");
                ++cur.p;
                std::string mkey;
                while (true) {
                    cur.skip_ws();
                    if (cur.p >= cur.end) throw std::runtime_error("tokenizer.json: unexpected EOF in model");
                    if (*cur.p == '}') { ++cur.p; break; }
                    cur.parse_string_into(mkey);
                    cur.skip_ws();
                    if (cur.p >= cur.end || *cur.p != ':') throw std::runtime_error("tokenizer.json: expected ':' in model");
                    ++cur.p;
                    cur.skip_ws();
                    if (mkey == "vocab") vocab_sv = cur.skip_value();
                    else if (mkey == "merges") merges_sv = cur.skip_value();
                    else (void)cur.skip_value();
                    cur.skip_ws();
                    if (cur.p < cur.end && *cur.p == ',') ++cur.p;
                }
            } else {
                (void)cur.skip_value();
            }
            cur.skip_ws();
            if (cur.p < cur.end && *cur.p == ',') ++cur.p;
        }
    }

    // 2. Parse the small metadata slices with the Json parser.
    if (!norm_sv.empty()) {
        Json nj = parse_json(norm_sv);
        if (nj.is_object() && nj["type"].as_string() == "NFC") {
            use_nfc_ = true;
        }
    }

    std::string pattern;
    bool split_isolated_ok = true;
    auto check_split_node = [&](const Json& node) -> bool {
        if (node["type"].as_string() != "Split" || !node["pattern"].contains("Regex")) return false;
        pattern = node["pattern"]["Regex"].as_string();
        bool isolated = (!node.contains("behavior") || node["behavior"].as_string() == "Isolated");
        bool invert = (node.contains("invert") && node["invert"].as_bool(false));
        split_isolated_ok = (isolated && !invert);
        return true;
    };
    if (!pretok_sv.empty()) {
        Json pt = parse_json(pretok_sv);
        if (pt.is_object()) {
            if (pt["type"].as_string() == "Sequence" && pt.contains("pretokenizers")) {
                for (const auto& sub : pt["pretokenizers"].as_array()) {
                    if (check_split_node(sub)) break;
                }
            } else {
                (void)check_split_node(pt);
            }
        }
    }
    if (!pattern.empty()) {
        if (split_isolated_ok) {
            if (pattern == kPatQwen35) fast_pretok_ = FastPreTok::QWEN35;
            else if (pattern == kPatQwen2) fast_pretok_ = FastPreTok::QWEN2;
            else if (pattern == kPatCl100k) fast_pretok_ = FastPreTok::CL100K;
            else if (pattern == kPatO200k) fast_pretok_ = FastPreTok::O200K;
        }
        // Compile an NSRegularExpression only for a pattern that the scanners do not implement.
        if (fast_pretok_ == FastPreTok::NONE) {
            @autoreleasepool {
                NSString* ns_pat = [[NSString alloc] initWithBytes:pattern.data()
                                                            length:pattern.size()
                                                          encoding:NSUTF8StringEncoding];
                if (!ns_pat) {
                    throw std::runtime_error("Tokenizer regex pattern is not valid UTF-8");
                }
                NSError* err = nil;
                NSRegularExpression* re = [NSRegularExpression regularExpressionWithPattern:ns_pat
                                                                                    options:0
                                                                                      error:&err];
                if (!re) {
                    throw std::runtime_error("Failed to compile tokenizer regex: " + pattern);
                }
                regex_handle_ = (void*)CFBridgingRetain(re);
            }
        }
    }

    constexpr int64_t kMaxVocabId = 16 * 1024 * 1024;
    struct AddedRec {
        int id = -1;
        std::string content;
        bool is_sp = false;
    };
    std::vector<AddedRec> added_recs;
    int max_id = -1;
    size_t added_str_bytes = 0;
    if (!added_sv.empty()) {
        Json aj = parse_json(added_sv);
        if (aj.is_array()) {
            added_recs.reserve(aj.as_array().size());
            for (const auto& at : aj.as_array()) {
                if (!at.is_object() || !at.contains("id") || !at["id"].is_int()) {
                    throw std::runtime_error("tokenizer.json: added_tokens entry missing integer id");
                }
                const int64_t raw_id = at["id"].as_int();
                if (raw_id < 0 || raw_id > kMaxVocabId) {
                    throw std::runtime_error("tokenizer.json: added_tokens id out of range: " + std::to_string(raw_id));
                }
                int id = static_cast<int>(raw_id);
                if (id > max_id) max_id = id;
                std::string content = at.contains("content") ? at["content"].as_string() : "";
                added_str_bytes += content.size();
                bool is_sp = at.contains("special") && at["special"].as_bool(false);
                added_recs.push_back(AddedRec{id, std::move(content), is_sp});
            }
        }
    }

    // 3. Stream model.vocab into vocab_arena_ and id_to_span_: one pass to size them, one to fill them.
    size_t vocab_count = 0;
    size_t vocab_str_bytes = 0;
    if (!vocab_sv.empty()) {
        StreamCursor cur{vocab_sv.data(), vocab_sv.data() + vocab_sv.size()};
        cur.skip_ws();
        if (cur.p >= cur.end || *cur.p != '{') throw std::runtime_error("tokenizer.json: vocab must be an object");
        ++cur.p;
        std::string tmp_tok;
        tmp_tok.reserve(128);
        while (true) {
            cur.skip_ws();
            if (cur.p >= cur.end) throw std::runtime_error("tokenizer.json: unexpected EOF in vocab");
            if (*cur.p == '}') break;
            cur.parse_string_into(tmp_tok);
            cur.skip_ws();
            if (cur.p >= cur.end || *cur.p != ':') throw std::runtime_error("tokenizer.json: expected ':' in vocab");
            ++cur.p;
            const int64_t raw_id = cur.parse_int64();
            if (raw_id < 0 || raw_id > kMaxVocabId) {
                throw std::runtime_error("tokenizer.json: vocab id out of range: " + std::to_string(raw_id));
            }
            int id = static_cast<int>(raw_id);
            if (id > max_id) max_id = id;
            vocab_str_bytes += tmp_tok.size();
            ++vocab_count;
            cur.skip_ws();
            if (cur.p < cur.end && *cur.p == ',') ++cur.p;
        }
    }

    vocab_arena_.reserve(vocab_str_bytes + added_str_bytes);
    id_to_span_.assign(static_cast<size_t>(max_id + 1), TokenSpan{});

    auto append_arena = [&](std::string_view sv) -> TokenSpan {
        if (vocab_arena_.size() + sv.size() > static_cast<size_t>(UINT32_MAX - 1u)) {
            throw std::runtime_error("tokenizer.json: vocab arena exceeds 4 GiB limit");
        }
        uint32_t off = static_cast<uint32_t>(vocab_arena_.size());
        vocab_arena_.insert(vocab_arena_.end(), sv.begin(), sv.end());
        return TokenSpan{off, static_cast<uint32_t>(sv.size())};
    };

    if (!vocab_sv.empty()) {
        StreamCursor cur{vocab_sv.data(), vocab_sv.data() + vocab_sv.size()};
        cur.skip_ws();
        if (cur.p >= cur.end || *cur.p != '{') throw std::runtime_error("tokenizer.json: vocab must be an object");
        ++cur.p; // '{'
        std::string tmp_tok;
        tmp_tok.reserve(128);
        while (cur.p < cur.end) {
            cur.skip_ws();
            if (cur.p >= cur.end) throw std::runtime_error("tokenizer.json: unexpected EOF in vocab");
            if (*cur.p == '}') break;
            cur.parse_string_into(tmp_tok);
            cur.skip_ws();
            if (cur.p >= cur.end || *cur.p != ':') throw std::runtime_error("tokenizer.json: expected ':' in vocab");
            ++cur.p; // ':'
            const int64_t raw_id = cur.parse_int64();
            if (raw_id >= 0 && raw_id < static_cast<int64_t>(id_to_span_.size())) {
                id_to_span_[static_cast<size_t>(raw_id)] = append_arena(tmp_tok);
            }
            cur.skip_ws();
            if (cur.p < cur.end && *cur.p == ',') ++cur.p;
        }
    }

    // 4. Merge in added_tokens.
    for (const auto& rec : added_recs) {
        if (!rec.content.empty()) {
            if (added_to_id_.find(rec.content) == added_to_id_.end()) {
                added_tokens_sorted_.push_back(rec.content);
            }
            added_to_id_[rec.content] = rec.id;
            added_ids_.insert(rec.id);
            added_first_byte_[static_cast<unsigned char>(rec.content[0])] = true;
        }
        if (rec.is_sp) {
            special_ids_.insert(rec.id);
        }
        if (rec.id >= 0 && rec.id < static_cast<int>(id_to_span_.size())) {
            if (id_to_span_[static_cast<size_t>(rec.id)].off == UINT32_MAX ||
                token_sv(rec.id) != rec.content) {
                id_to_span_[static_cast<size_t>(rec.id)] = append_arena(rec.content);
            }
        }
    }
    std::sort(added_tokens_sorted_.begin(), added_tokens_sorted_.end(),
              [](const std::string& a, const std::string& b) { return a.size() > b.size(); });
    for (const auto& sp : added_tokens_sorted_) {
        added_by_first_byte_[static_cast<unsigned char>(sp[0])].emplace_back(sp, added_to_id_.at(sp));
    }

    // 5. Build the open-addressed token string -> id table (load factor <= 0.5).
    size_t tcap = next_pow2((vocab_count + added_recs.size() + 1u) * 2u);
    tok_ht_ids_.assign(tcap, -1);
    tok_ht_mask_ = tcap - 1u;
    auto insert_tok = [&](std::string_view sv, int id) {
        size_t slot = static_cast<size_t>(hash_sv_fnv1a(sv)) & tok_ht_mask_;
        while (true) {
            int32_t cur_id = tok_ht_ids_[slot];
            if (cur_id < 0 || token_sv(cur_id) == sv) {
                tok_ht_ids_[slot] = id;
                return;
            }
            slot = (slot + 1u) & tok_ht_mask_;
        }
    };
    for (int id = 0; id < static_cast<int>(id_to_span_.size()); ++id) {
        if (id_to_span_[static_cast<size_t>(id)].off != UINT32_MAX) {
            insert_tok(token_sv(id), id);
        }
    }
    for (const auto& rec : added_recs) {
        if (!rec.content.empty() && rec.id >= 0 && rec.id < static_cast<int>(id_to_span_.size())) {
            insert_tok(rec.content, rec.id);
        }
    }

    // 6. Stream model.merges into merge_ht_: one pass to count, one to insert.
    if (!merges_sv.empty()) {
        size_t merge_count = 0;
        {
            StreamCursor cur{merges_sv.data(), merges_sv.data() + merges_sv.size()};
            cur.skip_ws();
            if (cur.p >= cur.end || *cur.p != '[') throw std::runtime_error("tokenizer.json: merges must be an array");
            ++cur.p;
            while (true) {
                cur.skip_ws();
                if (cur.p >= cur.end) throw std::runtime_error("tokenizer.json: unexpected EOF in merges");
                if (*cur.p == ']') break;
                (void)cur.skip_value();
                ++merge_count;
                cur.skip_ws();
                if (cur.p < cur.end && *cur.p == ',') ++cur.p;
            }
        }

        size_t mcap = next_pow2(merge_count * 2u + 1u);
        merge_ht_.assign(mcap, MergeSlot{});
        merge_ht_mask_ = mcap - 1u;

        StreamCursor cur{merges_sv.data(), merges_sv.data() + merges_sv.size()};
        cur.skip_ws();
        if (cur.p >= cur.end || *cur.p != '[') throw std::runtime_error("tokenizer.json: merges must be an array");
        ++cur.p; // '['
        std::string a_buf, b_buf, line_buf, merged_buf;
        a_buf.reserve(64);
        b_buf.reserve(64);
        line_buf.reserve(128);
        merged_buf.reserve(128);
        int rank = 0;
        while (cur.p < cur.end) {
            cur.skip_ws();
            if (cur.p >= cur.end) throw std::runtime_error("tokenizer.json: unexpected EOF in merges");
            if (*cur.p == ']') break;
            std::string_view a, b;
            bool ok_pair = false;
            if (*cur.p == '[') {
                ++cur.p;
                cur.skip_ws();
                cur.parse_string_into(a_buf);
                cur.skip_ws();
                if (cur.p >= cur.end || *cur.p != ',') throw std::runtime_error("tokenizer.json: expected ',' in merge pair");
                ++cur.p;
                cur.skip_ws();
                cur.parse_string_into(b_buf);
                cur.skip_ws();
                if (cur.p >= cur.end || *cur.p != ']') throw std::runtime_error("tokenizer.json: expected ']' in merge pair");
                ++cur.p;
                a = a_buf;
                b = b_buf;
                ok_pair = true;
            } else if (*cur.p == '"') {
                cur.parse_string_into(line_buf);
                size_t sp = line_buf.find(' ');
                if (sp != std::string::npos) {
                    a = std::string_view(line_buf.data(), sp);
                    b = std::string_view(line_buf.data() + sp + 1, line_buf.size() - sp - 1);
                    ok_pair = true;
                }
            } else {
                (void)cur.skip_value();
            }

            if (ok_pair) {
                int ia = find_token_id(a);
                int ib = find_token_id(b);
                if (ia >= 0 && ib >= 0) {
                    merged_buf.clear();
                    merged_buf.append(a.data(), a.size());
                    merged_buf.append(b.data(), b.size());
                    int im = find_token_id(merged_buf);
                    if (im >= 0) {
                        uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(ia)) << 32) |
                                       static_cast<uint32_t>(ib);
                        size_t slot = static_cast<size_t>(hash_u64_mix(key)) & merge_ht_mask_;
                        while (true) {
                            uint64_t k = merge_ht_[slot].key;
                            if (k == UINT64_MAX) {
                                merge_ht_[slot] = MergeSlot{key, rank, im};
                                break;
                            }
                            if (k == key) break; // a repeated pair keeps its first (lowest) rank
                            slot = (slot + 1u) & merge_ht_mask_;
                        }
                    }
                }
            }
            ++rank;
            cur.skip_ws();
            if (cur.p < cur.end && *cur.p == ',') ++cur.p;
        }
    }

    for (int b = 0; b < 256; ++b) {
        byte_to_id_[b] = find_token_id(byte_to_utf8_[b]);
    }

    // Read from chat_template.jinja or tokenizer_config.json whether the template has reasoning effort
    // and preserve_thinking.
    if (arch_ != "inkling2") {
        std::string tpl;
        for (const char* rel : {"/chat_template.jinja", "/tokenizer-compat/chat_template.jinja"}) {
            try {
                tpl = read_file_to_string(model_dir + rel);
                if (!tpl.empty()) break;
            } catch (...) {}
        }
        if (tpl.empty()) {
            for (const char* rel : {"/tokenizer_config.json", "/tokenizer-compat/tokenizer_config.json"}) {
                try {
                    std::string raw = read_file_to_string(model_dir + rel);
                    Json tc = parse_json(raw);
                    if (tc.is_object() && tc.contains("chat_template") && tc["chat_template"].is_string()) {
                        tpl = tc["chat_template"].as_string();
                        if (!tpl.empty()) break;
                    }
                } catch (...) {}
            }
        }
        if (!tpl.empty()) {
            qwen_has_reasoning_effort_ = (tpl.find("Reasoning effort is set to") != std::string::npos);
            qwen_preserve_thinking_ = (tpl.find("preserve_thinking") != std::string::npos);
        }
    }

    malloc_zone_pressure_relief(nullptr, 0);
}

bool Tokenizer::is_special(int id) const {
    if (id < 0 || id >= static_cast<int>(id_to_span_.size())) return false;
    return special_ids_.find(id) != special_ids_.end();
}

struct Tokenizer::BpeScratch {
    static constexpr size_t kCacheSize = 8192;
    static constexpr size_t kCacheMask = kCacheSize - 1u;
    static constexpr size_t kMaxPieceBytes = 32;
    static constexpr size_t kMaxPieceIds = 6;

    struct alignas(64) PieceCacheSlot {
        uint32_t hash = 0;
        uint8_t byte_len = 0;
        uint8_t id_count = 0;
        uint16_t pad = 0;
        int32_t ids[kMaxPieceIds] = {};
        char bytes[kMaxPieceBytes] = {};
    };
    static_assert(sizeof(PieceCacheSlot) == 64, "PieceCacheSlot must fit in one 64B cache line");

    uint64_t owner_id = 0;
    std::vector<int> tok;
    std::vector<int32_t> prev;
    std::vector<int32_t> next;
    std::vector<uint64_t> heap;
    std::vector<int32_t> touched;
    std::vector<PieceCacheSlot> cache;
    size_t pieces_seen = 0;

    BpeScratch() {
        tok.reserve(128);
        prev.reserve(128);
        next.reserve(128);
        heap.reserve(128);
        touched.reserve(32);
    }

    void ensure_cache() {
        if (cache.empty()) {
            cache.resize(kCacheSize);
        }
    }
};

Tokenizer::BpeScratch& Tokenizer::acquire_tls_scratch() const {
    thread_local BpeScratch tls;
    if (tls.owner_id != instance_id_) {
        tls.owner_id = instance_id_;
        tls.pieces_seen = 0;
        for (auto& s : tls.cache) {
            s.byte_len = 0;
        }
    }
    return tls;
}

void Tokenizer::bpe_encode_piece_into(std::string_view raw_bytes, std::vector<int>& out, BpeScratch& scratch) const {
    const size_t raw_n = raw_bytes.size();
    if (raw_n == 0) return;
    if (raw_n == 1) {
        int id = byte_to_id_[static_cast<unsigned char>(raw_bytes[0])];
        if (id >= 0) out.push_back(id);
        return;
    }

    ++scratch.pieces_seen;
    const bool use_cache = (raw_n <= BpeScratch::kMaxPieceBytes) &&
                           (!scratch.cache.empty() || scratch.pieces_seen >= 16u);
    uint32_t piece_hash32 = 0;
    size_t cache_slot = 0;
    if (use_cache) {
        scratch.ensure_cache();
        const uint64_t piece_hash = hash_sv_fnv1a(raw_bytes);
        piece_hash32 = static_cast<uint32_t>(piece_hash ^ (piece_hash >> 32));
        cache_slot = static_cast<size_t>(hash_u64_mix(piece_hash)) & BpeScratch::kCacheMask;
        const auto& slot = scratch.cache[cache_slot];
        if (slot.byte_len == raw_n &&
            slot.hash == piece_hash32 &&
            std::memcmp(slot.bytes, raw_bytes.data(), raw_n) == 0) {
            out.insert(out.end(), slot.ids, slot.ids + slot.id_count);
            return;
        }
    }

    const size_t out_start = out.size();
    auto store_cache = [&](size_t start_pos) {
        if (!use_cache) return;
        const size_t n_ids = out.size() - start_pos;
        if (n_ids > BpeScratch::kMaxPieceIds) return;
        auto& slot = scratch.cache[cache_slot];
        slot.hash = piece_hash32;
        slot.byte_len = static_cast<uint8_t>(raw_n);
        slot.id_count = static_cast<uint8_t>(n_ids);
        std::memcpy(slot.bytes, raw_bytes.data(), raw_n);
        for (size_t k = 0; k < n_ids; ++k) {
            slot.ids[k] = out[start_pos + k];
        }
    };

    auto make_pair_key = [](int a, int b) -> uint64_t {
        return (static_cast<uint64_t>(static_cast<uint32_t>(a)) << 32) |
               static_cast<uint32_t>(b);
    };

    // Two-byte piece: one merge_ht_ probe, no scratch state.
    if (raw_n == 2) {
        const int id0 = byte_to_id_[static_cast<unsigned char>(raw_bytes[0])];
        const int id1 = byte_to_id_[static_cast<unsigned char>(raw_bytes[1])];
        if (id0 >= 0 && id1 >= 0) {
            const uint64_t mv = find_merge(make_pair_key(id0, id1));
            if (mv != UINT64_MAX) {
                out.push_back(static_cast<int>(static_cast<uint32_t>(mv)));
            } else {
                out.push_back(id0);
                out.push_back(id1);
            }
        } else {
            if (id0 >= 0) out.push_back(id0);
            if (id1 >= 0) out.push_back(id1);
        }
        store_cache(out_start);
        return;
    }

    // Short pieces (3..24 bytes) use stack arrays. The merge lookup of each adjacent pair is cached, and
    // after a merge only the pairs next to it are looked up again. Equal pairs merge left to right
    // without overlap, as in the general path below.
    constexpr size_t kSmallPieceMax = 24;
    if (raw_n <= kSmallPieceMax) {
        int ids[kSmallPieceMax];
        size_t len = 0;
        for (size_t i = 0; i < raw_n; ++i) {
            const int id = byte_to_id_[static_cast<unsigned char>(raw_bytes[i])];
            if (id >= 0) ids[len++] = id;
        }
        if (len <= 1) {
            if (len == 1) out.push_back(ids[0]);
            store_cache(out_start);
            return;
        }
        if (len == 2) {
            const uint64_t mv = find_merge(make_pair_key(ids[0], ids[1]));
            if (mv != UINT64_MAX) {
                out.push_back(static_cast<int>(static_cast<uint32_t>(mv)));
            } else {
                out.push_back(ids[0]);
                out.push_back(ids[1]);
            }
            store_cache(out_start);
            return;
        }

        uint64_t pair_val[kSmallPieceMax];
        for (size_t i = 0; i + 1 < len; ++i) {
            pair_val[i] = find_merge(make_pair_key(ids[i], ids[i + 1]));
        }

        while (len >= 2) {
            uint64_t best_val = UINT64_MAX;
            for (size_t i = 0; i + 1 < len; ++i) {
                if (pair_val[i] < best_val) best_val = pair_val[i];
            }
            if (best_val == UINT64_MAX) break;

            const int merged_id = static_cast<int>(static_cast<uint32_t>(best_val));
            size_t w = 0;
            uint32_t changed_mask = 0;
            for (size_t r = 0; r < len; ) {
                if (r + 1 < len && pair_val[r] == best_val) {
                    ids[w] = merged_id;
                    changed_mask |= (1u << w);
                    if (w > 0) changed_mask |= (1u << (w - 1u));
                    ++w;
                    r += 2;
                } else {
                    ids[w] = ids[r];
                    if (r + 1 < len) pair_val[w] = pair_val[r];
                    ++w;
                    ++r;
                }
            }
            len = w;
            if (len < 2) break;
            uint32_t mask = changed_mask & ((1u << (len - 1u)) - 1u);
            while (mask) {
                const unsigned idx = static_cast<unsigned>(__builtin_ctz(mask));
                mask &= mask - 1u;
                pair_val[idx] = find_merge(make_pair_key(ids[idx], ids[idx + 1u]));
            }
        }

        out.insert(out.end(), ids, ids + len);
        store_cache(out_start);
        return;
    }

    // Long pieces (> 24 bytes): O(N log N) BPE merge with a doubly linked array and a min-heap.
    auto& tok = scratch.tok;
    tok.clear();
    tok.reserve(raw_n);
    for (unsigned char b : raw_bytes) {
        int id = byte_to_id_[b];
        if (id >= 0) tok.push_back(id);
    }

    const size_t n = tok.size();
    if (n <= 1) {
        if (n == 1) out.push_back(tok[0]);
        store_cache(out_start);
        return;
    }

    auto& prev = scratch.prev;
    auto& next = scratch.next;
    prev.resize(n);
    next.resize(n);
    for (size_t i = 0; i < n; ++i) {
        prev[i] = static_cast<int32_t>(i) - 1;
        next[i] = (i + 1 < n) ? static_cast<int32_t>(i + 1) : -1;
    }

    auto make_heap_item = [](int rank, int32_t pos) -> uint64_t {
        return (static_cast<uint64_t>(static_cast<uint32_t>(rank)) << 32) |
               static_cast<uint32_t>(pos);
    };

    auto& heap = scratch.heap;
    heap.clear();
    heap.reserve(n);
    for (size_t i = 0; i + 1 < n; ++i) {
        const uint64_t mv = find_merge(make_pair_key(tok[i], tok[i + 1]));
        if (mv != UINT64_MAX) {
            const int r = static_cast<int>(static_cast<uint32_t>(mv >> 32));
            heap.push_back(make_heap_item(r, static_cast<int32_t>(i)));
        }
    }
    if (heap.empty()) {
        out.insert(out.end(), tok.begin(), tok.end());
        store_cache(out_start);
        return;
    }
    std::make_heap(heap.begin(), heap.end(), std::greater<uint64_t>{});

    auto heap_pop = [&]() -> uint64_t {
        std::pop_heap(heap.begin(), heap.end(), std::greater<uint64_t>{});
        uint64_t top = heap.back();
        heap.pop_back();
        return top;
    };
    auto heap_push = [&](uint64_t item) {
        heap.push_back(item);
        std::push_heap(heap.begin(), heap.end(), std::greater<uint64_t>{});
    };

    auto& touched = scratch.touched;

    while (!heap.empty()) {
        const uint64_t item = heap_pop();
        const int best_rank = static_cast<int>(static_cast<uint32_t>(item >> 32));
        const int32_t u0 = static_cast<int32_t>(static_cast<uint32_t>(item));
        const int32_t v0 = next[u0];
        if (v0 < 0) continue;
        const int left_id = tok[u0];
        const int right_id = tok[v0];
        const uint64_t mv = find_merge(make_pair_key(left_id, right_id));
        if (mv == UINT64_MAX || static_cast<int>(static_cast<uint32_t>(mv >> 32)) != best_rank) continue;
        const int merged_id = static_cast<int>(static_cast<uint32_t>(mv));

        touched.clear();
        auto merge_at = [&](int32_t u) {
            const int32_t r = next[u];
            if (r < 0 || tok[u] != left_id || tok[r] != right_id) return;
            tok[u] = merged_id;
            const int32_t rn = next[r];
            next[u] = rn;
            if (rn >= 0) prev[rn] = u;
            next[r] = -2; // marks the consumed right node dead, so "X X X" merges left to right without overlap
            touched.push_back(u);
        };
        merge_at(u0);

        // Merge every remaining occurrence of the same rank, in left-to-right order.
        while (!heap.empty() && static_cast<int>(static_cast<uint32_t>(heap.front() >> 32)) == best_rank) {
            const uint64_t eq = heap_pop();
            const int32_t u = static_cast<int32_t>(static_cast<uint32_t>(eq));
            merge_at(u);
        }

        int32_t prev_touched = -1;
        for (int32_t u : touched) {
            if (next[u] == -2) continue;
            const int32_t p = prev[u];
            if (p >= 0 && p != prev_touched) {
                const uint64_t mvp = find_merge(make_pair_key(tok[p], tok[u]));
                if (mvp != UINT64_MAX) {
                    heap_push(make_heap_item(static_cast<int>(static_cast<uint32_t>(mvp >> 32)), p));
                }
            }
            const int32_t nx = next[u];
            if (nx >= 0) {
                const uint64_t mvn = find_merge(make_pair_key(tok[u], tok[nx]));
                if (mvn != UINT64_MAX) {
                    heap_push(make_heap_item(static_cast<int>(static_cast<uint32_t>(mvn >> 32)), u));
                }
            }
            prev_touched = u;
        }
    }

    for (int32_t cur = 0; cur >= 0; cur = next[cur]) {
        out.push_back(tok[cur]);
    }
    store_cache(out_start);
}

static std::string nsstring_to_utf8(NSString* s) {
    if (!s || s.length == 0) return {};
    NSData* d = [s dataUsingEncoding:NSUTF8StringEncoding];
    if (!d || d.length == 0) return {};
    return std::string(static_cast<const char*>(d.bytes), d.length);
}

// Converts a UTF-8 buffer to an NSString and keeps leading U+FEFF BOMs. On macOS both
// NSString initWithBytes:...NSUTF8StringEncoding and CFStringCreateWithBytes(..., false) strip a leading
// 0xEF 0xBB 0xBF, so the BOMs are rebuilt from unichar 0xFEFF, which is preserved.
static NSString* utf8_bytes_to_nsstring_exact(const char* data, size_t len) {
    if (len == 0) return @"";
    const auto* u = reinterpret_cast<const unsigned char*>(data);
    size_t n_bom = 0;
    while (n_bom * 3u + 3u <= len &&
           u[n_bom * 3u] == 0xEFu && u[n_bom * 3u + 1u] == 0xBBu && u[n_bom * 3u + 2u] == 0xBFu) {
        ++n_bom;
    }
    const size_t tail_off = n_bom * 3u;
    const size_t tail_len = len - tail_off;
    NSString* tail_ns = @"";
    if (tail_len > 0) {
        CFStringRef cf = CFStringCreateWithBytes(
            kCFAllocatorDefault,
            u + tail_off,
            static_cast<CFIndex>(tail_len),
            kCFStringEncodingUTF8,
            /*isExternalRepresentation=*/false);
        if (!cf) return nil;
        tail_ns = (__bridge_transfer NSString*)cf;
    }
    if (n_bom == 0) return tail_ns;
    std::vector<unichar> boms(n_bom, static_cast<unichar>(0xFEFFu));
    NSString* bom_ns = [[NSString alloc] initWithCharacters:boms.data() length:static_cast<NSUInteger>(n_bom)];
    return (tail_len > 0) ? [bom_ns stringByAppendingString:tail_ns] : bom_ns;
}

// Length of the valid RFC 3629 UTF-8 sequence starting at p[0], or 0 if it is invalid.
static size_t valid_utf8_seq_len(const unsigned char* p, size_t avail) {
    if (avail == 0) return 0;
    unsigned char b0 = p[0];
    if (b0 < 0x80u) return 1;
    size_t need = 0;
    unsigned char b1_lo = 0x80u, b1_hi = 0xBFu;
    if (b0 >= 0xC2u && b0 <= 0xDFu) {
        need = 2;
    } else if (b0 == 0xE0u) {
        need = 3; b1_lo = 0xA0u; b1_hi = 0xBFu;
    } else if ((b0 >= 0xE1u && b0 <= 0xECu) || (b0 >= 0xEEu && b0 <= 0xEFu)) {
        need = 3;
    } else if (b0 == 0xEDu) {
        need = 3; b1_lo = 0x80u; b1_hi = 0x9Fu;
    } else if (b0 == 0xF0u) {
        need = 4; b1_lo = 0x90u; b1_hi = 0xBFu;
    } else if (b0 >= 0xF1u && b0 <= 0xF3u) {
        need = 4;
    } else if (b0 == 0xF4u) {
        need = 4; b1_lo = 0x80u; b1_hi = 0x8Fu;
    } else {
        return 0;
    }
    if (avail < need) return 0;
    for (size_t k = 1; k < need; ++k) {
        unsigned char bk = p[k];
        unsigned char lo = (k == 1) ? b1_lo : 0x80u;
        unsigned char hi = (k == 1) ? b1_hi : 0xBFu;
        if (bk < lo || bk > hi) return 0;
    }
    return need;
}

void Tokenizer::encode_ordinary_with_scratch(
    std::string_view text,
    std::vector<int>& out,
    BpeScratch& scratch,
    const std::vector<size_t>* mark_byte_offsets,
    std::vector<size_t>* out_mark_tok_offsets
) const {
    const bool has_marks = (mark_byte_offsets != nullptr && out_mark_tok_offsets != nullptr && !mark_byte_offsets->empty());
    if (has_marks) {
        out_mark_tok_offsets->assign(mark_byte_offsets->size(), out.size());
    }
    if (text.empty()) return;

    const unsigned char* raw = reinterpret_cast<const unsigned char*>(text.data());
    const size_t n = text.size();

    // Find the end of the ASCII prefix, eight bytes at a time.
    size_t first_non_ascii = 0;
    while (first_non_ascii + 8u <= n) {
        uint64_t w = 0;
        std::memcpy(&w, raw + first_non_ascii, 8u);
        if (w & 0x8080808080808080ULL) break;
        first_non_ascii += 8u;
    }
    while (first_non_ascii < n && raw[first_non_ascii] < 0x80u) {
        ++first_non_ascii;
    }
    const bool all_ascii = (first_non_ascii == n);

    const size_t* mb_ptr = has_marks ? mark_byte_offsets->data() : nullptr;
    const size_t n_marks = has_marks ? mark_byte_offsets->size() : 0u;
    size_t* mt_ptr = has_marks ? out_mark_tok_offsets->data() : nullptr;

    // C++ UTF-8 pre-tokenizer for the known patterns (Qwen3.5/3.8, Qwen2, cl100k, Inkling2/o200k).
    // It uses no NSRegularExpression and no NSString.
    if (fast_pretok_ != FastPreTok::NONE) {
        auto run_native_utf8 = [&](bool pure_ascii, std::string_view sv,
                                   const size_t* sub_marks, size_t n_sub_marks, size_t* sub_toks) {
            const unsigned char* sptr = reinterpret_cast<const unsigned char*>(sv.data());
            const size_t slen = sv.size();
            auto dispatch = [&](auto&& emit) {
                if (pure_ascii) {
                    switch (fast_pretok_) {
                        case FastPreTok::QWEN35: scan_qwen_utf8<true, true, 1>(sptr, slen, emit); break;
                        case FastPreTok::QWEN2:  scan_qwen_utf8<true, false, 1>(sptr, slen, emit); break;
                        case FastPreTok::CL100K: scan_qwen_utf8<true, false, 3>(sptr, slen, emit); break;
                        case FastPreTok::O200K:  scan_o200k_utf8<true>(sptr, slen, emit); break;
                        default: break;
                    }
                } else {
                    switch (fast_pretok_) {
                        case FastPreTok::QWEN35: scan_qwen_utf8<false, true, 1>(sptr, slen, emit); break;
                        case FastPreTok::QWEN2:  scan_qwen_utf8<false, false, 1>(sptr, slen, emit); break;
                        case FastPreTok::CL100K: scan_qwen_utf8<false, false, 3>(sptr, slen, emit); break;
                        case FastPreTok::O200K:  scan_o200k_utf8<false>(sptr, slen, emit); break;
                        default: break;
                    }
                }
            };
            if (n_sub_marks == 0) {
                dispatch([&](size_t p_start, size_t p_end) {
                    if (p_end > p_start) {
                        bpe_encode_piece_into(std::string_view(sv.data() + p_start, p_end - p_start), out, scratch);
                    }
                });
            } else {
                size_t mi = 0;
                dispatch([&](size_t p_start, size_t p_end) {
                    if (p_end <= p_start) return;
                    while (mi < n_sub_marks && sub_marks[mi] <= p_start) {
                        sub_toks[mi++] = out.size();
                    }
                    const size_t tok_before = out.size();
                    bpe_encode_piece_into(std::string_view(sv.data() + p_start, p_end - p_start), out, scratch);
                    while (mi < n_sub_marks && sub_marks[mi] < p_end) {
                        sub_toks[mi++] = tok_before;
                    }
                    while (mi < n_sub_marks && sub_marks[mi] == p_end) {
                        sub_toks[mi++] = out.size();
                    }
                });
                while (mi < n_sub_marks) {
                    sub_toks[mi++] = out.size();
                }
            }
        };

        if (all_ascii) {
            run_native_utf8(true, text, mb_ptr, n_marks, mt_ptr);
            return;
        }

        auto encode_raw_chunks = [&](std::string_view sv, size_t base_off,
                                     const size_t* marks, size_t m_lo, size_t m_hi, size_t* toks) {
            constexpr size_t kMaxRawPieceBytes = 4096;
            size_t mk = m_lo;
            for (size_t off = 0; off < sv.size(); off += kMaxRawPieceBytes) {
                const size_t chunk_len = std::min(kMaxRawPieceBytes, sv.size() - off);
                const size_t abs_start = base_off + off;
                const size_t abs_end = abs_start + chunk_len;
                while (mk < m_hi && marks[mk] <= abs_start) toks[mk++] = out.size();
                const size_t tok_before = out.size();
                bpe_encode_piece_into(sv.substr(off, chunk_len), out, scratch);
                while (mk < m_hi && marks[mk] < abs_end) toks[mk++] = tok_before;
                while (mk < m_hi && marks[mk] == abs_end) toks[mk++] = out.size();
            }
            while (mk < m_hi) toks[mk++] = out.size();
        };

        auto encode_valid_utf8_nfc = [&](std::string_view raw_u8,
                                         const size_t* sub_marks, size_t n_sub_marks, size_t* sub_toks) {
            std::string norm_u8;
            std::vector<size_t> nfc_marks;
            nfc_normalize_utf8_with_marks(raw_u8, norm_u8, sub_marks, n_sub_marks, nfc_marks);
            run_native_utf8(false, norm_u8, nfc_marks.data(), n_sub_marks, sub_toks);
        };

        // One pass from first_non_ascii validates the UTF-8 and looks for NFC-unsafe code points.
        bool valid_utf8 = true;
        bool needs_nfc = false;
        for (size_t i = first_non_ascii; i < n; ) {
            const unsigned char b0 = raw[i];
            if (b0 < 0x80u) {
                ++i;
                continue;
            }
            const size_t sl = valid_utf8_seq_len(raw + i, n - i);
            if (sl == 0) {
                valid_utf8 = false;
                break;
            }
            if (use_nfc_ && !needs_nfc) {
                uint32_t cp;
                if (sl == 2) {
                    cp = (static_cast<uint32_t>(b0 & 0x1Fu) << 6) | static_cast<uint32_t>(raw[i + 1] & 0x3Fu);
                } else if (sl == 3) {
                    cp = (static_cast<uint32_t>(b0 & 0x0Fu) << 12) |
                         (static_cast<uint32_t>(raw[i + 1] & 0x3Fu) << 6) |
                         static_cast<uint32_t>(raw[i + 2] & 0x3Fu);
                } else {
                    cp = (static_cast<uint32_t>(b0 & 0x07u) << 18) |
                         (static_cast<uint32_t>(raw[i + 1] & 0x3Fu) << 12) |
                         (static_cast<uint32_t>(raw[i + 2] & 0x3Fu) << 6) |
                         static_cast<uint32_t>(raw[i + 3] & 0x3Fu);
                }
                if (classify_non_ascii_cp(cp) & CF_NFC_UNSAFE) {
                    needs_nfc = true;
                }
            }
            i += sl;
        }

        if (valid_utf8) {
            if (!needs_nfc) {
                run_native_utf8(false, text, mb_ptr, n_marks, mt_ptr);
            } else {
                encode_valid_utf8_nfc(text, mb_ptr, n_marks, mt_ptr);
            }
            return;
        }

        // The input has invalid UTF-8 bytes. Split it into maximal valid runs (scanner, NFC per run) and invalid
        // byte runs (ByteLevel BPE in chunks), so the valid text around them is tokenized as usual.
        size_t mi = 0;
        std::vector<size_t> local_marks;
        size_t i = 0;
        while (i < n) {
            const size_t run_start = i;
            bool run_all_ascii = true;
            bool run_needs_nfc = false;
            while (i < n) {
                const unsigned char b0 = raw[i];
                if (b0 < 0x80u) {
                    ++i;
                    continue;
                }
                const size_t sl = valid_utf8_seq_len(raw + i, n - i);
                if (sl == 0) break;
                run_all_ascii = false;
                if (use_nfc_ && !run_needs_nfc) {
                    uint32_t cp;
                    if (sl == 2) {
                        cp = (static_cast<uint32_t>(b0 & 0x1Fu) << 6) | static_cast<uint32_t>(raw[i + 1] & 0x3Fu);
                    } else if (sl == 3) {
                        cp = (static_cast<uint32_t>(b0 & 0x0Fu) << 12) |
                             (static_cast<uint32_t>(raw[i + 1] & 0x3Fu) << 6) |
                             static_cast<uint32_t>(raw[i + 2] & 0x3Fu);
                    } else {
                        cp = (static_cast<uint32_t>(b0 & 0x07u) << 18) |
                             (static_cast<uint32_t>(raw[i + 1] & 0x3Fu) << 12) |
                             (static_cast<uint32_t>(raw[i + 2] & 0x3Fu) << 6) |
                             static_cast<uint32_t>(raw[i + 3] & 0x3Fu);
                    }
                    if (classify_non_ascii_cp(cp) & CF_NFC_UNSAFE) {
                        run_needs_nfc = true;
                    }
                }
                i += sl;
            }
            while (mi < n_marks && mb_ptr[mi] <= run_start) {
                mt_ptr[mi++] = out.size();
            }
            if (i > run_start) {
                const size_t m_lo = mi;
                while (mi < n_marks && mb_ptr[mi] <= i) ++mi;
                const size_t m_cnt = mi - m_lo;
                local_marks.resize(m_cnt);
                for (size_t k = 0; k < m_cnt; ++k) local_marks[k] = mb_ptr[m_lo + k] - run_start;
                const std::string_view sub = text.substr(run_start, i - run_start);
                if (run_needs_nfc) {
                    encode_valid_utf8_nfc(sub, local_marks.data(), m_cnt, mt_ptr + m_lo);
                } else {
                    run_native_utf8(run_all_ascii, sub, local_marks.data(), m_cnt, mt_ptr + m_lo);
                }
            }
            const size_t bad_start = i;
            while (i < n && valid_utf8_seq_len(raw + i, n - i) == 0) {
                ++i;
            }
            while (mi < n_marks && mb_ptr[mi] <= bad_start) {
                mt_ptr[mi++] = out.size();
            }
            if (i > bad_start) {
                const size_t m_lo = mi;
                while (mi < n_marks && mb_ptr[mi] <= i) ++mi;
                encode_raw_chunks(text.substr(bad_start, i - bad_start), bad_start, mb_ptr, m_lo, mi, mt_ptr);
            }
        }
        while (mi < n_marks) {
            mt_ptr[mi++] = out.size();
        }
        return;
    }

    if (all_ascii && !regex_handle_) {
        const size_t tok_before = out.size();
        bpe_encode_piece_into(text, out, scratch);
        if (has_marks) {
            for (size_t k = 0; k < mark_byte_offsets->size(); ++k) {
                (*out_mark_tok_offsets)[k] = ((*mark_byte_offsets)[k] >= text.size()) ? out.size() : tok_before;
            }
        }
        return;
    }

    std::vector<int>* out_p = &out;
    BpeScratch* scratch_p = &scratch;
    const Tokenizer* self = this;

    auto encode_ns_general = [&](NSString* ns, std::string_view raw_u8,
                                 const size_t* sub_marks, size_t n_sub_marks, size_t* sub_toks) {
        if (use_nfc_) {
            ns = [ns precomposedStringWithCanonicalMapping];
        }
        if (!regex_handle_) {
            const size_t tok_before = out.size();
            std::string norm = nsstring_to_utf8(ns);
            if (!norm.empty()) {
                bpe_encode_piece_into(norm, out, scratch);
            }
            for (size_t k = 0; k < n_sub_marks; ++k) {
                sub_toks[k] = (sub_marks[k] >= raw_u8.size()) ? out.size() : tok_before;
            }
            return;
        }

        std::vector<size_t> mark_u16;
        if (n_sub_marks > 0) {
            mark_u16.resize(n_sub_marks);
            size_t prev_b = SIZE_MAX;
            size_t prev_u16 = 0;
            const size_t ns_len = static_cast<size_t>(ns.length);
            for (size_t k = 0; k < n_sub_marks; ++k) {
                const size_t b = sub_marks[k];
                if (b == prev_b) {
                    mark_u16[k] = prev_u16;
                } else if (b == 0) {
                    prev_b = 0;
                    prev_u16 = 0;
                    mark_u16[k] = 0;
                } else if (b >= raw_u8.size()) {
                    prev_b = b;
                    prev_u16 = ns_len;
                    mark_u16[k] = ns_len;
                } else {
                    NSString* pfx = utf8_bytes_to_nsstring_exact(raw_u8.data(), b);
                    if (pfx && use_nfc_) {
                        pfx = [pfx precomposedStringWithCanonicalMapping];
                    }
                    size_t u16 = pfx ? static_cast<size_t>(pfx.length) : prev_u16;
                    if (u16 < prev_u16) u16 = prev_u16;
                    if (u16 > ns_len) u16 = ns_len;
                    prev_b = b;
                    prev_u16 = u16;
                    mark_u16[k] = u16;
                }
            }
        }

        NSRegularExpression* re = (__bridge NSRegularExpression*)regex_handle_;
        const size_t* mu_ptr = mark_u16.data();
        size_t* st_ptr = sub_toks;
        __block size_t mi = 0;

        auto encode_range = [ns, out_p, scratch_p, self, mu_ptr, n_sub_marks, st_ptr](NSRange r, size_t& mi_ref) {
            if (r.length == 0) return;
            const size_t p_start = static_cast<size_t>(r.location);
            const size_t p_end = p_start + static_cast<size_t>(r.length);
            while (mi_ref < n_sub_marks && mu_ptr[mi_ref] <= p_start) {
                st_ptr[mi_ref++] = out_p->size();
            }
            const size_t tok_before = out_p->size();
            bool encoded_stack = false;
            if (r.length <= 64) {
                char stack_u8[256];
                NSUInteger used = 0;
                NSRange rem = NSMakeRange(0, 0);
                if ([ns getBytes:stack_u8
                       maxLength:sizeof(stack_u8)
                      usedLength:&used
                        encoding:NSUTF8StringEncoding
                         options:0
                           range:r
                  remainingRange:&rem] &&
                    rem.length == 0) {
                    if (used > 0) {
                        self->bpe_encode_piece_into(std::string_view(stack_u8, used), *out_p, *scratch_p);
                    }
                    encoded_stack = true;
                }
            }
            if (!encoded_stack) {
                std::string u8 = nsstring_to_utf8([ns substringWithRange:r]);
                if (!u8.empty()) {
                    self->bpe_encode_piece_into(u8, *out_p, *scratch_p);
                }
            }
            while (mi_ref < n_sub_marks && mu_ptr[mi_ref] < p_end) {
                st_ptr[mi_ref++] = tok_before;
            }
            while (mi_ref < n_sub_marks && mu_ptr[mi_ref] == p_end) {
                st_ptr[mi_ref++] = out_p->size();
            }
        };

        __block NSUInteger cursor = 0;
        [re enumerateMatchesInString:ns
                             options:0
                               range:NSMakeRange(0, ns.length)
                          usingBlock:^(NSTextCheckingResult* m, NSMatchingFlags flags, BOOL* stop) {
            (void)flags;
            (void)stop;
            if (!m) return;
            const NSRange mr = m.range;
            if (mr.location == NSNotFound) return;
            if (mr.location > cursor) {
                encode_range(NSMakeRange(cursor, mr.location - cursor), mi);
            }
            if (mr.length > 0) {
                encode_range(mr, mi);
            }
            cursor = mr.location + mr.length;
        }];
        if (cursor < ns.length) {
            encode_range(NSMakeRange(cursor, ns.length - cursor), mi);
        }
        while (mi < n_sub_marks) {
            st_ptr[mi++] = out.size();
        }
    };

    @autoreleasepool {
        if (all_ascii) {
            NSString* ns = [[NSString alloc] initWithBytesNoCopy:const_cast<char*>(text.data())
                                                          length:text.size()
                                                        encoding:NSASCIIStringEncoding
                                                    freeWhenDone:NO];
            if (ns && ns.length == text.size()) {
                NSRegularExpression* re = (__bridge NSRegularExpression*)regex_handle_;
                const char* base = text.data();
                __block size_t mi = 0;

                auto encode_ascii_span = [base, out_p, scratch_p, self, mb_ptr, n_marks, mt_ptr](size_t p_start, size_t p_len, size_t& mi_ref) {
                    if (p_len == 0) return;
                    const size_t p_end = p_start + p_len;
                    while (mi_ref < n_marks && mb_ptr[mi_ref] <= p_start) {
                        mt_ptr[mi_ref++] = out_p->size();
                    }
                    const size_t tok_before = out_p->size();
                    self->bpe_encode_piece_into(std::string_view(base + p_start, p_len), *out_p, *scratch_p);
                    while (mi_ref < n_marks && mb_ptr[mi_ref] < p_end) {
                        mt_ptr[mi_ref++] = tok_before;
                    }
                    while (mi_ref < n_marks && mb_ptr[mi_ref] == p_end) {
                        mt_ptr[mi_ref++] = out_p->size();
                    }
                };

                __block NSUInteger cursor = 0;
                [re enumerateMatchesInString:ns
                                     options:0
                                       range:NSMakeRange(0, ns.length)
                                  usingBlock:^(NSTextCheckingResult* m, NSMatchingFlags flags, BOOL* stop) {
                    (void)flags;
                    (void)stop;
                    if (!m) return;
                    const NSRange mr = m.range;
                    if (mr.location == NSNotFound) return;
                    if (mr.location > cursor) {
                        encode_ascii_span(static_cast<size_t>(cursor), static_cast<size_t>(mr.location - cursor), mi);
                    }
                    if (mr.length > 0) {
                        encode_ascii_span(static_cast<size_t>(mr.location), static_cast<size_t>(mr.length), mi);
                    }
                    cursor = mr.location + mr.length;
                }];
                if (cursor < ns.length) {
                    encode_ascii_span(static_cast<size_t>(cursor), static_cast<size_t>(ns.length - cursor), mi);
                }
                while (mi < n_marks) {
                    mt_ptr[mi++] = out.size();
                }
                return;
            }
        }

        NSString* ns = utf8_bytes_to_nsstring_exact(text.data(), text.size());
        if (ns) {
            encode_ns_general(ns, text, mb_ptr, n_marks, mt_ptr);
            return;
        }

        // The input has invalid UTF-8 bytes (NSRegularExpression path).
        size_t mi = 0;
        std::vector<size_t> local_marks;
        size_t i = 0;
        while (i < n) {
            size_t run_start = i;
            while (i < n) {
                size_t sl = valid_utf8_seq_len(raw + i, n - i);
                if (sl == 0) break;
                i += sl;
            }
            while (mi < n_marks && mb_ptr[mi] <= run_start) {
                mt_ptr[mi++] = out.size();
            }
            if (i > run_start) {
                const size_t m_lo = mi;
                while (mi < n_marks && mb_ptr[mi] <= i) ++mi;
                const size_t m_cnt = mi - m_lo;
                NSString* sub_ns = utf8_bytes_to_nsstring_exact(text.data() + run_start, i - run_start);
                if (sub_ns) {
                    local_marks.resize(m_cnt);
                    for (size_t k = 0; k < m_cnt; ++k) local_marks[k] = mb_ptr[m_lo + k] - run_start;
                    encode_ns_general(sub_ns, text.substr(run_start, i - run_start),
                                      local_marks.data(), m_cnt, mt_ptr + m_lo);
                } else {
                    constexpr size_t kMaxRawPieceBytes = 4096;
                    size_t mk = m_lo;
                    for (size_t off = run_start; off < i; off += kMaxRawPieceBytes) {
                        size_t chunk_len = std::min(kMaxRawPieceBytes, i - off);
                        const size_t c_end = off + chunk_len;
                        while (mk < mi && mb_ptr[mk] <= off) mt_ptr[mk++] = out.size();
                        const size_t tok_before = out.size();
                        bpe_encode_piece_into(text.substr(off, chunk_len), out, scratch);
                        while (mk < mi && mb_ptr[mk] < c_end) mt_ptr[mk++] = tok_before;
                        while (mk < mi && mb_ptr[mk] == c_end) mt_ptr[mk++] = out.size();
                    }
                    while (mk < mi) mt_ptr[mk++] = out.size();
                }
            }
            size_t bad_start = i;
            while (i < n && valid_utf8_seq_len(raw + i, n - i) == 0) {
                ++i;
            }
            while (mi < n_marks && mb_ptr[mi] <= bad_start) {
                mt_ptr[mi++] = out.size();
            }
            if (i > bad_start) {
                const size_t m_lo = mi;
                while (mi < n_marks && mb_ptr[mi] <= i) ++mi;
                constexpr size_t kMaxRawPieceBytes = 4096;
                size_t mk = m_lo;
                for (size_t off = bad_start; off < i; off += kMaxRawPieceBytes) {
                    size_t chunk_len = std::min(kMaxRawPieceBytes, i - off);
                    const size_t c_end = off + chunk_len;
                    while (mk < mi && mb_ptr[mk] <= off) mt_ptr[mk++] = out.size();
                    const size_t tok_before = out.size();
                    bpe_encode_piece_into(text.substr(off, chunk_len), out, scratch);
                    while (mk < mi && mb_ptr[mk] < c_end) mt_ptr[mk++] = tok_before;
                    while (mk < mi && mb_ptr[mk] == c_end) mt_ptr[mk++] = out.size();
                }
                while (mk < mi) mt_ptr[mk++] = out.size();
            }
        }
        while (mi < n_marks) {
            mt_ptr[mi++] = out.size();
        }
    }
}

std::vector<int> Tokenizer::encode(const std::string& text, bool parse_special) const {
    std::vector<int> out;
    out.reserve(text.size() / 4u + 8u);
    BpeScratch& scratch = acquire_tls_scratch();
    if (!parse_special || added_tokens_sorted_.empty()) {
        encode_ordinary_with_scratch(text, out, scratch);
        return out;
    }

    size_t pos = 0;
    size_t plain_start = 0;
    while (pos < text.size()) {
        bool matched = false;
        const unsigned char ch0 = static_cast<unsigned char>(text[pos]);
        if (added_first_byte_[ch0]) {
            for (const auto& [sp, sp_id] : added_by_first_byte_[ch0]) {
                if (pos + sp.size() <= text.size() &&
                    text.compare(pos, sp.size(), sp) == 0) {
                    if (pos > plain_start) {
                        encode_ordinary_with_scratch(
                            std::string_view(text.data() + plain_start, pos - plain_start), out, scratch);
                    }
                    out.push_back(sp_id);
                    pos += sp.size();
                    plain_start = pos;
                    matched = true;
                    break;
                }
            }
        }
        if (!matched) ++pos;
    }
    if (plain_start < text.size()) {
        encode_ordinary_with_scratch(
            std::string_view(text.data() + plain_start, text.size() - plain_start), out, scratch);
    }
    return out;
}

std::string Tokenizer::decode_token(int id, bool skip_special) const {
    if (id < 0 || id >= static_cast<int>(id_to_span_.size())) return "";
    std::string_view tok = token_sv(id);
    if (special_ids_.find(id) != special_ids_.end()) {
        return skip_special ? "" : std::string(tok);
    }
    if (added_ids_.find(id) != added_ids_.end()) {
        // An added token that is not special (e.g. <think>, <tool_call>, <|fim_prefix|>) is kept with skip_special.
        return std::string(tok);
    }

    // Map ByteLevel characters back to raw bytes through cp_to_byte_.
    std::string out;
    out.reserve(tok.size());
    size_t i = 0;
    const size_t n = tok.size();
    while (i < n) {
        unsigned char c = static_cast<unsigned char>(tok[i]);
        size_t len = 1;
        uint32_t cp = c;
        bool valid = (c < 0x80u);
        if ((c & 0xE0u) == 0xC0u && i + 2 <= n) {
            unsigned char b1 = static_cast<unsigned char>(tok[i + 1]);
            len = 2;
            if ((b1 & 0xC0u) == 0x80u) {
                cp = ((static_cast<uint32_t>(c & 0x1Fu) << 6) | (b1 & 0x3Fu));
                valid = (cp >= 0x80u);
            }
        } else if ((c & 0xF0u) == 0xE0u && i + 3 <= n) {
            len = 3;
            valid = false; // ByteLevel maps no byte to U+0800 or above
        } else if ((c & 0xF8u) == 0xF0u && i + 4 <= n) {
            len = 4;
            valid = false;
        }
        if (valid && cp < 512u && cp_to_byte_[cp] >= 0) {
            out.push_back(static_cast<char>(cp_to_byte_[cp]));
        } else {
            out.append(tok.data() + i, len);
        }
        i += len;
    }
    return out;
}

std::string Tokenizer::decode(const std::vector<int>& ids, bool skip_special) const {
    std::string out;
    for (int id : ids) out += decode_token(id, skip_special);
    return out;
}


} // namespace mi
