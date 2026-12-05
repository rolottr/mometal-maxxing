// Qwen4-35B-A3B whole-model checks of the default setup (ANE prefill and MTP) against the GPU-only model without the MTP
// head. One mode per run:
//   turns    a short MTP-decoded turn (p_chat) whose last draft round was rejected, or fully accepted, then a turn of
//            1001 or 1024 tokens (one ANE pair), 24 more tokens of MTP decode and 16 teacher-forced steps; the whole
//            sequence must repeat bit for bit after reset(). The ANE model without the MTP head (the same prefill path)
//            and the GPU-only model are fed the same tokens: the long turn's logits and the teacher-forced logits must
//            agree (median KL, positions above 0.3 nats, top-1), and so must the MTP tokens with their argmax; against
//            the GPU-only model, as closely as the ANE model without MTP does.
//   pairs    ANE prefill of 1001, 1024, 1025 and 1537 tokens (odd and even chunk pairs): the logits of every position
//            (MOMETAL_QWEN4_DUMP) repeat bit for bit, and their KL against the GPU-only prefill stays small at every
//            position (the rows on both sides of the pair's split are reported).
//   mtphead  GPU prefill of 4096 and 8192 tokens (two and four 2048-row chunks), and ANE prefill of 4396 tokens (a pair,
//            then a 300-row GPU chunk), with and without the MTP head: the argmax of every position, the logits of the last
//            64 positions and of 8 decode steps after are bitwise equal across the head and across repeats.
//   abort    MOMETAL_QWEN4_TEST_THROW=<layer> makes a call fail part-way (an ANE pair with an MTP verify pending, at its
//            first layer and at layer 20; a 300-row GPU chunk; an MTP round; a one-token step): the exception reaches the
//            caller, no encoder is left open (Metal would abort the process), the model is at position 0, and the same
//            sequence run afterwards matches one that never failed bit for bit.
// Loads the whole model, one instance at a time. The MTP head comes from MOMETAL_QWEN4_MTP or Qwen4Model::find_mtp, the
// ANE packs from MOMETAL_QWEN4_ANE or the default cache directory (checked with verify_ane_linear_packs); a mode that
// needs a missing one fails. Dumps go to a temporary directory (up to about 8 GB at once for `pairs`) and are removed.
//
// Run: build/test_qwen4_model MODE MODEL_DIR REFDUMP_F32_DIR [QSA_REF_DIR]
// tests/qwen4_ref_test.sh passes them from MOMETAL_QWEN4_REF and MOMETAL_QWEN4_QSA_REF (n4096_tokens.i32 and
// n8192_tokens.i32 from there; without it the long prompts repeat p_1900).
#import <Foundation/Foundation.h>

#include "ane_builder.hpp"
#include "metal_ctx.hpp"
#include "qwen4.hpp"

#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace {

namespace fs = std::filesystem;

int g_fail = 0;

void check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    std::fflush(stdout);
    if (!ok) ++g_fail;
}

std::string fmt(const char* f, ...) __attribute__((format(printf, 1, 2)));
std::string fmt(const char* f, ...) {
    char buf[512];
    va_list ap;
    va_start(ap, f);
    std::vsnprintf(buf, sizeof(buf), f, ap);
    va_end(ap);
    return buf;
}

std::vector<int> read_i32(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("cannot open " + path);
    const std::streamsize n = f.tellg();
    std::vector<int> v(static_cast<size_t>(n / 4));
    f.seekg(0);
    f.read(reinterpret_cast<char*>(v.data()), n);
    return v;
}

// A read-only mapping of a whole file.
struct Mapped {
    const uint8_t* p = nullptr;
    size_t n = 0;
    explicit Mapped(const std::string& path) {
        const int fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) throw std::runtime_error("cannot open " + path);
        struct stat st{};
        ::fstat(fd, &st);
        n = static_cast<size_t>(st.st_size);
        if (n > 0) {
            void* m = ::mmap(nullptr, n, PROT_READ, MAP_PRIVATE, fd, 0);
            if (m == MAP_FAILED) {
                ::close(fd);
                throw std::runtime_error("cannot map " + path);
            }
            p = static_cast<const uint8_t*>(m);
        }
        ::close(fd);
    }
    ~Mapped() {
        if (p) ::munmap(const_cast<uint8_t*>(p), n);
    }
    Mapped(const Mapped&) = delete;
    Mapped& operator=(const Mapped&) = delete;
    const float* f32() const { return reinterpret_cast<const float*>(p); }
};

int argmax(const float* l, int V) { return static_cast<int>(std::max_element(l, l + V) - l); }

// KL(P || Q) in nats for the softmaxes of logits p (reference) and q.
double kl(const float* p, const float* q, int V) {
    double mp = -INFINITY, mq = -INFINITY;
    for (int i = 0; i < V; ++i) {
        mp = std::max(mp, double(p[i]));
        mq = std::max(mq, double(q[i]));
    }
    double sp = 0, sq = 0;
    for (int i = 0; i < V; ++i) {
        sp += std::exp(double(p[i]) - mp);
        sq += std::exp(double(q[i]) - mq);
    }
    const double lp = mp + std::log(sp), lq = mq + std::log(sq);
    double k = 0;
    for (int i = 0; i < V; ++i) {
        const double a = double(p[i]) - lp;
        k += std::exp(a) * (a - (double(q[i]) - lq));
    }
    return std::max(k, 0.0);
}

struct Env {
    std::string model, ref, qsa, ane, mtp, tmp;
    std::vector<int> p_chat, p_long;   // p_1900
    std::vector<int> n4096, n8192;
};

std::unique_ptr<mi::Qwen4Model> load(mi::MetalContext& ctx, const Env& E, bool ane, bool mtp) {
    mi::Qwen4AneConfig a;
    if (ane) a.dir = E.ane;
    auto m = std::make_unique<mi::Qwen4Model>(ctx, E.model, mi::Qwen4Model::kDefaultMaxContext, a, mtp ? E.mtp : "", 0);
    if (ane && !m->ane_prefill()) throw std::runtime_error("the ANE packs did not load from " + E.ane);
    if (mtp && !m->has_mtp()) throw std::runtime_error("the MTP head did not load from " + E.mtp);
    std::printf("[model] ANE %s, MTP %s\n", m->ane_prefill() ? "on" : "off", m->has_mtp() ? "on" : "off");
    return m;
}

// One forward call that writes the debug dump (logits of the last `keep` positions, argmax of every position) into dir.
const float* dumped_forward(mi::Qwen4Model& m, const std::string& dir, const int* t, int n, uint32_t keep) {
    fs::create_directories(dir);
    ::setenv("MOMETAL_QWEN4_DUMP", dir.c_str(), 1);
    ::setenv("MOMETAL_QWEN4_DUMP_LAST", std::to_string(keep).c_str(), 1);
    const float* l = nullptr;
    try {
        @autoreleasepool {
            l = m.forward(t, n);
        }
    } catch (...) {
        ::unsetenv("MOMETAL_QWEN4_DUMP");
        ::unsetenv("MOMETAL_QWEN4_DUMP_LAST");
        throw;
    }
    ::unsetenv("MOMETAL_QWEN4_DUMP");
    ::unsetenv("MOMETAL_QWEN4_DUMP_LAST");
    return l;
}

const float* fwd(mi::Qwen4Model& m, const int* t, int n, int* am = nullptr) {
    @autoreleasepool {
        return m.forward(t, n, am);
    }
}

std::vector<int> mtp_round(mi::Qwen4Model& m, int anchor, mi::StepStats* st = nullptr) {
    std::vector<int> b;
    @autoreleasepool {
        m.forward_mtp_greedy(anchor, b, st);
    }
    return b;
}

// ------------------------------------------------------------------------------------------------ turns
struct Turn {
    std::vector<int> ids1;    // p_chat's argmax, then the MTP rounds' tokens (the last one not yet fed)
    std::vector<float> l2;    // logits after the long turn ([ids1.back()] + p2[0, N2))
    std::vector<int> g;       // its argmax, then 24 MTP tokens
    std::vector<float> l4;    // 16 teacher-forced steps with p2[N2, N2 + 16) after g[0, 24)
};

Turn run_turn(mi::Qwen4Model& m, const Env& E, int N2, bool reject) {
    const int V = m.info().vocab_size;
    Turn o;
    m.reset();
    int t = -1;
    fwd(m, E.p_chat.data(), static_cast<int>(E.p_chat.size()), &t);
    o.ids1 = {t};
    bool found = false;
    for (int r = 0; r < 400 && !found; ++r) {
        mi::StepStats st{};
        for (int x : mtp_round(m, o.ids1.back(), &st)) o.ids1.push_back(x);
        found = o.ids1.size() >= 24 && st.mtp_drafted > 0 && (reject ? st.mtp_accepted < st.mtp_drafted : st.mtp_accepted == st.mtp_drafted);
    }
    if (!found) throw std::runtime_error(std::string("no ") + (reject ? "rejected" : "fully accepted") + " draft round in 400 rounds");
    std::vector<int> in{o.ids1.back()};
    in.insert(in.end(), E.p_long.begin(), E.p_long.begin() + N2);
    int a2 = -1;
    const float* l = fwd(m, in.data(), static_cast<int>(in.size()), &a2);
    o.l2.assign(l, l + V);
    o.g = {a2};
    while (o.g.size() < 25) {
        m.set_max_spec_tokens(25 - static_cast<int>(o.g.size()));
        for (int x : mtp_round(m, o.g.back())) o.g.push_back(x);
    }
    m.set_max_spec_tokens(0);
    for (int j = 0; j < 16; ++j) {
        const int x = E.p_long[static_cast<size_t>(N2 + j)];
        l = fwd(m, &x, 1);
        o.l4.insert(o.l4.end(), l, l + V);
    }
    return o;
}

// The same tokens through a model without MTP rounds: one-token steps where the turn decoded.
struct TurnRef {
    std::vector<float> l2, l4;
    std::vector<int> g_argmax;   // argmax after feeding g[j], j < 24
};

TurnRef run_turn_ref(mi::Qwen4Model& m, const Env& E, int N2, const Turn& t) {
    const int V = m.info().vocab_size;
    TurnRef r;
    m.reset();
    fwd(m, E.p_chat.data(), static_cast<int>(E.p_chat.size()));
    for (size_t j = 0; j + 1 < t.ids1.size(); ++j) fwd(m, &t.ids1[j], 1);
    std::vector<int> in{t.ids1.back()};
    in.insert(in.end(), E.p_long.begin(), E.p_long.begin() + N2);
    const float* l = fwd(m, in.data(), static_cast<int>(in.size()));
    r.l2.assign(l, l + V);
    for (size_t j = 0; j + 1 < t.g.size(); ++j) {
        int a = -1;
        fwd(m, &t.g[j], 1, &a);
        r.g_argmax.push_back(a);
    }
    for (int j = 0; j < 16; ++j) {
        const int x = E.p_long[static_cast<size_t>(N2 + j)];
        l = fwd(m, &x, 1);
        r.l4.insert(r.l4.end(), l, l + V);
    }
    return r;
}

void mode_turns(mi::MetalContext& ctx, const Env& E) {
    struct Case { int N2; bool reject; };
    const Case cases[] = {{1000, false}, {1023, false}, {1000, true}, {1023, true}};
    std::vector<Turn> runs;
    std::vector<bool> ran;
    {
        auto m = load(ctx, E, true, true);
        for (const Case& c : cases) {
            const std::string name = fmt("turn %d tokens after a %s round", c.N2 + 1, c.reject ? "rejected" : "fully accepted");
            try {
                Turn a = run_turn(*m, E, c.N2, c.reject);
                Turn b = run_turn(*m, E, c.N2, c.reject);
                check(a.ids1 == b.ids1 && a.l2 == b.l2 && a.g == b.g && a.l4 == b.l4,
                      name + fmt(": ANE+MTP repeats bit for bit after reset() (%zu tokens before the turn)", a.ids1.size()));
                runs.push_back(std::move(a));
                ran.push_back(true);
            } catch (const std::exception& e) {
                check(false, name + ": ANE+MTP run throws: " + e.what());
                runs.emplace_back();
                ran.push_back(false);
                m->reset();
            }
        }
    }
    // The same tokens through the ANE model without the MTP head (the same prefill path, one-token steps where the turn
    // decoded) and through the GPU-only model.
    std::vector<TurnRef> ane_ref, gpu_ref;
    for (int k = 0; k < 2; ++k) {
        auto r = load(ctx, E, k == 0, false);
        for (size_t i = 0; i < runs.size(); ++i)
            (k == 0 ? ane_ref : gpu_ref).push_back(ran[i] ? run_turn_ref(*r, E, cases[i].N2, runs[i]) : TurnRef{});
    }
    int V = 0;
    for (size_t i = 0; i < runs.size(); ++i)
        if (ran[i]) V = static_cast<int>(runs[i].l2.size());
    // Over the long turn's last logits and the 16 teacher-forced steps (17 positions): the median KL and the positions
    // above 0.3 nats rather than the mean and the maximum, since a near tie (two tokens within rounding of each other)
    // can flip on any change of rounding and show 1-2 nats at its position alone.
    struct Cmp { double kmed, kmax; int big, top1, agree; std::string per; };
    auto cmp = [&](const TurnRef& r, const Turn& t) {
        Cmp c{0, 0, 0, 0, 0, ""};
        std::vector<double> ks;
        for (int j = -1; j < 16; ++j) {
            const float* a = j < 0 ? r.l2.data() : r.l4.data() + size_t(j) * V;
            const float* b = j < 0 ? t.l2.data() : t.l4.data() + size_t(j) * V;
            const double k = kl(a, b, V);
            ks.push_back(k);
            c.kmax = std::max(c.kmax, k);
            c.big += k > 0.3;
            c.top1 += argmax(a, V) == argmax(b, V);
            c.per += fmt("%s%.1e%s", j < 0 ? "" : " ", k, argmax(a, V) == argmax(b, V) ? "" : "*");
        }
        std::sort(ks.begin(), ks.end());
        c.kmed = ks[ks.size() / 2];
        for (size_t j = 0; j < r.g_argmax.size() && j + 1 < t.g.size(); ++j) c.agree += r.g_argmax[j] == t.g[j + 1];
        return c;
    };
    for (size_t i = 0; i < runs.size(); ++i) {
        if (!ran[i]) continue;
        const Case& c = cases[i];
        const std::string name = fmt("turn %d tokens after a %s round", c.N2 + 1, c.reject ? "rejected" : "fully accepted");
        // ANE+MTP against ANE without MTP: only the verify rows' rounding and the commit differ.
        const Cmp a = cmp(ane_ref[i], runs[i]);
        check(a.kmed < 0.05 && a.big <= 1 && a.top1 >= 14 && a.agree >= 21,
              name + fmt(": ANE+MTP vs ANE without MTP over the turn's last logits and 16 teacher-forced steps: KL median %.3e "
                         "(bar 0.05), above 0.3 at %d (bar 1), max %.3e; top-1 %d/17 (bar 14); MTP tokens equal to its argmax "
                         "%d/24 (bar 21)",
                         a.kmed, a.big, a.kmax, a.top1, a.agree));
        std::printf("       KL per position (* top-1 differs): vs ANE without MTP %s\n", a.per.c_str());
        // Against the GPU-only model: as close as the ANE model without MTP is (its FP16 projections set the floor).
        const Cmp g = cmp(gpu_ref[i], runs[i]);
        const Cmp f = cmp(gpu_ref[i], Turn{{}, ane_ref[i].l2, {}, ane_ref[i].l4});
        check(g.kmed <= 2 * f.kmed + 0.01 && g.big <= f.big + 1 && g.top1 >= f.top1 - 2 && g.agree >= 20,
              name + fmt(": ANE+MTP vs GPU-only: KL median %.3e, above 0.3 at %d, max %.3e, top-1 %d/17, MTP tokens equal to "
                         "its argmax %d/24; ANE without MTP vs GPU-only: KL median %.3e, above 0.3 at %d, max %.3e, top-1 %d/17 "
                         "(bars: median <= 2x + 0.01, above 0.3 <= its + 1, top-1 >= its - 2, tokens 20)",
                         g.kmed, g.big, g.kmax, g.top1, g.agree, f.kmed, f.big, f.kmax, f.top1));
        std::printf("       KL per position: ANE+MTP vs GPU-only %s\n       ANE without MTP vs GPU-only %s\n", g.per.c_str(), f.per.c_str());
    }
}

// ------------------------------------------------------------------------------------------------ pairs
void mode_pairs(mi::MetalContext& ctx, const Env& E) {
    const int Ns[] = {1001, 1024, 1025, 1537};
    const std::string dir = E.tmp + "/pairs";
    {
        auto g = load(ctx, E, false, false);
        for (int N : Ns) {
            g->reset();
            dumped_forward(*g, dir + "/gpu_" + std::to_string(N), E.p_long.data(), N, static_cast<uint32_t>(N));
        }
    }
    auto m = load(ctx, E, true, true);
    const int V = m->info().vocab_size;
    for (int N : Ns) {
        const int MA = (N + 1) / 2;
        const std::string a0 = dir + "/ane0_" + std::to_string(N), a1 = dir + "/ane1_" + std::to_string(N),
                          gd = dir + "/gpu_" + std::to_string(N);
        m->reset();
        dumped_forward(*m, a0, E.p_long.data(), N, static_cast<uint32_t>(N));
        m->reset();
        dumped_forward(*m, a1, E.p_long.data(), N, static_cast<uint32_t>(N));
        {
            Mapped l0(a0 + "/f0_logits.f32"), l1(a1 + "/f0_logits.f32"), r0(a0 + "/f0_argmax.i32"), r1(a1 + "/f0_argmax.i32");
            const bool same = l0.n == size_t(N) * V * 4 && l0.n == l1.n && std::memcmp(l0.p, l1.p, l0.n) == 0 && r0.n == r1.n &&
                              std::memcmp(r0.p, r1.p, r0.n) == 0;
            size_t first = 0;
            if (!same && l0.n == l1.n)
                while (first < size_t(N) * V && l0.f32()[first] == l1.f32()[first]) ++first;
            check(same, fmt("ANE prefill of %d tokens (%d + %d): logits of every position repeat bit for bit%s", N, MA, N - MA,
                            same ? "" : fmt(" (first difference at position %zu)", first / size_t(V)).c_str()));
            Mapped lg(gd + "/f0_logits.f32");
            if (lg.n != l0.n) throw std::runtime_error("dump sizes differ");
            double sum[2] = {0, 0}, kmax = 0;
            int at = 0, top1 = 0, over1 = 0;
            std::vector<double> k(static_cast<size_t>(N));
            for (int i = 0; i < N; ++i) {
                const float* p = lg.f32() + size_t(i) * V;
                const float* q = l0.f32() + size_t(i) * V;
                k[size_t(i)] = kl(p, q, V);
                sum[i < MA ? 0 : 1] += k[size_t(i)];
                if (k[size_t(i)] > kmax) {
                    kmax = k[size_t(i)];
                    at = i;
                }
                top1 += argmax(p, V) == argmax(q, V);
                over1 += k[size_t(i)] > 1.0;
            }
            // The FP16 projections alone give chunk means of 1-3e-2 and a few positions near or above 1 nat (1024
            // tokens, whose pair halves are equal: max 0.67).
            const double mA = sum[0] / MA, mB = sum[1] / (N - MA);
            check(mA < 0.04 && mB < 0.04 && over1 * 200 <= N && k[size_t(MA - 1)] < 0.3 && k[size_t(MA)] < 0.3,
                  fmt("ANE prefill of %d tokens vs GPU-only, KL at every position: mean chunk A %.3e, chunk B %.3e (bar 0.04); "
                      "at the split %.3e | %.3e (bar 0.3); above 1 nat at %d positions (bar 0.5%%), max %.3e at %d; top-1 %.2f%%",
                      N, mA, mB, k[size_t(MA - 1)], k[size_t(MA)], over1, kmax, at, 100.0 * top1 / N));
        }
        std::error_code ec;
        fs::remove_all(a0, ec);
        fs::remove_all(a1, ec);
        fs::remove_all(gd, ec);
        // Without the dump: the state after the prefill, through 8 decode steps.
        std::vector<float> s[2];
        for (int rep = 0; rep < 2; ++rep) {
            m->reset();
            int t = -1;
            fwd(*m, E.p_long.data(), N, &t);
            for (int j = 0; j < 8; ++j) {
                const float* l = fwd(*m, &t, 1, &t);
                s[rep].insert(s[rep].end(), l, l + V);
            }
        }
        check(s[0] == s[1], fmt("ANE prefill of %d tokens: 8 decode steps after it repeat bit for bit", N));
    }
}

// ------------------------------------------------------------------------------------------------ mtphead
struct Prefill {
    std::vector<int> am;      // argmax of every position
    std::vector<float> last;  // logits of the last 64 positions
    std::vector<float> dec;   // logits of 8 decode steps after
};

Prefill run_prefill(mi::Qwen4Model& m, const std::vector<int>& p, const std::string& dir) {
    const int V = m.info().vocab_size;
    Prefill o;
    m.reset();
    const float* l = dumped_forward(m, dir, p.data(), static_cast<int>(p.size()), 64);
    int t = argmax(l, V);
    {
        Mapped a(dir + "/f0_argmax.i32"), lg(dir + "/f0_logits.f32");
        o.am.assign(reinterpret_cast<const int*>(a.p), reinterpret_cast<const int*>(a.p) + a.n / 4);
        o.last.assign(lg.f32(), lg.f32() + lg.n / 4);
    }
    std::error_code ec;
    fs::remove_all(dir, ec);
    for (int j = 0; j < 8; ++j) {
        l = fwd(m, &t, 1, &t);
        o.dec.insert(o.dec.end(), l, l + V);
    }
    return o;
}

void mode_mtphead(mi::MetalContext& ctx, const Env& E) {
    struct Cfg { bool ane, mtp; };
    auto compare = [&](const std::string& what, const std::vector<std::pair<std::string, Prefill>>& runs) {
        const Prefill& r = runs.front().second;
        for (size_t i = 1; i < runs.size(); ++i) {
            const Prefill& o = runs[i].second;
            size_t am_diff = 0;
            for (size_t j = 0; j < std::min(r.am.size(), o.am.size()); ++j) am_diff += r.am[j] != o.am[j];
            double mx = 0, md = 0;
            for (size_t j = 0; j < std::min(r.last.size(), o.last.size()); ++j) mx = std::max(mx, double(std::fabs(r.last[j] - o.last[j])));
            for (size_t j = 0; j < std::min(r.dec.size(), o.dec.size()); ++j) md = std::max(md, double(std::fabs(r.dec[j] - o.dec[j])));
            const bool same = r.am == o.am && r.last == o.last && r.dec == o.dec;
            check(same, what + ": " + runs[i].first + " vs " + runs.front().first +
                            fmt(" bitwise equal (argmax differs at %zu of %zu positions, last-64 logits max |diff| %.3e, decode %.3e)",
                                am_diff, r.am.size(), mx, md));
        }
    };
    {
        std::vector<std::pair<std::string, Prefill>> r4, r8;
        for (const Cfg c : {Cfg{false, false}, Cfg{false, true}}) {
            auto m = load(ctx, E, c.ane, c.mtp);
            for (int rep = 0; rep < 2; ++rep) {
                const std::string tag = std::string(c.mtp ? "GPU+MTP" : "GPU") + " run " + std::to_string(rep);
                r4.emplace_back(tag, run_prefill(*m, E.n4096, E.tmp + "/mtphead"));
                r8.emplace_back(tag, run_prefill(*m, E.n8192, E.tmp + "/mtphead"));
            }
        }
        compare("GPU prefill of 4096 tokens", r4);
        compare("GPU prefill of 8192 tokens", r8);
    }
    std::vector<int> p(E.n8192.begin(), E.n8192.begin() + 4396);
    std::vector<std::pair<std::string, Prefill>> ra;
    for (const Cfg c : {Cfg{true, false}, Cfg{true, true}}) {
        auto m = load(ctx, E, c.ane, c.mtp);
        for (int rep = 0; rep < 2; ++rep)
            ra.emplace_back(std::string(c.mtp ? "ANE+MTP" : "ANE") + " run " + std::to_string(rep), run_prefill(*m, p, E.tmp + "/mtphead"));
    }
    compare("ANE prefill of 4396 tokens (2048 + 2048, then 300 on the GPU)", ra);
}

// ------------------------------------------------------------------------------------------------ abort
struct Seq {
    std::vector<int> ids;
    std::vector<float> l2, l3;
    bool operator==(const Seq& o) const { return ids == o.ids && l2 == o.l2 && l3 == o.l3; }
};

// From position 0 (no reset() here): p_chat, MTP rounds to 24 tokens, a 1001-token turn (ANE pair, with the last round's
// commit pending), 8 one-token steps.
Seq run_seq(mi::Qwen4Model& m, const Env& E) {
    const int V = m.info().vocab_size;
    Seq s;
    int t = -1;
    fwd(m, E.p_chat.data(), static_cast<int>(E.p_chat.size()), &t);
    s.ids = {t};
    while (s.ids.size() < 24)
        for (int x : mtp_round(m, s.ids.back())) s.ids.push_back(x);
    std::vector<int> in{s.ids.back()};
    in.insert(in.end(), E.p_long.begin(), E.p_long.begin() + 1000);
    const float* l = fwd(m, in.data(), static_cast<int>(in.size()), &t);
    s.l2.assign(l, l + V);
    for (int j = 0; j < 8; ++j) {
        l = fwd(m, &t, 1, &t);
        s.l3.insert(s.l3.end(), l, l + V);
    }
    return s;
}

void mode_abort(mi::MetalContext& ctx, const Env& E) {
    auto m = load(ctx, E, true, true);
    m->reset();
    const Seq ref = run_seq(*m, E);
    auto expect_throw = [&](const std::string& what, int layer, const std::function<void()>& f) {
        ::setenv("MOMETAL_QWEN4_TEST_THROW", std::to_string(layer).c_str(), 1);
        std::string err;
        @autoreleasepool {   // drained here: an encoder left open would now abort the process (Metal's assertion)
            try {
                f();
            } catch (const std::exception& e) {
                err = e.what();
            }
        }
        ::unsetenv("MOMETAL_QWEN4_TEST_THROW");
        check(!err.empty() && m->position() == 0, what + ": the call throws (" + (err.empty() ? std::string("nothing") : err) +
                                                       fmt(") and leaves the model at position %d", m->position()));
        Seq s;
        try {
            s = run_seq(*m, E);
        } catch (const std::exception& e) {
            check(false, what + ": the sequence after it throws: " + e.what());
            m->reset();
            return;
        }
        check(s == ref, what + ": the sequence run after it matches a run that never failed bit for bit");
    };
    // An ANE pair with a verify commit pending, failing at its first layer (nothing committed yet, the ANE packs of
    // both chunks queued) and at layer 20 (command buffers committed, ANE work in flight).
    for (int layer : {0, 20}) {
        m->reset();
        int t = -1;
        fwd(*m, E.p_chat.data(), static_cast<int>(E.p_chat.size()), &t);
        std::vector<int> ids{t};
        while (ids.size() < 24)
            for (int x : mtp_round(*m, ids.back())) ids.push_back(x);
        std::vector<int> in{ids.back()};
        in.insert(in.end(), E.p_long.begin(), E.p_long.begin() + 1000);
        expect_throw(fmt("ANE pair failing at layer %d", layer), layer, [&]() { fwd(*m, in.data(), static_cast<int>(in.size())); });
    }
    m->reset();
    expect_throw("300-row GPU chunk failing at layer 20", 20, [&]() { fwd(*m, E.p_long.data(), 300); });
    {
        m->reset();
        int t = -1;
        fwd(*m, E.p_chat.data(), static_cast<int>(E.p_chat.size()), &t);
        std::vector<int> ids{t};
        while (ids.size() < 8)
            for (int x : mtp_round(*m, ids.back())) ids.push_back(x);
        expect_throw("MTP round failing at layer 5", 5, [&]() { mtp_round(*m, ids.back()); });
    }
    {
        m->reset();
        int t = -1;
        fwd(*m, E.p_chat.data(), static_cast<int>(E.p_chat.size()), &t);
        expect_throw("one-token step failing at layer 5", 5, [&]() { fwd(*m, &t, 1); });
    }
}

void mode_cache(mi::MetalContext& ctx, const Env& E) {
    auto m = load(ctx, E, true, true);
    const int V = m->info().vocab_size;

    auto run_branch = [&](const std::vector<int>& suffix, int mtp_steps, int tf_steps, std::vector<int>& out_ids,
                          std::vector<float>& out_logits) {
        out_ids.clear();
        out_logits.clear();
        int t = -1;
        const float* l = fwd(*m, suffix.data(), static_cast<int>(suffix.size()), &t);
        out_logits.insert(out_logits.end(), l, l + V);
        out_ids.push_back(t);
        for (int s = 0; s < mtp_steps; ++s) {
            for (int x : mtp_round(*m, out_ids.back())) out_ids.push_back(x);
        }
        int cur = out_ids.back();
        for (int s = 0; s < tf_steps; ++s) {
            l = fwd(*m, &cur, 1, &cur);
            out_logits.insert(out_logits.end(), l, l + V);
            out_ids.push_back(cur);
        }
    };

    // Case 1: Non-page-aligned snapshot past QSA sparse threshold (pos = 2101, pos % 32 = 21, pos % 4 = 1).
    const std::vector<int> prefix1(E.n4096.begin(), E.n4096.begin() + 2101);
    const std::vector<int> branch_a(E.n4096.begin() + 2200, E.n4096.begin() + 2237);
    const std::vector<int> branch_b(E.n4096.begin() + 2400, E.n4096.begin() + 2441);

    std::vector<int> ref_b_ids;
    std::vector<float> ref_b_logits;
    m->reset();
    m->clear_ram_snapshots();
    fwd(*m, prefix1.data(), static_cast<int>(prefix1.size()));
    run_branch(branch_b, 6, 4, ref_b_ids, ref_b_logits);

    // Prefill prefix1, save RAM snapshot and MICACHE3 disk checkpoint, diverge on branch_a, then restore RAM snapshot and run branch_b.
    const std::string cache_path = E.tmp + "/qwen4_p2101.micache";
    m->reset();
    m->clear_ram_snapshots();
    fwd(*m, prefix1.data(), static_cast<int>(prefix1.size()));
    check(m->position() == 2101, fmt("cache case 1: prefill pos=%d == 2101", m->position()));
    check(m->save_ram_snapshot(prefix1), "cache case 1: save_ram_snapshot at pos 2101");
    check(m->save_state_to_file(cache_path, prefix1), "cache case 1: save_state_to_file at pos 2101");
    m->wait_pending_save();
    check(!m->has_pending_save() && fs::exists(cache_path) && fs::file_size(cache_path) > 0,
          "cache case 1: MICACHE3 file written and flushed");

    // Diverge along branch_a (mutates partial page 65 via COW + allocates new pages + mutates GDN/PLE/MTP/ring).
    std::vector<int> a_ids;
    std::vector<float> a_logits;
    run_branch(branch_a, 6, 2, a_ids, a_logits);

    // Restore RAM snapshot for prefix1 + branch_b and verify bit-exact match vs fresh run.
    std::vector<int> target_b = prefix1;
    target_b.insert(target_b.end(), branch_b.begin(), branch_b.end());
    std::vector<int> restored_toks;
    const int matched_ram = m->restore_best_ram_snapshot(target_b, restored_toks);
    check(matched_ram == 2101 && m->position() == 2101 && restored_toks == prefix1,
          fmt("cache case 1: restore_best_ram_snapshot matched=%d pos=%d", matched_ram, m->position()));
    std::vector<int> got_b_ram_ids;
    std::vector<float> got_b_ram_logits;
    run_branch(branch_b, 6, 4, got_b_ram_ids, got_b_ram_logits);
    check(got_b_ram_ids == ref_b_ids && got_b_ram_logits == ref_b_logits,
          "cache case 1: RAM COW restore at pos 2101 (QSA sparse + partial page) matches fresh run bit for bit");

    // Cold MICACHE3 restore after full reset + clear_ram_snapshots.
    m->reset();
    m->clear_ram_snapshots();
    std::vector<int> disk_toks;
    check(m->load_state_from_file(cache_path, disk_toks) && m->position() == 2101 && disk_toks == prefix1,
          fmt("cache case 1: load_state_from_file restored pos=%d", m->position()));
    std::vector<int> got_b_disk_ids;
    std::vector<float> got_b_disk_logits;
    run_branch(branch_b, 6, 4, got_b_disk_ids, got_b_disk_logits);
    check(got_b_disk_ids == ref_b_ids && got_b_disk_logits == ref_b_logits,
          "cache case 1: MICACHE3 disk restore at pos 2101 matches fresh run bit for bit");

    // Corrupt 1 byte inside MICACHE3 payload and verify checksum rejects it cleanly.
    {
        std::fstream f(cache_path, std::ios::in | std::ios::out | std::ios::binary);
        f.seekg(0, std::ios::end);
        const std::streamoff sz = f.tellg();
        const std::streamoff flip_pos = sz / 2;
        char c = 0;
        f.seekg(flip_pos);
        f.read(&c, 1);
        c ^= 0x5A;
        f.seekp(flip_pos);
        f.write(&c, 1);
        f.flush();
    }
    m->reset();
    disk_toks.clear();
    check(!m->load_state_from_file(cache_path, disk_toks) && m->position() == 0,
          "cache case 1: corrupted MICACHE3 file rejected cleanly");

    // Case 2: Page-aligned AND CR-aligned snapshot (pos = 2080, pos % 32 == 0, pos % 4 == 0) with active MTP pend == 2,
    // forcing MTP pending-row rewrite of row 2079 (sealed page 64 in mtp_pool) across two diverging branches + restoring Branch A!
    m->reset();
    m->clear_ram_snapshots();
    int tok = -1;
    std::vector<int> hist_2080(E.n4096.begin(), E.n4096.begin() + 2068);
    fwd(*m, hist_2080.data(), static_cast<int>(hist_2080.size()), &tok);
    while (m->position() < 2080) {
        if (2080 - m->position() >= 2) {
            const std::vector<int> emitted = mtp_round(*m, tok);
            hist_2080.push_back(tok);
            for (size_t i = 0; i + 1 < emitted.size(); ++i) hist_2080.push_back(emitted[i]);
            tok = emitted.back();
        } else {
            hist_2080.push_back(tok);
            fwd(*m, &tok, 1, &tok);
        }
    }
    // Trim if an accepted 2-token MTP round landed at 2081? No: the loop condition `2080 - pos >= 2` guarantees <= 2080.
    check(m->position() == 2080 && static_cast<int>(hist_2080.size()) == 2080,
          fmt("cache case 2: reached exact boundary pos=%d hist=%zu", m->position(), hist_2080.size()));
    check(m->save_ram_snapshot(hist_2080), "cache case 2: save_ram_snapshot at pos 2080 (mod 32 == 0, MTP active)");

    // Choose two branches whose first token differs from `tok` (the MTP guess), forcing MTP pend_row rewrite of row 2079!
    std::vector<int> fork_a(E.n4096.begin() + 2600, E.n4096.begin() + 2620);
    std::vector<int> fork_b(E.n4096.begin() + 2800, E.n4096.begin() + 2835);
    if (fork_a[0] == tok) fork_a[0] = (tok + 7) % V;
    if (fork_b[0] == tok || fork_b[0] == fork_a[0]) fork_b[0] = (tok + 13) % V;

    // Run Branch A, then save Snapshot A at pos 2100.
    int ta = -1;
    fwd(*m, fork_a.data(), static_cast<int>(fork_a.size()), &ta);
    std::vector<int> hist_a = hist_2080;
    hist_a.insert(hist_a.end(), fork_a.begin(), fork_a.end());
    check(m->position() == 2100 && m->save_ram_snapshot(hist_a), "cache case 2: save Snapshot A at pos 2100");
    std::vector<int> ref_a_cont_ids;
    std::vector<float> ref_a_cont_logits;
    run_branch(std::vector<int>{ta, fork_b[1], fork_b[2]}, 4, 4, ref_a_cont_ids, ref_a_cont_logits);

    // Restore 2080 snapshot and run Branch B (rewrites mtp_pool row 2079 AGAIN!).
    std::vector<int> target_fb = hist_2080;
    target_fb.insert(target_fb.end(), fork_b.begin(), fork_b.end());
    restored_toks.clear();
    const int matched_2080 = m->restore_best_ram_snapshot(target_fb, restored_toks);
    check(matched_2080 == 2080 && m->position() == 2080,
          fmt("cache case 2: restored pos 2080 (matched=%d)", matched_2080));
    std::vector<int> got_fb_ids;
    std::vector<float> got_fb_logits;
    run_branch(fork_b, 4, 4, got_fb_ids, got_fb_logits);

    // Now restore Snapshot A (pos 2100) and confirm Branch B did NOT clobber Snapshot A's pages or MTP pool!
    std::vector<int> target_fa_cont = hist_a;
    target_fa_cont.push_back(ta);
    restored_toks.clear();
    const int matched_a = m->restore_best_ram_snapshot(target_fa_cont, restored_toks);
    check(matched_a == 2100 && m->position() == 2100,
          fmt("cache case 2: restored Snapshot A at pos 2100 (matched=%d)", matched_a));
    std::vector<int> got_a_cont_ids;
    std::vector<float> got_a_cont_logits;
    run_branch(std::vector<int>{ta, fork_b[1], fork_b[2]}, 4, 4, got_a_cont_ids, got_a_cont_logits);
    check(got_a_cont_ids == ref_a_cont_ids && got_a_cont_logits == ref_a_cont_logits,
          "cache case 2: Snapshot A untouched after page-boundary MTP COW fork");

    // Reference fresh run for Branch B from 0 -> hist_2080 -> fork_b (replaying exact same steps to 2080).
    m->reset();
    m->clear_ram_snapshots();
    fwd(*m, E.n4096.data(), 2068, &tok);
    while (m->position() < 2080) {
        if (2080 - m->position() >= 2) {
            const std::vector<int> emitted = mtp_round(*m, tok);
            tok = emitted.back();
        } else {
            fwd(*m, &tok, 1, &tok);
        }
    }
    std::vector<int> ref_fb_ids;
    std::vector<float> ref_fb_logits;
    run_branch(fork_b, 4, 4, ref_fb_ids, ref_fb_logits);
    check(got_fb_ids == ref_fb_ids && got_fb_logits == ref_fb_logits,
          "cache case 2: page-boundary MTP COW fork at pos 2080 matches fresh run bit for bit");

    // Case 3: ANE prefill ending at pos = 2048 (pend == 1) MICACHE3 disk save/load + prefill cancellation salvage.
    const std::vector<int> p2048(E.n4096.begin(), E.n4096.begin() + 2048);
    const std::string cache2048 = E.tmp + "/qwen4_p2048_ane.micache";
    m->reset();
    m->clear_ram_snapshots();
    const float* l2048_ref = fwd(*m, p2048.data(), 2048);
    std::vector<float> ref_2048_logits(l2048_ref, l2048_ref + V);
    check(m->save_state_to_file(cache2048, p2048), "cache case 3: save_state_to_file after 2048 ANE prefill (pend=1)");
    m->wait_pending_save();
    std::vector<int> ref_2048_cont_ids;
    std::vector<float> ref_2048_cont_logits;
    run_branch(branch_b, 4, 4, ref_2048_cont_ids, ref_2048_cont_logits);

    m->reset();
    m->clear_ram_snapshots();
    disk_toks.clear();
    check(m->load_state_from_file(cache2048, disk_toks) && m->position() == 2048 && disk_toks == p2048,
          fmt("cache case 3: load_state_from_file (pend=1) pos=%d", m->position()));
    std::vector<int> got_2048_cont_ids;
    std::vector<float> got_2048_cont_logits;
    run_branch(branch_b, 4, 4, got_2048_cont_ids, got_2048_cont_logits);
    check(got_2048_cont_ids == ref_2048_cont_ids && got_2048_cont_logits == ref_2048_cont_logits,
          "cache case 3: MICACHE3 restore after ANE prefill (pend=1, pos=2048) matches fresh run bit for bit");

    // Prefill cancellation salvage on 6144 tokens (exceeds one 4096-token ANE pair): cancel after the first 4096-token pair,
    // then resume the remaining 2048 tokens and compare against an uninterrupted 6144-token prefill.
    const std::vector<int> p6144(E.n8192.begin(), E.n8192.begin() + 6144);
    m->reset();
    const float* l6144_ref = fwd(*m, p6144.data(), 6144);
    std::vector<float> ref_6144_logits(l6144_ref, l6144_ref + V);

    m->reset();
    m->set_prefill_cancel_check([]() { return true; });
    const float* cancelled = fwd(*m, p6144.data(), 6144);
    m->set_prefill_cancel_check({});
    const int saved_pos = m->position();
    check(cancelled == nullptr && m->was_prefill_cancelled() && saved_pos == 4096,
          fmt("cache case 3: prefill cancel salvaged pos=%d (was_cancelled=%d)", saved_pos, int(m->was_prefill_cancelled())));
    const float* l6144_resumed = fwd(*m, p6144.data() + saved_pos, 6144 - saved_pos);
    std::vector<float> got_6144_logits(l6144_resumed, l6144_resumed + V);
    check(!m->was_prefill_cancelled() && m->position() == 6144 && got_6144_logits == ref_6144_logits,
          "cache case 3: resuming after prefill cancel matches uninterrupted ANE prefill bit for bit");
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "usage: %s turns|pairs|mtphead|abort|cache MODEL_DIR REFDUMP_F32_DIR [QSA_REF_DIR]\n", argv[0]);
        return 2;
    }
    const std::string mode = argv[1];
    Env E;
    E.model = argv[2];
    E.ref = argv[3];
    E.qsa = argc > 4 ? argv[4] : "";
    try {
        E.p_chat = read_i32(E.ref + "/p_chat/prefill_tokens.i32");
        E.p_long = read_i32(E.ref + "/p_1900/prefill_tokens.i32");
        if (E.p_long.size() < 1537) throw std::runtime_error("p_1900 holds fewer than 1537 tokens");
        if (!E.qsa.empty() && fs::exists(E.qsa + "/n8192_tokens.i32")) {
            E.n4096 = read_i32(E.qsa + "/n4096_tokens.i32");
            E.n8192 = read_i32(E.qsa + "/n8192_tokens.i32");
        } else {
            for (std::vector<int>* v : {&E.n4096, &E.n8192}) {
                const size_t n = v == &E.n4096 ? 4096u : 8192u;
                while (v->size() < n) v->insert(v->end(), E.p_long.begin(), E.p_long.end());
                v->resize(n);
            }
        }
        const char* mtp = std::getenv("MOMETAL_QWEN4_MTP");
        E.mtp = mtp != nullptr ? mtp : mi::Qwen4Model::find_mtp(E.model);
        const char* ane = std::getenv("MOMETAL_QWEN4_ANE");
        mi::AneLinearBuildOptions lo;
        lo.model_dir = E.model;
        lo.format = "f16";
        lo.packs = mi::qwen4_ane_linear_packs(E.model);
        std::string why;
        if (ane != nullptr) {
            E.ane = ane;
            lo.rows = 512;
            if (!mi::verify_ane_linear_packs(lo, E.ane, &why)) {
                lo.rows = 256;
                if (!mi::verify_ane_linear_packs(lo, E.ane, &why))
                    throw std::runtime_error("ANE packs in " + E.ane + " not usable: " + why);
            }
        } else {
            E.ane = mi::default_ane_linear_dir(E.model, "f16", 512);
            lo.rows = 512;
            if (!mi::verify_ane_linear_packs(lo, E.ane, &why)) {
                const std::string dir256 = mi::default_ane_linear_dir(E.model, "f16", 256);
                lo.rows = 256;
                std::string why256;
                if (mi::verify_ane_linear_packs(lo, dir256, &why256)) {
                    E.ane = dir256;
                } else {
                    throw std::runtime_error("ANE packs in " + E.ane + " not usable: " + why);
                }
            }
        }
        if (E.mtp.empty()) throw std::runtime_error("no MTP head (set MOMETAL_QWEN4_MTP)");
        E.tmp = fs::temp_directory_path().string() + "/mometal_test_qwen4_model." + std::to_string(::getpid());
        fs::create_directories(E.tmp);
        mi::MetalContext ctx;
        if (mode == "turns") mode_turns(ctx, E);
        else if (mode == "pairs") mode_pairs(ctx, E);
        else if (mode == "mtphead") mode_mtphead(ctx, E);
        else if (mode == "abort") mode_abort(ctx, E);
        else if (mode == "cache") mode_cache(ctx, E);
        else throw std::runtime_error("unknown mode " + mode);
    } catch (const std::exception& e) {
        std::printf("FAIL: %s\n", e.what());
        ++g_fail;
    }
    if (!E.tmp.empty()) {
        std::error_code ec;
        fs::remove_all(E.tmp, ec);
    }
    std::printf("test_qwen4_model %s: %s\n", mode.c_str(), g_fail ? "FAILED" : "passed");
    return g_fail ? 1 : 0;
}
