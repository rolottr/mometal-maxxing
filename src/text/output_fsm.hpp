#pragma once

#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

namespace mi::text {

enum class OutputEventKind {
    TEXT_DELTA,
    REASONING_DELTA,
    TOOL_CALL_START,
    TOOL_CALL_DELTA,
    TOOL_CALL_END,
};

struct OutputEvent {
    OutputEventKind kind = OutputEventKind::TEXT_DELTA;
    std::string     text;
};

// Pure-C++20 incremental streaming state machine parsing <think>...</think> reasoning blocks
// and <tool_call>...</tool_call> blocks across arbitrary chunk boundaries (including 1-byte chunks)
// with bounded partial-tag holdback. Shared across HTTP SSE server and CLI streaming output.
class OutputFsm {
public:
    enum class State {
        TEXT,
        REASONING,
        TOOL_CALL,
    };

    explicit OutputFsm(bool start_in_reasoning = false)
        : state_(start_in_reasoning ? State::REASONING : State::TEXT) {}

    void reset(bool start_in_reasoning = false) {
        state_ = start_in_reasoning ? State::REASONING : State::TEXT;
        buf_.clear();
    }

    State state() const noexcept { return state_; }

    // Feeds a new decoded UTF-8 piece and emits all complete events. Any suffix that could be a
    // partial control tag is held in `buf_` until resolved or flush() is called.
    void feed(std::string_view chunk, std::vector<OutputEvent>& out) {
        buf_.append(chunk.data(), chunk.size());
        drain(/*final_flush=*/false, out);
    }

    void flush(std::vector<OutputEvent>& out) {
        drain(/*final_flush=*/true, out);
    }

private:
    static constexpr std::string_view kThinkOpen  = "<think>";
    static constexpr std::string_view kThinkClose = "</think>";
    static constexpr std::string_view kToolOpen   = "<tool_call>";
    static constexpr std::string_view kToolClose  = "</tool_call>";

    static size_t longest_prefix_suffix(std::string_view s, std::string_view tag) noexcept {
        const size_t max_len = (s.size() < tag.size() - 1u) ? s.size() : (tag.size() - 1u);
        for (size_t len = max_len; len > 0u; --len) {
            if (s.compare(s.size() - len, len, tag.data(), len) == 0) return len;
        }
        return 0u;
    }

    static void emit(std::vector<OutputEvent>& out, OutputEventKind kind, std::string_view sv) {
        if (sv.empty() && (kind == OutputEventKind::TEXT_DELTA ||
                           kind == OutputEventKind::REASONING_DELTA ||
                           kind == OutputEventKind::TOOL_CALL_DELTA)) {
            return;
        }
        if (!out.empty() && out.back().kind == kind &&
            (kind == OutputEventKind::TEXT_DELTA ||
             kind == OutputEventKind::REASONING_DELTA ||
             kind == OutputEventKind::TOOL_CALL_DELTA)) {
            out.back().text.append(sv.data(), sv.size());
            return;
        }
        out.push_back(OutputEvent{kind, std::string(sv)});
    }

    void drain(bool final_flush, std::vector<OutputEvent>& out) {
        while (!buf_.empty()) {
            std::string_view sv(buf_);
            if (state_ == State::TEXT) {
                const size_t p_th = sv.find(kThinkOpen);
                const size_t p_tc = sv.find(kToolOpen);
                if (p_th != std::string_view::npos && (p_tc == std::string_view::npos || p_th < p_tc)) {
                    emit(out, OutputEventKind::TEXT_DELTA, sv.substr(0, p_th));
                    buf_.erase(0, p_th + kThinkOpen.size());
                    state_ = State::REASONING;
                    continue;
                }
                if (p_tc != std::string_view::npos) {
                    emit(out, OutputEventKind::TEXT_DELTA, sv.substr(0, p_tc));
                    buf_.erase(0, p_tc + kToolOpen.size());
                    emit(out, OutputEventKind::TOOL_CALL_START, {});
                    state_ = State::TOOL_CALL;
                    continue;
                }
                const size_t hold = final_flush ? 0u
                    : std::max(longest_prefix_suffix(sv, kThinkOpen), longest_prefix_suffix(sv, kToolOpen));
                const size_t safe = sv.size() - hold;
                if (safe > 0u) {
                    emit(out, OutputEventKind::TEXT_DELTA, sv.substr(0, safe));
                    buf_.erase(0, safe);
                }
                break;
            } else if (state_ == State::REASONING) {
                const size_t p_cl = sv.find(kThinkClose);
                if (p_cl != std::string_view::npos) {
                    emit(out, OutputEventKind::REASONING_DELTA, sv.substr(0, p_cl));
                    buf_.erase(0, p_cl + kThinkClose.size());
                    state_ = State::TEXT;
                    continue;
                }
                const size_t hold = final_flush ? 0u : longest_prefix_suffix(sv, kThinkClose);
                const size_t safe = sv.size() - hold;
                if (safe > 0u) {
                    emit(out, OutputEventKind::REASONING_DELTA, sv.substr(0, safe));
                    buf_.erase(0, safe);
                }
                break;
            } else {
                const size_t p_cl = sv.find(kToolClose);
                if (p_cl != std::string_view::npos) {
                    emit(out, OutputEventKind::TOOL_CALL_DELTA, sv.substr(0, p_cl));
                    buf_.erase(0, p_cl + kToolClose.size());
                    emit(out, OutputEventKind::TOOL_CALL_END, {});
                    state_ = State::TEXT;
                    continue;
                }
                const size_t hold = final_flush ? 0u : longest_prefix_suffix(sv, kToolClose);
                const size_t safe = sv.size() - hold;
                if (safe > 0u) {
                    emit(out, OutputEventKind::TOOL_CALL_DELTA, sv.substr(0, safe));
                    buf_.erase(0, safe);
                }
                break;
            }
        }
    }

    State       state_ = State::TEXT;
    std::string buf_;
};

} // namespace mi::text
