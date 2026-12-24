// engine/think_splitter.h - splits a generated token stream into thinking text and answer text.
//
// veltra renders the think block of thinking models (qwen3/qwen35/qwen4/granite) inside the answer
// text. Clients that show reasoning as its own block (pi, and the OpenAI-compatible field
// `reasoning_content`) need the two apart. The splitter is a pure string state machine: no engine,
// no I/O, so it is unit-testable on its own (engine/think_split_selftest.cpp).
//
// States: OUTSIDE (the text is the answer) and INSIDE (the text is thinking). The start state comes
// from the chat template: qwen35/qwen4/granite pre-open the think block in the generation prompt, so
// those generations start INSIDE; qwen3 writes its own <think> and starts OUTSIDE. Tags the model
// writes itself always work in both directions, and a stray </think> outside a block stays answer text.
//
// push() never emits a tail that could still turn into a tag (same hold-back as StopFilter) and never
// emits an incomplete UTF-8 character; finish() releases both at end of generation. Text held back
// inside a block is thinking - an unterminated block at max_tokens stays thinking. The tag itself and
// the line breaks directly adjacent to it are swallowed, so the answer starts clean.
#pragma once

#include <algorithm>
#include <cstring>
#include <string>
#include <string_view>

namespace lb {

class ThinkSplitter {
public:
    enum class State { kOutside, kInside };

    // start_inside: the generation prompt already opened the think block (qwen35/qwen4/granite with
    // thinking on), so the first token continues the block. Otherwise the model writes <think> itself.
    explicit ThinkSplitter(bool start_inside)
        : state_(start_inside ? State::kInside : State::kOutside),
          skip_nl_(start_inside) {}   // the first token sits directly behind the prompt's tag

    struct Out {
        std::string reasoning;   // thinking text of this push
        std::string content;     // answer text of this push
    };

    State state() const { return state_; }
    bool inside() const { return state_ == State::kInside; }

    // Feed one text piece (a token may cut a tag or a UTF-8 character in half). Returns the text that
    // is definitely not part of a tag; a tail that could still become one is held back for the next
    // push (or for finish()).
    Out push(std::string_view piece) {
        pending_.append(piece.data(), piece.size());
        return drain(false);
    }

    // End of generation: a held-back tail can no longer become a tag. Text held back inside a block
    // is thinking (unterminated block at max_tokens); outside, it is answer.
    Out finish() {
        Out out = drain(true);
        pending_.clear();
        return out;
    }

private:
    static constexpr const char kOpen[] = "<think>";
    static constexpr const char kClose[] = "</think>";

    static bool is_cont(char c) { return (static_cast<unsigned char>(c) & 0xC0) == 0x80; }

    static void append_to(Out& out, State st, std::string_view s) {
        if (s.empty()) return;
        if (st == State::kInside) out.reasoning.append(s);
        else out.content.append(s);
    }

    // Length of the tail of s[pos..] that is a proper prefix of tag (how much to hold back so a tag
    // split across pieces is still recognised). 0 when the tail cannot start a tag.
    static size_t tag_prefix_tail(std::string_view s, size_t pos, const char* tag) {
        const size_t tag_len = std::strlen(tag);
        const size_t max_hold = std::min(tag_len - 1, s.size() - pos);
        for (size_t hold = max_hold; hold > 0; --hold)
            if (std::equal(tag, tag + hold, s.end() - hold)) return hold;
        return 0;
    }

    // Length of the trailing incomplete UTF-8 character (a piece may end mid-character); 0 when the
    // tail is a whole character or plain ASCII. The leading byte of the last character sits right
    // before the run of continuation bytes at the end.
    static size_t incomplete_char_tail(std::string_view s, size_t pos) {
        size_t k = s.size();
        while (k > pos && is_cont(s[k - 1])) --k;
        if (k <= pos) return 0;   // continuation bytes right up to pos: malformed, emit as-is
        const unsigned char lead = static_cast<unsigned char>(s[k - 1]);
        const size_t need = lead >= 0xF0 ? 4 : lead >= 0xE0 ? 3 : lead >= 0xC0 ? 2 : 1;
        return s.size() - (k - 1) < need ? s.size() - (k - 1) : 0;
    }

    Out drain(bool final) {
        Out out;
        size_t pos = 0;        // scan position within pending_
        size_t keep_from = 0;  // everything before this is consumed (emitted text or tags)
        while (true) {
            // The active tag follows the CURRENT state: one push may cross a tag in both directions
            // ("<think>a</think>x"), and the hold-back below must protect the tag the state now waits for.
            const char* tag = state_ == State::kInside ? kClose : kOpen;
            if (skip_nl_) {   // swallow the line breaks directly behind a tag, even across pieces
                while (pos < pending_.size() && (pending_[pos] == '\n' || pending_[pos] == '\r')) ++pos;
                if (pos < pending_.size()) skip_nl_ = false;
            }
            const size_t hit = pending_.find(tag, pos);
            if (hit != std::string::npos) {
                append_to(out, state_, std::string_view(pending_.data() + pos, hit - pos));
                state_ = state_ == State::kInside ? State::kOutside : State::kInside;
                skip_nl_ = true;
                pos = hit + std::strlen(tag);
                continue;
            }
            size_t cut = pending_.size();
            if (!final) {
                // Hold back a tail that could still become a tag, and a trailing incomplete UTF-8
                // character. Both can never apply at once (a tag prefix is ASCII, the character is
                // not), so the larger hold wins; the tag dies once a non-ASCII byte follows it.
                const size_t hold = std::max(tag_prefix_tail(pending_, pos, tag), incomplete_char_tail(pending_, pos));
                cut = pending_.size() - hold;
            }
            append_to(out, state_, std::string_view(pending_.data() + pos, cut - pos));
            keep_from = cut;
            break;
        }
        pending_.erase(0, keep_from);
        return out;
    }

    State state_;
    bool skip_nl_ = false;
    std::string pending_;
};

}  // namespace lb