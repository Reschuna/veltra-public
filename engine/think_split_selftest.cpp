// engine/think_split_selftest.cpp - see think_split_selftest.h. Pure string tests: no engine, no model, no I/O.
#include "think_split_selftest.h"

#include <string>
#include <vector>

#include "chat_template.h"
#include "think_splitter.h"

namespace lb {
namespace {

struct Check {
    int fails = 0;
    std::string& report;
    void ok(bool cond, const std::string& what) {
        if (!cond) {
            ++fails;
            report += "FAIL think-split: " + what + "\n";
        }
    }
    void eq(const std::string& got, const std::string& want, const std::string& what) {
        if (got != want) {
            ++fails;
            report += "FAIL think-split: " + what + ": got [" + got + "] want [" + want + "]\n";
        }
    }
};

// Both fields a splitter emitted, concatenated over the pieces (finish() included).
struct Parts {
    std::string reasoning, content;
};

Parts run(ThinkSplitter& sp, const std::vector<std::string>& pieces) {
    Parts p;
    for (const std::string& s : pieces) {
        const ThinkSplitter::Out o = sp.push(s);
        p.reasoning += o.reasoning;
        p.content += o.content;
    }
    const ThinkSplitter::Out f = sp.finish();
    p.reasoning += f.reasoning;
    p.content += f.content;
    return p;
}

bool ends_with(const std::string& s, const std::string& suffix) {
    return s.size() >= suffix.size() && s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

// ---- the splitter --------------------------------------------------------------------------

void test_qwen3_style(Check& c) {
    // qwen3 writes its own <think>...</think>; the generation starts outside the block.
    ThinkSplitter sp(false);
    const Parts p = run(sp, {"<thi", "nk>Denk ", "das\n</thi", "nk>\n\nAntwort"});
    c.eq(p.reasoning, "Denk das\n", "qwen3: reasoning between the model's own tags");
    c.eq(p.content, "Antwort", "qwen3: answer behind the closing tag");
    // The same stream in one piece.
    ThinkSplitter sp2(false);
    const Parts p2 = run(sp2, {"<think>Denk das\n</think>\n\nAntwort"});
    c.eq(p2.reasoning, "Denk das\n", "one-piece qwen3 stream: reasoning");
    c.eq(p2.content, "Antwort", "one-piece qwen3 stream: answer");
    // No tags at all (the model answered directly): everything is the answer.
    ThinkSplitter sp3(false);
    const Parts p3 = run(sp3, {"plain answer"});
    c.eq(p3.reasoning, "", "no tags: nothing is thinking");
    c.eq(p3.content, "plain answer", "no tags: everything is the answer");
}

void test_tags_across_pieces(Check& c) {
    // Every single split point of both tags must still be recognised.
    for (size_t cut = 1; cut < 7; ++cut) {   // "<think>" has 7 chars
        ThinkSplitter sp(false);
        const std::string t = "<think>";
        const Parts p = run(sp, {"a", t.substr(0, cut), t.substr(cut), "b"});
        c.ok(sp.inside(), "opening tag split at " + std::to_string(cut) + " opens the block");
        c.eq(p.reasoning, "b", "text behind a split opening tag is thinking");
        c.eq(p.content, "a", "text in front of a split opening tag is the answer");
    }
    for (size_t cut = 1; cut < 8; ++cut) {   // "</think>" has 8 chars
        ThinkSplitter sp(true);   // inside from the start, like a pre-opened qwen4 prompt
        const std::string t = "</think>";
        const Parts p = run(sp, {"a", t.substr(0, cut), t.substr(cut), "b"});
        c.ok(!sp.inside(), "closing tag split at " + std::to_string(cut) + " closes the block");
        c.eq(p.content, "b", "text behind a split closing tag is the answer");
        c.eq(p.reasoning, "a", "text in front of a split closing tag is thinking");
    }
    // Both tags split, with text between and behind them, checked piece by piece.
    ThinkSplitter sp(false);
    c.eq(sp.push("a<thi").content, "a", "text in front of a split opening tag is emitted");
    const ThinkSplitter::Out o2 = sp.push("nk>b");
    c.eq(o2.reasoning, "b", "text between the split tags is thinking");
    c.ok(sp.inside(), "split opening tag flips to inside");
    c.eq(sp.push("c</thin").reasoning, "c", "more thinking before the split closing tag");
    const ThinkSplitter::Out o4 = sp.push("k>d");
    c.eq(o4.content, "d", "text behind the split closing tag is the answer");
    c.ok(!sp.inside(), "split closing tag flips to outside");
}

void test_inside_start(Check& c) {
    // qwen4/qwen35/granite pre-open the block in the prompt: the first token continues it, and a
    // line break directly behind the prompt's tag is swallowed like one behind a written tag.
    ThinkSplitter sp(true);
    const Parts p = run(sp, {"\nErst ", "denken\n</think>\n\nFertig"});
    c.eq(p.reasoning, "Erst denken\n", "inside start: leading line break swallowed, thinking kept");
    c.eq(p.content, "Fertig", "inside start: answer after the swallowed line breaks");
    // Without a leading break the text simply continues the block.
    ThinkSplitter sp2(true);
    const Parts p2 = run(sp2, {"Denk ", "</think>", "Antwort"});
    c.eq(p2.reasoning, "Denk ", "inside start without a leading break: thinking");
    c.eq(p2.content, "Antwort", "inside start without a leading break: answer");
}

void test_unterminated_block(Check& c) {
    // max_tokens cut inside the block: everything stays thinking, nothing leaks into content.
    ThinkSplitter sp(true);
    const Parts p = run(sp, {"langes Denken ohne Abschluss"});
    c.eq(p.reasoning, "langes Denken ohne Abschluss", "unterminated block stays thinking at finish");
    c.eq(p.content, "", "no answer text when the block never closes");
    // A half-written closing tag at the end stays thinking too (it can no longer become a tag).
    ThinkSplitter sp2(false);
    const Parts p2 = run(sp2, {"<think>Denk ", "</thin"});
    c.eq(p2.reasoning, "Denk </thin", "held-back half tag at finish stays thinking");
    c.eq(p2.content, "", "no content from an unfinished close");
}

void test_hold_back(Check& c) {
    // Text is emitted as soon as it cannot become a tag; tag prefixes of the active tag are held.
    ThinkSplitter sp(false);
    const ThinkSplitter::Out o1 = sp.push("abc<thin");
    c.eq(o1.content, "abc", "text in front of a held-back tag prefix is emitted");
    c.eq(o1.reasoning, "", "nothing is thinking yet");
    c.eq(sp.push("x").content, "<thinx", "a false start is emitted once it cannot be a tag");
    // A closing tag outside a block is not the active tag: it stays answer text, never held as one.
    ThinkSplitter sp2(false);
    const Parts p2 = run(sp2, {"</think", "> stray"});
    c.eq(p2.content, "</think> stray", "a stray closing tag stays answer text");
    c.eq(p2.reasoning, "", "a stray closing tag never opens thinking");
}

void test_utf8(Check& c) {
    // Pieces may end mid-character; no incomplete character may be emitted early.
    const std::string u8 = "\xc3\xa4\xe2\x82\xac";   // "ä€"
    ThinkSplitter sp(false);
    c.eq(sp.push("hallo ").content, "hallo ", "plain text is emitted");
    c.eq(sp.push(u8.substr(0, 1)).content, "", "the first byte of a character is held back");
    c.eq(sp.push(u8.substr(1, 2)).content, "\xc3\xa4", "the completed 2-byte character is emitted whole");
    c.eq(sp.push(u8.substr(3)).content, "\xe2\x82\xac", "the completed 3-byte character is emitted whole");
    // A multi-byte character directly in front of a tag, split across pieces.
    ThinkSplitter sp2(false);
    c.eq(sp2.push("x\xc3").content, "x", "text in front of an incomplete character is emitted");
    const ThinkSplitter::Out o = sp2.push("\xa4<think>");
    c.eq(o.content, "\xc3\xa4", "the completed character in front of the tag is answer text");
    c.ok(sp2.inside(), "the opening tag flips to inside");
    const ThinkSplitter::Out o2 = sp2.push("y</think>z");
    c.eq(o2.reasoning, "y", "text inside the block is thinking");
    c.eq(o2.content, "z", "text behind the closing tag is the answer");
}

void test_multiple_blocks(Check& c) {
    ThinkSplitter sp(false);
    const ThinkSplitter::Out o = sp.push("<think>a</think>x<think>b</think>y");
    c.eq(o.reasoning, "ab", "several blocks concatenate into the reasoning");
    c.eq(o.content, "xy", "text between the blocks stays answer");
    c.eq(run(sp, {}).reasoning, "", "nothing left at finish");
}

void test_line_breaks_across_pieces(Check& c) {
    // The closing tag ends a piece exactly; the adjacent line breaks arrive with the next piece.
    ThinkSplitter sp(false);
    c.eq(sp.push("<think>R</think").reasoning, "R", "thinking text before the split closing tag");
    sp.push(">");
    c.ok(!sp.inside(), "the closing tag completes at the piece end");
    c.eq(sp.push("\n").reasoning, "", "the first line break is swallowed");
    c.eq(sp.push("\nAntwort").content, "Antwort", "the second line break is swallowed too");
    // Line breaks behind an opening tag written by the model are swallowed as well.
    ThinkSplitter sp2(false);
    sp2.push("<think>\n\n");
    const ThinkSplitter::Out o = sp2.push("R\n</think>\nA");
    const ThinkSplitter::Out f = sp2.finish();
    c.eq(o.reasoning + f.reasoning, "R\n", "line breaks behind the opening tag are swallowed");
    c.eq(o.content + f.content, "A", "answer after the block");
}

// Nothing may ever be lost: over every way of cutting the stream into pieces, reasoning + content must
// equal the generation text with the tags and the line breaks directly around them removed. This is the
// invariant a dropped tail (text released only at end of generation) breaks.
void test_lossless_over_all_cuts(Check& c) {
    const std::string gen = "<think>\ndenk\nzwei\n</think>\n\nAntwort\nmit Umbruch";
    for (size_t first = 1; first < gen.size(); ++first) {
        ThinkSplitter sp(false);
        const Parts p = run(sp, {gen.substr(0, first), gen.substr(first)});
        c.eq(p.reasoning + p.content, "denk\nzwei\nAntwort\nmit Umbruch",
             "two-piece cut at " + std::to_string(first) + " loses nothing");
    }
    // A block opened in the prompt (qwen4): same invariant, the prompt's tag is not part of the text.
    const std::string inside = "denken\n</think>\n\nAntwort";
    for (size_t first = 1; first < inside.size(); ++first) {
        ThinkSplitter sp(true);
        const Parts p = run(sp, {inside.substr(0, first), inside.substr(first)});
        c.eq(p.reasoning + p.content, "denken\nAntwort",
             "inside-start cut at " + std::to_string(first) + " loses nothing");
    }
    // Piece by piece (every boundary the engine can produce, including one character per push).
    {
        ThinkSplitter sp(false);
        std::vector<std::string> chars;
        for (char ch : gen) chars.emplace_back(1, ch);
        const Parts p = run(sp, chars);
        c.eq(p.reasoning + p.content, "denk\nzwei\nAntwort\nmit Umbruch", "one char per push loses nothing");
    }
}

// ---- the template mapping behind the splitter ----------------------------------------------

void test_template_helpers(Check& c) {
    for (const char* a : {"qwen3", "qwen35", "qwen4", "granite"})
        c.ok(template_thinks(a), std::string("template_thinks(") + a + ")");
    for (const char* a : {"chatml", "qwen2", "llama", ""})
        c.ok(!template_thinks(a), std::string("template_thinks(") + a + ") is false");
    for (const char* a : {"qwen35", "qwen4", "granite"})
        c.ok(template_prompt_opens_think(a, true), std::string(a) + " opens the think block in the prompt");
    c.ok(!template_prompt_opens_think("qwen3", true), "qwen3 writes its own <think>");
    for (const char* a : {"qwen3", "qwen35", "qwen4", "granite"})
        c.ok(!template_prompt_opens_think(a, false), std::string("thinking off: ") + a + " does not open");
    // effective_template_arch: the mapping engine.cpp renders with.
    c.eq(effective_template_arch("qwen3", "{% if enable_thinking %}", false), "qwen3", "qwen3 + thinking jinja");
    c.eq(effective_template_arch("qwen3", "{% if tools %}", false), "chatml",
         "qwen3 + jinja without enable_thinking is plain ChatML");
    c.eq(effective_template_arch("qwen3", "", false), "qwen3", "qwen3 without a jinja template stays qwen3");
    c.eq(effective_template_arch("qwen3", "", true), "qwen35", "hybrid qwen3 renders qwen35");
    c.eq(effective_template_arch("qwen3", "{% if no_think_here %}", true), "chatml", "the jinja check wins over hybrid");
    c.eq(effective_template_arch("qwen4", "", false), "qwen4", "qwen4 keeps its arch");
    c.eq(effective_template_arch("granite", "", false), "granite", "granite keeps its arch");
}

void test_generation_prompts_agree(Check& c) {
    // template_prompt_opens_think() must agree with what render_chat_template() actually emits,
    // or the splitter would start in the wrong state.
    const std::vector<ChatMessage> msgs = {{"user", "U", ""}};
    c.ok(ends_with(render_chat_template("qwen4", msgs, true, true), "<think>"), "qwen4 thinking prompt ends with <think>");
    c.ok(template_prompt_opens_think("qwen4", true), "helper agrees for qwen4");
    c.ok(ends_with(render_chat_template("qwen35", msgs, true, true), "<think>\n"), "qwen35 thinking prompt ends with <think> + line break");
    c.ok(ends_with(render_chat_template("granite", msgs, true, true), "<think>\n"), "granite thinking prompt ends with <think> + line break");
    const std::string q3_on = render_chat_template("qwen3", msgs, true, true);
    c.ok(!ends_with(q3_on, "<think>") && !ends_with(q3_on, "<think>\n"), "qwen3 thinking prompt carries no tag");
    c.ok(!template_prompt_opens_think("qwen3", true), "helper agrees for qwen3");
    // Thinking off: the prompts close an empty block (or carry none), the helper says "outside".
    c.ok(ends_with(render_chat_template("qwen4", msgs, true, false), "<think></think>"), "qwen4 thinking-off prompt");
    c.ok(ends_with(render_chat_template("qwen3", msgs, true, false), "<think>\n\n</think>\n\n"), "qwen3 thinking-off prompt");
    for (const char* a : {"qwen3", "qwen35", "qwen4", "granite"})
        c.ok(!template_prompt_opens_think(a, false), std::string("thinking off: ") + a);
    // Archs without think blocks: the splitter never activates for them.
    for (const char* a : {"chatml", "qwen2", "llama"}) {
        c.ok(!template_thinks(a), std::string(a) + " has no think block");
        c.ok(render_chat_template(a, msgs, true, true).find("<think>") == std::string::npos,
             std::string(a) + " prompt carries no <think>");
    }
}

void test_return_path(Check& c) {
    // A client sends the thinking separately (reasoning_content): the template puts it back into the
    // assistant turn, and the round trip through the splitter reproduces both parts.
    const std::vector<ChatMessage> msgs = {{"user", "U", ""}, {"assistant", "C", "R"}};
    const std::string out = render_chat_template("qwen3", msgs, false, true);
    c.ok(out.find("<|im_start|>assistant\n<think>\nR\n</think>\n\nC<|im_end|>") != std::string::npos,
         "explicit reasoning is re-inserted as a think block: [" + out + "]");
    // An embedded think block still works when no separate reasoning was sent.
    const std::vector<ChatMessage> msgs2 = {{"user", "U", ""}, {"assistant", "<think>\nR\n</think>\n\nC", ""}};
    c.eq(render_chat_template("qwen3", msgs2, false, true), out, "tagged content == separate reasoning");
    // The explicit reasoning wins over a (stale) embedded block, and content stays clean.
    const std::vector<ChatMessage> msgs3 = {{"user", "U", ""}, {"assistant", "<think>OLD</think>\n\nNEW", "R"}};
    const std::string out3 = render_chat_template("qwen3", msgs3, false, true);
    c.ok(out3.find("<think>\nR\n</think>\n\nNEW") != std::string::npos, "explicit reasoning wins: [" + out3 + "]");
    // Round trip: the rendered think block through a splitter starting outside gives R back as
    // reasoning and C back as answer (the <|im_end|> frame is not part of the generation text).
    const size_t start = out.find("<think>");
    const size_t end = out.find("<|im_end|>", start);   // the frame behind the answer, not the user turn's
    const std::string gen_text = out.substr(start, end - start);
    ThinkSplitter sp(false);
    const Parts p = run(sp, {gen_text});
    c.eq(p.reasoning, "R\n", "rendered think block splits back into reasoning");
    c.eq(p.content, "C", "... and into the answer");
}

void test_user_text_untouched(Check& c) {
    // Think-like text inside user messages is content, never reasoning: templates pass it through,
    // and the splitter only ever sees generated text.
    const std::vector<ChatMessage> msgs = {{"user", "Erkläre <think> und </think>", ""}};
    const std::string chatml = render_chat_template("chatml", msgs, false, true);
    c.ok(chatml.find("Erkläre <think> und </think>") != std::string::npos, "chatml passes think-like user text through");
    const std::string q3 = render_chat_template("qwen3", msgs, false, true);
    c.ok(q3.find("<|im_start|>user\nErkläre <think> und </think><|im_end|>") != std::string::npos,
         "qwen3 user turn unchanged");
}

}  // namespace

int run_think_split_selftest(std::string& report) {
    Check c{0, report};
    test_qwen3_style(c);
    test_tags_across_pieces(c);
    test_inside_start(c);
    test_unterminated_block(c);
    test_hold_back(c);
    test_utf8(c);
    test_multiple_blocks(c);
    test_line_breaks_across_pieces(c);
    test_lossless_over_all_cuts(c);
    test_template_helpers(c);
    test_generation_prompts_agree(c);
    test_return_path(c);
    test_user_text_untouched(c);
    if (c.fails == 0) report += "ok   think splitter + template mapping (reasoning_content split)\n";
    return c.fails;
}

}  // namespace lb