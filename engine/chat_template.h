// Built-in chat templates (no Jinja): Qwen3 / Qwen2.5 ChatML and Llama-3, mirroring the official HF
// templates for plain conversations (system / user / assistant / tool roles, no `tools=` schema).
#pragma once
#include <string>
#include <vector>

#include "engine.h"     // lb::ChatMessage
#include "tokenizer.h"

namespace lb {

// arch: "chatml" (Qwen3 Instruct-2507: plain ChatML, no default system, no <think>; engine.cpp picks it for arch qwen3 when the meta chat_template
// has no enable_thinking), "qwen3" (Qwen3 ChatML incl. <think> handling), "qwen2" (Qwen2/2.5 ChatML with the default system
// prompt), "llama" (Llama-3 header format, BOS first). Unknown archs fall back to the qwen2 format.
// enable_thinking=false makes the Qwen3 generation prompt end with the empty "<think>\n\n</think>\n\n"
// block (HF `enable_thinking=False`); true (default) is the plain HF behaviour. Ignored by other archs.
std::string render_chat_template(const std::string& arch, const std::vector<ChatMessage>& messages,
                                 bool add_generation_prompt = true, bool enable_thinking = true);

// render_chat_template() followed by tok.encode() (special tokens in the text map to single ids, the
// literal "<|begin_of_text|>" of the Llama-3 template yields the BOS id; no extra specials are added).
std::vector<int> apply_chat_template(const Tokenizer& tok, const std::string& arch,
                                     const std::vector<ChatMessage>& messages, bool add_generation_prompt = true,
                                     bool enable_thinking = true);

// ---- think-split helpers (server.cpp routes the generated stream; the selftest pins the mapping) ----

// The template name the engine actually renders for a raw model arch: Qwen3 whose meta chat_template
// does not mention enable_thinking (Instruct-2507) is plain ChatML; a hybrid Qwen3 (Qwen3.5/3.6 layer
// layout) renders the qwen35 template. Everything else keeps its arch name.
std::string effective_template_arch(const std::string& arch, const std::string& chat_template_jinja, bool hybrid);

// Whether this template knows <think>/</think> around reasoning (the others never emit a think block).
bool template_thinks(const std::string& arch);

// Whether the generation prompt of a thinking-enabled request already contains the opening <think>
// tag: the generation then starts INSIDE the block and the model never writes the opening tag itself
// (qwen35/qwen4/granite). qwen3 writes its own <think> and starts outside.
bool template_prompt_opens_think(const std::string& arch, bool enable_thinking);

}  // namespace lb
