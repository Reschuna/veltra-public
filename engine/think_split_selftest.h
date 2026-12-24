// engine/think_split_selftest.h - unit tests of the think splitter and the template mapping behind it.
//
// Covers engine/think_splitter.h (the reasoning_content split of the generated stream) and the
// chat_template helpers the server uses to decide where a generation's think block starts: tags
// across piece boundaries, unterminated blocks at max_tokens, archs without think blocks, UTF-8
// safety, the reasoning_content return path, and the agreement between the generation prompts and
// template_prompt_opens_think(). No model needed; runs inside veltra-selftest (tests/ci_checks.sh).
#pragma once
#include <string>

namespace lb {

// Returns the number of failures (0 = all pass). Appends a human-readable report.
int run_think_split_selftest(std::string& report);

}  // namespace lb