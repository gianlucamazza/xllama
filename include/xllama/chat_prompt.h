// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
// Chat prompt / output helpers shared by UWP UI and unit tests.
#pragma once

#include "xllama/thinking_split.h"

#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

namespace xllama {

// Shared system prompts (UI default, LAN API empty-system fill, CLI --chat).
inline constexpr const char kDefaultSystemPrompt[] = "You are a helpful AI assistant.";
// Applied when catalogue role is "coding" and the user has not set a custom system.
inline constexpr const char kCodingSystemPrompt[] =
    "You are a concise coding assistant. Prefer correct, complete code and brief explanations.";

// True for catalogue ids or filenames that refer to a Qwen GGUF chat model.
bool model_is_qwen(const std::string& model_id);

// True for Qwen3.x (thinking-capable) ids — not Qwen2.5 / Qwen2.5-Coder.
// Substring "qwen3" / "qwen-3" on the basename (catalogue id qwen35-0.8b matches).
bool model_is_qwen3(const std::string& model_id);

// True for Qwen3.5 ids or filenames ("qwen35", "qwen3.5", "qwen3_5" or
// "qwen-3.5" in the basename; catalogue id qwen35-0.8b matches). Its template
// opens <think> in the generation prompt when thinking is on; Qwen3 leaves it
// to the model.
bool model_is_qwen35(const std::string& model_id);

// True for catalogue ids or filenames that refer to a Gemma chat model
// (substring "gemma", case-insensitive).
bool model_is_gemma(const std::string& model_id);

// True for Gemma 4 ids or filenames ("gemma4", "gemma-4" or "gemma_4" in the
// basename; catalogue id gemma4-e2b matches). Gemma 4 replaced Gemma 3's
// <start_of_turn> / <end_of_turn> with <|turn> / <turn|> and has a system turn.
bool model_is_gemma4(const std::string& model_id);

// The catalogue E2B instruction checkpoint with the qualified thought-channel template.
bool model_is_gemma4_e2b_it(const std::string& model_id);

// True for Llama / Llama-3.x catalogue ids or filenames (substring "llama",
// case-insensitive). Used to select the Llama-3 instruct header template.
bool model_is_llama(const std::string& model_id);

// True for Phi / Phi-3.x catalogue ids or filenames (substring "phi",
// case-insensitive). Selects the Phi-3 instruct template (<|user|>…<|end|>).
bool model_is_phi(const std::string& model_id);

// True for Granite catalogue ids or filenames (substring "granite",
// case-insensitive). Granite 4.0 (and 3.x instruct) selects
// <|start_of_role|>…<|end_of_role|>…<|end_of_text|>; Granite 4.2 is
// model_is_granite42 and has its own format. Basename only — a cache dir
// named "granite" must not select this template.
bool model_is_granite(const std::string& model_id);

// True for Granite 4.2 ids or filenames ("granite-4.2", "granite_4.2" or
// "granite42", case-insensitive, basename only). Its template (#521) is ChatML
// with a thinking switch: the generation prompt opens "<think>\n" with thinking
// on and closes an empty "<think></think>" with it off, and every completed
// assistant turn in the history starts with "<think></think>".
bool model_is_granite42(const std::string& model_id);

// True for LFM3 ids or filenames ("lfm3", case-insensitive, basename only;
// never an LFM2 or LFM2.5 id). Its template (#522) has Granite 4.2's thinking
// switch on ChatML, except that thinking on opens "<think>" with no newline,
// and the GGUF does not add BOS: the template writes <|startoftext|>.
bool model_is_lfm3(const std::string& model_id);

// True for OLMoE ids or filenames containing "olmoe", "olmo-e", or
// "olmo_e", case-insensitive and basename only.
bool model_is_olmoe(const std::string& model_id);

// True for SmolLM3 ids or filenames ("smollm3", "smol-lm3" or "smol_lm3",
// case-insensitive, basename only).
bool model_is_smollm3(const std::string& model_id);

// True for DeepSeek-R1 ids or filenames ("deepseek-r1", "deepseek_r1" or
// "deepseekr1", case-insensitive, basename only), e.g.
// DeepSeek-R1-Distill-Qwen-1.5B. Checked before every other family: the
// distills' names also say "qwen" or "llama", but their template is
// DeepSeek's own (#903).
bool model_is_deepseek_r1(const std::string& model_id);

// True for models that emit chain-of-thought inside <think>…</think> before the
// user-visible answer (basename contains "thinking", e.g. lfm25-1.2b-thinking,
// LFM2.5-8B-A1B, the DeepSeek-R1 family, which reasons on every turn, and
// LFM3, whose template reasons unless told not to).
// These keep plain ChatML with no Qwen3 no-think prefill; postprocess strips
// think blocks for display/persist.
//
// The one answer to "does this model reason on a request" (#655). Plain chat
// (chat_format_for: no-think prefill off, think stripping on), a tool proposal
// (tool_template.cpp: the Jinja `enable_thinking`) and /v1/models
// `capabilities.reasoning` all read it. A model that is not thinking gets its
// template's no-think path (Qwen3, MiniCPM5, SmolLM3); a template without a
// thinking switch ignores it. It is the default a request overrides where the
// template can switch (decide_reasoning in reasoning_control.h, #648).
bool model_is_thinking(const std::string& model_id);

// Qwen3.x no-think generation prefill (matches Qwen3.5 Jinja with enable_thinking=false).
// Empty when the model is not Qwen3 (Qwen2.5-Coder must not receive <think> markers).
std::string qwen_no_think_gen_suffix(const std::string& model_id);

// MiniCPM5 (Phase 16 H16.1d). Plain ChatML plus TWO things nothing else needs:
// its template emits a literal <s> while the GGUF sets add_bos_token=false, and
// it reasons per turn unless given the same empty-think prefill Qwen3 uses.
// Measured, not assumed: without <s> the model closes the turn immediately; with
// <s> alone it opens <think>; with both it answers cleanly (0/3 leaks).
bool model_is_minicpm5(const std::string& model_id);

// Remove leading empty </think> blocks (whitespace-only inside tags).
std::string strip_empty_thinking_tags(std::string text);

// split_thinking(text).content (thinking_split.h). Removes complete
// <think>…</think> blocks (any content). If an unclosed
// <think> remains (n_predict cut mid-thought), drop from that open to EOF so
// the UI does not keep raw reasoning — which can leave an EMPTY string, and
// callers must handle that (see the empty-after-postprocess path in
// MainPage.cpp). A </think> with no opener before it (the model's template
// opened the reasoning) drops everything up to and including that closer.
// Leading/trailing whitespace cleaned.
std::string strip_thinking_blocks(std::string text);

// The earliest occurrence of any non-empty stop in `text` that ends at or after
// byte `new_from`, as {position, stop length}; position is npos when none.
// The earliest start wins; at the same start, the first stop in the list.
// `new_from` is where the text appended since the last check begins: a match
// that ended before it would already have been found then.
struct StopMatch {
    std::size_t pos = std::string::npos;
    std::size_t length = 0;
};
StopMatch find_stop_sequence(std::string_view text, const std::vector<std::string>& stops,
                             std::size_t new_from = 0);

// Stop-sequence check for streamed generation. Call after each piece is
// appended to `output`, with `new_from` = output's size before the append. A
// stop matches anywhere in the text, including inside a token piece (" bl" in
// " blue") and across pieces (Gemma's <end_of_turn>, split across
// llama_token_to_piece calls). On a match, `output` is cut where the stop
// starts, dropping the stop and anything after it, and the call returns true.
// Shared by the llama and ORT decode loops and mirrored by StopSequenceFilter,
// so their stop behaviour can't diverge.
bool apply_stop_sequences(std::string& output, const std::vector<std::string>& stops,
                          std::size_t new_from = 0);

// ---------------------------------------------------------------------------
// Per-architecture chat template
//
// Data-driven, backend-agnostic. Supported formats differ in delimiters, the
// assistant role label, how the system prompt is placed, the stop sequence and
// a per-model generation suffix. Built via chat_format_for().
// ---------------------------------------------------------------------------

enum class ChatFormatKind {
    ChatML,
    Gemma,
    Llama3,
    Phi3,
    Granite,
    Granite42,
    Olmoe,
    SmolLM3,
    DeepSeekR1,
    Lfm3
};

// How the system prompt is emitted.
// - DedicatedTurn: its own turn (ChatML / Llama-3 / Gemma 4 system role).
// - MergeIntoFirstUser: prepended to the first user turn (Gemma 3 has no system role).
enum class SystemStyle { DedicatedTurn, MergeIntoFirstUser };

// One completed exchange used when rendering a full multi-turn prompt.
struct ChatTurn {
    std::string user;
    std::string assistant;
};

struct ChatFormat {
    ChatFormatKind kind = ChatFormatKind::ChatML;

    // Delimiters / role labels.
    // Layout: turn_open + role_tag + role_sep + content + turn_close
    // Gemma 4 uses "<|turn>" and "<turn|>\n" with the Gemma 3 role layout.
    std::string turn_open;  // "<|im_start|>" | "<start_of_turn>" | "<|start_header_id|>"
    std::string turn_close; // "<|im_end|>\n" | "<end_of_turn>\n" | "<|eot_id|>"
    // Empty means assistant turns use turn_close.
    std::string assistant_turn_close;
    const std::string& assistant_close() const {
        return assistant_turn_close.empty() ? turn_close : assistant_turn_close;
    }
    std::string role_sep;      // "\n" | "\n" | "<|end_header_id|>\n\n"
    std::string user_tag;      // "user"
    std::string assistant_tag; // "assistant" | "model"
    std::string system_tag;    // "system"    | "" (Gemma 3: unused)
    std::string system_sep;    // ""          | "\n\n" (merge separator)
    SystemStyle system_style = SystemStyle::DedicatedTurn;

    std::vector<std::string> stop_sequences; // stop token(s); may be a prefix of assistant_close()
    std::string gen_suffix;                  // Qwen/MiniCPM5 no-think prefill; else ""

    // Include the generation prefill in completed assistant turns when required.
    bool gen_suffix_in_history = false;

    // Literal BOS the TEMPLATE must emit, for models whose GGUF declines to add
    // one (add_bos_token=false). Empty everywhere else — Gemma and Llama-3 GGUF
    // add BOS in the tokenizer, so emitting it here would double it. It lives
    // inside render_system_prefix so #169's pinned head counts it automatically
    // and cannot drift from render_prompt.
    std::string bos;

    // When true, postprocess_output strips full <think>…</think> reasoning
    // (the format renders the thinking path). Empty-think stripping for a
    // no-think prefill always runs.
    bool strip_thinking_content = false;

    // The generation prefill opens the reasoning block (gen_suffix ends with
    // "<think>\n": the Qwen3.5 and MiniCPM5 templates with thinking on), so
    // the reply starts inside it. split_output, ThinkingStreamSplitter and
    // ReasoningTokenCounter read the reply after reasoning_prefill().
    bool reasoning_opened = false;
    ThinkingMarkup thinking_markup = ThinkingMarkup::ThinkTags;
    // Text every completed assistant turn starts with when the template
    // re-renders the history, after the prefill gen_suffix_in_history adds.
    // Granite 4.2 puts an empty "<think></think>" there in both modes: past
    // reasoning is not replayed. Last field: positional initialisation of
    // the fields above stays valid (test_sdk_consumer.cpp).
    std::string history_assistant_prefix;
    std::string_view reasoning_prefill() const {
        return reasoning_opened ? kThinkOpenTag : std::string_view{};
    }

    // Full multi-turn prompt ending with the assistant generation header +
    // gen_suffix. History assistant headers also carry it when
    // gen_suffix_in_history is true, then history_assistant_prefix. History
    // turns are complete
    // (user + assistant) exchanges.
    std::string render_prompt(const std::string& system, const std::vector<ChatTurn>& history,
                              const std::string& final_user) const;

    // Delta appended onto a reused KV cache. prev_ended_with_stop == the previous
    // generation stopped on the stop token (turn already closed) vs cut short by
    // the n_predict cap.
    std::string render_delta(const std::string& user, bool prev_ended_with_stop) const;

    // #169: the exact prefix render_prompt emits before the first user turn —
    // what a context shift must pin (GenerateParams::n_keep is its token
    // count). Empty for MergeIntoFirstUser formats (Gemma 3), whose system text
    // lives inside the first user turn and cannot be pinned separately;
    // count_tokens("") still pins the BOS.
    std::string render_system_prefix(const std::string& system) const;

    // Output post-processing before display/persist: empty Qwen3 no-think tags;
    // full think blocks when strip_thinking_content (thinking catalogue models).
    std::string postprocess_output(std::string text) const;
    // The same, keeping what it removes: reasoning (thinking models only) and
    // the displayed content. postprocess_output(t) == split_output(t).content.
    ThinkingSplit split_output(std::string text) const;
};

// Select the chat format for a catalogue id / filename (as model_is_qwen does
// today). |thinking| picks the template's thinking or no-think path where it
// has both (Qwen3 / Qwen3.5, MiniCPM5, SmolLM3, catalogue Gemma 4 E2B IT); any other template only
// splits <think> blocks off the reply with it. Callers take it from
// decide_reasoning (reasoning_control.h). The one-argument form is the
// model's own behaviour, model_is_thinking(model_id).
ChatFormat chat_format_for(const std::string& model_id, bool thinking);
ChatFormat chat_format_for(const std::string& model_id);

struct InferenceParams;

// Turn a one-shot run's user message into the model's chat request, for
// run_inference (CLI --chat, headless text bench): params.prompt becomes the
// single-turn template selected by params.model_path, stop_sequences the
// template's stops, and chat_template true so the markers are tokenised as
// special tokens. Rendering without that flag feeds the model its own markers
// as plain text (#862), so the three are set here and nowhere else.
void apply_chat_template(InferenceParams& params, const std::string& system_prompt);

} // namespace xllama
