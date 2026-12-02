# Miscellaneous APIs

## Tool budget error

Format the overflow error for a tool proposal. The baseline counts the same
retained transcript rendered without tools. The formatter sets `param` when
either the baseline or the added tool tokens independently exceed the input
budget and the other fits. Pass `-1` for an unavailable baseline.

```cpp
struct ToolBudgetError {
    std::string message;
    const char* param = ""; // "tools", "messages", or empty
    const char* code = kContextLengthExceeded; // "context_length_exceeded"
};

ToolBudgetError tool_prompt_too_long(int n_tokens, int n_tokens_without_tools, int n_predict,
                                     int n_ctx);
```

## Cancel Policy

```cpp
enum class CancelTarget {
    None,     // nothing is running
    Image,    // diffuse-cancel.flag
    Training, // the training abort flag
    Text,     // the inference abort flag
};

CancelTarget cancel_target(bool image_running, bool training_running, bool text_running);
```

Precedence: image > training > text.

## JSON Utilities

```cpp
std::string json_escape(const std::string& s);
bool json_read_string(const std::string& s, size_t& pos, std::string& out);
```

## Speculative Decoding (Phase 15 W2)

```cpp
inline constexpr int kSpecDraftKDefault = 2;
inline constexpr int kSpecNgramDefault = 2;

std::vector<int32_t> prompt_lookup_draft(const std::vector<int32_t>& history,
                                         int n_gram = kSpecNgramDefault,
                                         int k_max = kSpecDraftKDefault);
```

## Personalization (Phase 11)

```cpp
struct PersonalizeSpec {
    std::string base_model;
    std::string dataset_path = "training/samples.jsonl";
    std::string out_dir = "training/out/personalized";
    std::string name = "personalized"; // job name: the trained id the run publishes
    int last_block = -1;
    int epochs = 8;
    float learning_rate = 2e-4f;
    int n_ctx_train = 256;
    std::string eval_prompt;
    std::string eval_expect_contains;
    double max_retention_loss_increase = kPersonalizeMaxRetentionLossIncrease; // 1.5
    bool include_lan_samples = false;
};

bool build_personalize_job(const PersonalizeSpec& spec, TrainingJob& out,
                           std::string* err = nullptr);
std::vector<std::string> last_block_param_filter(int last_block);
int guess_last_block_from_model_id(const std::string& model_id);

// Each run is a trained model of its own (#1076).
struct PersonalizeTarget {
    std::string id;
    std::string display;
};
std::string trained_id_from_name(std::string_view name);
std::optional<PersonalizeTarget> personalize_target(std::string_view name, std::time_t now,
                                                    const std::vector<std::string>& reserved_ids,
                                                    std::string* err = nullptr);

struct PreferenceSampleCounts {
    int gui = 0;
    int lan = 0;
};
PreferenceSampleCounts count_preference_samples(const std::string& samples_path);
std::string format_sample_counts(const PreferenceSampleCounts& counts, bool include_lan_samples);
```

`PreferenceSampleCounts::usable(include_lan_samples)` is what a run takes: the
pad samples, plus the LAN ones when the user opted in. `include_lan_samples`
false makes `build_personalize_job` set `TrainingJob::gui_samples_only`.

`personalize_target` names the model a run publishes: an empty name gives
`personalized-<YYYYMMDD-HHMMSS>` (UTC) shown as "Personalized <date time> UTC",
a name gives `trained_id_from_name(name)` shown as typed. It refuses a name
longer than 64 characters, one of which nothing makes an id, and one whose id is
in `reserved_ids` (catalogue and override ids, and trained LoRA adapters).

What a run shows while it runs and when it ends, shared by the GUI and the LAN
status so both say the same thing:

```cpp
double train_progress_fraction(const DeviceTrainProgress& p);   // [0, 1], never decreases
std::string format_train_status(const DeviceTrainProgress& p);  // one status line

enum class TrainOutcomeKind { Published, RetentionRejected, Cancelled, PublishFailed, Failed };

struct TrainOutcome {
    TrainOutcomeKind kind = TrainOutcomeKind::Failed;
    double retention_base = 0.0;
    double retention_trained = 0.0;
    double retention_limit = 0.0;
    std::string reason;
    std::string model; // Published: the trained id the run published as
};

const char* train_outcome_name(TrainOutcomeKind kind);
TrainOutcome make_train_outcome(const TrainingResult& result, bool published,
                                const std::string& publish_error, double retention_limit);
std::string format_train_outcome(const TrainOutcome& outcome);
```

The fraction gives prepare 5 %, retention base 10 %, train 70 %, retention check
10 % and export 5 %. The status line shows time left only after the first epoch,
from the pace of the train stage. `make_train_outcome` tells a cancellation from
`TrainingResult::aborted` and a retention rejection from the two readings and
the limit, never from the error text.

## Preference Capture

```cpp
bool preference_label_valid(const std::string& label);

enum class SampleOrigin { Gui, Lan };
const char* sample_origin_name(SampleOrigin origin); // "gui" | "lan"
SampleOrigin preference_sample_origin(const std::string& jsonl_line);

std::string format_preference_sample_jsonl(
    SampleOrigin origin,
    const std::string& label,
    const std::vector<std::pair<std::string, std::string>>& messages,
    const std::string& preferred_assistant = {},
    const std::string& ts_iso = {});
bool append_preference_sample_file(const std::string& path, const std::string& jsonl_line);
inline const char* kPreferenceSamplesRelPath = "training/samples.jsonl";
```

`preference_sample_origin` returns `Gui` only for a JSON object whose top-level
`origin` is `"gui"`. A line with no origin, an unknown value or a line that does
not parse is `Lan`, the less trusted origin.

## Basic content filter (Store SKU)

A packaged phrase list, not a classifier. The Store SKU turns it on by default;
Developer Mode leaves it off. The user can turn it off after an age/consent
confirmation. That choice is the LocalState knob `mature-content.opt-in`.

```cpp
struct ContentFilter {
    std::vector<std::string> phrases;
};

ContentFilter parse_content_filter_list(std::string_view text);
ContentFilter default_content_filter();
bool content_filter_blocks(std::string_view text, const ContentFilter& filter);
std::size_t content_filter_tail_window(const ContentFilter& filter);
std::size_t content_filter_utf8_floor(std::string_view s, std::size_t i);
struct StreamContentFilter {
    ContentFilter filter;
    std::string accum;
    std::size_t shown;
    bool blocked;
};
struct StreamFilterDelta {
    std::string emit;
    bool blocked;
};
StreamFilterDelta stream_content_filter_push(StreamContentFilter& state,
                                             std::string_view tok);
StreamFilterDelta stream_content_filter_finish(StreamContentFilter& state);
struct MatureContentOptIn {
    bool enabled = false;
    std::string confirmed_on;
};

MatureContentOptIn parse_mature_content_opt_in(std::string_view knob_text);
std::string format_mature_content_opt_in(bool enabled, std::string_view iso_date);
std::string mature_content_opt_in_date_for_save(bool unfiltered, bool already_enabled,
                                                std::string_view existing_date,
                                                std::string_view today);
bool retain_kv_after_turn(bool kv_reuse, bool complete, bool ep_kv_ok, bool filter_blocked);
bool mature_content_opt_in_enabled(std::string_view knob_text);
bool store_content_filter_enabled(bool store_sku, std::string_view knob_text);
std::string apply_output_content_filter(std::string_view output, bool enabled,
                                        const ContentFilter& filter);
```
