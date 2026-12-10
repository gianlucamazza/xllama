// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
//
// The autopilot script contract. Every console gate is written in this
// language, so a rule that is wrong here is wrong for all nine of them — and
// until this file existed none of those rules were covered by anything: the
// driver is UWP-only, so the checks could only be exercised by deploying to a
// console and watching what broke.

#include "xllama/autopilot.h"
#include "xllama/benchmark_identity.h"

#include <doctest/doctest.h>

using xllama::autopilot_op_known;
using xllama::AutopilotAction;
using xllama::validate_autopilot_script;

namespace {

AutopilotAction op(const char* name) {
    AutopilotAction a;
    a.op = name;
    return a;
}

bool ok(const std::vector<AutopilotAction>& actions, bool store_sku = false) {
    std::string err;
    return validate_autopilot_script(actions, store_sku, err);
}

std::string why(const std::vector<AutopilotAction>& actions, bool store_sku = false) {
    std::string err;
    validate_autopilot_script(actions, store_sku, err);
    return err;
}

AutopilotAction send(const wchar_t* text) {
    AutopilotAction a = op("send");
    a.arg = text;
    a.has_text = true;
    return a;
}

} // namespace

TEST_CASE("autopilot: the op table matches what the driver implements") {
    for (const char* name : {"send",
                             "new_chat",
                             "load_chat",
                             "set_model",
                             "set_api",
                             "api_token",
                             "set_routing",
                             "set_sampling",
                             "set_kv_reuse",
                             "set_taesd",
                             "set_system_prompt",
                             "wait_idle",
                             "generate_image",
                             "mark",
                             "show_pane",
                             "rate",
                             "start_train",
                             "train_status",
                             "gpu_selftest",
                             "dump_logits",
                             "dump_dashboard",
                             "focus",
                             "press",
                             "wait",
                             "set_dictation",
                             "dictate_wav",
                             "dictate_hold",
                             "dictate_discard",
                             "quit"})
        CHECK(autopilot_op_known(name));

    CHECK_FALSE(autopilot_op_known("sned"));  // typo
    CHECK_FALSE(autopilot_op_known("SEND"));  // case matters
    CHECK_FALSE(autopilot_op_known("send ")); // trailing space
    CHECK_FALSE(autopilot_op_known(""));
}

TEST_CASE("autopilot: an empty script is rejected") {
    CHECK_FALSE(ok({}));
    CHECK(why({}) == "empty 'actions'");
}

TEST_CASE("autopilot: an unknown op is caught before anything runs") {
    // The point of the whole file: this used to surface only when the driver
    // reached the action, by which time the earlier ones had already changed
    // settings.json, the chats folder and the selected model.
    std::vector<AutopilotAction> script = {op("new_chat"), send(L"hello"), op("teleport")};
    CHECK_FALSE(ok(script));
    CHECK(why(script) == "action 2: unknown op 'teleport'");
}

TEST_CASE("autopilot: payload-carrying ops reject an empty payload") {
    for (const char* name :
         {"send", "load_chat", "set_model", "generate_image", "dump_logits", "rate"}) {
        CAPTURE(name);
        CHECK_FALSE(ok({op(name)}));
    }
    // ...and accept a non-empty one.
    AutopilotAction m = op("set_model");
    m.arg = L"lfm25-350m";
    CHECK(ok({m}));
}

TEST_CASE("autopilot: mark requires a label") {
    // Without one the host is waiting for a name that never arrives: the run
    // stalls until the mark times out rather than failing. A silent hang is the
    // worst of the available outcomes.
    CHECK_FALSE(ok({op("mark")}));
    CHECK(why({op("mark")}) == "action 0 mark: 'label' is required");

    AutopilotAction m = op("mark");
    m.label = L"01-chat-answer";
    CHECK(ok({m}));

    // The label lives in its own slot, not in the shared payload: putting it in
    // `arg` is what show_pane would have done by accident, and it must not pass.
    AutopilotAction wrong = op("mark");
    wrong.arg = L"01-chat-answer";
    CHECK_FALSE(ok({wrong}));
}

TEST_CASE("autopilot: show_pane needs a known pane and a label") {
    auto pane = [](const wchar_t* name, const wchar_t* label) {
        AutopilotAction a = op("show_pane");
        a.arg = name;
        a.label = label;
        return a;
    };
    for (const wchar_t* name : {L"settings", L"history", L"image"}) {
        CAPTURE(name);
        CHECK(ok({pane(name, L"03-pane")}));
    }
    // A pane with no coroutine behind it would open nothing and then time out
    // waiting for a dialog that is never coming.
    CHECK_FALSE(ok({pane(L"chat", L"03-pane")}));
    CHECK_FALSE(ok({pane(L"Settings", L"03-pane")})); // case matters
    CHECK_FALSE(ok({pane(L"", L"03-pane")}));
    CHECK(why({pane(L"chat", L"03-pane")}) ==
          "action 0 show_pane: 'name' must be one of settings|history|image");

    // Both are required, and the label is the half that would fail silently:
    // the pane would open, nobody would be waiting for it, and the action would
    // sit there until its timeout.
    CHECK_FALSE(ok({pane(L"settings", L"")}));
    CHECK(why({pane(L"settings", L"")}) == "action 0 show_pane: 'label' is required");
}

TEST_CASE("autopilot: set_routing accepts only 0..2") {
    for (int r : {0, 1, 2}) {
        AutopilotAction a = op("set_routing");
        a.routing = r;
        CAPTURE(r);
        CHECK(ok({a}));
    }
    for (int r : {-1, 3, 99}) {
        AutopilotAction a = op("set_routing");
        a.routing = r;
        CAPTURE(r);
        CHECK_FALSE(ok({a}));
    }
}

TEST_CASE("autopilot: set_sampling needs at least one key") {
    CHECK_FALSE(ok({op("set_sampling")}));

    AutopilotAction a = op("set_sampling");
    a.temperature = 0.7;
    CHECK(ok({a}));

    // Negative means "leave unchanged", so n_predict alone is a real request.
    AutopilotAction b = op("set_sampling");
    b.n_predict = 80;
    CHECK(ok({b}));
}

TEST_CASE("autopilot: top_p must be in (0, 1]") {
    auto with_top_p = [](double v) {
        AutopilotAction a = op("set_sampling");
        a.top_p = v;
        return std::vector<AutopilotAction>{a};
    };
    CHECK(ok(with_top_p(1.0)));   // the closed end
    CHECK(ok(with_top_p(0.001))); // just inside the open end
    CHECK_FALSE(ok(with_top_p(0.0)));
    CHECK_FALSE(ok(with_top_p(1.0001)));
    // Unset (negative) is not a value, so it must not trip the range check —
    // but on its own it is also not a sampling key.
    AutopilotAction unset = op("set_sampling");
    unset.top_k = 40;
    CHECK(ok({unset}));
}

TEST_CASE("autopilot: toggles require 'enabled' rather than defaulting to off") {
    for (const char* name : {"set_kv_reuse", "set_taesd"}) {
        CAPTURE(name);
        // Without the key, the default false would mean "disable" — an op that
        // did nothing would still be reported as applied.
        CHECK_FALSE(ok({op(name)}));

        AutopilotAction on = op(name);
        on.has_enabled = true;
        on.enabled = true;
        CHECK(ok({on}));

        AutopilotAction off = op(name);
        off.has_enabled = true;
        off.enabled = false;
        CHECK(ok({off}));
    }
}

TEST_CASE("autopilot: set_system_prompt requires the key, not a non-empty value") {
    CHECK_FALSE(ok({op("set_system_prompt")}));

    AutopilotAction clear = op("set_system_prompt");
    clear.has_text = true;
    clear.arg = L""; // clearing the prompt is a legitimate request
    CHECK(ok({clear}));
}

TEST_CASE("autopilot: set_api is rejected in the Store SKU, accepted otherwise") {
    AutopilotAction a = op("set_api");
    a.has_enabled = true;
    a.enabled = true;
    CHECK(ok({a}, /*store_sku=*/false));
    CHECK_FALSE(ok({a}, /*store_sku=*/true));
    CHECK(why({a}, true) == "action 0 set_api: LAN API not available in Store SKU");
}

TEST_CASE("autopilot: rate is rejected in the Store SKU, accepted otherwise") {
    AutopilotAction a = op("rate");
    a.arg = L"like";
    CHECK(ok({a}, /*store_sku=*/false));
    CHECK_FALSE(ok({a}, /*store_sku=*/true));
    CHECK(why({a}, true) == "action 0 rate: feedback not available in Store SKU");
    AutopilotAction sampling = op("set_sampling");
    sampling.temperature = 0.7;
    CHECK_FALSE(ok({sampling, a}, /*store_sku=*/true));
    CHECK(why({sampling, a}, true) == "action 1 rate: feedback not available in Store SKU");
}

TEST_CASE("autopilot: UI GPU diagnostics validate before execution") {
    CHECK(ok({op("gpu_selftest")}));
    auto logits = op("dump_logits");
    CHECK_FALSE(ok({logits}));
    logits.arg = L"one raw prompt";
    CHECK_FALSE(ok({logits}));
    logits.has_text = true;
    CHECK(ok({op("wait_idle"), op("gpu_selftest"), logits}));
}

TEST_CASE("autopilot: gpu_selftest takes an optional hardware declaration") {
    // Absent: the rows keep the undeclared label, as before the field existed.
    AutopilotAction bare = op("gpu_selftest");
    CHECK(ok({bare}));
    CHECK(xllama::declared_benchmark_host(bare.hardware) == "xbox-unknown");

    for (const char* sku : {"xbox-series-s", "xbox-series-x"}) {
        AutopilotAction a = op("gpu_selftest");
        a.has_hardware = true;
        a.hardware = sku;
        CHECK(ok({a}));
        CHECK(xllama::declared_benchmark_host(a.hardware) == std::string(sku) + "-declared");
    }

    // A value that is not a declaration would be labelled xbox-unknown without
    // a word; the script is refused before it runs instead.
    for (const char* bad : {"", "series-s", "Xbox-Series-S", "xbox-series-s ", "xbox-series-s,x"}) {
        AutopilotAction a = op("gpu_selftest");
        a.has_hardware = true;
        a.hardware = bad;
        CHECK_FALSE(ok({a}));
        CHECK(why({a}) ==
              "action 0 gpu_selftest: 'hardware' must be xbox-series-s or xbox-series-x");
    }
}

TEST_CASE("autopilot: only gpu_selftest accepts a hardware declaration") {
    AutopilotAction logits = op("dump_logits");
    logits.arg = L"one raw prompt";
    logits.has_text = true;
    logits.has_hardware = true;
    logits.hardware = "xbox-series-s";
    CHECK(why({op("wait_idle"), logits}) ==
          "action 1 dump_logits: 'hardware' is only read by gpu_selftest");
    AutopilotAction idle = op("wait_idle");
    idle.has_hardware = true;
    CHECK_FALSE(ok({idle}));
}

TEST_CASE("benchmark hardware: the declarable SKUs are one list") {
    CHECK(xllama::is_benchmark_hardware("xbox-series-s"));
    CHECK(xllama::is_benchmark_hardware("xbox-series-x"));
    for (const char* bad : {"", "xbox-unknown", "xbox-series-s-declared", "xbox-series-s\n"})
        CHECK_FALSE(xllama::is_benchmark_hardware(bad));
}

TEST_CASE("autopilot: wait_idle is a no-payload park") {
    CHECK(ok({op("wait_idle")}));
    AutopilotAction timed = op("wait_idle");
    timed.timeout = std::chrono::seconds{120};
    CHECK(ok({timed}));
}

TEST_CASE("autopilot: generate_image needs at least one step") {
    AutopilotAction a = op("generate_image");
    a.arg = L"pixel art robot";
    a.steps = 1;
    CHECK(ok({a}));
    a.steps = 0;
    CHECK_FALSE(ok({a}));
    a.steps = -3;
    CHECK_FALSE(ok({a}));
}

TEST_CASE("autopilot: a negative timeout is rejected") {
    AutopilotAction a = send(L"hi");
    a.timeout = std::chrono::seconds{-1};
    CHECK_FALSE(ok({a}));
    a.timeout = std::chrono::seconds{0}; // 0 means "per-op default"
    CHECK(ok({a}));
}

TEST_CASE("autopilot: the error names the offending action, not just the problem") {
    // Gate scripts are generated, sometimes long. "action 3" is the difference
    // between a fix and a hunt.
    std::vector<AutopilotAction> script = {op("new_chat"), send(L"a"), send(L"b"),
                                           op("set_sampling")};
    CHECK(why(script).rfind("action 3 set_sampling:", 0) == 0);
}

TEST_CASE("autopilot: a realistic gate script validates") {
    AutopilotAction model = op("set_model");
    model.arg = L"lfm25-350m";
    AutopilotAction routing = op("set_routing");
    routing.routing = 0;
    AutopilotAction kv = op("set_kv_reuse");
    kv.has_enabled = true;
    kv.enabled = true;
    AutopilotAction mark = op("mark");
    mark.label = L"01-chat-answer";

    CHECK(ok({model, routing, kv, op("new_chat"), send(L"What can you do?"), mark, op("quit")}));

    AutopilotAction wait = op("wait_idle");
    wait.timeout = std::chrono::seconds{120};
    AutopilotAction image = op("generate_image");
    image.arg = L"a red sports car on a mountain road at sunset";
    image.steps = 1;
    CHECK(ok({wait, image, op("quit")}));
}

TEST_CASE("autopilot: dump_dashboard needs nothing and takes no declaration (#1040)") {
    std::string err;
    CHECK(validate_autopilot_script({op("wait_idle"), op("dump_dashboard")}, false, err));
    AutopilotAction a = op("dump_dashboard");
    a.has_hardware = true;
    a.hardware = "xbox-series-s";
    CHECK_FALSE(validate_autopilot_script({a}, false, err));
    CHECK(err.find("only read by gpu_selftest") != std::string::npos);
}

TEST_CASE("autopilot: set_dictation names a model and a Whisper language, no default") {
    AutopilotAction a = op("set_dictation");
    a.arg = L"whisper-small-dml-fp16";
    a.language = "it";
    a.has_language = true;
    CHECK(ok({a}));

    AutopilotAction no_model = a;
    no_model.arg.clear();
    CHECK(why({no_model}).find("payload") != std::string::npos);

    AutopilotAction no_language = a;
    no_language.language.clear();
    no_language.has_language = false;
    CHECK(why({no_language}).find("'language'") != std::string::npos);

    AutopilotAction bad_language = a;
    bad_language.language = "italian";
    CHECK(why({bad_language}).find("Whisper language") != std::string::npos);

    // Only set_dictation reads it.
    AutopilotAction stray = send(L"hi");
    stray.language = "it";
    stray.has_language = true;
    CHECK(why({stray}).find("only read by set_dictation") != std::string::npos);

    CHECK(why({a}, /*store_sku=*/true).find("Store SKU") != std::string::npos);
}

TEST_CASE("autopilot: dictate_wav reads a plain LocalState .wav name") {
    AutopilotAction a = op("dictate_wav");
    a.arg = L"dictate-clip.wav";
    CHECK(ok({a}));
    CHECK(why({a}, /*store_sku=*/true).find("Store SKU") != std::string::npos);

    for (const wchar_t* bad : {L"..\\settings.json", L"chats\\clip.wav", L"clip.txt"}) {
        AutopilotAction b = a;
        b.arg = bad;
        CHECK(why({b}).find("ending in .wav") != std::string::npos);
    }
    AutopilotAction empty = a;
    empty.arg.clear();
    CHECK(why({empty}).find("payload") != std::string::npos);
}

TEST_CASE("autopilot: a dictation gate script validates") {
    AutopilotAction set = op("set_dictation");
    set.arg = L"whisper-base-cpu-fp32";
    set.language = "en";
    set.has_language = true;
    AutopilotAction dictate = op("dictate_wav");
    dictate.arg = L"dictate-clip.wav";
    CHECK(ok({op("new_chat"), set, op("wait_idle"), dictate, op("quit")}));
}

TEST_CASE("autopilot: the live-microphone ops need a bounded hold_ms") {
    for (const char* name : {"dictate_hold", "dictate_discard"}) {
        AutopilotAction a = op(name);
        CHECK(why({a}).find("'hold_ms'") != std::string::npos); // no default
        a.has_hold_ms = true;
        a.hold_ms = 3000;
        CHECK(ok({a}));
        a.hold_ms = xllama::kDictateHoldMinMs;
        CHECK(ok({a}));
        a.hold_ms = xllama::kDictateHoldMaxMs;
        CHECK(ok({a}));
        a.hold_ms = xllama::kDictateHoldMinMs - 1;
        CHECK(why({a}).find("'hold_ms' must be") != std::string::npos);
        a.hold_ms = xllama::kDictateHoldMaxMs + 1;
        CHECK(why({a}).find("'hold_ms' must be") != std::string::npos);
        a.hold_ms = 3000;
        CHECK(why({a}, /*store_sku=*/true).find("Store SKU") != std::string::npos);
    }
    // The cap stays under the recorder's 30 s, so a hold ends on its release.
    CHECK(xllama::kDictateHoldMaxMs < 30000);

    AutopilotAction stray = op("dictate_wav");
    stray.arg = L"clip.wav";
    stray.has_hold_ms = true;
    stray.hold_ms = 1000;
    CHECK(why({stray}).find("only read by dictate_hold") != std::string::npos);
}

TEST_CASE("autopilot: a live-microphone gate script validates") {
    AutopilotAction set = op("set_dictation");
    set.arg = L"whisper-base-cpu-fp32";
    set.language = "en";
    set.has_language = true;
    AutopilotAction hold = op("dictate_hold");
    hold.has_hold_ms = true;
    hold.hold_ms = 4000;
    AutopilotAction discard = op("dictate_discard");
    discard.has_hold_ms = true;
    discard.hold_ms = 1500;
    CHECK(ok({op("new_chat"), set, op("wait_idle"), hold, discard, op("quit")}));
}

namespace {
AutopilotAction bar(const char* name, const char* target) {
    AutopilotAction a = op(name);
    a.target = target;
    return a;
}
AutopilotAction wait_s(int seconds) {
    AutopilotAction a = op("wait");
    a.wait_seconds = seconds;
    return a;
}
} // namespace

TEST_CASE("autopilot: focus and press name a bottom-bar button") {
    for (const char* t :
         {"settings", "new", "history", "image", "address", "dictate", "run", "cancel"}) {
        CHECK(ok({bar("focus", t)}));
        CHECK(ok({bar("press", t)}));
    }
    CHECK(why({op("wait_idle"), bar("press", "adress")}) ==
          "action 1 press: unknown target 'adress'");
    CHECK(why({bar("focus", "")}) == "action 0 focus: unknown target ''");
    CHECK_FALSE(ok({bar("press", "Address")})); // case matters
}

TEST_CASE("autopilot: image and address are not bar targets in the Store SKU") {
    CHECK_FALSE(ok({bar("press", "address")}, true));
    CHECK_FALSE(ok({bar("press", "dictate")}, true)); // no microphone in the Store package
    CHECK_FALSE(ok({bar("focus", "image")}, true));
    CHECK(ok({bar("focus", "run")}, true));
}

TEST_CASE("autopilot: only focus and press read 'target'") {
    AutopilotAction m = op("mark");
    m.label = L"x";
    m.target = "address";
    CHECK(why({m}) == "action 0 mark: 'target' is only read by focus and press");
}

TEST_CASE("autopilot: wait needs seconds within the cap") {
    CHECK(ok({wait_s(1)}));
    CHECK(ok({wait_s(xllama::kAutopilotMaxWaitSeconds)}));
    CHECK_FALSE(ok({op("wait")})); // key missing
    CHECK_FALSE(ok({wait_s(0)}));
    CHECK(why({wait_s(xllama::kAutopilotMaxWaitSeconds + 1)}) ==
          "action 0 wait: 'seconds' must be 1.." +
              std::to_string(xllama::kAutopilotMaxWaitSeconds));
}

TEST_CASE("autopilot: the #1019 address check script validates") {
    AutopilotAction m = op("mark");
    m.label = L"a-header";
    CHECK(ok({op("wait_idle"), op("dump_dashboard"), m, bar("focus", "address"), m,
              bar("press", "address"), m, wait_s(35), m, bar("press", "address"),
              bar("press", "address"), m}));
}

TEST_CASE("autopilot: main's bar ops and the dictation ops validate side by side") {
    // Both branches added ops and per-op fields (#1019 focus/press/wait with
    // target and seconds; #1089 dictation with language and hold_ms). Each
    // field stays with its own ops, and a script may use both sets.
    AutopilotAction set = op("set_dictation");
    set.arg = L"whisper-base-cpu-fp32";
    set.language = "en";
    set.has_language = true;
    AutopilotAction hold = op("dictate_hold");
    hold.has_hold_ms = true;
    hold.hold_ms = 2000;
    CHECK(ok({set, bar("focus", "dictate"), wait_s(1), hold, bar("press", "run")}));

    AutopilotAction hold_with_target = hold;
    hold_with_target.target = "dictate";
    CHECK(why({hold_with_target}).find("'target' is only read by focus and press") !=
          std::string::npos);
    AutopilotAction press_with_hold = bar("press", "dictate");
    press_with_hold.has_hold_ms = true;
    press_with_hold.hold_ms = 2000;
    CHECK(why({press_with_hold}).find("only read by dictate_hold") != std::string::npos);
    AutopilotAction press_with_language = bar("press", "dictate");
    press_with_language.language = "en";
    press_with_language.has_language = true;
    CHECK(why({press_with_language}).find("only read by set_dictation") != std::string::npos);
}

TEST_CASE("autopilot: api_token names make or remove, and not in the Store SKU (#1195)") {
    AutopilotAction a = op("api_token");
    a.arg = L"make";
    CHECK(why({a}, false).empty());
    a.arg = L"remove";
    CHECK(why({a}, false).empty());
    CHECK(why({a}, true) == "action 0 api_token: LAN API not available in Store SKU");
    a.arg = L"rotate";
    CHECK(why({a}, false) == "action 0 api_token: 'name' must be make or remove");
    a.arg = L"";
    CHECK(why({a}, false) == "action 0 api_token: 'name' must be make or remove");
}
