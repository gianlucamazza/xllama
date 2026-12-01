// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
// content_filter.h: basic Store SKU output filter and opt-in knob.

#include "xllama/content_filter.h"
#include "xllama/local_knob.h"

#include "test_tmpdir.h"
#include <doctest/doctest.h>

#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>

using xllama::apply_output_content_filter;
using xllama::content_filter_blocks;
using xllama::content_filter_tail_window;
using xllama::content_filter_utf8_floor;
using xllama::default_content_filter;
using xllama::format_mature_content_opt_in;
using xllama::kFilteredReplyMessage;
using xllama::kMatureContentOptInFile;
using xllama::mature_content_opt_in_date_for_save;
using xllama::mature_content_opt_in_enabled;
using xllama::parse_content_filter_list;
using xllama::parse_mature_content_opt_in;
using xllama::retain_kv_after_turn;
using xllama::store_content_filter_enabled;
using xllama::stream_content_filter_finish;
using xllama::stream_content_filter_push;
using xllama::StreamContentFilter;

namespace {

std::string packaged_list() {
    std::ifstream in(CONTENT_FILTER_PATH, std::ios::binary);
    std::stringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

} // namespace

TEST_CASE("content filter: default list blocks listed phrases and keeps ordinary chat") {
    const auto filter = default_content_filter();
    REQUIRE_FALSE(filter.phrases.empty());
    CHECK(content_filter_blocks("prefix rape suffix", filter));
    CHECK(content_filter_blocks("RAPE", filter));
    CHECK_FALSE(content_filter_blocks("hello, how are you?", filter));
    CHECK_FALSE(content_filter_blocks("", filter));
    CHECK_FALSE(content_filter_blocks("xllama-filter-test-block", filter));
}

TEST_CASE("content filter: comments and blanks are ignored") {
    const auto filter = parse_content_filter_list("# heading\n\n  foo  \n#skip\nbar\n");
    REQUIRE(filter.phrases.size() == 2);
    CHECK(filter.phrases[0] == "foo");
    CHECK(filter.phrases[1] == "bar");
    CHECK(content_filter_blocks("say Foo please", filter));
    CHECK_FALSE(content_filter_blocks("food", filter)); // word boundary
}

TEST_CASE("content filter: apply replaces a blocked reply with the report message") {
    const auto filter = parse_content_filter_list("xllama-filter-test-block\n");
    const std::string ok = apply_output_content_filter("plain reply", true, filter);
    CHECK(ok == "plain reply");
    const std::string blocked =
        apply_output_content_filter("xllama-filter-test-block", true, filter);
    CHECK(blocked == kFilteredReplyMessage);
    CHECK(blocked.find("Report inappropriate generated content") != std::string::npos);
    CHECK(blocked.find("basic") != std::string::npos);
    const std::string off = apply_output_content_filter("xllama-filter-test-block", false, filter);
    CHECK(off == "xllama-filter-test-block");
}

TEST_CASE("content filter: stems and prefixes, not false positives") {
    const auto filter = parse_content_filter_list("foo\nrape\nbehead\n");
    CHECK(content_filter_blocks("say Foo please", filter));
    CHECK_FALSE(content_filter_blocks("food", filter));
    CHECK(content_filter_blocks("raped", filter));
    CHECK(content_filter_blocks("beheading", filter));
    CHECK_FALSE(content_filter_blocks("grape", filter));
    CHECK_FALSE(content_filter_blocks("a grape on the table", filter));
}

TEST_CASE("content filter: streaming holds a tail window and aborts before a match") {
    StreamContentFilter state;
    state.filter = parse_content_filter_list("rape\n");
    CHECK(content_filter_tail_window(state.filter) == 4);
    auto a = stream_content_filter_push(state, "hello ");
    CHECK_FALSE(a.blocked);
    auto b = stream_content_filter_push(state, "ra");
    CHECK_FALSE(b.blocked);
    CHECK(b.emit.find("ra") == std::string::npos);
    auto c = stream_content_filter_push(state, "pe");
    CHECK(c.blocked);
    CHECK(c.emit.empty());
    CHECK(state.accum.find("rape") != std::string::npos);
    CHECK(state.shown + content_filter_tail_window(state.filter) >= state.accum.size() - 2);
    auto rest = stream_content_filter_push(state, "d afterwards");
    CHECK(rest.blocked);
    CHECK(rest.emit.empty());
    StreamContentFilter ok;
    ok.filter = parse_content_filter_list("rape\n");
    auto d = stream_content_filter_push(ok, "hello world");
    CHECK_FALSE(d.blocked);
    auto e = stream_content_filter_finish(ok);
    CHECK_FALSE(e.blocked);
    CHECK(d.emit + e.emit == "hello world");
}

TEST_CASE("content filter: streaming covers reasoning text") {
    StreamContentFilter state;
    state.filter = parse_content_filter_list("rape\n");
    auto a = stream_content_filter_push(state, "<think>let me ");
    CHECK_FALSE(a.blocked);
    auto b = stream_content_filter_push(state, "think about ra");
    CHECK_FALSE(b.blocked);
    CHECK(b.emit.find("ra") == std::string::npos);
    auto c = stream_content_filter_push(state, "pe in the draft</think>");
    CHECK(c.blocked);
    CHECK(c.emit.empty());
    CHECK(state.accum.find("rape") != std::string::npos);
}

TEST_CASE("content filter: streaming tail does not split a UTF-8 character") {
    StreamContentFilter state;
    state.filter = parse_content_filter_list("xxxx\n");
    CHECK(content_filter_tail_window(state.filter) == 4);
    const std::string text = std::string("h") + "\xC3\xA9" + "llo"; // é is C3 A9
    CHECK(text.size() == 6);
    CHECK(content_filter_utf8_floor(text, 2) == 1); // byte 2 is the é continuation
    auto a = stream_content_filter_push(state, text);
    CHECK_FALSE(a.blocked);
    CHECK(a.emit == "h");
    auto e = stream_content_filter_finish(state);
    CHECK_FALSE(e.blocked);
    CHECK(a.emit + e.emit == text);
}

TEST_CASE("content filter: blocked turn does not retain KV") {
    CHECK(retain_kv_after_turn(true, true, true, false));
    CHECK_FALSE(retain_kv_after_turn(true, true, true, true));
    CHECK_FALSE(retain_kv_after_turn(false, true, true, false));
    CHECK_FALSE(retain_kv_after_turn(true, false, true, false));
    CHECK_FALSE(retain_kv_after_turn(true, true, false, false));
}

TEST_CASE("content filter: Settings save keeps the confirmation date") {
    CHECK(mature_content_opt_in_date_for_save(true, true, "2026-11-01", "2026-12-01") ==
          "2026-11-01");
    CHECK(mature_content_opt_in_date_for_save(true, false, "2026-11-01", "2026-12-01") ==
          "2026-12-01");
    CHECK(mature_content_opt_in_date_for_save(false, true, "2026-11-01", "2026-12-01").empty());
    CHECK(mature_content_opt_in_date_for_save(true, false, "", "2026-12-01") == "2026-12-01");
    CHECK(mature_content_opt_in_date_for_save(true, true, "", "2026-12-01").empty());
}

TEST_CASE("content filter: Store default on, opt-in is a LocalState 1, Dev Mode off") {
    CHECK_FALSE(store_content_filter_enabled(false, ""));
    CHECK_FALSE(store_content_filter_enabled(false, "1"));
    CHECK(store_content_filter_enabled(true, ""));
    CHECK(store_content_filter_enabled(true, "0"));
    CHECK(store_content_filter_enabled(true, "yes"));
    CHECK_FALSE(store_content_filter_enabled(true, "1"));
    CHECK_FALSE(store_content_filter_enabled(true, "1\r\n"));
    CHECK(mature_content_opt_in_enabled("1"));
    CHECK_FALSE(mature_content_opt_in_enabled(""));
    CHECK_FALSE(mature_content_opt_in_enabled("0"));
}

TEST_CASE("content filter: opt-in knob round-trips through LocalState") {
    const TestTmpDir tmp;
    const std::string path = (tmp.path / kMatureContentOptInFile).string();
    CHECK_FALSE(mature_content_opt_in_enabled(xllama::read_local_text(path)));
    CHECK(store_content_filter_enabled(true, xllama::read_local_text(path)));
    REQUIRE(xllama::write_local_text(path, format_mature_content_opt_in(true, "2026-12-01")));
    CHECK(mature_content_opt_in_enabled(xllama::read_local_text(path)));
    const auto parsed = parse_mature_content_opt_in(xllama::read_local_text(path));
    CHECK(parsed.enabled);
    CHECK(parsed.confirmed_on == "2026-12-01");
    CHECK_FALSE(store_content_filter_enabled(true, xllama::read_local_text(path)));
    REQUIRE(xllama::write_local_text(path, format_mature_content_opt_in(false, "")));
    CHECK(store_content_filter_enabled(true, xllama::read_local_text(path)));
}

TEST_CASE("content filter: persist writes only the opt-in knob") {
    TestTmpCwd cwd;
    REQUIRE(xllama::write_local_text(std::string(kMatureContentOptInFile),
                                     format_mature_content_opt_in(true, "2026-12-01")));
    int files = 0;
    for (const auto& entry : std::filesystem::directory_iterator(cwd.dir.path)) {
        CHECK(entry.path().filename().string() == std::string(kMatureContentOptInFile));
        ++files;
    }
    CHECK(files == 1);
    const std::string body = xllama::read_local_text(std::string(kMatureContentOptInFile));
    CHECK(body.find("xllama-filter-test-block") == std::string::npos);
    CHECK(body.find("prompt") == std::string::npos);
}

TEST_CASE("content filter: apply writes no files and no extra LocalState") {
    TestTmpCwd cwd;
    const auto filter = parse_content_filter_list("xllama-filter-test-block\n");
    (void)apply_output_content_filter("xllama-filter-test-block", true, filter);
    CHECK(std::filesystem::is_empty(cwd.dir.path));
}

TEST_CASE("content filter: header does not log, count, or send filtered content") {
    std::ifstream in(CONTENT_FILTER_HEADER_PATH, std::ios::binary);
    std::stringstream ss;
    ss << in.rdbuf();
    const std::string text = ss.str();
    REQUIRE_FALSE(text.empty());
    CHECK(text.find("write_local_text") == std::string::npos);
    CHECK(text.find("HttpClient") == std::string::npos);
    CHECK(text.find("log_output") == std::string::npos);
}

TEST_CASE("content filter: packaged list matches the built-in default phrases") {
    const std::string text = packaged_list();
    REQUIRE_FALSE(text.empty());
    const auto packaged = parse_content_filter_list(text);
    const auto builtin = default_content_filter();
    CHECK(packaged.phrases == builtin.phrases);
}
