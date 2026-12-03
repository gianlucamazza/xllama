// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
#include "xllama/local_knob.h"

#include "test_tmpdir.h"
#include <doctest/doctest.h>

#include <climits>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <optional>
#include <string>
#include <system_error>

using xllama::parse_knob_int;
using xllama::parse_knob_int_or;

TEST_CASE("parse_knob_int accepts a plain integer with surrounding whitespace") {
    CHECK(parse_knob_int("6") == 6);
    CHECK(parse_knob_int("  12\r\n") == 12);
    CHECK(parse_knob_int("\t-1 ") == -1);
    CHECK(parse_knob_int("+3") == 3);
    CHECK(parse_knob_int("0") == 0);
}

TEST_CASE("parse_knob_int rejects text atoi would turn into 0 or a prefix") {
    CHECK_FALSE(parse_knob_int("").has_value());
    CHECK_FALSE(parse_knob_int("   \n").has_value());
    CHECK_FALSE(parse_knob_int("auto").has_value());
    CHECK_FALSE(parse_knob_int("6 threads").has_value());
    CHECK_FALSE(parse_knob_int("1.5").has_value());
    CHECK_FALSE(parse_knob_int("-").has_value());
    CHECK_FALSE(parse_knob_int("0x10").has_value());
}

TEST_CASE("parse_knob_int rejects values outside int") {
    CHECK(parse_knob_int(std::to_string(INT_MAX)) == INT_MAX);
    CHECK(parse_knob_int(std::to_string(INT_MIN)) == INT_MIN);
    CHECK_FALSE(parse_knob_int("2147483648").has_value());
    CHECK_FALSE(parse_knob_int("-2147483649").has_value());
    CHECK_FALSE(parse_knob_int("99999999999999999999").has_value());
}

TEST_CASE("parse_knob_int_or falls back when the knob is absent or unparsable") {
    CHECK(parse_knob_int_or("", -1) == -1);
    CHECK(parse_knob_int_or("auto", -1) == -1);
    CHECK(parse_knob_int_or("4\n", -1) == 4);
    // 0 is a real setting for gguf_gpu_layers.txt (all layers on CPU); only a
    // parsed "0" may produce it.
    CHECK(parse_knob_int_or("0", -1) == 0);
}

TEST_CASE("normalize_knob_text drops CRLF and trailing line ends, keeps the body") {
    using xllama::normalize_knob_text;
    CHECK(normalize_knob_text("1\r\n") == "1");
    CHECK(normalize_knob_text("line one\r\nline two \r\n\r\n") == "line one\nline two");
    CHECK(normalize_knob_text("  keep leading") == "  keep leading");
    CHECK(normalize_knob_text("a\rb") == "a\rb"); // a lone CR is data
    CHECK(normalize_knob_text("") == "");
}

// On Linux resolve_local_path is the identity, so an absolute path is a
// LocalState name for the host build.
TEST_CASE("LocalState text round trip, absent file and fallbacks") {
    const TestTmpDir tmp;
    const std::string path = (tmp.path / "knob.txt").string();
    CHECK_FALSE(xllama::read_local_file(path).has_value());
    CHECK(xllama::read_local_text(path).empty());
    CHECK(xllama::read_local_text_or(path, "dflt") == "dflt");
    CHECK(xllama::read_local_int(path, -1) == -1);

    REQUIRE(xllama::write_local_text(path, "line one\r\nline two\r\n"));
    REQUIRE(xllama::read_local_file(path).has_value());
    CHECK(*xllama::read_local_file(path) == "line one\nline two");

    REQUIRE(xllama::write_local_text(path, ""));
    CHECK(xllama::read_local_file(path).has_value()); // present but empty
    CHECK(xllama::read_local_text_or(path, "dflt") == "dflt");

    REQUIRE(xllama::write_local_text(path, " 12\n"));
    CHECK(xllama::read_local_int(path, -1) == 12);
    CHECK(xllama::read_local_int_in(path, 1, 1, 50) == 12);
    CHECK(xllama::read_local_int_in(path, 1, 1, 10) == 1); // out of range
    REQUIRE(xllama::write_local_text(path, "auto"));
    CHECK(xllama::read_local_int(path, -1) == -1);
    CHECK(xllama::read_local_int_in(path, 1, 1, 50) == 1);
}

TEST_CASE("read_local_bytes returns the file exactly, binary included") {
    const TestTmpDir tmp;
    const std::string path = (tmp.path / "clip.wav").string();
    CHECK_FALSE(xllama::read_local_bytes(path).has_value());
    const std::string bytes("RIFF\r\n\0\x01 \n", 10);
    REQUIRE(xllama::write_local_text(path, bytes));
    REQUIRE(xllama::read_local_bytes(path).has_value());
    CHECK(*xllama::read_local_bytes(path) == bytes); // CR, NUL and trailing LF kept
    CHECK(*xllama::read_local_file(path) != bytes);  // the text reader normalises
}

TEST_CASE("write_local_text reports a file it cannot create") {
    const TestTmpDir tmp;
    CHECK_FALSE(xllama::write_local_text((tmp.path / "no-such-dir" / "x.txt").string(), "x"));
}

// ---------------------------------------------------------------------------
// Receipts: a result file and its completion marker (<name>.done)
// ---------------------------------------------------------------------------

namespace {

// Raw bytes; read_local_file would normalise the line ends under test.
std::optional<std::string> raw_bytes(const std::filesystem::path& p) {
    std::ifstream in(p, std::ios::binary);
    if (!in)
        return std::nullopt;
    return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

} // namespace

TEST_CASE("crlf_line_ends is what text-mode stdio wrote on the console") {
    using xllama::crlf_line_ends;
    CHECK(crlf_line_ends("") == "");
    CHECK(crlf_line_ends("ok") == "ok");
    CHECK(crlf_line_ends("done\n") == "done\r\n");
    CHECK(crlf_line_ends("h1,h2\n1,2\n3,4\n") == "h1,h2\r\n1,2\r\n3,4\r\n");
    CHECK(crlf_line_ends("\n\n") == "\r\n\r\n");
    // The CRT does not look at what precedes the LF, and a lone CR is data.
    CHECK(crlf_line_ends("a\r\nb") == "a\r\r\nb");
    CHECK(crlf_line_ends("a\rb") == "a\rb");
}

TEST_CASE("write_local_receipt writes the body and then its marker, byte for byte") {
    const TestTmpDir tmp;
    const std::filesystem::path body = tmp.path / "probe-result.csv";
    const std::filesystem::path marker = tmp.path / "probe-result.csv.done";
    CHECK(xllama::receipt_marker_name("probe-result.csv") == "probe-result.csv.done");

    REQUIRE(xllama::write_local_receipt(body.string(), "h1,h2\r\n1,2\r\n", "done\r\n"));
    CHECK(raw_bytes(body) == std::string("h1,h2\r\n1,2\r\n"));
    CHECK(raw_bytes(marker) == std::string("done\r\n"));
    // The marker is the last thing written: a driver that sees it reads a
    // complete body.
    CHECK(std::filesystem::last_write_time(marker) >= std::filesystem::last_write_time(body));

    // A second run replaces both; no byte of the first survives.
    REQUIRE(xllama::write_local_receipt(body.string(), "x\n", "ok\n"));
    CHECK(raw_bytes(body) == std::string("x\n"));
    CHECK(raw_bytes(marker) == std::string("ok\n"));

    // An empty body is a body: a probe with no rows still completes.
    REQUIRE(xllama::write_local_receipt(body.string(), "", "done\n"));
    CHECK(raw_bytes(body) == std::string());
    CHECK(raw_bytes(marker) == std::string("done\n"));
}

TEST_CASE("write_local_receipt leaves no marker when the body cannot be created") {
    const TestTmpDir tmp;
    // A directory where the body should be: the open fails, the marker's would not.
    const std::filesystem::path body = tmp.path / "probe-result.csv";
    std::filesystem::create_directory(body);
    const std::filesystem::path marker = tmp.path / "probe-result.csv.done";

    CHECK_FALSE(xllama::write_local_receipt(body.string(), "h\n", "done\n"));
    CHECK_FALSE(std::filesystem::exists(marker));
}

TEST_CASE("write_local_receipt leaves no marker when the body is not written completely") {
    const TestTmpDir tmp;
    // /dev/full accepts the open and refuses the bytes, like a full volume.
    const std::filesystem::path body = tmp.path / "probe-result.csv";
    std::error_code ec;
    std::filesystem::create_symlink("/dev/full", body, ec);
    if (ec || !std::filesystem::exists("/dev/full")) {
        MESSAGE("no /dev/full here; the short-write case is not exercised");
        return;
    }
    const std::filesystem::path marker = tmp.path / "probe-result.csv.done";
    CHECK_FALSE(xllama::write_local_receipt(body.string(), "h1,h2\n1,2\n", "done\n"));
    CHECK_FALSE(std::filesystem::exists(marker));
}

TEST_CASE("write_local_receipt removes the previous run's marker before it writes") {
    const TestTmpDir tmp;
    const std::filesystem::path body = tmp.path / "probe-result.csv";
    const std::filesystem::path marker = tmp.path / "probe-result.csv.done";
    std::filesystem::create_directory(body);                      // this run's body will fail
    REQUIRE(xllama::write_local_text(marker.string(), "done\n")); // left by an earlier run

    // A stale marker beside a failed body would end a driver's wait on the
    // earlier run's result.
    CHECK_FALSE(xllama::write_local_receipt(body.string(), "h\n", "done\n"));
    CHECK_FALSE(std::filesystem::exists(marker));
}

TEST_CASE("ReceiptMarker::Always ends the wait even when the body failed") {
    const TestTmpDir tmp;
    const std::filesystem::path body = tmp.path / "probe-result.json";
    const std::filesystem::path marker = tmp.path / "probe-result.json.done";
    std::filesystem::create_directory(body);

    // False all the same: the caller logs that the body is missing.
    CHECK_FALSE(xllama::write_local_receipt(body.string(), "{}\n", "error\r\n",
                                            xllama::ReceiptMarker::Always));
    CHECK(raw_bytes(marker) == std::string("error\r\n"));

    std::filesystem::remove(body);
    CHECK(xllama::write_local_receipt(body.string(), "{}\n", "ok\r\n",
                                      xllama::ReceiptMarker::Always));
    CHECK(raw_bytes(body) == std::string("{}\n"));
    CHECK(raw_bytes(marker) == std::string("ok\r\n"));
}

TEST_CASE("write_local_receipt reports a marker it cannot create, with the body written") {
    const TestTmpDir tmp;
    const std::filesystem::path body = tmp.path / "probe-result.csv";
    // A directory with something in it where the marker should be: it can be
    // neither removed nor opened.
    std::filesystem::create_directories(tmp.path / "probe-result.csv.done" / "in-the-way");

    CHECK_FALSE(xllama::write_local_receipt(body.string(), "h\n", "done\n"));
    CHECK(raw_bytes(body) == std::string("h\n"));
}

TEST_CASE("write_local_marker completes a body some other writer streamed") {
    const TestTmpDir tmp;
    const std::filesystem::path body = tmp.path / "ramceil-result.csv";
    REQUIRE(xllama::write_local_text(body.string(), "step_mb\n128\n"));

    REQUIRE(xllama::write_local_marker(body.string(), "floor reached\r\n"));
    CHECK(raw_bytes(tmp.path / "ramceil-result.csv.done") == std::string("floor reached\r\n"));
    CHECK(raw_bytes(body) == std::string("step_mb\n128\n")); // untouched
    CHECK_FALSE(
        xllama::write_local_marker((tmp.path / "no-such-dir" / "x.csv").string(), "done\n"));
}
