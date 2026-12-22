// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
//
// #1273: which Host names the LAN API answers to.

#include <doctest/doctest.h>

#include "xllama/api_host.h"
#include "xllama/http_framing.h"

#include <string>

using namespace xllama;

namespace {

int status(std::string_view host, const ApiHostPolicy& policy = {}) {
    return check_api_host(policy, true, host).status;
}

// As the server does it: the parsed head, then the host check.
int served(const std::string& head) {
    const HttpHead h = parse_http_head(head);
    return h.status != 0 ? h.status : check_api_host({}, h.has_host, h.host).status;
}

} // namespace

TEST_CASE("api_host: addresses and local names are served, with or without a port") {
    CHECK(check_api_host({}, false, "").status == 0); // absent
    for (const char* host : {"192.0.2.10",
                             "192.0.2.10:11434",
                             "192.0.2.10:",
                             "0.0.0.0",
                             "255.255.255.255",
                             "[2001:db8::1]",
                             "[2001:DB8::1]:11434",
                             "[::]",
                             "[::1]",
                             "[fe80::1]:80",
                             "[1:2:3:4:5:6:7:8]",
                             "[1:2:3:4:5:6:7::]",
                             "[::ffff:192.0.2.10]",
                             "[1:2:3:4:5:6:192.0.2.10]",
                             "localhost",
                             "LOCALHOST:11434",
                             "localhost.",
                             "xbox",
                             "Living_Room-1:11434",
                             "xbox.local",
                             "XBOX.Local.:11434",
                             "a.b.local",
                             "192.0.2.10:65535"}) {
        CAPTURE(host);
        CHECK(status(host) == 0);
    }
}

TEST_CASE("api_host: a DNS name is refused with 403 and logged in its normal form") {
    for (const char* host : {"attacker.example", "attacker.example:11434", "Attacker.Example.",
                             "local.example", "xbox.local.example", "notlocal.example",
                             "192.0.2.10.example", "localhost.example", "xbox.lan", "x.notlocal"}) {
        CAPTURE(host);
        CHECK(status(host) == 403);
    }
    const ApiHostVerdict v = check_api_host({}, true, "Attacker.Example.:80");
    CHECK(v.error == "host not allowed: attacker.example (add it to LocalState\\api-hosts.txt)");
    CHECK(v.log == "attacker.example");
}

TEST_CASE("api_host: a malformed value is refused with 400 and never repeated") {
    const std::string long_label(64, 'a');
    std::string long_name;
    for (int i = 0; i < 64; ++i)
        long_name += "abc.";
    for (const std::string& host :
         {std::string(""), std::string(":80"), std::string("."), std::string(".local"),
          std::string("xbox..local"), std::string("xbox.."), std::string("-xbox"),
          std::string("xbox-"), std::string("xbox-.local"), long_label, long_name,
          // userinfo, lists, paths, schemes, escapes, whitespace and control bytes
          std::string("user@192.0.2.10"), std::string("192.0.2.10, attacker.example"),
          std::string("xbox/path"), std::string("http://xbox"), std::string("xbox%2elocal"),
          std::string("xbox local"), std::string("xbox\tlocal"), std::string("xbox\nlocal"),
          std::string("xbox\0.local", 11), std::string("xb\xc3\xb6x"), std::string("*"),
          // ports
          std::string("xbox:80:80"), std::string("xbox:+80"), std::string("xbox:80a"),
          std::string("xbox:65536"), std::string("xbox:99999999999999999999"),
          // numbers that are not a dotted quad
          std::string("192.0.2"), std::string("192.0.2.256"), std::string("192.0.2.010"),
          std::string("192.0.2.10.5"), std::string("3221225994"), std::string("0xc000020a"),
          std::string("attacker.0x1"), std::string("192.0.2.10."),
          // IPv6
          std::string("2001:db8::1"), std::string("["), std::string("[]"), std::string("[::1"),
          std::string("[::1]80"), std::string("[::1]:x"), std::string("[::1]]"),
          std::string("[:::1]"), std::string("[1::2::3]"), std::string("[1:2:3:4:5:6:7]"),
          std::string("[1:2:3:4:5:6:7:8:9]"), std::string("[1:2:3:4::5:6:7:8]"),
          std::string("[12345::]"), std::string("[g::]"), std::string("[192.0.2.10]"),
          std::string("[192.0.2.10::]"), std::string("[fe80::1%25eth0]"), std::string("[v1.x]")}) {
        CAPTURE(host);
        const ApiHostVerdict v = check_api_host({}, true, host);
        CHECK(v.status == 400);
        CHECK(v.error == "invalid Host header");
        CHECK(v.log == "malformed value");
    }
}

TEST_CASE("api_host: api-hosts.txt adds exact names and nothing else") {
    const ApiHostPolicy p = parse_api_hosts("# my router's name\n"
                                            "Xbox.Example.\r\n"
                                            "\n"
                                            "  console.example.net  # second\n"
                                            "http://bad.example\n"
                                            "bad.example:11434\n"
                                            "*.example\n"
                                            "*");
    CHECK(p.names.size() == 2);
    CHECK(p.ignored == 4);
    CHECK(status("xbox.example", p) == 0);
    CHECK(status("XBOX.EXAMPLE.:11434", p) == 0);
    CHECK(status("console.example.net", p) == 0);
    // Exact: no subdomain, no parent, and an ignored line allows nothing.
    CHECK(status("a.xbox.example", p) == 403);
    CHECK(status("example", p) == 0); // a single label, as without the file
    CHECK(status("example.net", p) == 403);
    CHECK(status("bad.example", p) == 403);
    // The built-in rule stays, and an override does not relax the syntax.
    CHECK(status("192.0.2.10", p) == 0);
    CHECK(status("xbox.example:x", p) == 400);
    CHECK(describe_api_host_policy(p) ==
          "IP addresses, single-label and .local names, xbox.example, console.example.net"
          " (api-hosts.txt: 4 invalid lines ignored)");
    CHECK(describe_api_host_policy(parse_api_hosts("")) ==
          "IP addresses, single-label and .local names");
}

TEST_CASE("api_host: a rebound page's request is refused from the head, whatever the method") {
    // What a browser sends after attacker.example is repointed at the console:
    // same-origin, so no Origin for api_origin to refuse.
    for (const char* method : {"GET", "POST", "DELETE", "OPTIONS"}) {
        CAPTURE(method);
        const std::string line = std::string(method) + " /v1/models HTTP/1.1\r\n";
        CHECK(served(line + "Host: attacker.example:11434\r\n\r\n") == 403);
        CHECK(served(line + "Host: 192.0.2.10:11434\r\n\r\n") == 0);
        // The body has not arrived: the decision does not wait for it.
        CHECK(served(line + "Host: attacker.example\r\nContent-Length: 5\r\n\r\n") == 403);
    }
    CHECK(std::string(http_framing_status(403)) == "403 Forbidden");
    // No Host is a framing error in HTTP/1.1, and only HTTP/1.0 may omit it.
    CHECK(served("GET / HTTP/1.1\r\n\r\n") == 400);
    CHECK(served("GET / HTTP/1.0\r\n\r\n") == 0);
    CHECK(served("GET / HTTP/1.0\r\nHost: attacker.example\r\n\r\n") == 403);
}
