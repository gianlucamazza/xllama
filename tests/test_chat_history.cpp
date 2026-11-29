// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT

#include "../uwp/chat-history.h"
#include "xllama/atomic_file.h"
#include <chrono>
#include <doctest/doctest.h>
#include <filesystem>
#include <fstream>
#ifdef __linux__
    #include <csignal>
    #include <sys/resource.h>
    #include <sys/wait.h>
    #include <unistd.h>
#endif

TEST_CASE("ChatHistory::TitleFrom — basic") {
    CHECK(xllama::ui::ChatHistory::TitleFrom("Hello world") == "Hello world");
    CHECK(xllama::ui::ChatHistory::TitleFrom("") == "Conversation");
    CHECK(xllama::ui::ChatHistory::TitleFrom("   ") == "Conversation");
    CHECK(xllama::ui::ChatHistory::TitleFrom("\n\nActual title") == "Actual title");
}

TEST_CASE("ChatHistory::TitleFrom — truncates at 60 chars") {
    std::string long_str(70, 'x');
    std::string result = xllama::ui::ChatHistory::TitleFrom(long_str);
    CHECK(result.size() == 60);
    CHECK(result.substr(57) == "...");
}

TEST_CASE("ChatHistory::TitleFrom — stops at first newline") {
    std::string result = xllama::ui::ChatHistory::TitleFrom("line one\nline two");
    CHECK(result == "line one");
}

TEST_CASE("ChatHistory::TitleFrom — exact 60 chars not truncated") {
    std::string exact(60, 'a');
    CHECK(xllama::ui::ChatHistory::TitleFrom(exact) == exact);
}

struct ChatDirectory {
    std::filesystem::path path =
        std::filesystem::temp_directory_path() /
        ("xllama-chat-test-" +
         std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    ~ChatDirectory() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
};

TEST_CASE("ChatHistory::Save + Load roundtrip") {
    ChatDirectory temp;
    std::string dir = temp.path.string();
    xllama::ui::ChatHistory h(dir);
    h.LoadIndex();

    xllama::ui::Conversation conv;
    conv.id = "chat";
    conv.title = "Test conversation";
    xllama::ui::ChatMessage msg;
    msg.role = xllama::ui::MessageRole::User;
    msg.content = "Hello!";
    conv.messages.push_back(msg);
    xllama::ui::ChatMessage assistant;
    assistant.role = xllama::ui::MessageRole::Assistant;
    assistant.content = "Hi!";
    assistant.feedback_label = "like";
    conv.messages.push_back(assistant);
    h.Save(conv);

    auto loaded = h.Load(conv.id);
    CHECK(loaded.id == conv.id);
    CHECK(loaded.title == conv.title);
    CHECK(loaded.messages.size() == 2);
    CHECK(loaded.messages[0].content == "Hello!");
    CHECK(loaded.messages[1].feedback_label == "like");
}

TEST_CASE("ChatHistory::Delete removes entry from index and disk") {
    ChatDirectory temp;
    std::string dir = temp.path.string();
    xllama::ui::ChatHistory h(dir);
    h.LoadIndex();

    xllama::ui::Conversation conv;
    conv.id = "chat";
    conv.title = "To be deleted";
    h.Save(conv);

    CHECK(h.Index().size() >= 1);
    h.Delete(conv.id);

    // Not in index
    bool found = false;
    for (const auto& m : h.Index())
        if (m.id == conv.id)
            found = true;
    CHECK_FALSE(found);

    // File gone
    std::string path = (std::filesystem::path(dir) / (conv.id + ".json")).string();
    CHECK_FALSE(std::filesystem::exists(path));
}

TEST_CASE("ChatHistory::Clear wipes all entries") {
    ChatDirectory temp;
    std::string dir = temp.path.string();
    xllama::ui::ChatHistory h(dir);
    h.LoadIndex();

    for (int i = 0; i < 3; ++i) {
        xllama::ui::Conversation c;
        c.id = "chat" + std::to_string(i);
        c.title = "Conv " + std::to_string(i);
        h.Save(c);
    }
    CHECK(h.Index().size() >= 3);

    h.Clear();
    CHECK(h.Index().empty());
}

TEST_CASE("ChatHistory::TitleFrom") {
    CHECK(xllama::ui::ChatHistory::TitleFrom("Hello world") == "Hello world");
    CHECK(xllama::ui::ChatHistory::TitleFrom("") == "Conversation");
    CHECK(xllama::ui::ChatHistory::TitleFrom(std::string(70, 'x')).size() == 60);
}

TEST_CASE("ChatHistory preserves committed bytes and repairs an interrupted index update") {
    ChatDirectory temp;
    xllama::ui::ChatHistory history(temp.path.string());
    xllama::ui::Conversation chat{"test", "previous", {}};
    REQUIRE(history.Save(chat));
    chat.title = "updated";
    // Prevent opening the sibling staging file. An existing chat must survive.
    std::filesystem::create_directory(temp.path / "test.json.tmp");
    CHECK_FALSE(history.Save(chat));
    CHECK(history.Load(chat.id).title == "previous");
    std::filesystem::remove(temp.path / "test.json.tmp");
    // The conversation succeeds but replacing the index fails.
    std::filesystem::create_directory(temp.path / "index.json.tmp");
    CHECK_FALSE(history.Save(chat));
    std::filesystem::remove(temp.path / "index.json.tmp");
    xllama::ui::ChatHistory reopened(temp.path.string());
    reopened.LoadIndex();
    REQUIRE(reopened.Index().size() == 1);
    CHECK(reopened.Index()[0].title == "updated");
    CHECK_FALSE(std::filesystem::exists(temp.path / "test.json.pending"));
}

TEST_CASE("aborted staged write preserves the entire prior chat") {
    ChatDirectory temp;
    xllama::ui::ChatHistory history(temp.path.string());
    xllama::ui::Conversation chat{"interrupted", "last good chat", {}};
    chat.messages.push_back({xllama::ui::MessageRole::User, "existing message", 10, false, {}});
    REQUIRE(history.Save(chat));
    CHECK_FALSE(xllama::replace_file_checked(temp.path / "interrupted.json", [](FILE* file) {
        std::fputs("{partial", file);
        return false;
    }));
    const auto recovered = history.Load(chat.id);
    REQUIRE(recovered.messages.size() == 1);
    CHECK(recovered.messages.front().content == "existing message");
}

#ifdef __linux__
TEST_CASE("ChatHistory keeps the committed conversation after a partial write") {
    ChatDirectory temp;
    xllama::ui::ChatHistory history(temp.path.string());
    xllama::ui::Conversation chat{"limited", "saved", {}};
    xllama::ui::ChatMessage msg;
    msg.role = xllama::ui::MessageRole::Assistant;
    msg.content = "original reply";
    chat.messages.push_back(msg);
    REQUIRE(history.Save(chat));

    const auto child = fork();
    REQUIRE(child >= 0);
    if (child == 0) {
        const struct rlimit limit = {600, 600};
        if (signal(SIGXFSZ, SIG_IGN) == SIG_ERR || setrlimit(RLIMIT_FSIZE, &limit) != 0)
            _exit(2);
        chat.title = "interrupted";
        chat.messages.front().content.assign(65536, 'x');
        _exit(history.Save(chat) ? 1 : 0);
    }
    int status = 0;
    REQUIRE(waitpid(child, &status, 0) == child);
    REQUIRE(WIFEXITED(status));
    REQUIRE(WEXITSTATUS(status) == 0);
    xllama::ui::ChatHistory reopened(temp.path.string());
    reopened.LoadIndex();
    REQUIRE(reopened.Index().size() == 1);
    CHECK(reopened.Index().front().title == "saved");
    const auto loaded = reopened.Load(chat.id);
    REQUIRE(loaded.messages.size() == 1);
    CHECK(loaded.messages.front().content == "original reply");
}
#endif

TEST_CASE("ChatHistory rebuilds an invalid index from the conversation files") {
    ChatDirectory temp;
    xllama::ui::ChatHistory history(temp.path.string());
    REQUIRE(history.Save({"first", "keep", {}}));
    REQUIRE(history.Save({"second", "pending", {}}));
    std::ofstream(temp.path / "second.json.pending").close();
    // An index truncated by an older in-place writer must not block every later save.
    std::ofstream(temp.path / "index.json") << "[{\"id\":\"first\",\"ti";
    xllama::ui::ChatHistory reopened(temp.path.string());
    REQUIRE(reopened.LoadIndex());
    REQUIRE(reopened.Index().size() == 2);
    CHECK_FALSE(std::filesystem::exists(temp.path / "second.json.pending"));
    REQUIRE(reopened.Save({"third", "after rebuild", {}}));
    xllama::ui::ChatHistory again(temp.path.string());
    REQUIRE(again.LoadIndex());
    CHECK(again.Index().size() == 3);
}

TEST_CASE("ChatHistory keeps an undecodable pending chat without blocking other saves") {
    ChatDirectory temp;
    xllama::ui::ChatHistory history(temp.path.string());
    REQUIRE(history.Save({"first", "keep", {}}));
    REQUIRE(history.Save({"second", "committed", {}}));
    const auto pending = temp.path / "second.json.pending";
    const auto chat = temp.path / "second.json";
    std::ofstream(pending).close();
    auto backup = chat;
    backup += ".backup";
    std::filesystem::rename(chat, backup);
    std::ofstream(chat) << "{truncated";
    xllama::ui::ChatHistory reopened(temp.path.string());
    REQUIRE(reopened.LoadIndex());
    CHECK(std::filesystem::exists(pending));
    REQUIRE(reopened.Index().size() == 2);
    REQUIRE(reopened.Save({"third", "saved", {}}));
    CHECK(std::filesystem::exists(pending));
    std::filesystem::remove(chat);
    std::filesystem::rename(backup, chat);
    REQUIRE(reopened.LoadIndex());
    CHECK(reopened.Index().size() == 3);
    CHECK_FALSE(std::filesystem::exists(pending));
}

TEST_CASE("ChatHistory reads titles truncated in older UTF-8 indexes") {
    ChatDirectory temp;
    std::filesystem::create_directories(temp.path);
    std::ofstream(temp.path / "index.json")
        << "[{\"id\":\"a\",\"title\":\"" << std::string(56, 'x') << char(0xc3) << "...\"}]";
    xllama::ui::ChatHistory history(temp.path.string());
    REQUIRE(history.LoadIndex());
    REQUIRE(history.Index().size() == 1);
    CHECK(history.Index().front().title == std::string(56, 'x') + "\xef\xbf\xbd...");
    CHECK(history.TitleFrom(std::string(56, 'x') + "\xc3\xa9" + "long") ==
          std::string(56, 'x') + "...");
}

TEST_CASE("ChatHistory rejects incomplete saves without replacing their committed index entries") {
    ChatDirectory temp;
    xllama::ui::ChatHistory history(temp.path.string());
    xllama::ui::Conversation chat{"interrupted", "saved title", {}};
    chat.messages.push_back({xllama::ui::MessageRole::User, "saved turn", 10, false, {}});
    REQUIRE(history.Save(chat));
    const auto path = temp.path / "interrupted.json";
    const auto marker = temp.path / "interrupted.json.pending";
    std::ifstream input(path, std::ios::binary);
    const std::string original((std::istreambuf_iterator<char>(input)), {});
    input.close();
    REQUIRE_FALSE(original.empty());
    std::ofstream(marker).close();
    REQUIRE(xllama::replace_file_bytes(path, original.substr(0, original.find("\"messages\""))));
    CHECK(history.Load(chat.id).id.empty());
    xllama::ui::ChatHistory reopened(temp.path.string());
    reopened.LoadIndex();
    REQUIRE(reopened.Index().size() == 1);
    CHECK(reopened.Index().front().title == "saved title");
    CHECK(reopened.Index().front().n_messages == 1);
    CHECK(std::filesystem::exists(marker));
    REQUIRE(xllama::replace_file_bytes(path, original));
    reopened.LoadIndex();
    CHECK_FALSE(std::filesystem::exists(marker));
    CHECK(reopened.Load(chat.id).messages.size() == 1);
    CHECK(reopened.Load("missing").id.empty());
}

TEST_CASE("ChatHistory preserves legacy messages, ignores extension fields and checks identity") {
    ChatDirectory temp;
    std::filesystem::create_directories(temp.path);
    xllama::ui::ChatHistory history(temp.path.string());
    const auto path = temp.path / "saved.json";
    const std::string legacy =
        R"({"messages":[{"role":"user","content":"a\u0020turn"}],"extra":{"revision":2},"title":"messages","id":"saved"})";
    REQUIRE(xllama::replace_file_bytes(path, legacy));
    const auto loaded = history.Load("saved");
    REQUIRE(loaded.id == "saved");
    CHECK(loaded.title == "messages");
    REQUIRE(loaded.messages.size() == 1);
    CHECK(loaded.messages.front().content == "a turn");
    CHECK_FALSE(loaded.messages.front().partial);
    CHECK(loaded.messages.front().feedback_label.empty());
    REQUIRE(xllama::replace_file_bytes(path, R"({"id":"different","title":"a","messages":[]})"));
    CHECK(history.Load("saved").id.empty());
    REQUIRE(xllama::replace_file_bytes(path, R"({"id":"saved","title":"a","messages":[]})"));
    CHECK(history.Load("saved").id == "saved");
}

TEST_CASE("ChatHistory reads titles that older releases cut inside a UTF-8 character") {
    ChatDirectory temp;
    xllama::ui::ChatHistory history(temp.path.string());
    const std::string prefix(56, 'a');
    const std::string text = prefix + "\xe2\x82\xac" + "padding";
    xllama::ui::Conversation chat{"legacy", prefix + "\xe2" + "...", {}};
    chat.messages.push_back({xllama::ui::MessageRole::User, text, 10, false, {}});
    REQUIRE(history.Save(chat));
    const auto path = temp.path / "legacy.json";
    std::ifstream input(path, std::ios::binary);
    std::string old((std::istreambuf_iterator<char>(input)), {});
    input.close();
    old.insert(old.find('\n'), "\r"); // the legacy Windows writer used text mode
    REQUIRE(xllama::replace_file_bytes(path, old));
    const auto loaded = history.Load(chat.id);
    REQUIRE(loaded.messages.size() == 1);
    CHECK(loaded.messages.front().content == text);
    CHECK(loaded.title == prefix + "...");
    CHECK(history.TitleFrom(text) == prefix + "...");
}

TEST_CASE("ChatHistory rebuilds an index with unrepresentable metadata") {
    ChatDirectory temp;
    xllama::ui::ChatHistory history(temp.path.string());
    REQUIRE(history.Save({"current", "keep", {}}));
    const auto path = temp.path / "index.json";
    for (const char* field :
         {R"("n_messages":-1)", R"("n_messages":1.5)", R"("n_messages":2147483648)",
          R"("last_modified":18446744073709551615)"}) {
        const std::string bad = std::string(R"([{"id":"other",)") + field + "}]";
        REQUIRE(xllama::replace_file_bytes(path, bad));
        REQUIRE(history.LoadIndex());
        // "other" has no conversation file; the rebuilt index lists what is on disk.
        REQUIRE(history.Index().size() == 1);
        CHECK(history.Index().front().id == "current");
        std::ifstream input(path, std::ios::binary);
        CHECK(std::string(std::istreambuf_iterator<char>(input), {}) != bad);
    }
    REQUIRE(xllama::replace_file_bytes(
        path, R"([{"id":"other","n_messages":2147483647,"last_modified":9223372036854775807}])"));
    REQUIRE(history.LoadIndex());
    REQUIRE(history.Index().size() == 1);
    CHECK(history.Index().front().n_messages == 2147483647);
    CHECK(history.Index().front().last_modified == INT64_MAX);
}
