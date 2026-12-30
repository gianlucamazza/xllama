// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
//
// Test-only inclusion gives the pipe probe access to the candidate's private
// WindowsIo adapter without changing its code or adding hooks to the app.
#include "uwp/windows_held_reader.cpp"

#include <cstdio>

namespace {
using namespace xllama::uwp;
using namespace std::chrono_literals;

void require(bool ok, const char* message) {
    if (!ok)
        throw std::runtime_error(message);
}

void expect_blocked(const wchar_t* path, DWORD access) {
    Handle h(CreateFileW(path, access, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                         nullptr, OPEN_EXISTING, 0, nullptr));
    require(h.value == INVALID_HANDLE_VALUE && GetLastError() == ERROR_SHARING_VIOLATION,
            "held file did not exclude writer or delete access");
}

void held_file() {
    wchar_t base[MAX_PATH + 1]{}, path[MAX_PATH + 1]{};
    const DWORD n = GetTempPathW(MAX_PATH, base);
    require(n && n < MAX_PATH && GetTempFileNameW(base, L"xll", 0, path), "temp file");
    struct Cleanup {
        const wchar_t* path;
        ~Cleanup() {
            DeleteFileW(path);
        }
    } cleanup{path};
    {
        Handle h(CreateFileW(path, GENERIC_WRITE, 0, nullptr, OPEN_EXISTING, 0, nullptr));
        DWORD done = 0;
        require(WriteFile(h.value, "abc", 3, &done, nullptr) && done == 3, "write fixture");
    }
    const auto deadline = Clock::now() + 15s;
    std::atomic_bool stop{false};
    ExpectedFile expected{3, "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"};
    const auto admit = [&] {
        return open_windows_input_candidate(
            path, expected,
            [&](FILE* f, uint64_t count) { return digest_file(f, count, stop, deadline); },
            deadline, 1, 3);
    };
    {
        Handle writer(CreateFileW(path, GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr,
                                  OPEN_EXISTING, 0, nullptr));
        require(writer.value != INVALID_HANDLE_VALUE, "existing writer");
        bool denied = false;
        try {
            admit();
        } catch (const std::system_error& e) {
            denied = e.code().value() == ERROR_SHARING_VIOLATION;
        }
        require(denied, "pre-existing writer was not excluded");
    }
    auto source = admit();
    auto reader = source.make_reader(3);
    auto control = source.control;
    source.validate_binding(source.file, 1);
    require(!source.admission.identity.empty(), "missing held identity");
    expect_blocked(path, GENERIC_WRITE);
    expect_blocked(path, DELETE);
    control->request_stop(1);
    source.validate_terminal(source.file, 1);
    bool rejected = false;
    try {
        source.validate_binding(source.file, 1);
    } catch (const std::runtime_error&) {
        rejected = true;
    }
    require(rejected && control->renew(2, deadline), "stopped binding or renewal");
    source.validate_binding(source.file, 2);
    source = {};
    unsigned char data[2]{};
    require(reader->read(1, data, 2) == 2 && std::memcmp(data, "bc", 2) == 0, "offset read");
    const auto stats = reader->ledger_after_drain();
    require(stats.submissions == 1 && stats.terminal_operations == 1 && stats.committed_bytes == 2,
            "unaccounted file read");
    reader.reset();
    require(control->drain_to_terminal(), "terminal file operation");
    expect_blocked(path, GENERIC_WRITE);
    control.reset();
    require(DeleteFileW(path) != 0, "last owner did not release file");
}

// A disk read can finish before Stop. An empty local pipe keeps ReadFile
// pending deterministically. File identity is tested separately above.
struct PipeIo {
    WindowsIo io;
    std::shared_ptr<TurnGate> gate;
    bool stop;
    bool& defer_poll;
    bool identity() const noexcept {
        return true;
    }
    IoResult start(uint64_t offset, unsigned char* dst, size_t bytes) noexcept {
        auto result = io.start(offset, dst, bytes);
        if (stop && !result.terminal && !result.error)
            gate->request_stop(1);
        return result;
    }
    void cancel() noexcept {
        io.cancel();
    }
    IoResult poll(uint32_t timeout) noexcept {
        // Withhold observation only. The real cancellation still goes to Windows.
        if (defer_poll)
            return {false, 0, 0};
        return io.poll(timeout);
    }
};

void pipe_read(bool cancel, bool delayed = false) {
    auto owner = std::make_shared<FileOwner>();
    const auto name = LR"(\\.\pipe\xllama-reader-)" + std::to_wstring(GetCurrentProcessId());
    owner->async_file = Handle(CreateNamedPipeW(
        name.c_str(), PIPE_ACCESS_INBOUND | FILE_FLAG_OVERLAPPED | FILE_FLAG_FIRST_PIPE_INSTANCE,
        PIPE_TYPE_BYTE | PIPE_READMODE_BYTE | PIPE_WAIT | PIPE_REJECT_REMOTE_CLIENTS, 1, 4096, 4096,
        0, nullptr));
    require(owner->async_file.value != INVALID_HANDLE_VALUE, "pipe server");
    Handle writer(CreateFileW(name.c_str(), GENERIC_WRITE, 0, nullptr, OPEN_EXISTING, 0, nullptr));
    require(writer.value != INVALID_HANDLE_VALUE, "pipe writer");
    if (!cancel) {
        DWORD done = 0;
        require(WriteFile(writer.value, "x", 1, &done, nullptr) && done == 1, "short input");
    }
    const auto deadline = Clock::now() + 10s;
    auto gate = std::make_shared<TurnGate>(1, deadline);
    bool defer_poll = delayed;
    StagedReaderCore<PipeIo> core(PipeIo{WindowsIo(owner), gate, cancel, defer_poll}, 3, 3, gate);
    unsigned char dst[3] = {9, 8, 7};
    bool stopped = false;
    try {
        core.read(0, dst, 3);
    } catch (const StoppedRead&) {
        stopped = true;
    } catch (const std::runtime_error&) {
        // Check the exact terminal cause and number of bytes below.
    }
    if (delayed) {
        require(stopped && !core.renew(2, deadline) && !core.drain_to_terminal(),
                "reader was released before terminal observation");
        defer_poll = false;
    }
    while (!core.drain_to_terminal())
        require(Clock::now() < deadline, "no terminal completion");
    const auto stats = core.ledger_after_drain();
    require(stats.submissions == 1 && stats.terminal_operations == 1 && !stats.commits &&
                dst[0] == 9 && dst[1] == 8 && dst[2] == 7,
            "failed read published data");
    if (cancel) {
        require(stopped && core.cause_after_drain() == Cause::stopped && stats.cancellations == 1 &&
                    stats.first_native_error == ERROR_OPERATION_ABORTED && !stats.terminal_bytes,
                "missing terminal cancellation");
        require(!core.renew(1, deadline) && core.renew(2, deadline), "renew after stop");
    } else {
        require(!stopped && core.cause_after_drain() == Cause::short_read &&
                    stats.terminal_bytes == 1 && !core.renew(2, deadline),
                "short read must invalidate reader");
    }
}
} // namespace

int main() {
    try {
        held_file();
        std::puts("PASS held file identity, offset, writer exclusion and last-owner release");
        pipe_read(true);
        std::puts("PASS pending pipe read cancelled and drained");
        pipe_read(true, true);
        std::puts("PASS renewal blocked until deferred terminal observation");
        pipe_read(false);
        std::puts("PASS short pipe read rejected without publication");
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL %s\n", e.what());
        return 1;
    }
}
