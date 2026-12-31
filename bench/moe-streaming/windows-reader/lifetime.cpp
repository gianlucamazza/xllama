// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
//
// Test-only inclusion gives the pipe probe access to the candidate's private
// WindowsIo adapter without changing its code or adding hooks to the app.
#include "uwp/windows_held_reader.cpp"

#include "reader-drain.h"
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
    struct Observed {
        unsigned terminals = 0;
        IoResult result{};
    };
    Observed* observed = nullptr;
    bool complete_first = false;
    IoResult buffered_result{};
    bool identity() const noexcept {
        return true;
    }
    IoResult start(uint64_t offset, unsigned char* dst, size_t bytes) noexcept {
        auto result = io.start(offset, dst, bytes);
        if (stop && !result.terminal && !result.error) {
            // Order completion before Stop explicitly. Only delivery to the core
            // is delayed in this arm, independent of OS scheduling.
            if (complete_first)
                buffered_result = io.poll(1000);
            gate->request_stop(1);
        }
        return result;
    }
    void cancel() noexcept {
        io.cancel();
    }
    IoResult poll(uint32_t timeout) noexcept {
        // Withhold observation only. The real cancellation still goes to Windows.
        if (defer_poll)
            return {false, 0, 0};
        auto result = buffered_result.terminal ? buffered_result : io.poll(timeout);
        buffered_result = {};
        if (result.terminal && observed) {
            ++observed->terminals;
            observed->result = result;
        }
        return result;
    }
};

Handle connect_pipe(const std::shared_ptr<FileOwner>& owner) {
    const auto name = LR"(\\.\pipe\xllama-reader-)" + std::to_wstring(GetCurrentProcessId());
    owner->async_file = Handle(CreateNamedPipeW(
        name.c_str(), PIPE_ACCESS_INBOUND | FILE_FLAG_OVERLAPPED | FILE_FLAG_FIRST_PIPE_INSTANCE,
        PIPE_TYPE_BYTE | PIPE_READMODE_BYTE | PIPE_WAIT | PIPE_REJECT_REMOTE_CLIENTS, 1, 4096, 4096,
        0, nullptr));
    require(owner->async_file.value != INVALID_HANDLE_VALUE, "pipe server");
    Handle writer(CreateFileW(name.c_str(), GENERIC_WRITE, 0, nullptr, OPEN_EXISTING, 0, nullptr));
    require(writer.value != INVALID_HANDLE_VALUE, "pipe writer");
    return writer;
}

// Model an exception leaving the worker while completion is still unknown.
// Only the worker's drain guard may retain the control after the read.
void last_owner(bool buffered) {
    using Core = StagedReaderCore<PipeIo>;
    auto owner = std::make_shared<FileOwner>();
    auto writer = connect_pipe(owner);
    if (buffered) {
        DWORD written = 0;
        require(WriteFile(writer.value, "abc", 3, &written, nullptr) && written == 3,
                "buffer input");
    }
    std::weak_ptr<FileOwner> file = owner;
    const auto deadline = Clock::now() + 10s;
    owner->gate = std::make_shared<TurnGate>(1, deadline);
    bool defer = true;
    PipeIo::Observed observed;
    auto control = std::make_shared<HeldControl<FileOwner, Core>>(owner);
    control->core = std::make_shared<Core>(
        PipeIo{WindowsIo(owner), owner->gate, true, defer, &observed, buffered}, 3, 3, owner->gate);
    owner->reader_created = true;
    auto reader = std::make_shared<StagedFileReader<Core>>(control->core);
    unsigned char dst[3] = {9, 8, 7};
    owner.reset();
    try {
        ReaderDrain drain{control};
        struct ResumePolling {
            bool& defer;
            ~ResumePolling() {
                defer = false;
            }
        } resume{defer};
        try {
            reader->read(0, dst, 3);
            require(false, "pending read committed");
        } catch (const StoppedRead&) {
            require(!control->drain_to_terminal() && !control->renew(2, deadline),
                    "renewed with pending operation");
            bool refused = false;
            try {
                reader->read(0, dst, 3);
            } catch (const std::logic_error&) {
                refused = true;
            }
            require(refused, "late read submitted");
            reader.reset();
            control.reset();
            require(!file.expired() && !observed.terminals, "early release");
            throw;
        }
    } catch (const StoppedRead&) {
        require(observed.terminals == 1 && file.expired(), "last owner lost pending drain");
        const auto result = observed.result;
        if (buffered)
            require(!result.error && result.bytes == 3, "missing completed transfer");
        else
            require(result.aborted && result.error == ERROR_OPERATION_ABORTED && !result.bytes,
                    "missing aborted transfer");
        require(dst[0] == 9 && dst[1] == 8 && dst[2] == 7, "late publication");
    }
}

void pipe_read(bool cancel, bool delayed = false) {
    auto owner = std::make_shared<FileOwner>();
    auto writer = connect_pipe(owner);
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
        last_owner(false);
        last_owner(true);
        std::puts("PASS last worker drains before releasing pending pipe");
        pipe_read(false);
        std::puts("PASS short pipe read rejected without publication");
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL %s\n", e.what());
        return 1;
    }
}
