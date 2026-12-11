// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
//
// Host tests for the #753 segment barrier predicates: which consecutive
// dispatches of one submission need a UAV barrier between them. The cases
// mirror the range tracking the segment submit path will use — tensor and
// view ranges over the mapped host buffer, scratch (xq) ranges, and the
// broadcast-operand overlaps from the #753 discussion (2026-12-09).

#include "xllama/d3d12_barrier_ranges.h"

#include <doctest/doctest.h>

#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

using namespace xllama;

namespace {

constexpr std::uintptr_t kBase = 0x100000; // a mapped host buffer
constexpr std::uintptr_t kXq = 0x800000;   // the scratch allocation

D3d12ByteRange range(std::uintptr_t lo, std::size_t bytes) {
    return {lo, lo + bytes};
}

} // namespace

TEST_CASE("d3d12 barrier ranges: overlap is half-open and empty ranges never hazard") {
    const D3d12ByteRange a = range(kBase, 1024);
    CHECK(a.overlaps(range(kBase, 1024)));             // identical
    CHECK(a.overlaps(range(kBase + 512, 1024)));       // partial
    CHECK(a.overlaps(range(kBase + 256, 128)));        // contained
    CHECK_FALSE(a.overlaps(range(kBase + 1024, 512))); // adjacent: hi == lo
    CHECK_FALSE(a.overlaps(range(kBase - 512, 512)));  // adjacent below
    CHECK_FALSE(a.overlaps(range(kBase + 4096, 512))); // disjoint
    CHECK_FALSE(a.overlaps(range(kBase + 512, 0)));    // empty inside a
    CHECK_FALSE(range(kBase, 0).overlaps(a));          // empty a
    CHECK(range(kBase, 0).empty());
    CHECK_FALSE(a.empty());
}

TEST_CASE("d3d12 barrier ranges: RAW, WAR and WAW each force a barrier") {
    const D3d12ByteRange r = range(kBase, 1024);

    SUBCASE("RAW: read after write") {
        D3d12BarrierTracker t;
        CHECK_FALSE(t.needs_barrier({}, {r})); // first dispatch: nothing before it
        CHECK(t.needs_barrier({r}, {}));
    }
    SUBCASE("WAR: write after read") {
        D3d12BarrierTracker t;
        CHECK_FALSE(t.needs_barrier({r}, {}));
        CHECK(t.needs_barrier({}, {r}));
    }
    SUBCASE("WAW: write after write") {
        D3d12BarrierTracker t;
        CHECK_FALSE(t.needs_barrier({}, {r}));
        CHECK(t.needs_barrier({}, {r}));
    }
    SUBCASE("read after read is free") {
        D3d12BarrierTracker t;
        CHECK_FALSE(t.needs_barrier({r}, {}));
        CHECK_FALSE(t.needs_barrier({r}, {}));
    }
    SUBCASE("disjoint dispatches accumulate history without a barrier") {
        D3d12BarrierTracker t;
        CHECK_FALSE(t.needs_barrier({}, {range(kBase, 256)}));
        CHECK_FALSE(t.needs_barrier({range(kBase + 1024, 256)}, {range(kBase + 2048, 256)}));
        // The first write is still unbarriered two dispatches later.
        CHECK(t.needs_barrier({range(kBase + 128, 256)}, {}));
    }
    SUBCASE("a taken barrier restarts the history") {
        D3d12BarrierTracker t;
        CHECK_FALSE(t.needs_barrier({}, {r}));
        CHECK(t.needs_barrier({r}, {}));       // barrier taken, history = this read
        CHECK_FALSE(t.needs_barrier({r}, {})); // the pre-barrier write is ordered
        CHECK(t.needs_barrier({}, {r}));       // WAR against the recorded read
    }
    SUBCASE("reset() models an externally emitted barrier") {
        D3d12BarrierTracker t;
        CHECK_FALSE(t.needs_barrier({}, {r}));
        t.reset();
        CHECK_FALSE(t.needs_barrier({r}, {}));
    }
}

TEST_CASE("d3d12 barrier ranges: view offsets and xq slots") {
    // A view covering floats [256, 384) of a 1024-float allocation.
    const D3d12ByteRange view = d3d12_offset_range(kBase, 256 * sizeof(float), 128 * sizeof(float));
    CHECK(view.lo == kBase + 1024);
    CHECK(view.hi == kBase + 1536);

    D3d12BarrierTracker t;
    // A write ending exactly where the view starts does not hazard it.
    CHECK_FALSE(t.needs_barrier({}, {range(kBase, 1024)}));
    CHECK_FALSE(t.needs_barrier({view}, {}));
    // A write inside the view does.
    CHECK(t.needs_barrier({}, {range(kBase + 1400, 64)}));

    // Scratch: a quantize dispatch writes an xq slot the next matmul reads.
    const D3d12ByteRange q8_slot = d3d12_offset_range(kXq, 0, 34 * 8);
    const D3d12ByteRange other_slot = d3d12_offset_range(kXq, 4096, 34 * 8);
    D3d12BarrierTracker xq;
    CHECK_FALSE(xq.needs_barrier({}, {q8_slot}));    // quantize writes the slot
    CHECK_FALSE(xq.needs_barrier({other_slot}, {})); // a different slot is free
    CHECK(xq.needs_barrier({q8_slot}, {}));          // the matmul reads the slot: RAW
    // A staged copy written into xq before submit is not a GPU write, so a
    // quantize reading it needs no barrier against the matmul's xq reads.
    D3d12BarrierTracker staged;
    CHECK_FALSE(staged.needs_barrier({d3d12_offset_range(kXq, 8192, 1024)}, {q8_slot}));
    CHECK_FALSE(staged.needs_barrier({other_slot}, {}));
}

TEST_CASE("d3d12 barrier ranges: broadcast operands") {
    // A 4-row destination and a one-row broadcast operand B.
    const D3d12ByteRange a_rows = range(kBase, 4 * 256);
    const D3d12ByteRange b_row = range(kBase + 8192, 256);

    SUBCASE("B produced earlier in the submission: reading it hazards") {
        D3d12BarrierTracker t;
        CHECK_FALSE(t.needs_barrier({}, {b_row}));         // producer writes the bias row
        CHECK(t.needs_barrier({a_rows, b_row}, {a_rows})); // ADD reads B, writes A
    }
    SUBCASE("B is a read-only weight row: repeated reads never hazard") {
        D3d12BarrierTracker t;
        CHECK_FALSE(t.needs_barrier({b_row}, {a_rows}));
        CHECK_FALSE(t.needs_barrier({b_row}, {range(kBase + 16384, 1024)}));
    }
    SUBCASE("B aliases A's second row (in-place broadcast): write hazards") {
        const D3d12ByteRange b_alias = range(kBase + 256, 256);
        D3d12BarrierTracker t;
        CHECK_FALSE(t.needs_barrier({}, {a_rows}));          // producer writes all rows
        CHECK(t.needs_barrier({a_rows, b_alias}, {a_rows})); // RAW on B and WAW on A
    }
    SUBCASE("B disjoint from A, A written twice: only the A hazard fires") {
        D3d12BarrierTracker t;
        CHECK_FALSE(t.needs_barrier({b_row}, {a_rows}));
        CHECK(t.needs_barrier({b_row}, {a_rows})); // WAW on A; B stays a pure read
        CHECK_FALSE(t.needs_barrier({b_row}, {}));
    }
}

TEST_CASE("d3d12 barrier ranges: tensor ranges carry view offsets") {
    using Context = std::unique_ptr<ggml_context, decltype(&ggml_free)>;
    using Buffer = std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)>;
    Context ctx(ggml_init({8 * ggml_tensor_overhead(), nullptr, true}), ggml_free);
    Buffer arena(
        ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), 1024 * sizeof(float)),
        ggml_backend_buffer_free);
    REQUIRE(ctx);
    REQUIRE(arena);
    auto* storage = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 1024);
    REQUIRE(ggml_backend_tensor_alloc(arena.get(), storage,
                                      ggml_backend_buffer_get_base(arena.get())) ==
            GGML_STATUS_SUCCESS);
    auto* view = ggml_view_1d(ctx.get(), storage, 128, 256 * sizeof(float));

    const D3d12ByteRange whole = d3d12_tensor_byte_range(storage);
    const D3d12ByteRange part = d3d12_tensor_byte_range(view);
    CHECK(part.lo == whole.lo + 1024);
    CHECK(part.hi == whole.lo + 1536);
    CHECK(whole.overlaps(part));

    D3d12BarrierTracker t;
    CHECK_FALSE(t.needs_barrier({}, {whole}));
    CHECK(t.needs_barrier({part}, {})); // reading the view after writing the storage
}
