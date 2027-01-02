// Experimental eight-column prefill, opt-in; see docs/gguf-gpu-decode.md (#778).
// ggml backend d3d12: Q4_0 x q8_0 matmul, eight activation columns per group.
// Ported from knyazz/xllama (xbox-dev, the C8 path of its
// ggml_d3d12_mmv_q4_0_c4.hlsl); the four-column kernel and its blobs are
// untouched.
//
// Layout as in ggml_d3d12_mmv_q4_0_c4.hlsl: block_q4_0 = { half d; uint8
// qs[16]; } = 18 B, block_q8_0 = { half d; int8 qs[32]; } = 34 B, one
// 256-element chunk is 8 blocks, thread itid takes block b = itid/2 and half
// h = itid%2. Each column's q8_0 half-block is loaded once per chunk and
// reused across the NUM_ROWS weight rows.
//
// Three things differ from the four-column kernel. None changes a result:
//  * Loads. A 64-bit run at a 2-byte-aligned address comes from one Load2 or
//    Load3 (pair8) where ld32/xld32 take up to four Loads.
//  * Integer sum. Each nibble is biased to a signed byte (centered), so the
//    packed dot gives sum((nibble - 8) * q8) directly. The four-column kernel
//    computes sum(nibble * q8) - 8 * sum(q8); both are exact in int32.
//  * Reduction. All eight columns share one barrier per tree level
//    (tile_sum holds a float4 of the four rows per column). Every output adds
//    the same partials in the same descending-stride order as reduce_store:
//    the last level, [0] + [1], is done by the writer.
// So the output is expected to be byte-identical to the single-column kernel.
// The selftest checks against the CPU (gate A); identity is a #778 control
// check on the console, not assumed here. Host twin:
// d3d12_mmv_q4_0_c8_emulate (src/bridge/ggml_d3d12_emulation.cpp).

#include "ggml_d3d12_multicolumn.hlsli"

#undef NUM_COLS
#define NUM_COLS 8

// Eight bytes at the 2-byte-aligned address a, as two little-endian words.
// `words` are the three aligned words from (a - 2) & ~3: when a is 4-byte
// aligned that is the word before a and the pair; otherwise the three words
// the pair spans. The first address never precedes the buffer, because a
// block's scale precedes its payload. The last read ends at most 2 bytes past
// the 8 it needs, like ld32 and xld32 at the same addresses.
uint2 pair8(uint3 words, uint a) {
    return (a & 2u) ? ((words.xy >> 16) | (words.yz << 16)) : words.yz;
}

uint2 weight8(uint a) {
    return pair8(W.Load3((a - 2u) & ~3u), a);
}

uint2 activation8(uint a) {
    return pair8(X.Load3((a - 2u) & ~3u), a);
}

// Bias each byte independently. Adding 120 to 0..15 cannot carry, and
// flipping the sign bit maps the result to signed -8..7 for packed dots.
uint centered(uint x) {
    return ((x & 0x0F0F0F0Fu) + 0x78787878u) ^ 0x80808080u;
}

// 16 KiB at 128 threads.
groupshared float4 tile_sum[NUM_COLS][NUM_THREADS];

[numthreads(NUM_THREADS, 1, 1)]
void CSMain(uint tid : SV_GroupIndex, uint3 gid : SV_GroupID) {
    const uint row0 = gid.x * NUM_ROWS;
    const uint col0 = gid.y * NUM_COLS;
    const uint ix = tid >> 4;
    const uint itid = tid & 15u;
    const uint b = itid >> 1;
    const uint h = itid & 1u;

    float acc[NUM_COLS][NUM_ROWS];
    [unroll]
    for (uint c = 0; c < NUM_COLS; ++c)
        [unroll]
        for (uint r = 0; r < NUM_ROWS; ++r)
            acc[c][r] = 0.0;

    for (uint blk = ix; blk < nchunk; blk += IN_FLIGHT) {
        float dx[NUM_COLS];
        uint xl0[NUM_COLS], xl1[NUM_COLS], xh0[NUM_COLS], xh1[NUM_COLS];
        [unroll]
        for (uint c = 0; c < NUM_COLS; ++c) {
            const uint col = min(col0 + c, ncols - 1u);
            const uint xb = col * x_stride + (blk * 8u + b) * 34u;
            dx[c] = f16tof32(xld16(xb));
            const uint2 low = activation8(xb + 2u + 8u * h);
            const uint2 high = activation8(xb + 18u + 8u * h);
            xl0[c] = low.x;
            xl1[c] = low.y;
            xh0[c] = high.x;
            xh1[c] = high.y;
        }

        [unroll]
        for (uint r = 0; r < NUM_ROWS; ++r) {
            const uint row = min(row0 + r, n - 1u);
            const uint bb = row * w_row_bytes + (blk * 8u + b) * 18u;
            const float d = f16tof32(ld16(bb));
            const uint2 q = weight8(bb + 2u + 8u * h);
            const uint lo0 = centered(q.x);
            const uint lo1 = centered(q.y);
            const uint hi0 = centered(q.x >> 4);
            const uint hi1 = centered(q.y >> 4);
            [unroll]
            for (uint c = 0; c < NUM_COLS; ++c) {
                const int lo = dot4add_i8packed(lo1, xl1[c], dot4(lo0, xl0[c]));
                const int hi = dot4add_i8packed(hi1, xh1[c], dot4(hi0, xh0[c]));
                acc[c][r] += (d * dx[c]) * (float)(lo + hi);
            }
        }
    }

    [unroll]
    for (uint c = 0; c < NUM_COLS; ++c)
        tile_sum[c][tid] = float4(acc[c][0], acc[c][1], acc[c][2], acc[c][3]);
    GroupMemoryBarrierWithGroupSync();
    [unroll]
    for (uint stride = NUM_THREADS / 2u; stride > 1u; stride >>= 1u) {
        if (tid < stride) {
            [unroll]
            for (uint c = 0; c < NUM_COLS; ++c)
                tile_sum[c][tid] += tile_sum[c][tid + stride];
        }
        GroupMemoryBarrierWithGroupSync();
    }
    // One writer per output. All lanes above took part even when this tile
    // clips a row or column boundary.
    if (tid < NUM_COLS * NUM_ROWS) {
        const uint c = tid / NUM_ROWS;
        const uint r = tid % NUM_ROWS;
        if (col0 + c < ncols && row0 + r < n)
            Y[(col0 + c) * y_stride + row0 + r] = tile_sum[c][0][r] + tile_sum[c][1][r];
    }
}
