// Experimental four-column prefill, opt-in; see docs/gguf-gpu-decode.md (#778).
// ggml backend d3d12: Q4_0 x q8_0 matmul, four activation columns per group.
// block_q4_0 = { half d; uint8 qs[16]; } = 18 B, value = (nibble - 8) * d;
// low nibbles are elements 0..15, high nibbles 16..31 (dequantize_row_q4_0).
// block_q8_0 = { half d; int8 qs[32]; } = 34 B. One 256-element chunk is 8
// blocks; thread itid takes block b = itid/2 and half h = itid%2: qs[8h..8h+7]
// → elements 8h+i (lo) and 16+8h+i (hi). Per block, like
// ggml_vec_dot_q4_0_q8_0: (d_w * d_x) * sum((nibble - 8) * q8).
//
// Each column's q8_0 block is loaded, converted and summed once per chunk and
// reused across the NUM_ROWS weight rows, as the single-column kernel does.
// #414 read it inside the row loop (NUM_ROWS times per chunk), which made the
// Q4_0 tile slower than four single-column dispatches (#421). Every acc[c][r]
// still adds the same terms in the same order as the single-column kernel.
// The selftest checks against the CPU (gate A); identity with the
// single-column output is a #778 control check, not assumed here.

#include "ggml_d3d12_multicolumn.hlsli"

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
        int sq[NUM_COLS];
        [unroll]
        for (uint c = 0; c < NUM_COLS; ++c) {
            const uint col = min(col0 + c, ncols - 1u);
            const uint xb = col * x_stride + (blk * 8u + b) * 34u;
            dx[c] = f16tof32(xld16(xb));
            xl0[c] = xld32(xb + 2u + 8u * h);
            xl1[c] = xld32(xb + 6u + 8u * h);
            xh0[c] = xld32(xb + 18u + 8u * h);
            xh1[c] = xld32(xb + 22u + 8u * h);
            sq[c] = sum4(xl0[c]) + sum4(xl1[c]) + sum4(xh0[c]) + sum4(xh1[c]);
        }

        [unroll]
        for (uint r = 0; r < NUM_ROWS; ++r) {
            const uint row = min(row0 + r, n - 1u);
            const uint bb = row * w_row_bytes + (blk * 8u + b) * 18u;
            const float d = f16tof32(ld16(bb));
            const uint q0 = ld32(bb + 2u + 8u * h);
            const uint q1 = ld32(bb + 6u + 8u * h);
            const uint lo0 = q0 & 0x0F0F0F0Fu;
            const uint lo1 = q1 & 0x0F0F0F0Fu;
            const uint hi0 = (q0 >> 4) & 0x0F0F0F0Fu;
            const uint hi1 = (q1 >> 4) & 0x0F0F0F0Fu;
            [unroll]
            for (uint c = 0; c < NUM_COLS; ++c) {
                const int lo = dot4(lo0, xl0[c]) + dot4(lo1, xl1[c]);
                const int hi = dot4(hi0, xh0[c]) + dot4(hi1, xh1[c]);
                acc[c][r] += (d * dx[c]) * (float)(lo + hi - 8 * sq[c]);
            }
        }
    }
    [unroll]
    for (uint c = 0; c < NUM_COLS; ++c) {
        float partial[NUM_ROWS];
        [unroll]
        for (uint r = 0; r < NUM_ROWS; ++r)
            partial[r] = acc[c][r];
        reduce_store(partial, tid, row0, col0 + c);
        // All lanes finish reading shared reduction storage before its reuse.
        GroupMemoryBarrierWithGroupSync();
    }
}
