// ggml backend d3d12: Q8_0 x q8_0 matmul (decode and per-column prefill).
// block_q8_0 = { half d; int8 qs[32]; } = 34 B for both the weight and the
// activation. One 256-element chunk is 8 blocks; thread itid takes block
// b = itid/2 and half h = itid%2: qs[16h..16h+15], four packed dwords.
// Per block, like ggml_vec_dot_q8_0_q8_0: (d_w * d_x) * sum(q_w * q_x).

#include "ggml_d3d12_common.hlsli"

[numthreads(NUM_THREADS, 1, 1)]
void CSMain(uint tid : SV_GroupIndex, uint3 gid : SV_GroupID) {
    const uint row0 = gid.x * NUM_ROWS;
    const uint col = gid.y;
    const uint ix = tid >> 4;
    const uint itid = tid & 15u;
    const uint b = itid >> 1;
    const uint h = itid & 1u;

    float acc[NUM_ROWS];
    [unroll]
    for (uint r = 0; r < NUM_ROWS; ++r)
        acc[r] = 0.0;

    for (uint blk = ix; blk < nchunk; blk += IN_FLIGHT) {
        const uint xb = col * x_stride + (blk * 8u + b) * 34u + 2u + 16u * h;
        const float dx = f16tof32(xld16(col * x_stride + (blk * 8u + b) * 34u));
        const uint4 xv = xld128(xb);

        [unroll]
        for (uint r = 0; r < NUM_ROWS; ++r) {
            const uint row = min(row0 + r, n - 1u);
            const uint bb = row * w_row_bytes + (blk * 8u + b) * 34u;
            const float d = f16tof32(ld16(bb));
            const uint q = bb + 2u + 16u * h;
            const uint4 wv = ld128(q);
            const int s = dot4(wv.x, xv.x) + dot4(wv.y, xv.y) + dot4(wv.z, xv.z) + dot4(wv.w, xv.w);
            acc[r] += (d * dx) * (float)s;
        }
    }
    reduce_store(acc, tid, row0, col);
}
