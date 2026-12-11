// ggml backend d3d12 (segment, #753): RMS_NORM over rows of n floats,
//   Y[r * y_stride + i] = X[r * x_stride + i] / sqrt(mean_i(X^2) + eps).
// One group per row (SV_GroupID.x, rows flattened by the caller, which requires
// a uniform row stride). Tree reduction in groupshared memory, so the wave size
// does not matter. The sum is fp32 (ggml-cpu sums in double), so results are
// close to, not bit-equal with, the CPU. Y may alias X exactly (ggml's
// in-place contract): the second loop re-reads X after the barrier, and each
// element is read and written by the same thread, so no thread overwrites an
// element another still needs. A shifted or stride-mismatched alias would
// race; ggml-cpu makes the same assumption, and supports_op requires the
// exact-alias shape.
// Root signature (create_backend_root_sig): b0 constants, u0 Y, u1 X.

#define NUM_THREADS 256 // kD3d12NormThreads

cbuffer Params : register(b0) {
    uint n;
    uint x_stride;
    uint y_stride;
    uint eps_bits;
    uint pad0;
    uint pad1;
    uint pad2;
    uint pad3;
};

RWStructuredBuffer<float> Y : register(u0);
RWStructuredBuffer<float> X : register(u1);
groupshared float part[NUM_THREADS];

[numthreads(NUM_THREADS, 1, 1)]
void CSMain(uint3 gid : SV_GroupID, uint tid : SV_GroupIndex) {
    const uint xb = gid.x * x_stride;
    float s = 0.0f;
    for (uint i = tid; i < n; i += NUM_THREADS) {
        const float v = X[xb + i];
        s += v * v;
    }
    part[tid] = s;
    GroupMemoryBarrierWithGroupSync();
    [unroll] for (uint w = NUM_THREADS / 2; w > 0; w >>= 1) {
        if (tid < w)
            part[tid] += part[tid + w];
        GroupMemoryBarrierWithGroupSync();
    }
    const float scale = 1.0f / sqrt(part[0] / (float) n + asfloat(eps_bits));
    const uint yb = gid.x * y_stride;
    for (uint j = tid; j < n; j += NUM_THREADS)
        Y[yb + j] = X[xb + j] * scale;
}
