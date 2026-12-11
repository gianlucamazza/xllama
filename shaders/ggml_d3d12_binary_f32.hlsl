// ggml backend d3d12 (segment, #753): F32 ADD / MUL with row broadcast of B,
//   Y[r * y_stride + i] = A[r * a_stride + i] (+|*) B[(r % b_rows) * b_stride + i].
// One thread per element, SV_GroupID.y the flattened row. A single correctly
// rounded fp32 op compiled with -denorm preserve: bit-equal with ggml-cpu.
// B comes from t0 (a weight in D3D12_Weights) when b_srv is 1, else from u2.
// Root signature: b0 constants, t0 weight, u0 Y, u1 A, u2 B.

#define NUM_THREADS 256 // kD3d12AddThreads

cbuffer Params : register(b0) {
    uint n;
    uint a_stride;
    uint b_stride;
    uint y_stride;
    uint b_rows;
    uint is_mul;
    uint b_srv;
    uint pad0;
};

StructuredBuffer<float> W : register(t0);
RWStructuredBuffer<float> Y : register(u0);
RWStructuredBuffer<float> A : register(u1);
RWStructuredBuffer<float> B : register(u2);

[numthreads(NUM_THREADS, 1, 1)]
void CSMain(uint3 gid : SV_GroupID, uint tid : SV_GroupIndex) {
    const uint i = gid.x * NUM_THREADS + tid;
    if (i >= n)
        return;
    const uint bi = (gid.y % b_rows) * b_stride + i;
    const float b = b_srv != 0 ? W[bi] : B[bi];
    const float a = A[gid.y * a_stride + i];
    precise float r = is_mul != 0 ? a * b : a + b;
    Y[gid.y * y_stride + i] = r;
}
