// ggml backend d3d12 (segment, #753): GLU SWIGLU, Y = silu(A) * B per element,
//   silu(x) = x / (1 + exp(-x)) as ggml_silu_f32. GPU exp is not correctly
// rounded, so results are close to, not bit-equal with, the CPU.
// A and B are bound at their own addresses (split form, or the two halves of
// one source). Root signature: b0 constants, u0 Y, u1 A, u2 B.

#define NUM_THREADS 256 // kD3d12AddThreads

cbuffer Params : register(b0) {
    uint n;
    uint a_stride;
    uint b_stride;
    uint y_stride;
    uint geglu; // 1: GEGLU, gelu(a) * b (tanh form, as ggml_gelu_f32)
    uint pad1;
    uint pad2;
    uint pad3;
};

RWStructuredBuffer<float> Y : register(u0);
RWStructuredBuffer<float> A : register(u1);
RWStructuredBuffer<float> B : register(u2);

[numthreads(NUM_THREADS, 1, 1)]
void CSMain(uint3 gid : SV_GroupID, uint tid : SV_GroupIndex) {
    const uint i = gid.x * NUM_THREADS + tid;
    if (i >= n)
        return;
    const float a = A[gid.y * a_stride + i];
    const float b = B[gid.y * b_stride + i];
    float act;
    if (geglu != 0) {
        const float t = 0.79788456080286535587989211986876f * a * (1.0f + 0.044715f * a * a);
        act = 0.5f * a * (1.0f + tanh(t));
    } else {
        act = a / (1.0f + exp(-a));
    }
    Y[gid.y * y_stride + i] = act * b;
}
