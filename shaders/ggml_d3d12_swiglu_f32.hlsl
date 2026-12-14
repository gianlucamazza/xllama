// Split SwiGLU. Each thread reads both operands before writing its own element.
cbuffer Params : register(b0) {
    uint n;
    uint gate_stride;
    uint out_stride;
    uint up_stride;
};

RWStructuredBuffer<float> Y : register(u0);
RWStructuredBuffer<float> Gate : register(u1);
RWStructuredBuffer<float> Up : register(u2);

[numthreads(64, 1, 1)]
void CSMain(uint3 p : SV_DispatchThreadID) {
    if (p.x >= n)
        return;

    const float gate = Gate[p.y * gate_stride + p.x];
    const float up = Up[p.y * up_stride + p.x];
    precise float silu = gate / (1.0f + exp(-gate));
    precise float value = silu * up;
    Y[p.y * out_stride + p.x] = value;
}
