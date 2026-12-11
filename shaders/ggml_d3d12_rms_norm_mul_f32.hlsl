// One group per activation row, with the same root slots as F32 bias ADD.
// In-place output is supported for identical input/output layouts. Each thread
// owns the same elements in both passes and all reduction reads finish first.
#define THREADS 64

cbuffer Params : register(b0) {
    uint n;
    uint x_stride;
    uint y_stride;
    float epsilon;
};

StructuredBuffer<float> W : register(t0);
RWStructuredBuffer<float> X : register(u1);
RWStructuredBuffer<float> Y : register(u0);

groupshared float squares[THREADS];

[numthreads(THREADS, 1, 1)]
void CSMain(uint3 gid : SV_GroupID, uint tid : SV_GroupIndex) {
    uint x_base = gid.y * x_stride;
    uint y_base = gid.y * y_stride;
    precise float sum = 0.0f;
    for (uint i = tid; i < n; i += THREADS) {
        float value = X[x_base + i];
        sum += value * value;
    }
    squares[tid] = sum;
    GroupMemoryBarrierWithGroupSync();
    for (uint span = THREADS / 2; span > 0; span /= 2) {
        if (tid < span)
            squares[tid] += squares[tid + span];
        GroupMemoryBarrierWithGroupSync();
    }
    float scale = rsqrt(squares[0] / (float)n + epsilon);
    for (uint i = tid; i < n; i += THREADS) {
        precise float normalized = X[x_base + i] * scale;
        Y[y_base + i] = normalized * W[i];
    }
}
