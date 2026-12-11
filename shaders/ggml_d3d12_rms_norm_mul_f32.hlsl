// One group per activation row, with the same root slots as F32 bias ADD.
// In-place output is supported for identical input/output layouts. Each thread
// owns the same elements in both passes and all reduction reads finish first.
#define THREADS 64 // kD3d12RmsThreads

cbuffer Params : register(b0) {
    uint n;
    uint x_stride;
    uint y_stride;
    float epsilon;
};

#ifndef NORM_ONLY
StructuredBuffer<float> W : register(t0);
#endif
RWStructuredBuffer<float> X : register(u1);
RWStructuredBuffer<float> Y : register(u0);

#ifndef MUL_ONLY
groupshared float squares[THREADS];
#endif

[numthreads(THREADS, 1, 1)]
void CSMain(uint3 gid : SV_GroupID, uint tid : SV_GroupIndex) {
    uint x_base = gid.y * x_stride;
    uint y_base = gid.y * y_stride;
#ifndef MUL_ONLY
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
    float mean = squares[0] / (float)n;
    // The CPU accumulates the FP32 squares in double. If the FP32 sum
    // overflowed, reduce a half-mean so even the largest finite square
    // leaves headroom for rounding. Restore the factor after the reduction.
    if (isinf(squares[0])) {
        precise float half_mean = 0.0f;
        for (uint i = tid; i < n; i += THREADS) {
            float value = X[x_base + i];
            precise float square = value * value;
            half_mean += (square / (float)n) * 0.5f;
        }
        // Every lane has already loaded the overflow decision from squares[0].
        GroupMemoryBarrierWithGroupSync();
        squares[tid] = half_mean;
        GroupMemoryBarrierWithGroupSync();
        for (uint span = THREADS / 2; span > 0; span /= 2) {
            if (tid < span)
                squares[tid] += squares[tid + span];
            GroupMemoryBarrierWithGroupSync();
        }
        mean = min(squares[0] * 2.0f, asfloat(0x7f7fffff));
    }
    float scale = rsqrt(mean + epsilon);
#endif
    for (uint i = tid; i < n; i += THREADS) {
#ifdef MUL_ONLY
        precise float value = X[x_base + i] * W[i];
#else
        precise float normalized = X[x_base + i] * scale;
#ifdef NORM_ONLY
        float value = normalized;
#else
        precise float value = normalized * W[i];
#endif
#endif
        Y[y_base + i] = value;
    }
}
