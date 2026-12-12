// One query, width 64, 32 Q heads and 8 interleaved F16 KV heads.
// A packed F16 mask covers the padded row extent (up to 2048).
cbuffer Params : register(b0) {
    uint keys;
};

// The backend's host-visible graph buffers stay in UAV state.
RWStructuredBuffer<float> Y : register(u0);
RWStructuredBuffer<float> Q : register(u1);
RWByteAddressBuffer K : register(u2);
RWByteAddressBuffer V : register(u3);
RWByteAddressBuffer Mask : register(u4);

static const uint width = 64;
static const uint kv_heads = 8;
static const uint workers = 128;
static const float floor_score = -3.402823466e+38f;
groupshared float scores[2048];
groupshared float reduce[workers];
groupshared float value_partials[workers];

float load_half(RWByteAddressBuffer source, uint index) {
    uint bits = source.Load((index >> 1) * 4);
    return f16tof32((bits >> ((index & 1) * 16)) & 0xffff);
}

[numthreads(128, 1, 1)]
void CSMain(uint3 group : SV_GroupID, uint worker : SV_GroupIndex) {
    if (keys == 0 || keys > 2048 || (keys & 1) != 0 || group.x >= 32)
        return;

    const uint q_offset = group.x * width;
    const uint kv_offset = (group.x / 4) * width;
    float maximum = floor_score;
    for (uint row = worker; row < keys; row += workers) {
        const float bias = load_half(Mask, row);
        float score = floor_score;
        if (isfinite(bias)) {
            const uint base = row * width * kv_heads + kv_offset;
            float dot = 0.0f;
            for (uint lane = 0; lane < width; lane += 2) {
                const uint packed = K.Load((base + lane) * 2);
                dot += Q[q_offset + lane] * f16tof32(packed & 0xffff);
                dot += Q[q_offset + lane + 1] * f16tof32(packed >> 16);
            }
            score = dot * 0.125f + bias;
        }
        scores[row] = score;
        maximum = max(maximum, score);
    }
    reduce[worker] = maximum;
    GroupMemoryBarrierWithGroupSync();
    for (uint stride = workers / 2; stride > 0; stride >>= 1) {
        if (worker < stride)
            reduce[worker] = max(reduce[worker], reduce[worker + stride]);
        GroupMemoryBarrierWithGroupSync();
    }
    maximum = reduce[0];
    GroupMemoryBarrierWithGroupSync();

    float sum = 0.0f;
    for (uint row = worker; row < keys; row += workers) {
        const float weight = scores[row] > floor_score ? exp(scores[row] - maximum) : 0.0f;
        scores[row] = weight;
        sum += weight;
    }
    reduce[worker] = sum;
    GroupMemoryBarrierWithGroupSync();
    for (uint stride = workers / 2; stride > 0; stride >>= 1) {
        if (worker < stride)
            reduce[worker] += reduce[worker + stride];
        GroupMemoryBarrierWithGroupSync();
    }

    // Two row stripes use the whole group during the value reduction.
    // Neighbouring lanes still read adjacent F16 channels from each row.
    const uint channel = worker % width;
    const uint stripe = worker / width;
    float output = 0.0f;
    const float denominator = reduce[0];
    if (denominator > 0.0f) {
        for (uint row = stripe; row < keys; row += workers / width) {
            const float weight = scores[row];
            if (weight != 0.0f)
                output += weight * load_half(V, row * width * kv_heads + kv_offset + channel);
        }
    }
    value_partials[worker] = output;
    GroupMemoryBarrierWithGroupSync();
    if (worker < width)
        Y[q_offset + channel] = denominator > 0.0f
            ? (output + value_partials[worker + width]) / denominator
            : 0.0f;
}
