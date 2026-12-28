// Downsample on the display adapter. Only packed RGB crosses to system RAM.
Texture2D<float4> screen : register(t0);
RWBuffer<uint> rgb : register(u0);
cbuffer Dimensions : register(b0) {
    uint2 source;
    uint2 dest;
};

// Area average, including partial coverage at non-integer scale factors.
// Integer boundaries keep the colors of a stationary desktop bit-exact.
uint pixel(uint2 pos) {
    uint2 lo = pos * source;
    uint2 hi = lo + source;
    uint2 first = lo / dest;
    uint2 end = (hi + dest - 1) / dest;
    float3 sum = 0;
    for (uint y = first.y; y < end.y; ++y) {
        uint dy = min(hi.y, (y + 1) * dest.y) - max(lo.y, y * dest.y);
        for (uint x = first.x; x < end.x; ++x) {
            uint dx = min(hi.x, (x + 1) * dest.x) - max(lo.x, x * dest.x);
            sum += screen.Load(int3(x, y, 0)).rgb * float(dx * dy);
        }
    }
    uint3 c = uint3(round(sum * (255.0f / float(source.x * source.y))));
    return c.r | (c.g << 8) | (c.b << 16);
}

// One lane per pixel. Pack four adjacent RGB triples as three words.
groupshared uint colors[256];
[numthreads(32, 8, 1)]
void main(uint3 idx : SV_DispatchThreadID, uint lane : SV_GroupIndex) {
    colors[lane] = pixel(idx.xy);
    GroupMemoryBarrierWithGroupSync();
    if (lane % 4 == 0) {
        uint a = colors[lane];
        uint b = colors[lane + 1];
        uint c = colors[lane + 2];
        uint d = colors[lane + 3];
        uint offset = 3 * (idx.y * (dest.x / 4) + idx.x / 4);
        rgb[offset] = a | (b << 24);
        rgb[offset + 1] = (b >> 8) | (c << 16);
        rgb[offset + 2] = (c >> 16) | (d << 8);
    }
}
