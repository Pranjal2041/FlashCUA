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

// Each thread owns four adjacent pixels (three words). Dimensions are
// multiples of 32, so every group has exactly 8 x 8 active threads.
[numthreads(8, 8, 1)]
void main(uint3 idx : SV_DispatchThreadID) {
    uint2 p = uint2(4 * idx.x, idx.y);
    uint a = pixel(p);
    uint b = pixel(p + uint2(1, 0));
    uint c = pixel(p + uint2(2, 0));
    uint d = pixel(p + uint2(3, 0));
    uint offset = 3 * (idx.y * (dest.x / 4) + idx.x);
    rgb[offset] = a | (b << 24);
    rgb[offset + 1] = (b >> 8) | (c << 16);
    rgb[offset + 2] = (c >> 16) | (d << 8);
}
