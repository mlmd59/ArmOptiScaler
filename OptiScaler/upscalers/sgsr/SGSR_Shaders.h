#pragma once

// Snapdragon Game Super Resolution shaders, ported to D3D12 compute (cs_5_0) for OptiScaler.
//
// SGSR 1 comes from sgsr/v1/include/hlsl (pixel shader, mobile RGBA mode), SGSR 2 from the 3 pass compute GLSL of
// sgsr/v2/include/glsl_3_pass_cs. Changes from the originals:
//  - SGSR 1 runs as a compute shader, unjitters its sampling and can work on HDR colors through a reversible tonemap.
//  - SGSR 2 takes the game's motion vectors directly instead of encoded velocities plus a reprojection matrix,
//    flips inverted depth in its convert pass and reads the alpha mask from the reactive mask when there is one.
//
// Copyright (c) 2023-2024, Qualcomm Innovation Center, Inc. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause

namespace SGSRShaders
{

// SGSR 1 ----------------------------------------------------------------------------------------------------------

struct Sgsr1Constants
{
    float ViewportInfo[4]; // xy: 1 / input texture size, zw: input texture size
    float UvScale[2];      // render size / input texture size
    float JitterUv[2];     // jitter / input texture size
    float OutputSizeRcp[2];
    uint32_t OutputSize[2];
    uint32_t Hdr;
    float EdgeSharpness;
    float Padding[2];
};

static_assert(sizeof(Sgsr1Constants) == 64);

inline constexpr const char* Sgsr1 = R"(
cbuffer Params : register(b0)
{
    float4 ViewportInfo;
    float2 UvScale;
    float2 JitterUv;
    float2 OutputSizeRcp;
    uint2  OutputSize;
    uint   Hdr;
    float  EdgeSharpness;
    float2 Padding;
};

SamplerState PointClamp : register(s0);
SamplerState LinearClamp : register(s1);
Texture2D<float4> InputTexture : register(t0);
RWTexture2D<float4> OutputTexture : register(u0);

#define EdgeThreshold (8.0 / 255.0)

float3 Tonemap(float3 c)
{
    c = max(c, 0.0);
    return Hdr != 0 ? c / (1.0 + c) : c;
}

float4 TonemapG(float4 g)
{
    g = max(g, 0.0);
    return Hdr != 0 ? g / (1.0 + g) : g;
}

float3 InverseTonemap(float3 c)
{
    return Hdr != 0 ? c / max(1.0 - c, 1.0e-4) : c;
}

float4 SampleRgb(float2 p)
{
    float4 c = InputTexture.SampleLevel(LinearClamp, p, 0);
    c.rgb = Tonemap(c.rgb);
    return c;
}

// RGBA mode of SGSR works on the green channel
float4 GatherG(float2 p)
{
    return TonemapG(InputTexture.GatherGreen(PointClamp, p));
}

float fastLanczos2(float x)
{
    float wA = x - 4.0;
    float wB = x * wA - wA;
    wA *= wA;
    return wB * wA;
}

#if defined(SGSR_EDGE_DIRECTION)
float2 weightY(float dx, float dy, float c, float3 data)
{
    float stdDev = data.x;
    float2 dir = data.yz;

    float edgeDis = ((dx * dir.y) + (dy * dir.x));
    float x = (((dx * dx) + (dy * dy)) + ((edgeDis * edgeDis) * ((clamp(((c * c) * stdDev), 0.0, 1.0) * 0.7) + -1.0)));

    float w = fastLanczos2(x);
    return float2(w, w * c);
}
#else
float2 weightY(float dx, float dy, float c, float data)
{
    float stdDev = data;
    float x = ((dx * dx) + (dy * dy)) * 0.5 + clamp(abs(c) * stdDev, 0.0, 1.0);

    float w = fastLanczos2(x);
    return float2(w, w * c);
}
#endif

float2 edgeDirection(float4 left, float4 right)
{
    float2 dir;
    float RxLz = (right.x + (-left.z));
    float RwLy = (right.w + (-left.y));
    float2 delta;
    delta.x = (RxLz + RwLy);
    delta.y = (RxLz + (-RwLy));
    float lengthInv = rsqrt((delta.x * delta.x + 3.075740e-05) + (delta.y * delta.y));
    dir.x = (delta.x * lengthInv);
    dir.y = (delta.y * lengthInv);
    return dir;
}

float3 SgsrRgb(float2 uv, float4 con1)
{
    float4 pix = float4(SampleRgb(uv).xyz, 0.0);

    float2 imgCoord = ((uv.xy * con1.zw) + float2(-0.5, 0.5));
    float2 imgCoordPixel = floor(imgCoord);
    float2 coord = (imgCoordPixel * con1.xy);
    float2 pl = (imgCoord + (-imgCoordPixel));
    float4 left = GatherG(coord);

    float edgeVote = abs(left.z - left.y) + abs(pix.y - left.y) + abs(pix.y - left.z);

    [branch]
    if (edgeVote > EdgeThreshold)
    {
        coord.x += con1.x;

        float4 right = GatherG(coord + float2(con1.x, 0.0));
        float4 upDown;
        upDown.xy = GatherG(coord + float2(0.0, -con1.y)).wz;
        upDown.zw = GatherG(coord + float2(0.0, con1.y)).yx;

        float mean = (left.y + left.z + right.x + right.w) * 0.25;
        left = left - mean;
        right = right - mean;
        upDown = upDown - mean;
        pix.w = pix.y - mean;

        float sum = (((((abs(left.x) + abs(left.y)) + abs(left.z)) + abs(left.w)) +
                      (((abs(right.x) + abs(right.y)) + abs(right.z)) + abs(right.w))) +
                     (((abs(upDown.x) + abs(upDown.y)) + abs(upDown.z)) + abs(upDown.w)));
        float sumMean = 1.014185e+01 / max(sum, 1.0e-6);
        float stdDev = (sumMean * sumMean);

#if defined(SGSR_EDGE_DIRECTION)
        float3 data = float3(stdDev, edgeDirection(left, right));
#else
        float data = stdDev;
#endif

        float2 aWY = weightY(pl.x, pl.y + 1.0, upDown.x, data);
        aWY += weightY(pl.x - 1.0, pl.y + 1.0, upDown.y, data);
        aWY += weightY(pl.x - 1.0, pl.y - 2.0, upDown.z, data);
        aWY += weightY(pl.x, pl.y - 2.0, upDown.w, data);
        aWY += weightY(pl.x + 1.0, pl.y - 1.0, left.x, data);
        aWY += weightY(pl.x, pl.y - 1.0, left.y, data);
        aWY += weightY(pl.x, pl.y, left.z, data);
        aWY += weightY(pl.x + 1.0, pl.y, left.w, data);
        aWY += weightY(pl.x - 1.0, pl.y - 1.0, right.x, data);
        aWY += weightY(pl.x - 2.0, pl.y - 1.0, right.y, data);
        aWY += weightY(pl.x - 2.0, pl.y, right.z, data);
        aWY += weightY(pl.x - 1.0, pl.y, right.w, data);

        float finalY = aWY.y / aWY.x;

        float max4 = max(max(left.y, left.z), max(right.x, right.w));
        float min4 = min(min(left.y, left.z), min(right.x, right.w));
        finalY = clamp(EdgeSharpness * finalY, min4, max4);

        float deltaY = finalY - pix.w;

        pix.x = saturate((pix.x + deltaY));
        pix.y = saturate((pix.y + deltaY));
        pix.z = saturate((pix.z + deltaY));
    }

    return pix.xyz;
}

[numthreads(8, 8, 1)]
void CSMain(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= OutputSize.x || id.y >= OutputSize.y)
        return;

    float2 uv = (float2(id.xy) + 0.5) * OutputSizeRcp * UvScale + JitterUv;
    float3 color = SgsrRgb(uv, ViewportInfo);

    OutputTexture[id.xy] = float4(InverseTonemap(color), 1.0);
}
)";

// SGSR 2 ----------------------------------------------------------------------------------------------------------

struct Sgsr2Constants
{
    uint32_t renderSize[2];
    uint32_t displaySize[2];
    float renderSizeRcp[2];
    float displaySizeRcp[2];
    float jitterOffset[2];
    float mvScale[2];    // To pixels of the space the motion vectors are in
    float mvSizeRcp[2];  // 1 / size of that space, render or display
    float mvTexScale[2]; // Render pixel to motion vector texel
    float preExposure;   // Tonemap constant of the YCoCg conversion
    float cameraFovAngleHor;
    float reactiveScale;
    uint32_t reset;
    uint32_t depthInverted;
    uint32_t hasReactive;
    uint32_t padding[2];
};

static_assert(sizeof(Sgsr2Constants) == 96);

inline constexpr const char* Sgsr2Common = R"(
cbuffer Params : register(b0)
{
    uint2  renderSize;
    uint2  displaySize;
    float2 renderSizeRcp;
    float2 displaySizeRcp;
    float2 jitterOffset;
    float2 mvScale;
    float2 mvSizeRcp;
    float2 mvTexScale;
    float  preExposure;
    float  cameraFovAngleHor;
    float  reactiveScale;
    uint   reset;
    uint   depthInverted;
    uint   hasReactive;
    uint2  padding;
};

SamplerState PointClamp : register(s0);
SamplerState LinearClamp : register(s1);
)";

inline constexpr const char* Sgsr2Convert = R"(
Texture2D<float4> InputColor : register(t0);
Texture2D<float> InputDepth : register(t1);
Texture2D<float4> InputVelocity : register(t2);
Texture2D<float4> InputReactive : register(t3);
RWTexture2D<uint> YCoCgColor : register(u0);
RWTexture2D<float4> MotionDepthAlphaBuffer : register(u1);

float LoadDepth(int2 p)
{
    p = clamp(p, int2(0, 0), int2(renderSize) - 1);
    float d = InputDepth.Load(int3(p, 0));
    return depthInverted != 0 ? 1.0 - d : d;
}

[numthreads(8, 8, 1)]
void CSMain(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= renderSize.x || id.y >= renderSize.y)
        return;

    int2 pos = int2(id.xy);
    float h0 = preExposure;

    // Nearest depth of the 3x3 block, like FindNearestDepth of FSR 2
    float NearestZ = LoadDepth(pos);

    [unroll]
    for (int y = -1; y <= 1; ++y)
    {
        [unroll]
        for (int x = -1; x <= 1; ++x)
            NearestZ = min(NearestZ, LoadDepth(pos + int2(x, y)));
    }

    // Game motion vectors point to the previous position, SGSR uses PrevUV = UV - 0.5 * motion
    int2 mvPos = int2((float2(pos) + 0.5) * mvTexScale);
    float2 mv = InputVelocity.Load(int3(mvPos, 0)).xy * mvScale;
    float2 motion = -2.0 * mv * mvSizeRcp;

    // Luma
    float3 Colorrgb = max(InputColor.Load(int3(pos, 0)).xyz, 0.0);

    // Simple tonemap
    Colorrgb /= max(max(Colorrgb.x, Colorrgb.y), Colorrgb.z) + h0;

    float3 Colorycocg;
    Colorycocg.x = 0.25 * (Colorrgb.x + 2.0 * Colorrgb.y + Colorrgb.z);
    Colorycocg.y = clamp(0.5 * Colorrgb.x + 0.5 - 0.5 * Colorrgb.z, 0.0, 1.0);
    Colorycocg.z = clamp(Colorycocg.x + Colorycocg.y - Colorrgb.x, 0.0, 1.0);

    // YCoCg is in the range of [0,1]
    uint x11 = uint(Colorycocg.x * 2047.5);
    uint y11 = uint(Colorycocg.y * 2047.5);
    uint z10 = uint(Colorycocg.z * 1023.5);

    // The reactive mask stands in for the opaque only color difference
    float alpha_mask = 0.0;
    if (hasReactive != 0)
        alpha_mask = saturate(InputReactive.Load(int3(pos, 0)).x * reactiveScale) * (0.35 * 1000.0);

    YCoCgColor[pos] = ((x11 << 21u) | (y11 << 10u)) | z10;
    MotionDepthAlphaBuffer[pos] = float4(motion, NearestZ, alpha_mask);
}
)";

inline constexpr const char* Sgsr2Activate = R"(
Texture2D<uint> PrevLumaHistory : register(t0);
Texture2D<float4> MotionDepthAlphaBuffer : register(t1);
Texture2D<uint> YCoCgColor : register(t2);
RWTexture2D<float4> MotionDepthClipAlphaBuffer : register(u0);
RWTexture2D<uint> LumaHistory : register(u1);

#define EPSILON 1.19e-07f

float DecodeColorY(uint sample32)
{
    uint x11 = sample32 >> 21u;
    return float(x11) * (1.0 / 2047.5);
}

float DepthWeight(float fPrevdepth, float depth, float Ksep_Kfov_diagonal, float weight)
{
    float Depthsep = Ksep_Kfov_diagonal * (1.0 - min(fPrevdepth, depth));
    return saturate(Depthsep / (abs(fPrevdepth - depth) + EPSILON)) * weight;
}

[numthreads(8, 8, 1)]
void CSMain(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= renderSize.x || id.y >= renderSize.y)
        return;

    int2 pos = int2(id.xy);

    float2 ViewportUV = (float2(pos) + 0.5) * renderSizeRcp;
    float luma_reference = DecodeColorY(YCoCgColor.Load(int3(pos, 0)));

    float4 mda = MotionDepthAlphaBuffer.Load(int3(pos, 0)); // motion depth alpha
    float depth = mda.z;
    float alphamask = mda.w;
    float2 motion = mda.xy;

    float2 PrevUV = float2(-0.5 * motion.x + ViewportUV.x, -0.5 * motion.y + ViewportUV.y);
    float depthclip = 0.0;

    [branch]
    if (depth < 1.0 - 1.0e-05)
    {
        float2 Prevf_sample = PrevUV * float2(renderSize) - 0.5;
        float2 Prevfrac = Prevf_sample - floor(Prevf_sample);
        float OneMinusPrevfacx = 1.0 - Prevfrac.x;

        float w0 = OneMinusPrevfacx - OneMinusPrevfacx * Prevfrac.y;
        float w1 = Prevfrac.x - Prevfrac.x * Prevfrac.y;
        float w2 = OneMinusPrevfacx * Prevfrac.y;
        float w3 = Prevfrac.x * Prevfrac.y;

        float diagonal_length = length(float2(renderSize));
        float Ksep = 1.37e-05;
        float Kfov = cameraFovAngleHor;
        float Ksep_Kfov_diagonal = Ksep * Kfov * diagonal_length;

        float Wdepth = 0.0;

        float4 g0 = MotionDepthAlphaBuffer.GatherBlue(PointClamp, PrevUV, int2(-1, -1));
        float2 g1 = MotionDepthAlphaBuffer.GatherBlue(PointClamp, PrevUV, int2(-1, 0)).zw;
        float4 g2 = MotionDepthAlphaBuffer.GatherBlue(PointClamp, PrevUV, int2(0, -1));
        float2 g3 = MotionDepthAlphaBuffer.GatherBlue(PointClamp, PrevUV, int2(0, 0)).zw;

        float tdepth1 = min(g0.x, g0.y);
        float tdepth2 = min(g0.z, g0.w);
        Wdepth += DepthWeight(min(tdepth1, tdepth2), depth, Ksep_Kfov_diagonal, w0);
        Wdepth += DepthWeight(min(min(g1.x, g1.y), tdepth2), depth, Ksep_Kfov_diagonal, w1);

        tdepth1 = min(g2.x, g2.y);
        tdepth2 = min(g2.z, g2.w);
        Wdepth += DepthWeight(min(tdepth1, tdepth2), depth, Ksep_Kfov_diagonal, w2);
        Wdepth += DepthWeight(min(min(g3.x, g3.y), tdepth2), depth, Ksep_Kfov_diagonal, w3);

        depthclip = saturate(1.0 - Wdepth);
    }

    float2 current_luma_diff;
    uint prev_luma_diff_pack = PrevLumaHistory.GatherRed(PointClamp, PrevUV).w;
    float2 prev_luma_diff;
    prev_luma_diff.x = f16tof32(prev_luma_diff_pack >> 16u);
    prev_luma_diff.y = f16tof32(prev_luma_diff_pack & 0xFFFFu);

    bool enable = false;
    if (depthclip + float(reset) < 0.1)
        enable = all(PrevUV >= 0.0) && all(PrevUV <= 1.0);

    float luma_diff = luma_reference - prev_luma_diff.x;

    if (!enable)
    {
        current_luma_diff = float2(0.0, 0.0);
    }
    else
    {
        current_luma_diff.x = luma_reference;
        current_luma_diff.y =
            (prev_luma_diff.y != 0.0)
                ? ((sign(luma_diff) == sign(prev_luma_diff.y)) ? (sign(luma_diff) * min(abs(prev_luma_diff.y), abs(luma_diff)))
                                                               : prev_luma_diff.y)
                : luma_diff;
    }

    alphamask = floor(alphamask) + 0.5 * float((current_luma_diff.x != 0.0) && (abs(current_luma_diff.y) != abs(luma_diff)));
    uint pack = (f32tof16(current_luma_diff.x) << 16u) | f32tof16(current_luma_diff.y);

    LumaHistory[pos] = pack;
    MotionDepthClipAlphaBuffer[pos] = float4(motion, depthclip, alphamask);
}
)";

inline constexpr const char* Sgsr2Upscale = R"(
Texture2D<float4> PrevHistoryOutput : register(t0);
Texture2D<float4> MotionDepthClipAlphaBuffer : register(t1);
Texture2D<uint> YCoCgColor : register(t2);
RWTexture2D<float4> HistoryOutput : register(u0);
RWTexture2D<float4> SceneColorOutput : register(u1);

float FastLanczos(float base)
{
    float y = base - 1.0;
    float y2 = y * y;
    float y_temp = 0.75 * y + y2;
    return y_temp * y2;
}

float3 DecodeColor(uint sample32)
{
    uint x11 = sample32 >> 21u;
    uint y11 = sample32 & (2047u << 10u);
    uint z10 = sample32 & 1023u;
    float3 samplecolor;
    samplecolor.x = (float(x11) * (1.0 / 2047.5));
    samplecolor.y = (float(y11) * (4.76953602e-7)) - 0.5;
    samplecolor.z = (float(z10) * (1.0 / 1023.5)) - 0.5;
    return samplecolor;
}

struct Box
{
    float4 upsampled;
    float3 rmin;
    float3 rmax;
    float3 center;
    float3 var;
    float weight;
};

void AddSample(inout Box box, float3 samplecolor, float2 baseoffset, float kernelbias2, float curvebias)
{
    float baseoffset_dot = dot(baseoffset, baseoffset);
    float base = clamp(baseoffset_dot * kernelbias2, 0.0, 1.0);
    float weight = FastLanczos(base);
    box.upsampled += float4(samplecolor * weight, weight);
    float boxweight = exp(baseoffset_dot * curvebias);
    box.rmin = min(box.rmin, samplecolor);
    box.rmax = max(box.rmax, samplecolor);
    float3 wsample = samplecolor * boxweight;
    box.center += wsample;
    box.var += samplecolor * wsample;
    box.weight += boxweight;
}

[numthreads(8, 8, 1)]
void CSMain(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= displaySize.x || id.y >= displaySize.y)
        return;

    float Biasmax_viewportXScale = min(float(displaySize.x) / float(renderSize.x), 1.99);
    float scalefactor = min(20.0, pow((float(displaySize.x) / float(renderSize.x)) * (float(displaySize.y) / float(renderSize.y)), 3.0));
    float2 HistoryInfoViewportSizeInverse = displaySizeRcp;
    float2 HistoryInfoViewportSize = float2(displaySize);
    float2 InputJitter = jitterOffset;
    float2 InputInfoViewportSize = float2(renderSize);
    float2 Hruv = (float2(id.xy) + 0.5) * HistoryInfoViewportSizeInverse;

    float2 Jitteruv;
    Jitteruv.x = clamp(Hruv.x + (InputJitter.x * renderSizeRcp.x), 0.0, 1.0);
    Jitteruv.y = clamp(Hruv.y + (InputJitter.y * renderSizeRcp.y), 0.0, 1.0);

    int2 maxPos = int2(renderSize) - 1;
    int2 InputPos = min(int2(Jitteruv * InputInfoViewportSize), maxPos);

    float alphab = MotionDepthClipAlphaBuffer.Load(int3(InputPos, 0)).w;
    float3 mda = MotionDepthClipAlphaBuffer.SampleLevel(LinearClamp, Jitteruv, 0).xyz;
    float2 Motion = mda.xy;

    float2 PrevUV;
    PrevUV.x = clamp(-0.5 * Motion.x + Hruv.x, 0.0, 1.0);
    PrevUV.y = clamp(-0.5 * Motion.y + Hruv.y, 0.0, 1.0);

    float depthfactor = mda.z;
    float history_value = frac(alphab);
    float alphamask = (alphab - history_value) * 0.001;
    history_value *= 2.0;

    float4 History = PrevHistoryOutput.SampleLevel(LinearClamp, PrevUV, 0);
    float3 HistoryColor = History.xyz;
    float Historyw = History.w;
    float Wfactor = max(saturate(abs(Historyw)), alphamask);

    // Upsample and compute box
    float kernelfactor = saturate(Wfactor + float(reset));
    float biasmax = Biasmax_viewportXScale - Biasmax_viewportXScale * kernelfactor;
    float biasmin = max(1.0, 0.3 + 0.3 * biasmax);
    float biasfactor = max(0.25 * depthfactor, kernelfactor);
    float kernelbias = lerp(biasmax, biasmin, biasfactor);
    float motion_viewport_len = length(Motion * HistoryInfoViewportSize);
    float curvebias = lerp(-2.0, -3.0, saturate(motion_viewport_len * 0.02));

    float2 srcpos = float2(InputPos) + 0.5 - InputJitter;
    float2 srcOutputPos = Hruv * InputInfoViewportSize;

    kernelbias *= 0.5;
    float kernelbias2 = kernelbias * kernelbias;
    float2 d = srcpos - srcOutputPos;

    uint btmRight = YCoCgColor.Load(int3(min(InputPos + 1, maxPos), 0));
    float2 gatherCoord = float2(InputPos) * renderSizeRcp;
    uint4 topleft = YCoCgColor.GatherRed(PointClamp, gatherCoord);
    uint2 topRight = YCoCgColor.GatherRed(PointClamp, gatherCoord + float2(renderSizeRcp.x, 0.0)).yz;
    uint2 bottomLeft = YCoCgColor.GatherRed(PointClamp, gatherCoord + float2(0.0, renderSizeRcp.y)).xy;

    Box box;
    box.upsampled = float4(0.0, 0.0, 0.0, 0.0);
    box.rmin = float3(1.0e30, 1.0e30, 1.0e30);
    box.rmax = float3(-1.0e30, -1.0e30, -1.0e30);
    box.center = float3(0.0, 0.0, 0.0);
    box.var = float3(0.0, 0.0, 0.0);
    box.weight = 0.0;

    AddSample(box, DecodeColor(btmRight), d + float2(1.0, 1.0), kernelbias2, curvebias);
    AddSample(box, DecodeColor(bottomLeft.x), d + float2(-1.0, 1.0), kernelbias2, curvebias);
    AddSample(box, DecodeColor(bottomLeft.y), d + float2(0.0, 1.0), kernelbias2, curvebias);
    AddSample(box, DecodeColor(topRight.x), d + float2(1.0, 0.0), kernelbias2, curvebias);
    AddSample(box, DecodeColor(topRight.y), d + float2(1.0, -1.0), kernelbias2, curvebias);
    AddSample(box, DecodeColor(topleft.x), d + float2(-1.0, 0.0), kernelbias2, curvebias);
    AddSample(box, DecodeColor(topleft.y), d, kernelbias2, curvebias);
    AddSample(box, DecodeColor(topleft.z), d + float2(0.0, -1.0), kernelbias2, curvebias);
    AddSample(box, DecodeColor(topleft.w), d + float2(-1.0, -1.0), kernelbias2, curvebias);

    float4 Upsampledcw = box.upsampled;
    float3 rectboxmin = box.rmin;
    float3 rectboxmax = box.rmax;

    float rectboxweight = 1.0 / box.weight;
    float3 rectboxcenter = box.center * rectboxweight;
    float3 rectboxvar = box.var * rectboxweight;
    rectboxvar = sqrt(abs(rectboxvar - rectboxcenter * rectboxcenter));

    Upsampledcw.xyz = clamp(Upsampledcw.xyz / Upsampledcw.w, rectboxmin - 0.05, rectboxmax + 0.05);
    Upsampledcw.w = Upsampledcw.w * (1.0 / 3.0);

    float tcontribute = history_value * saturate(rectboxvar.x * 10.0);
    float OneMinusWfactor = 1.0 - Wfactor;
    tcontribute = tcontribute * OneMinusWfactor;

    float baseupdate = OneMinusWfactor - OneMinusWfactor * depthfactor;
    baseupdate = min(baseupdate, lerp(baseupdate, Upsampledcw.w * 10.0, saturate(10.0 * motion_viewport_len)));
    baseupdate = min(baseupdate, lerp(baseupdate, Upsampledcw.w, saturate(motion_viewport_len * 0.05)));
    float basealpha = baseupdate;

    const float EPSILON = 1.192e-07;
    float boxscale = max(depthfactor, saturate(motion_viewport_len * 0.05));
    float boxsize = lerp(scalefactor, 1.0, boxscale);
    float3 sboxvar = rectboxvar * boxsize;
    float3 boxmin = rectboxcenter - sboxvar;
    float3 boxmax = rectboxcenter + sboxvar;
    rectboxmax = min(rectboxmax, boxmax);
    rectboxmin = max(rectboxmin, boxmin);

    float3 clampedcolor = clamp(HistoryColor, rectboxmin, rectboxmax);
    float lerpcontribution = (any(rectboxmin > HistoryColor) || any(HistoryColor > rectboxmax)) ? tcontribute : 1.0;
    lerpcontribution = lerpcontribution - lerpcontribution * sqrt(alphamask);
    HistoryColor = lerp(clampedcolor, HistoryColor, saturate(lerpcontribution));
    float basemin = min(basealpha, 0.1);
    basealpha = lerp(basemin, basealpha, saturate(lerpcontribution));

    // Blend color
    float alphasum = max(EPSILON, basealpha + Upsampledcw.w);
    float alpha = saturate(Upsampledcw.w / alphasum + float(reset));
    Upsampledcw.xyz = lerp(HistoryColor, Upsampledcw.xyz, alpha);

    HistoryOutput[id.xy] = float4(Upsampledcw.xyz, Wfactor);

    // YCoCg to RGB
    float x_z = Upsampledcw.x - Upsampledcw.z;
    float3 rgb = float3(x_z + Upsampledcw.y, Upsampledcw.x + Upsampledcw.z, x_z - Upsampledcw.y);

    // Inverse of the convert pass tonemap
    float compMax = max(max(rgb.x, rgb.y), rgb.z);
    float scale = preExposure / ((1.0 + 1.0 / 65504.0) - compMax);

    SceneColorOutput[id.xy] = float4(max(rgb * scale, 0.0), 1.0);
}
)";

} // namespace SGSRShaders
