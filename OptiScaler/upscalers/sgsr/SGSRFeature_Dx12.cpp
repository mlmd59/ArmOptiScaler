#include <pch.h>
#include <Config.h>
#include "SGSRFeature_Dx12.h"
#include "SGSR_Shaders.h"
#include "MathUtils.h"

#include <misc/DeferredRelease.h>

using namespace OptiMath;

// Base ------------------------------------------------------------------------------------------------------------

SGSRFeatureBase_Dx12::SGSRFeatureBase_Dx12(unsigned int InHandleId, NVSDK_NGX_Parameter* InParameters)
    : IFeature_Dx12(InHandleId, InParameters), IFeature(InHandleId, InParameters)
{
    _initParameters = SetInitParameters(InParameters);
    _moduleLoaded = true;
}

void SGSRFeatureBase_Dx12::SetupTargetSize()
{
    auto& cfg = *Config::Instance();

    if (cfg.OutputScalingEnabled.value_or_default() && (LowResMV() || RenderWidth() == DisplayWidth()))
    {
        float ssMulti = cfg.OutputScalingMultiplier.value_or_default();

        if (ssMulti < 0.5f)
        {
            ssMulti = 0.5f;
            cfg.OutputScalingMultiplier.set_volatile_value(ssMulti);
        }
        else if (ssMulti > 3.0f)
        {
            ssMulti = 3.0f;
            cfg.OutputScalingMultiplier.set_volatile_value(ssMulti);
        }

        _targetWidth = static_cast<unsigned int>(DisplayWidth() * ssMulti);
        _targetHeight = static_cast<unsigned int>(DisplayHeight() * ssMulti);
    }
    else
    {
        _targetWidth = DisplayWidth();
        _targetHeight = DisplayHeight();
    }
}

ID3D12Resource* SGSRFeatureBase_Dx12::GetColor(ID3D12GraphicsCommandList* InCommandList,
                                               NVSDK_NGX_Parameter* InParameters)
{
    auto& cfg = *Config::Instance();

    ID3D12Resource* paramColor = nullptr;
    if (InParameters->Get(NVSDK_NGX_Parameter_Color, &paramColor) != NVSDK_NGX_Result_Success)
        InParameters->Get(NVSDK_NGX_Parameter_Color, (void**) &paramColor);

    if (paramColor == nullptr)
    {
        LOG_ERROR("Color not exist!!");
        return nullptr;
    }

    if (std::optional<int32_t> barrier = cfg.ColorResourceBarrier; barrier.has_value())
    {
        ForwardBarrier(InCommandList, paramColor, (D3D12_RESOURCE_STATES) barrier.value(),
                       D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    }
    else if (State::Instance().NVNGX_Engine == NVSDK_NGX_ENGINE_TYPE_UNREAL ||
             State::Instance().gameQuirks & GameQuirk::ForceUnrealEngine)
    {
        cfg.ColorResourceBarrier.set_volatile_value(D3D12_RESOURCE_STATE_RENDER_TARGET);
        ForwardBarrier(InCommandList, paramColor, D3D12_RESOURCE_STATE_RENDER_TARGET,
                       D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    }

    paramColor = SubrectInput(InCommandList, paramColor, SubrectSlot::Color);
    _hasColor = paramColor != nullptr;

    return paramColor;
}

ID3D12Resource* SGSRFeatureBase_Dx12::GetMotionVectors(ID3D12GraphicsCommandList* InCommandList,
                                                       NVSDK_NGX_Parameter* InParameters)
{
    auto& cfg = *Config::Instance();

    ID3D12Resource* paramVelocity = nullptr;
    if (InParameters->Get(NVSDK_NGX_Parameter_MotionVectors, &paramVelocity) != NVSDK_NGX_Result_Success)
        InParameters->Get(NVSDK_NGX_Parameter_MotionVectors, (void**) &paramVelocity);

    if (paramVelocity == nullptr)
    {
        LOG_ERROR("MotionVectors not exist!!");
        return nullptr;
    }

    if (std::optional<int32_t> barrier = cfg.MVResourceBarrier; barrier.has_value())
    {
        ForwardBarrier(InCommandList, paramVelocity, (D3D12_RESOURCE_STATES) barrier.value(),
                       D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    }
    else if (State::Instance().NVNGX_Engine == NVSDK_NGX_ENGINE_TYPE_UNREAL ||
             State::Instance().gameQuirks & GameQuirk::ForceUnrealEngine)
    {
        cfg.MVResourceBarrier.set_volatile_value(D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        ForwardBarrier(InCommandList, paramVelocity, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                       D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    }

    paramVelocity = SubrectInput(InCommandList, paramVelocity, SubrectSlot::MV);
    _hasMV = paramVelocity != nullptr;

    return paramVelocity;
}

ID3D12Resource* SGSRFeatureBase_Dx12::GetDepth(ID3D12GraphicsCommandList* InCommandList,
                                               NVSDK_NGX_Parameter* InParameters)
{
    auto& cfg = *Config::Instance();

    ID3D12Resource* paramDepth = nullptr;
    if (InParameters->Get(NVSDK_NGX_Parameter_Depth, &paramDepth) != NVSDK_NGX_Result_Success)
        InParameters->Get(NVSDK_NGX_Parameter_Depth, (void**) &paramDepth);

    if (paramDepth == nullptr)
    {
        LOG_ERROR("Depth not exist!!");
        return nullptr;
    }

    if (std::optional<int32_t> barrier = cfg.DepthResourceBarrier; barrier.has_value())
        ForwardBarrier(InCommandList, paramDepth, (D3D12_RESOURCE_STATES) barrier.value(),
                       D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

    paramDepth = SubrectInput(InCommandList, paramDepth, SubrectSlot::Depth);
    _hasDepth = paramDepth != nullptr;

    return paramDepth;
}

ID3D12Resource* SGSRFeatureBase_Dx12::GetReactive(ID3D12GraphicsCommandList* InCommandList,
                                                  NVSDK_NGX_Parameter* InParameters)
{
    auto& cfg = *Config::Instance();

    ID3D12Resource* paramReactiveMask = nullptr;
    InParameters->Get("FSR.reactive", (void**) &paramReactiveMask);

    ID3D12Resource* paramBiasMask = nullptr;
    InParameters->Get(NVSDK_NGX_Parameter_DLSS_Input_Bias_Current_Color_Mask, (void**) &paramBiasMask);

    // Integer masks can't be read as float, like the game didn't pass them
    paramReactiveMask = MaskInput(paramReactiveMask);
    paramBiasMask = MaskInput(paramBiasMask);

    if (cfg.DisableReactiveMask.value_or(paramReactiveMask == nullptr && paramBiasMask == nullptr))
        return nullptr;

    ID3D12Resource* mask = paramReactiveMask != nullptr ? paramReactiveMask : paramBiasMask;

    if (mask == nullptr)
        return nullptr;

    if (std::optional<int32_t> barrier = cfg.MaskResourceBarrier; barrier.has_value())
        ForwardBarrier(InCommandList, mask, (D3D12_RESOURCE_STATES) barrier.value(),
                       D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

    if (mask == paramBiasMask)
        mask = SubrectInput(InCommandList, mask, SubrectSlot::Mask);

    _accessToReactiveMask = paramReactiveMask != nullptr;

    return mask;
}

ID3D12Resource* SGSRFeatureBase_Dx12::GetOutput(NVSDK_NGX_Parameter* InParameters)
{
    ID3D12Resource* paramOutput = nullptr;
    if (InParameters->Get(NVSDK_NGX_Parameter_Output, &paramOutput) != NVSDK_NGX_Result_Success)
        InParameters->Get(NVSDK_NGX_Parameter_Output, (void**) &paramOutput);

    if (paramOutput == nullptr)
        LOG_ERROR("Output not exist!!");

    _hasOutput = paramOutput != nullptr;

    return paramOutput;
}

// SGSR 1 ----------------------------------------------------------------------------------------------------------

bool SGSR1FeatureDx12::InitInternal(ID3D12GraphicsCommandList* InCommandList, NVSDK_NGX_Parameter* InParameters)
{
    LOG_FUNC();

    if (IsInited())
        return true;

    if (Device == nullptr)
    {
        LOG_ERROR("D3D12Device is null!");
        return false;
    }

    SetupTargetSize();

    _compute = std::make_unique<SGSRCompute_Dx12>("SGSR1", Device);

    if (!_compute->IsInit())
        return false;

    _pipeline = _compute->CreatePipeline(SGSRShaders::Sgsr1, "SGSR1");

    const std::string edgeSource = std::string("#define SGSR_EDGE_DIRECTION 1\n") + SGSRShaders::Sgsr1;
    _pipelineEdgeDirection = _compute->CreatePipeline(edgeSource.c_str(), "SGSR1 edge direction");

    if (_pipeline == nullptr || _pipelineEdgeDirection == nullptr)
        return false;

    SetInit(true);
    return true;
}

bool SGSR1FeatureDx12::EvaluateInternal(ID3D12GraphicsCommandList* InCommandList, NVSDK_NGX_Parameter* InParameters)
{
    LOG_FUNC();

    auto color = GetColor(InCommandList, InParameters);
    auto output = GetOutput(InParameters);

    if (color == nullptr || output == nullptr)
        return false;

    unsigned int renderWidth = 0;
    unsigned int renderHeight = 0;
    GetRenderResolution(InParameters, &renderWidth, &renderHeight);

    float jitterX = 0.0f;
    float jitterY = 0.0f;
    InParameters->Get(NVSDK_NGX_Parameter_Jitter_Offset_X, &jitterX);
    InParameters->Get(NVSDK_NGX_Parameter_Jitter_Offset_Y, &jitterY);

    const auto colorDesc = color->GetDesc();
    const auto outputDesc = output->GetDesc();

    const float texWidth = (float) colorDesc.Width;
    const float texHeight = (float) colorDesc.Height;

    const uint32_t outWidth = (uint32_t) std::min<UINT64>(TargetWidth(), outputDesc.Width);
    const uint32_t outHeight = std::min<UINT>(TargetHeight(), outputDesc.Height);

    if (renderWidth == 0 || renderHeight == 0)
    {
        renderWidth = (unsigned int) colorDesc.Width;
        renderHeight = colorDesc.Height;
    }

    SGSRShaders::Sgsr1Constants constants {};
    constants.ViewportInfo[0] = 1.0f / texWidth;
    constants.ViewportInfo[1] = 1.0f / texHeight;
    constants.ViewportInfo[2] = texWidth;
    constants.ViewportInfo[3] = texHeight;
    constants.UvScale[0] = renderWidth / texWidth;
    constants.UvScale[1] = renderHeight / texHeight;
    constants.JitterUv[0] = jitterX / texWidth;
    constants.JitterUv[1] = jitterY / texHeight;
    constants.OutputSizeRcp[0] = 1.0f / outWidth;
    constants.OutputSizeRcp[1] = 1.0f / outHeight;
    constants.OutputSize[0] = outWidth;
    constants.OutputSize[1] = outHeight;
    constants.Hdr = IsHdr() ? 1 : 0;
    constants.EdgeSharpness = 2.0f;

    SGSRCompute_Dx12::Bindings bindings {};
    bindings.srvs[0] = color;
    bindings.uavs[0] = output;

    auto pipeline =
        Config::Instance()->Sgsr1EdgeDirection.value_or_default() ? _pipelineEdgeDirection : _pipeline;

    if (!_compute->Dispatch(InCommandList, pipeline, &constants, sizeof(constants), bindings, (outWidth + 7) / 8,
                            (outHeight + 7) / 8))
    {
        return false;
    }

    _frameCount++;
    return true;
}

SGSR1FeatureDx12::~SGSR1FeatureDx12()
{
    if (!State::Instance().isShuttingDown)
    {
        DeferredRelease::Release(_pipeline);
        DeferredRelease::Release(_pipelineEdgeDirection);
    }

    SetInit(false);
}

// SGSR 2 ----------------------------------------------------------------------------------------------------------

bool SGSR2FeatureDx12::InitInternal(ID3D12GraphicsCommandList* InCommandList, NVSDK_NGX_Parameter* InParameters)
{
    LOG_FUNC();

    if (IsInited())
        return true;

    if (Device == nullptr)
    {
        LOG_ERROR("D3D12Device is null!");
        return false;
    }

    SetupTargetSize();

    _compute = std::make_unique<SGSRCompute_Dx12>("SGSR2", Device);

    if (!_compute->IsInit())
        return false;

    const std::string convert = std::string(SGSRShaders::Sgsr2Common) + SGSRShaders::Sgsr2Convert;
    const std::string activate = std::string(SGSRShaders::Sgsr2Common) + SGSRShaders::Sgsr2Activate;
    const std::string upscale = std::string(SGSRShaders::Sgsr2Common) + SGSRShaders::Sgsr2Upscale;

    _convert = _compute->CreatePipeline(convert.c_str(), "SGSR2 convert");
    _activate = _compute->CreatePipeline(activate.c_str(), "SGSR2 activate");
    _upscale = _compute->CreatePipeline(upscale.c_str(), "SGSR2 upscale");

    if (_convert == nullptr || _activate == nullptr || _upscale == nullptr)
        return false;

    _barriers.reserve(8);
    SetInit(true);
    return true;
}

bool SGSR2FeatureDx12::CreateTexture(Texture& texture, uint32_t width, uint32_t height, DXGI_FORMAT format,
                                     const wchar_t* name)
{
    D3D12_HEAP_PROPERTIES heapProps = {};
    heapProps.Type = D3D12_HEAP_TYPE_DEFAULT;

    D3D12_RESOURCE_DESC desc = {};
    desc.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    desc.Width = width;
    desc.Height = height;
    desc.DepthOrArraySize = 1;
    desc.MipLevels = 1;
    desc.Format = format;
    desc.SampleDesc.Count = 1;
    desc.Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN;
    desc.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;

    ScopedSkipHeapCapture skipHeapCapture {};

    // Committed resources start zeroed, the first frame resets anyway
    auto hr = Device->CreateCommittedResource(&heapProps, D3D12_HEAP_FLAG_NONE, &desc,
                                              D3D12_RESOURCE_STATE_UNORDERED_ACCESS, nullptr,
                                              IID_PPV_ARGS(&texture.resource));

    if (FAILED(hr))
    {
        LOG_ERROR("Can't create {}: {:X}", wstring_to_string(name), (unsigned int) hr);
        texture.resource = nullptr;
        return false;
    }

    texture.resource->SetName(name);
    texture.state = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    return true;
}

void SGSR2FeatureDx12::ReleaseTextures()
{
    for (Texture* texture : { &_ycocg, &_motionDepthAlpha, &_motionDepthClipAlpha, &_lumaHistory[0], &_lumaHistory[1],
                              &_history[0], &_history[1] })
    {
        DeferredRelease::Release(texture->resource);
    }

    _texRenderWidth = _texRenderHeight = _texDisplayWidth = _texDisplayHeight = 0;
}

bool SGSR2FeatureDx12::EnsureTextures(uint32_t renderWidth, uint32_t renderHeight, uint32_t displayWidth,
                                      uint32_t displayHeight)
{
    if (renderWidth != _texRenderWidth || renderHeight != _texRenderHeight)
    {
        for (Texture* texture : { &_ycocg, &_motionDepthAlpha, &_motionDepthClipAlpha, &_lumaHistory[0],
                                  &_lumaHistory[1] })
        {
            DeferredRelease::Release(texture->resource);
        }

        bool ok = CreateTexture(_ycocg, renderWidth, renderHeight, DXGI_FORMAT_R32_UINT, L"SGSR2_YCoCgColor");
        ok &= CreateTexture(_motionDepthAlpha, renderWidth, renderHeight, DXGI_FORMAT_R16G16B16A16_FLOAT,
                            L"SGSR2_MotionDepthAlpha");
        ok &= CreateTexture(_motionDepthClipAlpha, renderWidth, renderHeight, DXGI_FORMAT_R16G16B16A16_FLOAT,
                            L"SGSR2_MotionDepthClipAlpha");
        ok &= CreateTexture(_lumaHistory[0], renderWidth, renderHeight, DXGI_FORMAT_R32_UINT, L"SGSR2_LumaHistory0");
        ok &= CreateTexture(_lumaHistory[1], renderWidth, renderHeight, DXGI_FORMAT_R32_UINT, L"SGSR2_LumaHistory1");

        if (!ok)
        {
            ReleaseTextures();
            return false;
        }

        _texRenderWidth = renderWidth;
        _texRenderHeight = renderHeight;
        _resetHistory = true;
    }

    if (displayWidth != _texDisplayWidth || displayHeight != _texDisplayHeight)
    {
        DeferredRelease::Release(_history[0].resource);
        DeferredRelease::Release(_history[1].resource);

        bool ok = CreateTexture(_history[0], displayWidth, displayHeight, DXGI_FORMAT_R16G16B16A16_FLOAT,
                                L"SGSR2_History0");
        ok &= CreateTexture(_history[1], displayWidth, displayHeight, DXGI_FORMAT_R16G16B16A16_FLOAT,
                            L"SGSR2_History1");

        if (!ok)
        {
            ReleaseTextures();
            return false;
        }

        _texDisplayWidth = displayWidth;
        _texDisplayHeight = displayHeight;
        _resetHistory = true;
    }

    return true;
}

void SGSR2FeatureDx12::Transition(Texture& texture, D3D12_RESOURCE_STATES state)
{
    if (texture.resource == nullptr || texture.state == state)
        return;

    D3D12_RESOURCE_BARRIER barrier = {};
    barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    barrier.Transition.pResource = texture.resource;
    barrier.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    barrier.Transition.StateBefore = texture.state;
    barrier.Transition.StateAfter = state;
    _barriers.push_back(barrier);

    texture.state = state;
}

void SGSR2FeatureDx12::FlushBarriers(ID3D12GraphicsCommandList* InCommandList)
{
    if (_barriers.empty())
        return;

    InCommandList->ResourceBarrier((UINT) _barriers.size(), _barriers.data());
    _barriers.clear();
}

bool SGSR2FeatureDx12::EvaluateInternal(ID3D12GraphicsCommandList* InCommandList, NVSDK_NGX_Parameter* InParameters)
{
    LOG_FUNC();

    auto& cfg = *Config::Instance();

    auto color = GetColor(InCommandList, InParameters);
    auto motionVectors = GetMotionVectors(InCommandList, InParameters);
    auto depth = GetDepth(InCommandList, InParameters);
    auto output = GetOutput(InParameters);

    if (color == nullptr || motionVectors == nullptr || depth == nullptr || output == nullptr)
        return false;

    auto reactive = GetReactive(InCommandList, InParameters);

    unsigned int renderWidth = 0;
    unsigned int renderHeight = 0;
    GetRenderResolution(InParameters, &renderWidth, &renderHeight);

    const auto colorDesc = color->GetDesc();
    if (renderWidth == 0 || renderHeight == 0)
    {
        renderWidth = (unsigned int) colorDesc.Width;
        renderHeight = colorDesc.Height;
    }

    const auto outputDesc = output->GetDesc();
    const uint32_t outWidth = (uint32_t) std::min<UINT64>(TargetWidth(), outputDesc.Width);
    const uint32_t outHeight = std::min<UINT>(TargetHeight(), outputDesc.Height);

    if (!EnsureTextures(renderWidth, renderHeight, outWidth, outHeight))
        return false;

    unsigned int reset = 0;
    InParameters->Get(NVSDK_NGX_Parameter_Reset, &reset);

    float jitterX = 0.0f;
    float jitterY = 0.0f;
    InParameters->Get(NVSDK_NGX_Parameter_Jitter_Offset_X, &jitterX);
    InParameters->Get(NVSDK_NGX_Parameter_Jitter_Offset_Y, &jitterY);

    float mvScaleX = 1.0f;
    float mvScaleY = 1.0f;

    if (InParameters->Get(NVSDK_NGX_Parameter_MV_Scale_X, &mvScaleX) != NVSDK_NGX_Result_Success ||
        InParameters->Get(NVSDK_NGX_Parameter_MV_Scale_Y, &mvScaleY) != NVSDK_NGX_Result_Success)
    {
        LOG_WARN("Can't get motion vector scales!");
    }

    // Same camera field of view sources as FSR
    float fovVertical = 0.0f;
    if (!cfg.FsrUseFsrInputValues.value_or_default() ||
        InParameters->Get(OptiKeys::FSR_CameraFovVertical, &fovVertical) != NVSDK_NGX_Result_Success)
    {
        if (cfg.FsrVerticalFov.has_value())
            fovVertical = GetRadiansFromDeg(cfg.FsrVerticalFov.value());
        else if (cfg.FsrHorizontalFov.value_or_default() > 0.0f)
            fovVertical = GetVerticalFovFromHorizontal(GetRadiansFromDeg(cfg.FsrHorizontalFov.value()),
                                                       (float) TargetWidth(), (float) TargetHeight());
        else
            fovVertical = GetRadiansFromDeg(60);
    }

    // Motion vectors are in render or display pixels
    const bool lowResMV = LowResMV();
    const float mvSpaceWidth = lowResMV ? (float) renderWidth : (float) DisplayWidth();
    const float mvSpaceHeight = lowResMV ? (float) renderHeight : (float) DisplayHeight();

    SGSRShaders::Sgsr2Constants constants {};
    constants.renderSize[0] = renderWidth;
    constants.renderSize[1] = renderHeight;
    constants.displaySize[0] = outWidth;
    constants.displaySize[1] = outHeight;
    constants.renderSizeRcp[0] = 1.0f / renderWidth;
    constants.renderSizeRcp[1] = 1.0f / renderHeight;
    constants.displaySizeRcp[0] = 1.0f / outWidth;
    constants.displaySizeRcp[1] = 1.0f / outHeight;
    constants.jitterOffset[0] = jitterX;
    constants.jitterOffset[1] = jitterY;
    constants.mvScale[0] = mvScaleX;
    constants.mvScale[1] = mvScaleY;
    constants.mvSizeRcp[0] = 1.0f / mvSpaceWidth;
    constants.mvSizeRcp[1] = 1.0f / mvSpaceHeight;
    constants.mvTexScale[0] = mvSpaceWidth / renderWidth;
    constants.mvTexScale[1] = mvSpaceHeight / renderHeight;
    constants.preExposure = 1.0f;
    constants.cameraFovAngleHor = std::tan(fovVertical * 0.5f) * (float) renderWidth / (float) renderHeight;
    constants.reactiveScale = 1.0f;
    constants.reset = (reset == 1 || _resetHistory) ? 1 : 0;
    constants.depthInverted = DepthInverted() ? 1 : 0;
    constants.hasReactive = reactive != nullptr ? 1 : 0;

    const uint32_t current = _frameIndex & 1;
    const uint32_t previous = current ^ 1;

    const uint32_t renderGroupsX = (renderWidth + 7) / 8;
    const uint32_t renderGroupsY = (renderHeight + 7) / 8;

    // Convert
    Transition(_ycocg, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    Transition(_motionDepthAlpha, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    FlushBarriers(InCommandList);

    SGSRCompute_Dx12::Bindings convertBindings {};
    convertBindings.srvs[0] = color;
    convertBindings.srvs[1] = depth;
    convertBindings.srvs[2] = motionVectors;
    convertBindings.srvs[3] = reactive;
    convertBindings.uavs[0] = _ycocg.resource;
    convertBindings.uavs[1] = _motionDepthAlpha.resource;

    if (!_compute->Dispatch(InCommandList, _convert, &constants, sizeof(constants), convertBindings, renderGroupsX,
                            renderGroupsY))
    {
        return false;
    }

    // Activate
    Transition(_ycocg, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    Transition(_motionDepthAlpha, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    Transition(_lumaHistory[previous], D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    Transition(_lumaHistory[current], D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    Transition(_motionDepthClipAlpha, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    FlushBarriers(InCommandList);

    SGSRCompute_Dx12::Bindings activateBindings {};
    activateBindings.srvs[0] = _lumaHistory[previous].resource;
    activateBindings.srvs[1] = _motionDepthAlpha.resource;
    activateBindings.srvs[2] = _ycocg.resource;
    activateBindings.uavs[0] = _motionDepthClipAlpha.resource;
    activateBindings.uavs[1] = _lumaHistory[current].resource;

    if (!_compute->Dispatch(InCommandList, _activate, &constants, sizeof(constants), activateBindings, renderGroupsX,
                            renderGroupsY))
    {
        return false;
    }

    // Upscale
    Transition(_motionDepthClipAlpha, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    Transition(_history[previous], D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    Transition(_history[current], D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    FlushBarriers(InCommandList);

    SGSRCompute_Dx12::Bindings upscaleBindings {};
    upscaleBindings.srvs[0] = _history[previous].resource;
    upscaleBindings.srvs[1] = _motionDepthClipAlpha.resource;
    upscaleBindings.srvs[2] = _ycocg.resource;
    upscaleBindings.uavs[0] = _history[current].resource;
    upscaleBindings.uavs[1] = output;

    if (!_compute->Dispatch(InCommandList, _upscale, &constants, sizeof(constants), upscaleBindings,
                            (outWidth + 7) / 8, (outHeight + 7) / 8))
    {
        return false;
    }

    _frameIndex++;
    _resetHistory = false;
    _frameCount++;

    return true;
}

SGSR2FeatureDx12::~SGSR2FeatureDx12()
{
    if (!State::Instance().isShuttingDown)
    {
        ReleaseTextures();
        DeferredRelease::Release(_convert);
        DeferredRelease::Release(_activate);
        DeferredRelease::Release(_upscale);
    }

    SetInit(false);
}
