#include <pch.h>
#include <Config.h>
#include "ASRFeature_Dx12.h"
#include "ffxm_dx12/ffxm_dx12.h"
#include "MathUtils.h"

#include <misc/DeferredRelease.h>

#include <algorithm>
#include <malloc.h>

using namespace OptiMath;

static std::string AsrResultToString(arm::FfxmErrorCode result)
{
    switch ((uint32_t) result)
    {
    case (uint32_t) arm::FFXM_OK:
        return "OK";
    case (uint32_t) arm::FFXM_ERROR_INVALID_POINTER:
        return "Invalid pointer";
    case (uint32_t) arm::FFXM_ERROR_INVALID_ALIGNMENT:
        return "Invalid alignment";
    case (uint32_t) arm::FFXM_ERROR_INVALID_SIZE:
        return "Invalid size";
    case (uint32_t) arm::FFXM_ERROR_OUT_OF_MEMORY:
        return "Out of memory";
    case (uint32_t) arm::FFXM_ERROR_INCOMPLETE_INTERFACE:
        return "Incomplete interface";
    case (uint32_t) arm::FFXM_ERROR_INVALID_ENUM:
        return "Invalid enum";
    case (uint32_t) arm::FFXM_ERROR_INVALID_ARGUMENT:
        return "Invalid argument";
    case (uint32_t) arm::FFXM_ERROR_OUT_OF_RANGE:
        return "Out of range";
    case (uint32_t) arm::FFXM_ERROR_NULL_DEVICE:
        return "Null device";
    case (uint32_t) arm::FFXM_ERROR_BACKEND_API_ERROR:
        return "Backend API error (no shader model 6.2 / 16-bit shader support, or a D3D12 call failed)";
    case (uint32_t) arm::FFXM_ERROR_INSUFFICIENT_MEMORY:
        return "Insufficient memory";
    default:
        return "Unknown";
    }
}

static void AsrLogCallback(arm::FfxmMsgType type, const wchar_t* message)
{
    std::wstring string(message);

    if (type == arm::FFXM_MESSAGE_TYPE_ERROR)
        LOG_ERROR("ASR Runtime: {0}", wstring_to_string(string));
    else
        LOG_DEBUG("ASR Runtime: {0}", wstring_to_string(string));
}

ASRFeatureDx12::ASRFeatureDx12(unsigned int InHandleId, NVSDK_NGX_Parameter* InParameters)
    : IFeature_Dx12(InHandleId, InParameters), IFeature(InHandleId, InParameters)
{
    _initParameters = SetInitParameters(InParameters);
    _moduleLoaded = true;
    _lastFrameTime = Util::MillisecondsNow();
}

double ASRFeatureDx12::GetDeltaTime()
{
    double currentTime = Util::MillisecondsNow();
    double deltaTime = (currentTime - _lastFrameTime);
    _lastFrameTime = currentTime;
    return deltaTime;
}

bool ASRFeatureDx12::InitInternal(ID3D12GraphicsCommandList* InCommandList, NVSDK_NGX_Parameter* InParameters)
{
    LOG_FUNC();

    if (IsInited())
        return true;

    return InitASR(InParameters);
}

bool ASRFeatureDx12::InitASR(const NVSDK_NGX_Parameter* InParameters)
{
    LOG_FUNC();

    if (IsInited())
        return true;

    if (Device == nullptr)
    {
        LOG_ERROR("D3D12Device is null!");
        return false;
    }

    ScopedSkipSpoofingGlobal skipSpoofingGlobal {};

    const size_t scratchBufferSize = arm::ffxmGetScratchMemorySizeDX12();
    _scratchBuffer = _aligned_malloc(scratchBufferSize, 64);

    if (_scratchBuffer == nullptr)
    {
        LOG_ERROR("Can't allocate the ASR scratch buffer");
        return false;
    }

    memset(_scratchBuffer, 0, scratchBufferSize);

    auto errorCode =
        arm::ffxmGetInterfaceDX12(&_contextDesc.backendInterface, Device, _scratchBuffer, scratchBufferSize);

    if (errorCode != arm::FFXM_OK)
    {
        LOG_ERROR("ffxmGetInterfaceDX12 error: {0}", AsrResultToString(errorCode));
        _aligned_free(_scratchBuffer);
        _scratchBuffer = nullptr;
        return false;
    }

    _contextDesc.flags = 0;

    if (DepthInverted())
        _contextDesc.flags |= arm::FFXM_FSR2_ENABLE_DEPTH_INVERTED;

    if (AutoExposure())
        _contextDesc.flags |= arm::FFXM_FSR2_ENABLE_AUTO_EXPOSURE;

    if (IsHdr())
        _contextDesc.flags |= arm::FFXM_FSR2_ENABLE_HIGH_DYNAMIC_RANGE;

    if (JitteredMV())
        _contextDesc.flags |= arm::FFXM_FSR2_ENABLE_MOTION_VECTORS_JITTER_CANCELLATION;

    if (!LowResMV())
        _contextDesc.flags |= arm::FFXM_FSR2_ENABLE_DISPLAY_RESOLUTION_MOTION_VECTORS;

    // Shader quality preset of ASR, 1 Quality to 4 Ultra Performance
    int quality = Config::Instance()->AsrShaderQuality.value_or_default();
    quality = std::clamp(quality, 1, 4);
    _contextDesc.qualityMode = (arm::FfxmFsr2ShaderQualityMode) quality;

    if (Config::Instance()->OutputScalingEnabled.value_or_default() && (LowResMV() || RenderWidth() == DisplayWidth()))
    {
        float ssMulti = Config::Instance()->OutputScalingMultiplier.value_or_default();

        if (ssMulti < 0.5f)
        {
            ssMulti = 0.5f;
            Config::Instance()->OutputScalingMultiplier.set_volatile_value(ssMulti);
        }
        else if (ssMulti > 3.0f)
        {
            ssMulti = 3.0f;
            Config::Instance()->OutputScalingMultiplier.set_volatile_value(ssMulti);
        }

        _targetWidth = static_cast<unsigned int>(DisplayWidth() * ssMulti);
        _targetHeight = static_cast<unsigned int>(DisplayHeight() * ssMulti);
    }
    else
    {
        _targetWidth = DisplayWidth();
        _targetHeight = DisplayHeight();
    }

    // extended limits changes how resolution
    if (Config::Instance()->ExtendedLimits.value_or_default() && RenderWidth() > DisplayWidth())
    {
        _contextDesc.maxRenderSize.width = RenderWidth();
        _contextDesc.maxRenderSize.height = RenderHeight();

        Config::Instance()->OutputScalingMultiplier.set_volatile_value(1.0f);

        // if output scaling active let it to handle downsampling
        if (Config::Instance()->OutputScalingEnabled.value_or_default() && (LowResMV() || RenderWidth() == DisplayWidth()))
        {
            _contextDesc.displaySize.width = _contextDesc.maxRenderSize.width;
            _contextDesc.displaySize.height = _contextDesc.maxRenderSize.height;

            // update target res
            _targetWidth = _contextDesc.maxRenderSize.width;
            _targetHeight = _contextDesc.maxRenderSize.height;
        }
        else
        {
            _contextDesc.displaySize.width = DisplayWidth();
            _contextDesc.displaySize.height = DisplayHeight();
        }
    }
    else
    {
        _contextDesc.maxRenderSize.width = TargetWidth() > DisplayWidth() ? TargetWidth() : DisplayWidth();
        _contextDesc.maxRenderSize.height = TargetHeight() > DisplayHeight() ? TargetHeight() : DisplayHeight();
        _contextDesc.displaySize.width = TargetWidth();
        _contextDesc.displaySize.height = TargetHeight();
    }

#if _DEBUG
    _contextDesc.flags |= arm::FFXM_FSR2_ENABLE_DEBUG_CHECKING;
#endif
    _contextDesc.fpMessage = AsrLogCallback;

    // The ASR context is made at the first frame, when the real render size is known
    SetInit(true);

    return true;
}

bool ASRFeatureDx12::CreateContext(uint32_t renderWidth, uint32_t renderHeight)
{
    // ASR's shaders turn render positions into UVs with the render size, on textures made at maxRenderSize.
    // Both have to be the same or the image gets squeezed into a corner, so the context is made for the size
    // the game renders at and recreated when it changes.
    _contextDesc.maxRenderSize.width = renderWidth;
    _contextDesc.maxRenderSize.height = renderHeight;

    LOG_INFO("ffxmFsr2ContextCreate, render: {}x{}, display: {}x{}, quality mode: {}", renderWidth, renderHeight,
             _contextDesc.displaySize.width, _contextDesc.displaySize.height, (int) _contextDesc.qualityMode);

    ScopedSkipHeapCapture skipHeapCapture {};
    auto ret = arm::ffxmFsr2ContextCreate(&_context, &_contextDesc);

    if (ret != arm::FFXM_OK)
    {
        LOG_ERROR("ffxmFsr2ContextCreate error: {0}", AsrResultToString(ret));
        return false;
    }

    _contextCreated = true;
    return true;
}

ID3D12Resource* ASRFeatureDx12::GetOutputTarget(ID3D12Resource* InOutput)
{
    auto outDesc = InOutput->GetDesc();

    // Can be drawn into directly
    if (outDesc.Flags & D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET)
        return InOutput;

    if (_outputRt != nullptr)
    {
        auto rtDesc = _outputRt->GetDesc();

        if (rtDesc.Width == outDesc.Width && rtDesc.Height == outDesc.Height && rtDesc.Format == outDesc.Format)
            return _outputRt;

        DeferredRelease::Release(_outputRt);
    }

    D3D12_HEAP_PROPERTIES heapProps = {};
    heapProps.Type = D3D12_HEAP_TYPE_DEFAULT;

    D3D12_RESOURCE_DESC desc = {};
    desc.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    desc.Width = outDesc.Width;
    desc.Height = outDesc.Height;
    desc.DepthOrArraySize = 1;
    desc.MipLevels = 1;
    desc.Format = outDesc.Format; // Same format so it can be copied to the output
    desc.SampleDesc.Count = 1;
    desc.Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN;
    desc.Flags = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;

    ScopedSkipHeapCapture skipHeapCapture {};

    auto hr = Device->CreateCommittedResource(&heapProps, D3D12_HEAP_FLAG_NONE, &desc,
                                              D3D12_RESOURCE_STATE_RENDER_TARGET, nullptr, IID_PPV_ARGS(&_outputRt));

    if (FAILED(hr))
    {
        LOG_ERROR("Can't create the ASR output render target, format: {}, error: {:X}", (int) desc.Format,
                  (unsigned int) hr);
        _outputRt = nullptr;
        return nullptr;
    }

    _outputRt->SetName(L"ASR_OutputRT");
    return _outputRt;
}

bool ASRFeatureDx12::EvaluateInternal(ID3D12GraphicsCommandList* InCommandList, NVSDK_NGX_Parameter* InParameters)
{
    LOG_FUNC();

    auto& cfg = *Config::Instance();

    arm::FfxmFsr2DispatchDescription params {};

    InParameters->Get(NVSDK_NGX_Parameter_Jitter_Offset_X, &params.jitterOffset.x);
    InParameters->Get(NVSDK_NGX_Parameter_Jitter_Offset_Y, &params.jitterOffset.y);

    params.enableSharpening = _sharpness > 0.0f;
    params.sharpness = _sharpness;

    unsigned int reset = 0;
    InParameters->Get(NVSDK_NGX_Parameter_Reset, &reset);
    params.reset = (reset == 1);

    GetRenderResolution(InParameters, &params.renderSize.width, &params.renderSize.height);
    LOG_DEBUG("Input Resolution: {0}x{1}", params.renderSize.width, params.renderSize.height);

    if (!_contextCreated)
    {
        if (!CreateContext(params.renderSize.width, params.renderSize.height))
            return false;
    }
    else if (params.renderSize.width != _contextDesc.maxRenderSize.width ||
             params.renderSize.height != _contextDesc.maxRenderSize.height)
    {
        // A new context needs the old one's resources to be done on the GPU, OptiScaler recreates the feature
        LOG_INFO("ASR render size changed from {}x{} to {}x{}, recreating", _contextDesc.maxRenderSize.width,
                 _contextDesc.maxRenderSize.height, params.renderSize.width, params.renderSize.height);
        State::Instance().changeBackend[Handle()->Id] = true;
        return true;
    }

    params.commandList = arm::ffxmGetCommandListDX12(InCommandList);

    ID3D12Resource* paramColor = nullptr;
    if (InParameters->Get(NVSDK_NGX_Parameter_Color, &paramColor) != NVSDK_NGX_Result_Success)
        InParameters->Get(NVSDK_NGX_Parameter_Color, (void**) &paramColor);

    if (paramColor == nullptr)
    {
        LOG_ERROR("Color not exist!!");
        return false;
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
    params.color = arm::ffxmGetResourceDX12(paramColor, L"ASR_Color", arm::FFXM_RESOURCE_STATE_COMPUTE_READ);

    ID3D12Resource* paramVelocity = nullptr;
    if (InParameters->Get(NVSDK_NGX_Parameter_MotionVectors, &paramVelocity) != NVSDK_NGX_Result_Success)
        InParameters->Get(NVSDK_NGX_Parameter_MotionVectors, (void**) &paramVelocity);

    if (paramVelocity == nullptr)
    {
        LOG_ERROR("MotionVectors not exist!!");
        return false;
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
    params.motionVectors =
        arm::ffxmGetResourceDX12(paramVelocity, L"ASR_MotionVectors", arm::FFXM_RESOURCE_STATE_COMPUTE_READ);

    ID3D12Resource* paramOutput = nullptr;
    if (InParameters->Get(NVSDK_NGX_Parameter_Output, &paramOutput) != NVSDK_NGX_Result_Success)
        InParameters->Get(NVSDK_NGX_Parameter_Output, (void**) &paramOutput);

    if (paramOutput == nullptr)
    {
        LOG_ERROR("Output not exist!!");
        return false;
    }

    ID3D12Resource* outputTarget = GetOutputTarget(paramOutput);

    if (outputTarget == nullptr)
        return false;

    const bool copyOutput = outputTarget != paramOutput;

    // Our render target stays in RENDER_TARGET between frames, the game's output comes in UAV
    params.output = arm::ffxmGetResourceDX12(outputTarget, L"ASR_Output",
                                             copyOutput ? arm::FFXM_RESOURCE_STATE_PIXEL_WRITE
                                                        : arm::FFXM_RESOURCE_STATE_UNORDERED_ACCESS);

    ID3D12Resource* paramDepth = nullptr;
    if (InParameters->Get(NVSDK_NGX_Parameter_Depth, &paramDepth) != NVSDK_NGX_Result_Success)
        InParameters->Get(NVSDK_NGX_Parameter_Depth, (void**) &paramDepth);

    if (paramDepth == nullptr)
    {
        LOG_ERROR("Depth not exist!!");
        return false;
    }

    if (std::optional<int32_t> barrier = cfg.DepthResourceBarrier; barrier.has_value())
        ForwardBarrier(InCommandList, paramDepth, (D3D12_RESOURCE_STATES) barrier.value(),
                       D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

    paramDepth = SubrectInput(InCommandList, paramDepth, SubrectSlot::Depth);
    params.depth = arm::ffxmGetResourceDX12(paramDepth, L"ASR_Depth", arm::FFXM_RESOURCE_STATE_COMPUTE_READ);

    ID3D12Resource* paramExp = nullptr;
    if (AutoExposure())
    {
        LOG_DEBUG("AutoExposure enabled!");
    }
    else
    {
        if (InParameters->Get(NVSDK_NGX_Parameter_ExposureTexture, &paramExp) != NVSDK_NGX_Result_Success)
            InParameters->Get(NVSDK_NGX_Parameter_ExposureTexture, (void**) &paramExp);

        if (paramExp)
        {
            if (std::optional<int32_t> barrier = cfg.ExposureResourceBarrier; barrier.has_value())
                ForwardBarrier(InCommandList, paramExp, (D3D12_RESOURCE_STATES) barrier.value(),
                               D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

            params.exposure =
                arm::ffxmGetResourceDX12(paramExp, L"ASR_Exposure", arm::FFXM_RESOURCE_STATE_COMPUTE_READ);
        }
        else
        {
            LOG_DEBUG("AutoExposure disabled but ExposureTexture is not exist, it may cause problems!!");
            State::Instance().autoExposure = true;
            State::Instance().changeBackend[Handle()->Id] = true;
            return true;
        }
    }

    ID3D12Resource* paramTransparency = nullptr;
    InParameters->Get("FSR.transparencyAndComposition", (void**) &paramTransparency);

    ID3D12Resource* paramReactiveMask = nullptr;
    InParameters->Get("FSR.reactive", (void**) &paramReactiveMask);

    ID3D12Resource* paramReactiveMask2 = nullptr;
    InParameters->Get(NVSDK_NGX_Parameter_DLSS_Input_Bias_Current_Color_Mask, (void**) &paramReactiveMask2);

    // Integer masks can't be read as float, like the game didn't pass them
    paramReactiveMask = MaskInput(paramReactiveMask);
    paramReactiveMask2 = MaskInput(paramReactiveMask2);

    if (!cfg.DisableReactiveMask.value_or(paramReactiveMask == nullptr && paramReactiveMask2 == nullptr))
    {
        if (paramTransparency != nullptr)
        {
            params.transparencyAndComposition = arm::ffxmGetResourceDX12(paramTransparency, L"ASR_Transparency",
                                                                         arm::FFXM_RESOURCE_STATE_COMPUTE_READ);
        }

        if (paramReactiveMask != nullptr)
        {
            if (std::optional<int32_t> barrier = cfg.MaskResourceBarrier; barrier.has_value())
                ForwardBarrier(InCommandList, paramReactiveMask, (D3D12_RESOURCE_STATES) barrier.value(),
                               D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

            params.reactive =
                arm::ffxmGetResourceDX12(paramReactiveMask, L"ASR_Reactive", arm::FFXM_RESOURCE_STATE_COMPUTE_READ);
        }
        else if (paramReactiveMask2 != nullptr)
        {
            cfg.DisableReactiveMask.set_volatile_value(false);

            if (std::optional<int32_t> barrier = cfg.MaskResourceBarrier; barrier.has_value())
                ForwardBarrier(InCommandList, paramReactiveMask2, (D3D12_RESOURCE_STATES) barrier.value(),
                               D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

            paramReactiveMask2 = SubrectInput(InCommandList, paramReactiveMask2, SubrectSlot::Mask);

            if (paramTransparency == nullptr && cfg.FsrUseMaskForTransparency.value_or_default())
                params.transparencyAndComposition = arm::ffxmGetResourceDX12(
                    paramReactiveMask2, L"ASR_Transparency", arm::FFXM_RESOURCE_STATE_COMPUTE_READ);

            if (cfg.DlssReactiveMaskBias.value_or_default() > 0.0f && Bias->IsInit() &&
                Bias->CreateBufferResource(Device, paramReactiveMask2, D3D12_RESOURCE_STATE_UNORDERED_ACCESS) &&
                Bias->CanRender())
            {
                Bias->SetBufferState(InCommandList, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

                if (Bias->Dispatch(InCommandList, paramReactiveMask2, cfg.DlssReactiveMaskBias.value_or_default(),
                                   Bias->Buffer()))
                {
                    Bias->SetBufferState(InCommandList, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
                    params.reactive = arm::ffxmGetResourceDX12(Bias->Buffer(), L"ASR_Reactive",
                                                               arm::FFXM_RESOURCE_STATE_COMPUTE_READ);
                }
            }
        }
    }

    _hasColor = params.color.resource != nullptr;
    _hasDepth = params.depth.resource != nullptr;
    _hasMV = params.motionVectors.resource != nullptr;
    _hasExposure = params.exposure.resource != nullptr;
    _hasTM = params.transparencyAndComposition.resource != nullptr;
    _accessToReactiveMask = paramReactiveMask != nullptr;
    _hasOutput = params.output.resource != nullptr;

    params.motionVectorScale.x = 1.0f;
    params.motionVectorScale.y = 1.0f;

    if (InParameters->Get(NVSDK_NGX_Parameter_MV_Scale_X, &params.motionVectorScale.x) != NVSDK_NGX_Result_Success ||
        InParameters->Get(NVSDK_NGX_Parameter_MV_Scale_Y, &params.motionVectorScale.y) != NVSDK_NGX_Result_Success)
    {
        LOG_WARN("Can't get motion vector scales!");
    }

    if (!cfg.FsrUseFsrInputValues.value_or_default() ||
        InParameters->Get(OptiKeys::FSR_NearPlane, &params.cameraNear) != NVSDK_NGX_Result_Success)
    {
        if (DepthInverted())
            params.cameraFar = cfg.FsrCameraNear.value_or_default();
        else
            params.cameraNear = cfg.FsrCameraNear.value_or_default();
    }

    if (!cfg.FsrUseFsrInputValues.value_or_default() ||
        InParameters->Get(OptiKeys::FSR_FarPlane, &params.cameraFar) != NVSDK_NGX_Result_Success)
    {
        if (DepthInverted())
            params.cameraNear = cfg.FsrCameraFar.value_or_default();
        else
            params.cameraFar = cfg.FsrCameraFar.value_or_default();
    }

    if (!cfg.FsrUseFsrInputValues.value_or_default() ||
        InParameters->Get(OptiKeys::FSR_CameraFovVertical, &params.cameraFovAngleVertical) != NVSDK_NGX_Result_Success)
    {
        if (cfg.FsrVerticalFov.has_value())
            params.cameraFovAngleVertical = GetRadiansFromDeg(cfg.FsrVerticalFov.value());
        else if (cfg.FsrHorizontalFov.value_or_default() > 0.0f)
        {
            const float hFovRad = GetRadiansFromDeg(cfg.FsrHorizontalFov.value());
            params.cameraFovAngleVertical =
                GetVerticalFovFromHorizontal(hFovRad, (float) TargetWidth(), (float) TargetHeight());
        }
        else
            params.cameraFovAngleVertical = GetRadiansFromDeg(60);
    }

    if (!cfg.FsrUseFsrInputValues.value_or_default() ||
        InParameters->Get(OptiKeys::FSR_FrameTimeDelta, &params.frameTimeDelta) != NVSDK_NGX_Result_Success)
    {
        if (InParameters->Get(NVSDK_NGX_Parameter_FrameTimeDeltaInMsec, &params.frameTimeDelta) !=
                NVSDK_NGX_Result_Success ||
            params.frameTimeDelta < 1.0f)
            params.frameTimeDelta = (float) GetDeltaTime();
    }

    if (InParameters->Get(NVSDK_NGX_Parameter_DLSS_Pre_Exposure, &params.preExposure) != NVSDK_NGX_Result_Success)
        params.preExposure = 1.0f;

    if (!cfg.FsrUseFsrInputValues.value_or_default() ||
        InParameters->Get(OptiKeys::FSR_ViewSpaceToMetersFactor, &params.viewSpaceToMetersFactor) !=
            NVSDK_NGX_Result_Success)
    {
        params.viewSpaceToMetersFactor = 1.0f;
    }

    LOG_DEBUG("Dispatch!!");
    auto result = arm::ffxmFsr2ContextDispatch(&_context, &params);

    if (result != arm::FFXM_OK)
    {
        LOG_ERROR("ffxmFsr2ContextDispatch error: {0}", AsrResultToString(result));
        return false;
    }

    // ASR's passes reset the root signature and the descriptor heaps, the game rebinds them like after DLSS
    if (copyOutput)
    {
        const auto outDesc = paramOutput->GetDesc();

        D3D12_RESOURCE_BARRIER barriers[2] = {};
        barriers[0].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        barriers[0].Transition.pResource = outputTarget;
        barriers[0].Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
        barriers[0].Transition.StateBefore = D3D12_RESOURCE_STATE_RENDER_TARGET;
        barriers[0].Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_SOURCE;

        barriers[1].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        barriers[1].Transition.pResource = paramOutput;
        barriers[1].Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
        barriers[1].Transition.StateBefore = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        barriers[1].Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_DEST;

        InCommandList->ResourceBarrier(2, barriers);

        D3D12_TEXTURE_COPY_LOCATION dst = {};
        dst.pResource = paramOutput;
        dst.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
        dst.SubresourceIndex = 0;

        D3D12_TEXTURE_COPY_LOCATION src = {};
        src.pResource = outputTarget;
        src.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
        src.SubresourceIndex = 0;

        D3D12_BOX box = {};
        box.left = 0;
        box.top = 0;
        box.front = 0;
        box.right = (UINT) std::min<UINT64>(_contextDesc.displaySize.width, outDesc.Width);
        box.bottom = std::min<UINT>(_contextDesc.displaySize.height, outDesc.Height);
        box.back = 1;

        InCommandList->CopyTextureRegion(&dst, 0, 0, 0, &src, &box);

        std::swap(barriers[0].Transition.StateBefore, barriers[0].Transition.StateAfter);
        std::swap(barriers[1].Transition.StateBefore, barriers[1].Transition.StateAfter);
        InCommandList->ResourceBarrier(2, barriers);
    }

    _frameCount++;

    return true;
}

ASRFeatureDx12::~ASRFeatureDx12()
{
    if (!State::Instance().isShuttingDown)
    {
        if (_contextCreated)
            arm::ffxmFsr2ContextDestroy(&_context);

        if (_scratchBuffer != nullptr)
            arm::ffxmReleaseInterfaceDX12(&_contextDesc.backendInterface);
    }

    if (_scratchBuffer != nullptr && !State::Instance().isShuttingDown)
    {
        _aligned_free(_scratchBuffer);
        _scratchBuffer = nullptr;
    }

    if (_outputRt != nullptr && !State::Instance().isShuttingDown)
        DeferredRelease::Release(_outputRt);

    SetInit(false);
}
