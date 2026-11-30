#pragma once

// Snapdragon Game Super Resolution (SGSR) 1 and 2 on DirectX 12.
// SGSR 1 is a single pass spatial upscaler, SGSR 2 a 3 pass temporal one. Both are compute shaders here.

#include <upscalers/IFeature_Dx12.h>
#include "SGSRCompute_Dx12.h"

// Shared input handling of the SGSR features
class SGSRFeatureBase_Dx12 : public IFeature_Dx12
{
  protected:
    std::unique_ptr<SGSRCompute_Dx12> _compute;

    // Sets the target size like the other upscalers, output scaling resizes from it
    void SetupTargetSize();

    ID3D12Resource* GetColor(ID3D12GraphicsCommandList* InCommandList, NVSDK_NGX_Parameter* InParameters);
    ID3D12Resource* GetMotionVectors(ID3D12GraphicsCommandList* InCommandList, NVSDK_NGX_Parameter* InParameters);
    ID3D12Resource* GetDepth(ID3D12GraphicsCommandList* InCommandList, NVSDK_NGX_Parameter* InParameters);
    ID3D12Resource* GetReactive(ID3D12GraphicsCommandList* InCommandList, NVSDK_NGX_Parameter* InParameters);
    ID3D12Resource* GetOutput(NVSDK_NGX_Parameter* InParameters);

  public:
    SGSRFeatureBase_Dx12(unsigned int InHandleId, NVSDK_NGX_Parameter* InParameters);

    API Api() const override { return IFeature_Dx12::Api(); }
    bool IsWithDx12() override { return false; }

    std::optional<double> ReadUpscalerTime(void* commandQueue) override
    {
        return IFeature_Dx12::ReadUpscalerTime(commandQueue);
    };
    void ReadDetailedGpuTimes(void* commandQueue, std::vector<DetailedGpuTime>& detailedGpuTimes) override
    {
        return IFeature_Dx12::ReadDetailedGpuTimes(commandQueue, detailedGpuTimes);
    };
};

class SGSR1FeatureDx12 : public SGSRFeatureBase_Dx12
{
  private:
    static inline feature_version _version { 1, 1, 0 };

    ID3D12PipelineState* _pipeline = nullptr;
    ID3D12PipelineState* _pipelineEdgeDirection = nullptr;

  protected:
    bool InitInternal(ID3D12GraphicsCommandList* InCommandList, NVSDK_NGX_Parameter* InParameters) override;
    bool EvaluateInternal(ID3D12GraphicsCommandList* InCommandList, NVSDK_NGX_Parameter* InParameters) override;

  public:
    SGSR1FeatureDx12(unsigned int InHandleId, NVSDK_NGX_Parameter* InParameters)
        : SGSRFeatureBase_Dx12(InHandleId, InParameters), IFeature(InHandleId, InParameters)
    {
    }

    feature_version Version() override { return _version; }
    Upscaler GetUpscalerType() const final { return Upscaler::SGSR1; }

    ~SGSR1FeatureDx12();
};

class SGSR2FeatureDx12 : public SGSRFeatureBase_Dx12
{
  private:
    static inline feature_version _version { 2, 0, 0 };

    struct Texture
    {
        ID3D12Resource* resource = nullptr;
        D3D12_RESOURCE_STATES state = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    };

    ID3D12PipelineState* _convert = nullptr;
    ID3D12PipelineState* _activate = nullptr;
    ID3D12PipelineState* _upscale = nullptr;

    // Render resolution
    Texture _ycocg;
    Texture _motionDepthAlpha;
    Texture _motionDepthClipAlpha;
    Texture _lumaHistory[2];

    // Display resolution
    Texture _history[2];

    uint32_t _texRenderWidth = 0;
    uint32_t _texRenderHeight = 0;
    uint32_t _texDisplayWidth = 0;
    uint32_t _texDisplayHeight = 0;
    uint32_t _frameIndex = 0;
    bool _resetHistory = true;

    std::vector<D3D12_RESOURCE_BARRIER> _barriers;

    bool CreateTexture(Texture& texture, uint32_t width, uint32_t height, DXGI_FORMAT format, const wchar_t* name);
    void ReleaseTextures();
    bool EnsureTextures(uint32_t renderWidth, uint32_t renderHeight, uint32_t displayWidth, uint32_t displayHeight);
    void Transition(Texture& texture, D3D12_RESOURCE_STATES state);
    void FlushBarriers(ID3D12GraphicsCommandList* InCommandList);

  protected:
    bool InitInternal(ID3D12GraphicsCommandList* InCommandList, NVSDK_NGX_Parameter* InParameters) override;
    bool EvaluateInternal(ID3D12GraphicsCommandList* InCommandList, NVSDK_NGX_Parameter* InParameters) override;

  public:
    SGSR2FeatureDx12(unsigned int InHandleId, NVSDK_NGX_Parameter* InParameters)
        : SGSRFeatureBase_Dx12(InHandleId, InParameters), IFeature(InHandleId, InParameters)
    {
    }

    feature_version Version() override { return _version; }
    Upscaler GetUpscalerType() const final { return Upscaler::SGSR2; }

    ~SGSR2FeatureDx12();
};
