#pragma once

// Arm Accuracy Super Resolution (Arm ASR) on DirectX 12.
// ASR is a mobile oriented temporal upscaler derived from FSR 2.2.2, it runs here on the DX12 backend in ffxm_dx12.

#include <upscalers/IFeature_Dx12.h>

#include <host/ffxm_fsr2.h>

class ASRFeatureDx12 : public IFeature_Dx12
{
  private:
    static inline feature_version _version { 25, 6, 0 };

    arm::FfxmFsr2Context _context = {};
    arm::FfxmFsr2ContextDescription _contextDesc = {};
    void* _scratchBuffer = nullptr;
    bool _contextCreated = false;

    double _lastFrameTime = 0.0;

    // ASR draws its output as a render target, games' outputs usually only allow UAVs
    ID3D12Resource* _outputRt = nullptr;

    bool InitASR(const NVSDK_NGX_Parameter* InParameters);
    bool CreateContext(uint32_t renderWidth, uint32_t renderHeight);
    double GetDeltaTime();
    ID3D12Resource* GetOutputTarget(ID3D12Resource* InOutput);

  protected:
    bool InitInternal(ID3D12GraphicsCommandList* InCommandList, NVSDK_NGX_Parameter* InParameters) override;
    bool EvaluateInternal(ID3D12GraphicsCommandList* InCommandList, NVSDK_NGX_Parameter* InParameters) override;

  public:
    ASRFeatureDx12(unsigned int InHandleId, NVSDK_NGX_Parameter* InParameters);

    feature_version Version() override { return _version; }
    Upscaler GetUpscalerType() const final { return Upscaler::ASR; }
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

    ~ASRFeatureDx12();
};
