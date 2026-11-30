#pragma once

// Small compute pass runner shared by the Snapdragon GSR features.
// Every pass uses the same root signature: t0-t7, u0-u3, b0, s0 point clamp, s1 linear clamp.
// Shaders are HLSL sources compiled at init with D3DCompile (cs_5_0), like OptiScaler's other runtime shaders.

#include <d3d12.h>
#include <string>
#include <array>

class SGSRCompute_Dx12
{
  public:
    static constexpr uint32_t SrvCount = 8;
    static constexpr uint32_t UavCount = 4;

    struct Bindings
    {
        std::array<ID3D12Resource*, SrvCount> srvs {};
        std::array<ID3D12Resource*, UavCount> uavs {};
    };

  private:
    static constexpr uint32_t DescriptorsPerDispatch = SrvCount + UavCount;
    static constexpr uint32_t HeapSize = DescriptorsPerDispatch * 1024;
    static constexpr uint64_t ConstantRingSize = 256 * 1024;

    std::string _name;
    ID3D12Device* _device = nullptr;
    ID3D12RootSignature* _rootSignature = nullptr;

    ID3D12DescriptorHeap* _heap = nullptr;
    uint32_t _heapNext = 0;
    UINT _increment = 0;

    ID3D12Resource* _constantRing = nullptr;
    uint8_t* _constantRingCpu = nullptr;
    uint64_t _constantRingOffset = 0;

    bool _init = false;

    void CreateSrv(ID3D12Resource* resource, D3D12_CPU_DESCRIPTOR_HANDLE handle);
    void CreateUav(ID3D12Resource* resource, D3D12_CPU_DESCRIPTOR_HANDLE handle);

  public:
    explicit SGSRCompute_Dx12(std::string name, ID3D12Device* device);
    ~SGSRCompute_Dx12();

    bool IsInit() const { return _init; }

    // Compiles CSMain of the source, nullptr on failure
    ID3D12PipelineState* CreatePipeline(const char* source, const char* debugName);

    // Binds and dispatches, the resources must already be in the right states
    bool Dispatch(ID3D12GraphicsCommandList* commandList, ID3D12PipelineState* pipeline, const void* constants,
                  size_t constantsSize, const Bindings& bindings, uint32_t groupsX, uint32_t groupsY);
};
