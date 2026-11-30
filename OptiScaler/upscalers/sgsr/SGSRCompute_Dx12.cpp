#include <pch.h>
#include "SGSRCompute_Dx12.h"

#include <State.h>

#include <shaders/Shader_Common.h>
#include <upscalers/asr/ffxm_dx12/ffxm_dx12.h>
#include <misc/DeferredRelease.h>

SGSRCompute_Dx12::SGSRCompute_Dx12(std::string name, ID3D12Device* device) : _name(std::move(name)), _device(device)
{
    if (_device == nullptr)
        return;

    // Root signature
    D3D12_DESCRIPTOR_RANGE ranges[2] = {};
    ranges[0].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
    ranges[0].NumDescriptors = SrvCount;
    ranges[0].BaseShaderRegister = 0;
    ranges[0].OffsetInDescriptorsFromTableStart = 0;

    ranges[1].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_UAV;
    ranges[1].NumDescriptors = UavCount;
    ranges[1].BaseShaderRegister = 0;
    ranges[1].OffsetInDescriptorsFromTableStart = SrvCount;

    D3D12_ROOT_PARAMETER parameters[2] = {};
    parameters[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    parameters[0].DescriptorTable.NumDescriptorRanges = 2;
    parameters[0].DescriptorTable.pDescriptorRanges = ranges;
    parameters[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

    parameters[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;
    parameters[1].Descriptor.ShaderRegister = 0;
    parameters[1].Descriptor.RegisterSpace = 0;
    parameters[1].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

    D3D12_STATIC_SAMPLER_DESC samplers[2] = {};
    for (uint32_t i = 0; i < 2; ++i)
    {
        samplers[i].Filter = i == 0 ? D3D12_FILTER_MIN_MAG_MIP_POINT : D3D12_FILTER_MIN_MAG_MIP_LINEAR;
        samplers[i].AddressU = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
        samplers[i].AddressV = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
        samplers[i].AddressW = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
        samplers[i].MaxAnisotropy = 1;
        samplers[i].ComparisonFunc = D3D12_COMPARISON_FUNC_NEVER;
        samplers[i].BorderColor = D3D12_STATIC_BORDER_COLOR_TRANSPARENT_BLACK;
        samplers[i].MinLOD = 0.0f;
        samplers[i].MaxLOD = D3D12_FLOAT32_MAX;
        samplers[i].ShaderRegister = i;
        samplers[i].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
    }

    D3D12_ROOT_SIGNATURE_DESC rsDesc = {};
    rsDesc.NumParameters = 2;
    rsDesc.pParameters = parameters;
    rsDesc.NumStaticSamplers = 2;
    rsDesc.pStaticSamplers = samplers;

    ID3DBlob* blob = nullptr;
    ID3DBlob* errors = nullptr;

    if (FAILED(D3D12SerializeRootSignature(&rsDesc, D3D_ROOT_SIGNATURE_VERSION_1, &blob, &errors)))
    {
        LOG_ERROR("[{}] Root signature serialization failed: {}", _name,
                  errors != nullptr ? (char*) errors->GetBufferPointer() : "");

        if (errors != nullptr)
            errors->Release();

        return;
    }

    if (errors != nullptr)
        errors->Release();

    auto hr = _device->CreateRootSignature(0, blob->GetBufferPointer(), blob->GetBufferSize(),
                                           IID_PPV_ARGS(&_rootSignature));
    blob->Release();

    if (FAILED(hr))
    {
        LOG_ERROR("[{}] CreateRootSignature error: {:X}", _name, (unsigned int) hr);
        return;
    }

    // Shader visible descriptor ring
    D3D12_DESCRIPTOR_HEAP_DESC heapDesc = {};
    heapDesc.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
    heapDesc.NumDescriptors = HeapSize;
    heapDesc.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;

    {
        ScopedSkipHeapCapture skipHeapCapture {};
        hr = _device->CreateDescriptorHeap(&heapDesc, IID_PPV_ARGS(&_heap));
    }

    if (FAILED(hr))
    {
        LOG_ERROR("[{}] CreateDescriptorHeap error: {:X}", _name, (unsigned int) hr);
        return;
    }

    _increment = _device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);

    // Constants ring
    D3D12_HEAP_PROPERTIES heapProps = {};
    heapProps.Type = D3D12_HEAP_TYPE_UPLOAD;

    D3D12_RESOURCE_DESC bufferDesc = {};
    bufferDesc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    bufferDesc.Width = ConstantRingSize;
    bufferDesc.Height = 1;
    bufferDesc.DepthOrArraySize = 1;
    bufferDesc.MipLevels = 1;
    bufferDesc.SampleDesc.Count = 1;
    bufferDesc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;

    hr = _device->CreateCommittedResource(&heapProps, D3D12_HEAP_FLAG_NONE, &bufferDesc,
                                          D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&_constantRing));

    if (FAILED(hr))
    {
        LOG_ERROR("[{}] Constant buffer creation error: {:X}", _name, (unsigned int) hr);
        return;
    }

    D3D12_RANGE readRange = { 0, 0 };
    if (FAILED(_constantRing->Map(0, &readRange, reinterpret_cast<void**>(&_constantRingCpu))))
    {
        LOG_ERROR("[{}] Can't map the constant buffer", _name);
        return;
    }

    _init = true;
}

SGSRCompute_Dx12::~SGSRCompute_Dx12()
{
    if (State::Instance().isShuttingDown)
        return;

    if (_constantRing != nullptr && _constantRingCpu != nullptr)
        _constantRing->Unmap(0, nullptr);

    DeferredRelease::Release(_constantRing);
    DeferredRelease::Release(_heap);
    DeferredRelease::Release(_rootSignature);
}

ID3D12PipelineState* SGSRCompute_Dx12::CreatePipeline(const char* source, const char* debugName)
{
    if (!_init)
        return nullptr;

    ID3DBlob* shader = CompileShader(source, "CSMain", "cs_5_0");

    if (shader == nullptr)
    {
        LOG_ERROR("[{}] {} shader compilation failed", _name, debugName);
        return nullptr;
    }

    D3D12_COMPUTE_PIPELINE_STATE_DESC psoDesc = {};
    psoDesc.pRootSignature = _rootSignature;
    psoDesc.CS.pShaderBytecode = shader->GetBufferPointer();
    psoDesc.CS.BytecodeLength = shader->GetBufferSize();

    ID3D12PipelineState* pso = nullptr;
    auto hr = _device->CreateComputePipelineState(&psoDesc, IID_PPV_ARGS(&pso));
    shader->Release();

    if (FAILED(hr))
    {
        LOG_ERROR("[{}] {} CreateComputePipelineState error: {:X}", _name, debugName, (unsigned int) hr);
        return nullptr;
    }

    return pso;
}

void SGSRCompute_Dx12::CreateSrv(ID3D12Resource* resource, D3D12_CPU_DESCRIPTOR_HANDLE handle)
{
    D3D12_SHADER_RESOURCE_VIEW_DESC desc = {};
    desc.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    desc.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
    desc.Texture2D.MipLevels = 1;

    if (resource == nullptr)
    {
        desc.Format = DXGI_FORMAT_R32_FLOAT;
        _device->CreateShaderResourceView(nullptr, &desc, handle);
        return;
    }

    auto resDesc = resource->GetDesc();
    desc.Format = arm::ffxmDX12SrvFormat(resDesc.Format, (resDesc.Flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL) != 0);
    desc.Texture2D.MipLevels = resDesc.MipLevels;

    _device->CreateShaderResourceView(resource, &desc, handle);
}

void SGSRCompute_Dx12::CreateUav(ID3D12Resource* resource, D3D12_CPU_DESCRIPTOR_HANDLE handle)
{
    D3D12_UNORDERED_ACCESS_VIEW_DESC desc = {};
    desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;

    if (resource == nullptr)
    {
        desc.Format = DXGI_FORMAT_R32_FLOAT;
        _device->CreateUnorderedAccessView(nullptr, nullptr, &desc, handle);
        return;
    }

    desc.Format = arm::ffxmDX12UavFormat(resource->GetDesc().Format);
    _device->CreateUnorderedAccessView(resource, nullptr, &desc, handle);
}

bool SGSRCompute_Dx12::Dispatch(ID3D12GraphicsCommandList* commandList, ID3D12PipelineState* pipeline,
                                const void* constants, size_t constantsSize, const Bindings& bindings,
                                uint32_t groupsX, uint32_t groupsY)
{
    if (!_init || pipeline == nullptr || commandList == nullptr)
        return false;

    // Descriptors
    if (_heapNext + DescriptorsPerDispatch > HeapSize)
        _heapNext = 0;

    const uint32_t base = _heapNext;
    _heapNext += DescriptorsPerDispatch;

    auto cpuStart = _heap->GetCPUDescriptorHandleForHeapStart();
    auto gpuStart = _heap->GetGPUDescriptorHandleForHeapStart();

    for (uint32_t i = 0; i < SrvCount; ++i)
    {
        D3D12_CPU_DESCRIPTOR_HANDLE handle = cpuStart;
        handle.ptr += (SIZE_T) (base + i) * _increment;
        CreateSrv(bindings.srvs[i], handle);
    }

    for (uint32_t i = 0; i < UavCount; ++i)
    {
        D3D12_CPU_DESCRIPTOR_HANDLE handle = cpuStart;
        handle.ptr += (SIZE_T) (base + SrvCount + i) * _increment;
        CreateUav(bindings.uavs[i], handle);
    }

    // Constants
    const uint64_t aligned = (constantsSize + D3D12_CONSTANT_BUFFER_DATA_PLACEMENT_ALIGNMENT - 1) &
                             ~(uint64_t) (D3D12_CONSTANT_BUFFER_DATA_PLACEMENT_ALIGNMENT - 1);

    if (_constantRingOffset + aligned > ConstantRingSize)
        _constantRingOffset = 0;

    memcpy(_constantRingCpu + _constantRingOffset, constants, constantsSize);
    const D3D12_GPU_VIRTUAL_ADDRESS cbAddress = _constantRing->GetGPUVirtualAddress() + _constantRingOffset;
    _constantRingOffset += aligned;

    D3D12_GPU_DESCRIPTOR_HANDLE table = gpuStart;
    table.ptr += (UINT64) base * _increment;

    ID3D12DescriptorHeap* heaps[] = { _heap };
    commandList->SetDescriptorHeaps(1, heaps);
    commandList->SetComputeRootSignature(_rootSignature);
    commandList->SetComputeRootDescriptorTable(0, table);
    commandList->SetComputeRootConstantBufferView(1, cbAddress);
    commandList->SetPipelineState(pipeline);
    commandList->Dispatch(groupsX, groupsY, 1);

    return true;
}
