// DirectX 12 backend for Arm Accuracy Super Resolution (Arm ASR), see ffxm_dx12.h.
// Written for OptiScaler, it follows the structure of Arm's Vulkan backend (ffxm_vk.cpp).
//
// Arm ASR: Copyright (c) 2023 Advanced Micro Devices, Inc. / Copyright (c) 2024-2025 Arm Limited.
// SPDX-License-Identifier: MIT

#ifndef NOMINMAX
#define NOMINMAX
#endif

#include "ffxm_dx12.h"
#include "ffxm_shader_blobs_dx12.h"

#include <host/ffxm_util.h>

#include <dxgiformat.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstring>
#include <cwchar>
#include <memory>
#include <new>
#include <vector>

namespace arm
{
namespace
{

// Index 0 is the null resource, the host maps unset resources to it
constexpr uint32_t kMaxResources = 256;

// Every pipeline uses the same root signature: t0-t15, u0-u15, b0, b1, s0 point clamp, s1 linear clamp
constexpr uint32_t kTableSize = 16;
constexpr uint32_t kDescriptorsPerJob = kTableSize * 2;
constexpr uint32_t kMaxConstantBuffers = 2;

constexpr uint32_t kGpuHeapSize = kDescriptorsPerJob * 2048;
constexpr uint32_t kCpuHeapSize = kDescriptorsPerJob + 256; // nulls + clear views
constexpr uint32_t kRtvHeapSize = 1024;
constexpr uint64_t kConstantRingSize = 4ull * 1024 * 1024;
constexpr uint32_t kMaxGraphicsPsos = 4;

enum RootParameter : uint32_t
{
    RootSrvTable = 0,
    RootUavTable,
    RootCbv0,
    RootCbv1,
    RootParameterCount
};

struct Resource
{
    ID3D12Resource* resource = nullptr;
    bool owned = false;
    bool isUploadBuffer = false;

    FfxmResourceDescription description {};
    FfxmResourceStates ffxmState = FFXM_RESOURCE_STATE_COMPUTE_READ;
    D3D12_RESOURCE_STATES initialState = D3D12_RESOURCE_STATE_COMMON;
    D3D12_RESOURCE_STATES currentState = D3D12_RESOURCE_STATE_COMMON;

    // Upload buffers of the init data
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT footprint {};
};

struct GraphicsPso
{
    uint32_t rtCount = 0;
    DXGI_FORMAT formats[FFXM_MAX_NUM_RTS] {};
    ID3D12PipelineState* pso = nullptr;
};

struct Pipeline
{
    bool graphics = false;
    ID3D12PipelineState* computePso = nullptr;

    // Graphics PSOs need the render target formats, made at the first dispatch
    const uint8_t* vsData = nullptr;
    uint32_t vsSize = 0;
    const uint8_t* psData = nullptr;
    uint32_t psSize = 0;
    GraphicsPso graphicsPsos[kMaxGraphicsPsos];
    uint32_t graphicsPsoCount = 0;

    wchar_t name[64] {};
};

struct Backend
{
    ID3D12Device* device = nullptr;
    bool contextActive = false;

    ID3D12RootSignature* rootSignature = nullptr;

    ID3D12DescriptorHeap* gpuHeap = nullptr; // shader visible CBV/SRV/UAV ring
    uint32_t gpuHeapNext = 0;
    ID3D12DescriptorHeap* cpuHeap = nullptr; // null descriptors, then a ring for UAV clears
    uint32_t cpuHeapNext = kDescriptorsPerJob;
    ID3D12DescriptorHeap* rtvHeap = nullptr;
    uint32_t rtvHeapNext = 0;
    UINT csuIncrement = 0;
    UINT rtvIncrement = 0;

    ID3D12Resource* constantRing = nullptr;
    uint8_t* constantRingCpu = nullptr;
    D3D12_GPU_VIRTUAL_ADDRESS constantRingGpu = 0;
    uint64_t constantRingOffset = 0;

    Resource resources[kMaxResources];
    uint32_t nextStatic = 1;
    uint32_t nextDynamic = kMaxResources - 1;

    std::unique_ptr<FfxmGpuJobDescription[]> jobs;
    uint32_t jobCount = 0;

    std::vector<D3D12_RESOURCE_BARRIER> barriers;

    FfxmDeviceCapabilities capabilities {};
};

Backend* GetBackend(FfxmInterface* backendInterface)
{
    return reinterpret_cast<Backend*>(backendInterface->scratchBuffer);
}

template <typename T> void SafeRelease(T*& object)
{
    if (object != nullptr)
    {
        object->Release();
        object = nullptr;
    }
}

//////////////////////////////////////////////////////////////////////////
// Formats and states

DXGI_FORMAT ToDxgiFormat(FfxmSurfaceFormat format)
{
    switch (format)
    {
    case FFXM_SURFACE_FORMAT_R32G32B32A32_TYPELESS:
        return DXGI_FORMAT_R32G32B32A32_TYPELESS;
    case FFXM_SURFACE_FORMAT_R32G32B32A32_UINT:
        return DXGI_FORMAT_R32G32B32A32_UINT;
    case FFXM_SURFACE_FORMAT_R32G32B32A32_FLOAT:
        return DXGI_FORMAT_R32G32B32A32_FLOAT;
    case FFXM_SURFACE_FORMAT_R16G16B16A16_FLOAT:
        return DXGI_FORMAT_R16G16B16A16_FLOAT;
    case FFXM_SURFACE_FORMAT_R32G32_FLOAT:
        return DXGI_FORMAT_R32G32_FLOAT;
    case FFXM_SURFACE_FORMAT_R8_UINT:
        return DXGI_FORMAT_R8_UINT;
    case FFXM_SURFACE_FORMAT_R32_UINT:
        return DXGI_FORMAT_R32_UINT;
    case FFXM_SURFACE_FORMAT_R8G8B8A8_TYPELESS:
        return DXGI_FORMAT_R8G8B8A8_TYPELESS;
    case FFXM_SURFACE_FORMAT_R8G8B8A8_UNORM:
        return DXGI_FORMAT_R8G8B8A8_UNORM;
    case FFXM_SURFACE_FORMAT_R8G8B8A8_SNORM:
        return DXGI_FORMAT_R8G8B8A8_SNORM;
    case FFXM_SURFACE_FORMAT_R8G8B8A8_SRGB:
        return DXGI_FORMAT_R8G8B8A8_UNORM_SRGB;
    case FFXM_SURFACE_FORMAT_R11G11B10_FLOAT:
        return DXGI_FORMAT_R11G11B10_FLOAT;
    case FFXM_SURFACE_FORMAT_R16G16_FLOAT:
        return DXGI_FORMAT_R16G16_FLOAT;
    case FFXM_SURFACE_FORMAT_R16G16_UINT:
        return DXGI_FORMAT_R16G16_UINT;
    case FFXM_SURFACE_FORMAT_R16_FLOAT:
        return DXGI_FORMAT_R16_FLOAT;
    case FFXM_SURFACE_FORMAT_R16_UINT:
        return DXGI_FORMAT_R16_UINT;
    case FFXM_SURFACE_FORMAT_R16_UNORM:
        return DXGI_FORMAT_R16_UNORM;
    case FFXM_SURFACE_FORMAT_R16_SNORM:
        return DXGI_FORMAT_R16_SNORM;
    case FFXM_SURFACE_FORMAT_R8_UNORM:
        return DXGI_FORMAT_R8_UNORM;
    case FFXM_SURFACE_FORMAT_R8_SNORM:
        return DXGI_FORMAT_R8_SNORM;
    case FFXM_SURFACE_FORMAT_R8G8_UNORM:
        return DXGI_FORMAT_R8G8_UNORM;
    case FFXM_SURFACE_FORMAT_R32_FLOAT:
        return DXGI_FORMAT_R32_FLOAT;
    default:
        return DXGI_FORMAT_UNKNOWN;
    }
}

FfxmSurfaceFormat ToFfxmFormat(DXGI_FORMAT format)
{
    switch (format)
    {
    case DXGI_FORMAT_R32G32B32A32_TYPELESS:
        return FFXM_SURFACE_FORMAT_R32G32B32A32_TYPELESS;
    case DXGI_FORMAT_R32G32B32A32_UINT:
        return FFXM_SURFACE_FORMAT_R32G32B32A32_UINT;
    case DXGI_FORMAT_R32G32B32A32_FLOAT:
        return FFXM_SURFACE_FORMAT_R32G32B32A32_FLOAT;
    case DXGI_FORMAT_R16G16B16A16_TYPELESS:
    case DXGI_FORMAT_R16G16B16A16_FLOAT:
        return FFXM_SURFACE_FORMAT_R16G16B16A16_FLOAT;
    case DXGI_FORMAT_R32G32_TYPELESS:
    case DXGI_FORMAT_R32G32_FLOAT:
        return FFXM_SURFACE_FORMAT_R32G32_FLOAT;
    case DXGI_FORMAT_R8_UINT:
        return FFXM_SURFACE_FORMAT_R8_UINT;
    case DXGI_FORMAT_R32_UINT:
        return FFXM_SURFACE_FORMAT_R32_UINT;
    case DXGI_FORMAT_R8G8B8A8_TYPELESS:
        return FFXM_SURFACE_FORMAT_R8G8B8A8_TYPELESS;
    case DXGI_FORMAT_R8G8B8A8_UNORM:
        return FFXM_SURFACE_FORMAT_R8G8B8A8_UNORM;
    case DXGI_FORMAT_R8G8B8A8_SNORM:
        return FFXM_SURFACE_FORMAT_R8G8B8A8_SNORM;
    case DXGI_FORMAT_R8G8B8A8_UNORM_SRGB:
        return FFXM_SURFACE_FORMAT_R8G8B8A8_SRGB;
    case DXGI_FORMAT_R11G11B10_FLOAT:
        return FFXM_SURFACE_FORMAT_R11G11B10_FLOAT;
    case DXGI_FORMAT_R16G16_TYPELESS:
    case DXGI_FORMAT_R16G16_FLOAT:
        return FFXM_SURFACE_FORMAT_R16G16_FLOAT;
    case DXGI_FORMAT_R16G16_UINT:
        return FFXM_SURFACE_FORMAT_R16G16_UINT;
    case DXGI_FORMAT_R16_FLOAT:
        return FFXM_SURFACE_FORMAT_R16_FLOAT;
    case DXGI_FORMAT_R16_UINT:
        return FFXM_SURFACE_FORMAT_R16_UINT;
    case DXGI_FORMAT_R16_TYPELESS:
    case DXGI_FORMAT_D16_UNORM:
    case DXGI_FORMAT_R16_UNORM:
        return FFXM_SURFACE_FORMAT_R16_UNORM;
    case DXGI_FORMAT_R16_SNORM:
        return FFXM_SURFACE_FORMAT_R16_SNORM;
    case DXGI_FORMAT_R8_TYPELESS:
    case DXGI_FORMAT_R8_UNORM:
        return FFXM_SURFACE_FORMAT_R8_UNORM;
    case DXGI_FORMAT_R8_SNORM:
        return FFXM_SURFACE_FORMAT_R8_SNORM;
    case DXGI_FORMAT_R8G8_TYPELESS:
    case DXGI_FORMAT_R8G8_UNORM:
        return FFXM_SURFACE_FORMAT_R8G8_UNORM;
    case DXGI_FORMAT_R32_TYPELESS:
    case DXGI_FORMAT_D32_FLOAT:
    case DXGI_FORMAT_R32_FLOAT:
    case DXGI_FORMAT_R24G8_TYPELESS:
    case DXGI_FORMAT_D24_UNORM_S8_UINT:
    case DXGI_FORMAT_R24_UNORM_X8_TYPELESS:
    case DXGI_FORMAT_R32G8X24_TYPELESS:
    case DXGI_FORMAT_D32_FLOAT_S8X24_UINT:
    case DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS:
        return FFXM_SURFACE_FORMAT_R32_FLOAT;
    default:
        // R10G10B10A2, B8G8R8A8 and the like, the host only reads the size of the game's resources
        return FFXM_SURFACE_FORMAT_UNKNOWN;
    }
}

bool IsUintFormat(DXGI_FORMAT format)
{
    switch (format)
    {
    case DXGI_FORMAT_R32G32B32A32_UINT:
    case DXGI_FORMAT_R32G32B32_UINT:
    case DXGI_FORMAT_R16G16B16A16_UINT:
    case DXGI_FORMAT_R32G32_UINT:
    case DXGI_FORMAT_R10G10B10A2_UINT:
    case DXGI_FORMAT_R8G8B8A8_UINT:
    case DXGI_FORMAT_R16G16_UINT:
    case DXGI_FORMAT_R32_UINT:
    case DXGI_FORMAT_R8G8_UINT:
    case DXGI_FORMAT_R16_UINT:
    case DXGI_FORMAT_R8_UINT:
        return true;
    default:
        return false;
    }
}

D3D12_RESOURCE_STATES ToD3D12State(FfxmResourceStates state)
{
    switch (state)
    {
    case FFXM_RESOURCE_STATE_UNORDERED_ACCESS:
        return D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    case FFXM_RESOURCE_STATE_COMPUTE_READ:
        return D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
    case FFXM_RESOURCE_STATE_PIXEL_READ:
        return D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
    case FFXM_RESOURCE_STATE_PIXEL_COMPUTE_READ:
        return D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
    case FFXM_RESOURCE_STATE_COPY_SRC:
        return D3D12_RESOURCE_STATE_COPY_SOURCE;
    case FFXM_RESOURCE_STATE_COPY_DEST:
        return D3D12_RESOURCE_STATE_COPY_DEST;
    case FFXM_RESOURCE_STATE_GENERIC_READ:
        return D3D12_RESOURCE_STATE_GENERIC_READ;
    case FFXM_RESOURCE_STATE_INDIRECT_ARGUMENT:
        return D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT;
    case FFXM_RESOURCE_STATE_PIXEL_WRITE:
        return D3D12_RESOURCE_STATE_RENDER_TARGET;
    default:
        return D3D12_RESOURCE_STATE_COMMON;
    }
}

//////////////////////////////////////////////////////////////////////////
// Barriers

void AddBarrier(Backend* backend, uint32_t index, D3D12_RESOURCE_STATES newState)
{
    Resource& res = backend->resources[index];

    // Upload heap resources stay in GENERIC_READ
    if (res.resource == nullptr || res.isUploadBuffer)
        return;

    if (res.currentState == newState)
    {
        // Orders the writes of the previous job before this one
        if (newState == D3D12_RESOURCE_STATE_UNORDERED_ACCESS)
        {
            D3D12_RESOURCE_BARRIER barrier = {};
            barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
            barrier.UAV.pResource = res.resource;
            backend->barriers.push_back(barrier);
        }

        return;
    }

    D3D12_RESOURCE_BARRIER barrier = {};
    barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    barrier.Transition.pResource = res.resource;
    barrier.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    barrier.Transition.StateBefore = res.currentState;
    barrier.Transition.StateAfter = newState;
    backend->barriers.push_back(barrier);

    res.currentState = newState;
}

void FlushBarriers(Backend* backend, ID3D12GraphicsCommandList* commandList)
{
    if (backend->barriers.empty())
        return;

    commandList->ResourceBarrier((UINT) backend->barriers.size(), backend->barriers.data());
    backend->barriers.clear();
}

//////////////////////////////////////////////////////////////////////////
// Descriptors

D3D12_CPU_DESCRIPTOR_HANDLE CpuHandle(ID3D12DescriptorHeap* heap, UINT increment, uint32_t index)
{
    D3D12_CPU_DESCRIPTOR_HANDLE handle = heap->GetCPUDescriptorHandleForHeapStart();
    handle.ptr += (SIZE_T) index * increment;
    return handle;
}

D3D12_GPU_DESCRIPTOR_HANDLE GpuHandle(ID3D12DescriptorHeap* heap, UINT increment, uint32_t index)
{
    D3D12_GPU_DESCRIPTOR_HANDLE handle = heap->GetGPUDescriptorHandleForHeapStart();
    handle.ptr += (UINT64) index * increment;
    return handle;
}

uint32_t AllocateGpuDescriptors(Backend* backend, uint32_t count)
{
    if (backend->gpuHeapNext + count > kGpuHeapSize)
        backend->gpuHeapNext = 0;

    uint32_t index = backend->gpuHeapNext;
    backend->gpuHeapNext += count;
    return index;
}

uint32_t AllocateCpuDescriptor(Backend* backend)
{
    // The first kDescriptorsPerJob hold the null descriptors
    if (backend->cpuHeapNext >= kCpuHeapSize)
        backend->cpuHeapNext = kDescriptorsPerJob;

    return backend->cpuHeapNext++;
}

uint32_t AllocateRtvs(Backend* backend, uint32_t count)
{
    if (backend->rtvHeapNext + count > kRtvHeapSize)
        backend->rtvHeapNext = 0;

    uint32_t index = backend->rtvHeapNext;
    backend->rtvHeapNext += count;
    return index;
}

bool IsDepthResource(const D3D12_RESOURCE_DESC& desc)
{
    return (desc.Flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL) != 0;
}

void CreateSrv(Backend* backend, ID3D12Resource* resource, D3D12_CPU_DESCRIPTOR_HANDLE handle)
{
    D3D12_SHADER_RESOURCE_VIEW_DESC srvDesc = {};
    srvDesc.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;

    if (resource == nullptr)
    {
        srvDesc.Format = DXGI_FORMAT_R32_FLOAT;
        srvDesc.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
        srvDesc.Texture2D.MipLevels = 1;
        backend->device->CreateShaderResourceView(nullptr, &srvDesc, handle);
        return;
    }

    const D3D12_RESOURCE_DESC desc = resource->GetDesc();
    srvDesc.Format = ffxmDX12SrvFormat(desc.Format, IsDepthResource(desc));

    if (desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE1D)
    {
        srvDesc.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE1D;
        srvDesc.Texture1D.MipLevels = desc.MipLevels;
    }
    else
    {
        srvDesc.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
        srvDesc.Texture2D.MipLevels = desc.MipLevels;
    }

    backend->device->CreateShaderResourceView(resource, &srvDesc, handle);
}

void CreateUav(Backend* backend, ID3D12Resource* resource, uint32_t mip, D3D12_CPU_DESCRIPTOR_HANDLE handle)
{
    D3D12_UNORDERED_ACCESS_VIEW_DESC uavDesc = {};

    if (resource == nullptr)
    {
        uavDesc.Format = DXGI_FORMAT_R32_FLOAT;
        uavDesc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
        backend->device->CreateUnorderedAccessView(nullptr, nullptr, &uavDesc, handle);
        return;
    }

    const D3D12_RESOURCE_DESC desc = resource->GetDesc();
    uavDesc.Format = ffxmDX12UavFormat(desc.Format);

    if (desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE1D)
    {
        uavDesc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE1D;
        uavDesc.Texture1D.MipSlice = mip;
    }
    else
    {
        uavDesc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
        uavDesc.Texture2D.MipSlice = mip;
    }

    backend->device->CreateUnorderedAccessView(resource, nullptr, &uavDesc, handle);
}

void CreateRtv(Backend* backend, ID3D12Resource* resource, D3D12_CPU_DESCRIPTOR_HANDLE handle)
{
    const D3D12_RESOURCE_DESC desc = resource->GetDesc();

    D3D12_RENDER_TARGET_VIEW_DESC rtvDesc = {};
    rtvDesc.Format = ffxmDX12RtvFormat(desc.Format);
    rtvDesc.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE2D;
    rtvDesc.Texture2D.MipSlice = 0;

    backend->device->CreateRenderTargetView(resource, &rtvDesc, handle);
}

// Fills a job's 16 SRV and 16 UAV slots, null descriptors where nothing is bound
uint32_t PrepareDescriptorTables(Backend* backend, const FfxmPipelineState& pipeline,
                                 const FfxmResourceInternal* srvTextures, const FfxmResourceInternal* uavTextures,
                                 const uint32_t* uavTextureMips)
{
    const uint32_t base = AllocateGpuDescriptors(backend, kDescriptorsPerJob);

    backend->device->CopyDescriptorsSimple(kDescriptorsPerJob, CpuHandle(backend->gpuHeap, backend->csuIncrement, base),
                                           CpuHandle(backend->cpuHeap, backend->csuIncrement, 0),
                                           D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);

    for (uint32_t i = 0; i < pipeline.srvTextureCount; ++i)
    {
        const uint32_t slot = pipeline.srvTextureBindings[i].slotIndex;
        if (slot >= kTableSize)
            continue;

        ID3D12Resource* resource = backend->resources[srvTextures[i].internalIndex].resource;
        CreateSrv(backend, resource, CpuHandle(backend->gpuHeap, backend->csuIncrement, base + slot));
    }

    for (uint32_t i = 0; i < pipeline.uavTextureCount; ++i)
    {
        const uint32_t slot = pipeline.uavTextureBindings[i].slotIndex;
        if (slot >= kTableSize)
            continue;

        ID3D12Resource* resource = backend->resources[uavTextures[i].internalIndex].resource;
        CreateUav(backend, resource, uavTextureMips[i],
                  CpuHandle(backend->gpuHeap, backend->csuIncrement, base + kTableSize + slot));
    }

    return base;
}

//////////////////////////////////////////////////////////////////////////
// Constants

D3D12_GPU_VIRTUAL_ADDRESS PushConstants(Backend* backend, const FfxmConstantBuffer& cb)
{
    const uint64_t size = std::max<uint64_t>(cb.num32BitEntries * sizeof(uint32_t), 16);
    const uint64_t alignedSize = (size + D3D12_CONSTANT_BUFFER_DATA_PLACEMENT_ALIGNMENT - 1) &
                                 ~(uint64_t) (D3D12_CONSTANT_BUFFER_DATA_PLACEMENT_ALIGNMENT - 1);

    if (backend->constantRingOffset + alignedSize > kConstantRingSize)
        backend->constantRingOffset = 0;

    const uint64_t offset = backend->constantRingOffset;
    backend->constantRingOffset += alignedSize;

    memset(backend->constantRingCpu + offset, 0, (size_t) alignedSize);
    memcpy(backend->constantRingCpu + offset, cb.data, cb.num32BitEntries * sizeof(uint32_t));

    return backend->constantRingGpu + offset;
}

// Root CBVs of the job, the unused root parameter gets the first one so it is never stale
void SetConstants(Backend* backend, ID3D12GraphicsCommandList* commandList, const FfxmPipelineState& pipeline,
                  const FfxmConstantBuffer* cbs, bool graphics)
{
    D3D12_GPU_VIRTUAL_ADDRESS addresses[kMaxConstantBuffers] = {};

    for (uint32_t i = 0; i < pipeline.constCount && i < FFXM_MAX_NUM_CONST_BUFFERS; ++i)
    {
        const uint32_t slot = pipeline.constantBufferBindings[i].slotIndex;
        if (slot >= kMaxConstantBuffers)
            continue;

        addresses[slot] = PushConstants(backend, cbs[i]);
    }

    D3D12_GPU_VIRTUAL_ADDRESS fallback = addresses[0] != 0 ? addresses[0] : addresses[1];
    if (fallback == 0)
        fallback = backend->constantRingGpu;

    for (uint32_t slot = 0; slot < kMaxConstantBuffers; ++slot)
    {
        const D3D12_GPU_VIRTUAL_ADDRESS address = addresses[slot] != 0 ? addresses[slot] : fallback;

        if (graphics)
            commandList->SetGraphicsRootConstantBufferView(RootCbv0 + slot, address);
        else
            commandList->SetComputeRootConstantBufferView(RootCbv0 + slot, address);
    }
}

//////////////////////////////////////////////////////////////////////////
// Backend callbacks

FfxmUInt32 GetSDKVersionDX12(FfxmInterface*)
{
    return FFXM_SDK_MAKE_VERSION(FFXM_SDK_VERSION_MAJOR, FFXM_SDK_VERSION_MINOR, FFXM_SDK_VERSION_PATCH);
}

FfxmErrorCode GetDeviceCapabilitiesDX12(FfxmInterface* backendInterface, FfxmDeviceCapabilities* deviceCapabilities)
{
    Backend* backend = GetBackend(backendInterface);
    *deviceCapabilities = backend->capabilities;
    return FFXM_OK;
}

void QueryCapabilities(Backend* backend)
{
    FfxmDeviceCapabilities& caps = backend->capabilities;
    caps = {};
    caps.minimumSupportedShaderModel = FFXM_SHADER_MODEL_5_1;
    caps.waveLaneCountMin = 32;
    caps.waveLaneCountMax = 32;

    // Highest shader model the runtime and the device know about
    const D3D_SHADER_MODEL models[] = { (D3D_SHADER_MODEL) 0x67, (D3D_SHADER_MODEL) 0x66, (D3D_SHADER_MODEL) 0x65,
                                        (D3D_SHADER_MODEL) 0x64, (D3D_SHADER_MODEL) 0x63, (D3D_SHADER_MODEL) 0x62,
                                        (D3D_SHADER_MODEL) 0x61, (D3D_SHADER_MODEL) 0x60 };

    for (D3D_SHADER_MODEL model : models)
    {
        D3D12_FEATURE_DATA_SHADER_MODEL shaderModel = { model };

        if (SUCCEEDED(
                backend->device->CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL, &shaderModel, sizeof(shaderModel))))
        {
            switch ((int) shaderModel.HighestShaderModel)
            {
            case 0x67:
                caps.minimumSupportedShaderModel = FFXM_SHADER_MODEL_6_7;
                break;
            case 0x66:
                caps.minimumSupportedShaderModel = FFXM_SHADER_MODEL_6_6;
                break;
            case 0x65:
                caps.minimumSupportedShaderModel = FFXM_SHADER_MODEL_6_5;
                break;
            case 0x64:
                caps.minimumSupportedShaderModel = FFXM_SHADER_MODEL_6_4;
                break;
            case 0x63:
                caps.minimumSupportedShaderModel = FFXM_SHADER_MODEL_6_3;
                break;
            case 0x62:
                caps.minimumSupportedShaderModel = FFXM_SHADER_MODEL_6_2;
                break;
            case 0x61:
                caps.minimumSupportedShaderModel = FFXM_SHADER_MODEL_6_1;
                break;
            case 0x60:
                caps.minimumSupportedShaderModel = FFXM_SHADER_MODEL_6_0;
                break;
            default:
                break;
            }

            break;
        }
    }

    D3D12_FEATURE_DATA_D3D12_OPTIONS1 options1 = {};
    if (SUCCEEDED(backend->device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS1, &options1, sizeof(options1))))
    {
        caps.waveLaneCountMin = options1.WaveLaneCountMin;
        caps.waveLaneCountMax = options1.WaveLaneCountMax;
    }

    D3D12_FEATURE_DATA_D3D12_OPTIONS4 options4 = {};
    if (SUCCEEDED(backend->device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS4, &options4, sizeof(options4))))
        caps.fp16Supported = options4.Native16BitShaderOpsSupported != FALSE;
}

bool CreateRootSignature(Backend* backend)
{
    D3D12_DESCRIPTOR_RANGE ranges[2] = {};
    ranges[0].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
    ranges[0].NumDescriptors = kTableSize;
    ranges[0].BaseShaderRegister = 0;
    ranges[0].OffsetInDescriptorsFromTableStart = 0;

    ranges[1].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_UAV;
    ranges[1].NumDescriptors = kTableSize;
    ranges[1].BaseShaderRegister = 0;
    ranges[1].OffsetInDescriptorsFromTableStart = 0;

    D3D12_ROOT_PARAMETER parameters[RootParameterCount] = {};

    parameters[RootSrvTable].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    parameters[RootSrvTable].DescriptorTable.NumDescriptorRanges = 1;
    parameters[RootSrvTable].DescriptorTable.pDescriptorRanges = &ranges[0];
    parameters[RootSrvTable].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

    parameters[RootUavTable].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    parameters[RootUavTable].DescriptorTable.NumDescriptorRanges = 1;
    parameters[RootUavTable].DescriptorTable.pDescriptorRanges = &ranges[1];
    parameters[RootUavTable].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

    for (uint32_t i = 0; i < kMaxConstantBuffers; ++i)
    {
        parameters[RootCbv0 + i].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;
        parameters[RootCbv0 + i].Descriptor.ShaderRegister = i;
        parameters[RootCbv0 + i].Descriptor.RegisterSpace = 0;
        parameters[RootCbv0 + i].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
    }

    // s0 point clamp, s1 linear clamp, as declared by ffxm_fsr2_callbacks_hlsl.h
    D3D12_STATIC_SAMPLER_DESC samplers[2] = {};
    for (uint32_t i = 0; i < 2; ++i)
    {
        samplers[i].Filter = i == 0 ? D3D12_FILTER_MIN_MAG_MIP_POINT : D3D12_FILTER_MIN_MAG_MIP_LINEAR;
        samplers[i].AddressU = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
        samplers[i].AddressV = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
        samplers[i].AddressW = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
        samplers[i].MipLODBias = 0.0f;
        samplers[i].MaxAnisotropy = 1;
        samplers[i].ComparisonFunc = D3D12_COMPARISON_FUNC_NEVER;
        samplers[i].BorderColor = D3D12_STATIC_BORDER_COLOR_TRANSPARENT_BLACK;
        samplers[i].MinLOD = 0.0f;
        samplers[i].MaxLOD = D3D12_FLOAT32_MAX;
        samplers[i].ShaderRegister = i;
        samplers[i].RegisterSpace = 0;
        samplers[i].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
    }

    D3D12_ROOT_SIGNATURE_DESC desc = {};
    desc.NumParameters = RootParameterCount;
    desc.pParameters = parameters;
    desc.NumStaticSamplers = 2;
    desc.pStaticSamplers = samplers;
    desc.Flags = D3D12_ROOT_SIGNATURE_FLAG_NONE;

    ID3DBlob* blob = nullptr;
    ID3DBlob* errors = nullptr;
    HRESULT hr = D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &blob, &errors);

    if (errors != nullptr)
        errors->Release();

    if (FAILED(hr) || blob == nullptr)
        return false;

    hr = backend->device->CreateRootSignature(0, blob->GetBufferPointer(), blob->GetBufferSize(),
                                              IID_PPV_ARGS(&backend->rootSignature));
    blob->Release();

    return SUCCEEDED(hr);
}

bool CreateHeaps(Backend* backend)
{
    backend->csuIncrement = backend->device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    backend->rtvIncrement = backend->device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV);

    D3D12_DESCRIPTOR_HEAP_DESC desc = {};
    desc.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
    desc.NumDescriptors = kGpuHeapSize;
    desc.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;

    if (FAILED(backend->device->CreateDescriptorHeap(&desc, IID_PPV_ARGS(&backend->gpuHeap))))
        return false;

    desc.NumDescriptors = kCpuHeapSize;
    desc.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_NONE;

    if (FAILED(backend->device->CreateDescriptorHeap(&desc, IID_PPV_ARGS(&backend->cpuHeap))))
        return false;

    desc.Type = D3D12_DESCRIPTOR_HEAP_TYPE_RTV;
    desc.NumDescriptors = kRtvHeapSize;

    if (FAILED(backend->device->CreateDescriptorHeap(&desc, IID_PPV_ARGS(&backend->rtvHeap))))
        return false;

    // The null descriptors every job starts from
    for (uint32_t i = 0; i < kTableSize; ++i)
    {
        CreateSrv(backend, nullptr, CpuHandle(backend->cpuHeap, backend->csuIncrement, i));
        CreateUav(backend, nullptr, 0, CpuHandle(backend->cpuHeap, backend->csuIncrement, kTableSize + i));
    }

    return true;
}

bool CreateConstantRing(Backend* backend)
{
    D3D12_HEAP_PROPERTIES heapProps = {};
    heapProps.Type = D3D12_HEAP_TYPE_UPLOAD;

    D3D12_RESOURCE_DESC desc = {};
    desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    desc.Width = kConstantRingSize;
    desc.Height = 1;
    desc.DepthOrArraySize = 1;
    desc.MipLevels = 1;
    desc.Format = DXGI_FORMAT_UNKNOWN;
    desc.SampleDesc.Count = 1;
    desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;

    if (FAILED(backend->device->CreateCommittedResource(&heapProps, D3D12_HEAP_FLAG_NONE, &desc,
                                                        D3D12_RESOURCE_STATE_GENERIC_READ, nullptr,
                                                        IID_PPV_ARGS(&backend->constantRing))))
    {
        return false;
    }

    D3D12_RANGE readRange = { 0, 0 };
    if (FAILED(backend->constantRing->Map(0, &readRange, reinterpret_cast<void**>(&backend->constantRingCpu))))
        return false;

    backend->constantRingGpu = backend->constantRing->GetGPUVirtualAddress();
    backend->constantRingOffset = 0;
    return true;
}

void ReleaseDeviceObjects(Backend* backend)
{
    for (uint32_t i = 0; i < kMaxResources; ++i)
    {
        Resource& res = backend->resources[i];
        if (res.owned)
            SafeRelease(res.resource);

        res = Resource {};
    }

    backend->nextStatic = 1;
    backend->nextDynamic = kMaxResources - 1;

    if (backend->constantRing != nullptr && backend->constantRingCpu != nullptr)
        backend->constantRing->Unmap(0, nullptr);

    backend->constantRingCpu = nullptr;
    SafeRelease(backend->constantRing);
    SafeRelease(backend->gpuHeap);
    SafeRelease(backend->cpuHeap);
    SafeRelease(backend->rtvHeap);
    SafeRelease(backend->rootSignature);

    backend->jobs.reset();
    backend->jobCount = 0;
    backend->barriers.clear();
}

FfxmErrorCode CreateBackendContextDX12(FfxmInterface* backendInterface, FfxmUInt32* effectContextId)
{
    Backend* backend = GetBackend(backendInterface);

    // One context per backend
    if (backend->contextActive)
        return FFXM_ERROR_BACKEND_API_ERROR;

    QueryCapabilities(backend);

    // The shaders use 16-bit types, compiled for shader model 6.2
    if (backend->capabilities.minimumSupportedShaderModel < FFXM_SHADER_MODEL_6_2 ||
        !backend->capabilities.fp16Supported)
    {
        return FFXM_ERROR_BACKEND_API_ERROR;
    }

    backend->jobs.reset(new (std::nothrow) FfxmGpuJobDescription[FFXM_MAX_GPU_JOBS]);
    if (!backend->jobs)
        return FFXM_ERROR_OUT_OF_MEMORY;

    backend->jobCount = 0;
    backend->barriers.reserve(FFXM_MAX_BARRIERS * 4);

    if (!CreateRootSignature(backend) || !CreateHeaps(backend) || !CreateConstantRing(backend))
    {
        ReleaseDeviceObjects(backend);
        return FFXM_ERROR_BACKEND_API_ERROR;
    }

    // Index 0 is the null resource
    backend->resources[0] = Resource {};
    backend->nextStatic = 1;
    backend->nextDynamic = kMaxResources - 1;

    backend->contextActive = true;
    *effectContextId = 0;

    return FFXM_OK;
}

FfxmErrorCode DestroyBackendContextDX12(FfxmInterface* backendInterface, FfxmUInt32)
{
    Backend* backend = GetBackend(backendInterface);

    ReleaseDeviceObjects(backend);
    backend->contextActive = false;

    return FFXM_OK;
}

FfxmErrorCode CreateResourceDX12(FfxmInterface* backendInterface, const FfxmCreateResourceDescription* createDesc,
                                 FfxmUInt32, FfxmResourceInternal* outResource)
{
    Backend* backend = GetBackend(backendInterface);

    if (backend->nextStatic >= backend->nextDynamic)
        return FFXM_ERROR_OUT_OF_MEMORY;

    const uint32_t index = backend->nextStatic++;
    outResource->internalIndex = (int32_t) index;

    Resource& res = backend->resources[index];
    res = Resource {};
    res.owned = true;
    res.description = createDesc->resourceDescription;

    D3D12_HEAP_PROPERTIES heapProps = {};
    D3D12_RESOURCE_DESC desc = {};
    desc.SampleDesc.Count = 1;

    D3D12_RESOURCE_STATES initialState = ToD3D12State(createDesc->initalState);

    if (createDesc->resourceDescription.type == FFXM_RESOURCE_TYPE_BUFFER)
    {
        heapProps.Type =
            createDesc->heapType == FFXM_HEAP_TYPE_UPLOAD ? D3D12_HEAP_TYPE_UPLOAD : D3D12_HEAP_TYPE_DEFAULT;

        desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
        desc.Width = createDesc->resourceDescription.size;
        desc.Height = 1;
        desc.DepthOrArraySize = 1;
        desc.MipLevels = 1;
        desc.Format = DXGI_FORMAT_UNKNOWN;
        desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;

        if (createDesc->resourceDescription.usage & FFXM_RESOURCE_USAGE_UAV)
            desc.Flags |= D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;

        if (heapProps.Type == D3D12_HEAP_TYPE_UPLOAD)
        {
            initialState = D3D12_RESOURCE_STATE_GENERIC_READ;
            res.isUploadBuffer = true;
        }
    }
    else
    {
        heapProps.Type = D3D12_HEAP_TYPE_DEFAULT;

        const FfxmResourceDescription& rd = createDesc->resourceDescription;
        uint32_t mipCount = rd.mipCount;

        if (mipCount == 0)
        {
            const uint32_t largest = std::max(rd.width, rd.height);
            mipCount = 1 + (uint32_t) std::floor(std::log2((double) std::max(largest, 1u)));
        }

        res.description.mipCount = mipCount;

        desc.Dimension = rd.type == FFXM_RESOURCE_TYPE_TEXTURE1D ? D3D12_RESOURCE_DIMENSION_TEXTURE1D
                                                                  : D3D12_RESOURCE_DIMENSION_TEXTURE2D;
        desc.Width = std::max(rd.width, 1u);
        desc.Height = rd.type == FFXM_RESOURCE_TYPE_TEXTURE1D ? 1 : std::max(rd.height, 1u);
        desc.DepthOrArraySize = 1;
        desc.MipLevels = (UINT16) mipCount;
        desc.Format = ToDxgiFormat(rd.format);
        desc.Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN;

        if (rd.usage & FFXM_RESOURCE_USAGE_UAV)
            desc.Flags |= D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;

        if (rd.usage & FFXM_RESOURCE_USAGE_RENDERTARGET)
            desc.Flags |= D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;

        if (desc.Format == DXGI_FORMAT_UNKNOWN)
            return FFXM_ERROR_INVALID_ENUM;

        // The init data is copied in
        if (createDesc->initData != nullptr)
            initialState = D3D12_RESOURCE_STATE_COPY_DEST;
    }

    if (FAILED(backend->device->CreateCommittedResource(&heapProps, D3D12_HEAP_FLAG_NONE, &desc, initialState, nullptr,
                                                        IID_PPV_ARGS(&res.resource))))
    {
        res = Resource {};
        return FFXM_ERROR_BACKEND_API_ERROR;
    }

    if (createDesc->name != nullptr)
        res.resource->SetName(createDesc->name);

    res.initialState = initialState;
    res.currentState = initialState;
    res.ffxmState = createDesc->initData != nullptr ? FFXM_RESOURCE_STATE_COPY_DEST : createDesc->initalState;

    if (createDesc->initData == nullptr || createDesc->initDataSize == 0)
        return FFXM_OK;

    // Upload buffers write straight into their memory
    if (res.isUploadBuffer)
    {
        void* mapped = nullptr;
        D3D12_RANGE readRange = { 0, 0 };

        if (FAILED(res.resource->Map(0, &readRange, &mapped)))
            return FFXM_ERROR_BACKEND_API_ERROR;

        memcpy(mapped, createDesc->initData,
               std::min<size_t>(createDesc->initDataSize, createDesc->resourceDescription.size));
        res.resource->Unmap(0, nullptr);
        return FFXM_OK;
    }

    // Textures get an upload buffer in the next slot, ffxmSafeReleaseCopyResource frees it from there
    if (backend->nextStatic >= backend->nextDynamic)
        return FFXM_ERROR_OUT_OF_MEMORY;

    const uint32_t uploadIndex = backend->nextStatic++;
    Resource& upload = backend->resources[uploadIndex];
    upload = Resource {};
    upload.owned = true;
    upload.isUploadBuffer = true;

    UINT numRows = 0;
    UINT64 rowSize = 0;
    UINT64 totalSize = 0;
    backend->device->GetCopyableFootprints(&desc, 0, 1, 0, &upload.footprint, &numRows, &rowSize, &totalSize);

    D3D12_HEAP_PROPERTIES uploadHeap = {};
    uploadHeap.Type = D3D12_HEAP_TYPE_UPLOAD;

    D3D12_RESOURCE_DESC uploadDesc = {};
    uploadDesc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    uploadDesc.Width = totalSize;
    uploadDesc.Height = 1;
    uploadDesc.DepthOrArraySize = 1;
    uploadDesc.MipLevels = 1;
    uploadDesc.Format = DXGI_FORMAT_UNKNOWN;
    uploadDesc.SampleDesc.Count = 1;
    uploadDesc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;

    if (FAILED(backend->device->CreateCommittedResource(&uploadHeap, D3D12_HEAP_FLAG_NONE, &uploadDesc,
                                                        D3D12_RESOURCE_STATE_GENERIC_READ, nullptr,
                                                        IID_PPV_ARGS(&upload.resource))))
    {
        upload = Resource {};
        return FFXM_ERROR_BACKEND_API_ERROR;
    }

    upload.initialState = D3D12_RESOURCE_STATE_GENERIC_READ;
    upload.currentState = D3D12_RESOURCE_STATE_GENERIC_READ;
    upload.ffxmState = FFXM_RESOURCE_STATE_GENERIC_READ;
    upload.description.type = FFXM_RESOURCE_TYPE_BUFFER;
    upload.description.size = (uint32_t) totalSize;

    uint8_t* mapped = nullptr;
    D3D12_RANGE readRange = { 0, 0 };

    if (FAILED(upload.resource->Map(0, &readRange, reinterpret_cast<void**>(&mapped))))
        return FFXM_ERROR_BACKEND_API_ERROR;

    // The init data rows are packed, the footprint's are aligned
    const uint8_t* src = static_cast<const uint8_t*>(createDesc->initData);
    size_t remaining = createDesc->initDataSize;

    for (UINT row = 0; row < numRows && remaining > 0; ++row)
    {
        const size_t copySize = std::min<size_t>((size_t) rowSize, remaining);
        memcpy(mapped + upload.footprint.Offset + (size_t) row * upload.footprint.Footprint.RowPitch, src, copySize);
        src += copySize;
        remaining -= copySize;
    }

    upload.resource->Unmap(0, nullptr);

    FfxmGpuJobDescription copyJob = {};
    copyJob.jobType = FFXM_GPU_JOB_COPY;
    copyJob.copyJobDescriptor.src.internalIndex = (int32_t) uploadIndex;
    copyJob.copyJobDescriptor.dst = *outResource;

    return backendInterface->fpScheduleGpuJob(backendInterface, &copyJob);
}

FfxmErrorCode DestroyResourceDX12(FfxmInterface* backendInterface, FfxmResourceInternal resource)
{
    Backend* backend = GetBackend(backendInterface);

    // The host releases aliases and null entries too
    if (resource.internalIndex <= 0 || resource.internalIndex >= (int32_t) kMaxResources)
        return FFXM_OK;

    Resource& res = backend->resources[resource.internalIndex];

    if (res.owned)
    {
        SafeRelease(res.resource);
        res = Resource {};
    }

    return FFXM_OK;
}

FfxmErrorCode RegisterResourceDX12(FfxmInterface* backendInterface, const FfxmResource* inResource, FfxmUInt32,
                                   FfxmResourceInternal* outResource)
{
    Backend* backend = GetBackend(backendInterface);

    if (inResource->resource == nullptr)
    {
        outResource->internalIndex = 0;
        return FFXM_OK;
    }

    // The same game resource can come in twice (a mask used as reactive and transparency), one entry keeps its
    // state tracking right
    for (uint32_t index = backend->nextDynamic + 1; index < kMaxResources; ++index)
    {
        if (backend->resources[index].resource == inResource->resource)
        {
            outResource->internalIndex = (int32_t) index;
            return FFXM_OK;
        }
    }

    if (backend->nextDynamic <= backend->nextStatic)
        return FFXM_ERROR_OUT_OF_MEMORY;

    const uint32_t index = backend->nextDynamic--;
    outResource->internalIndex = (int32_t) index;

    Resource& res = backend->resources[index];
    res = Resource {};
    res.resource = static_cast<ID3D12Resource*>(inResource->resource);
    res.owned = false;
    res.description = inResource->description;
    res.ffxmState = inResource->state;
    res.initialState = ToD3D12State(inResource->state);
    res.currentState = res.initialState;

    return FFXM_OK;
}

FfxmResource GetResourceDX12(FfxmInterface* backendInterface, FfxmResourceInternal inResource)
{
    Backend* backend = GetBackend(backendInterface);

    FfxmResource resource = {};

    if (inResource.internalIndex < 0 || inResource.internalIndex >= (int32_t) kMaxResources)
        return resource;

    const Resource& res = backend->resources[inResource.internalIndex];
    resource.resource = res.resource;
    resource.description = res.description;
    resource.state = res.ffxmState;

    return resource;
}

FfxmErrorCode UnregisterResourcesDX12(FfxmInterface* backendInterface, FfxmCommandList commandList, FfxmUInt32)
{
    Backend* backend = GetBackend(backendInterface);
    auto* cmdList = static_cast<ID3D12GraphicsCommandList*>(commandList);

    // The game's resources go back to the states they came in
    for (uint32_t index = backend->nextDynamic + 1; index < kMaxResources; ++index)
    {
        Resource& res = backend->resources[index];

        if (res.resource != nullptr && !res.owned && res.currentState != res.initialState)
        {
            D3D12_RESOURCE_BARRIER barrier = {};
            barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
            barrier.Transition.pResource = res.resource;
            barrier.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
            barrier.Transition.StateBefore = res.currentState;
            barrier.Transition.StateAfter = res.initialState;
            backend->barriers.push_back(barrier);
        }

        res = Resource {};
    }

    if (cmdList != nullptr)
        FlushBarriers(backend, cmdList);
    else
        backend->barriers.clear();

    backend->nextDynamic = kMaxResources - 1;

    return FFXM_OK;
}

FfxmResourceDescription GetResourceDescriptionDX12(FfxmInterface* backendInterface, FfxmResourceInternal resource)
{
    Backend* backend = GetBackend(backendInterface);

    if (resource.internalIndex < 0 || resource.internalIndex >= (int32_t) kMaxResources)
        return FfxmResourceDescription {};

    return backend->resources[resource.internalIndex].description;
}

void FillPipelineBindings(const FfxmShaderBlob& blob, FfxmPipelineState* outPipeline)
{
    auto copyName = [](wchar_t* dst, const char* src)
    {
        size_t i = 0;
        for (; src != nullptr && src[i] != '\0' && i < 63; ++i)
            dst[i] = (wchar_t) src[i];
        dst[i] = L'\0';
    };

    outPipeline->srvTextureCount = std::min<uint32_t>(blob.srvTextureCount, FFXM_MAX_NUM_SRVS);
    outPipeline->uavTextureCount = std::min<uint32_t>(blob.uavTextureCount, FFXM_MAX_NUM_UAVS);
    outPipeline->srvBufferCount = 0;
    outPipeline->uavBufferCount = 0;
    outPipeline->constCount = std::min<uint32_t>(blob.cbvCount, FFXM_MAX_NUM_CONST_BUFFERS);
    outPipeline->rtCount = std::min<uint32_t>(blob.rtTextureCount, FFXM_MAX_NUM_RTS);
    outPipeline->descriptorSetCount = 1;

    for (uint32_t i = 0; i < outPipeline->srvTextureCount; ++i)
    {
        outPipeline->srvTextureBindings[i].slotIndex = blob.boundSRVTextures[i];
        outPipeline->srvTextureBindings[i].bindCount = blob.boundSRVTextureCounts[i];
        outPipeline->srvTextureBindings[i].bindSet = 0;
        copyName(outPipeline->srvTextureBindings[i].name, blob.boundSRVTextureNames[i]);
    }

    for (uint32_t i = 0; i < outPipeline->uavTextureCount; ++i)
    {
        outPipeline->uavTextureBindings[i].slotIndex = blob.boundUAVTextures[i];
        outPipeline->uavTextureBindings[i].bindCount = blob.boundUAVTextureCounts[i];
        outPipeline->uavTextureBindings[i].bindSet = 0;
        copyName(outPipeline->uavTextureBindings[i].name, blob.boundUAVTextureNames[i]);
    }

    for (uint32_t i = 0; i < outPipeline->constCount; ++i)
    {
        outPipeline->constantBufferBindings[i].slotIndex = blob.boundConstantBuffers[i];
        outPipeline->constantBufferBindings[i].bindCount = blob.boundConstantBufferCounts[i];
        outPipeline->constantBufferBindings[i].bindSet = 0;
        copyName(outPipeline->constantBufferBindings[i].name, blob.boundConstantBufferNames[i]);
    }

    for (uint32_t i = 0; i < outPipeline->rtCount; ++i)
    {
        outPipeline->rtBindings[i].slotIndex = blob.boundRTTextures[i];
        outPipeline->rtBindings[i].bindCount = 1;
        outPipeline->rtBindings[i].bindSet = 0;
        copyName(outPipeline->rtBindings[i].name, blob.boundRTTextureNames[i]);
    }
}

FfxmErrorCode CreateComputePipelineDX12(FfxmInterface* backendInterface, FfxmEffect effect, FfxmPass pass,
                                        FfxmShaderQuality, FfxmUInt32 permutationOptions,
                                        const FfxmPipelineDescription* pipelineDescription, FfxmUInt32,
                                        FfxmPipelineState* outPipeline)
{
    Backend* backend = GetBackend(backendInterface);

    FfxmShaderBlob blob = {};
    FfxmErrorCode error = ffxmGetPermutationBlobByIndexDX12(effect, pass, permutationOptions, &blob);
    if (error != FFXM_OK || blob.data == nullptr || blob.size == 0)
        return FFXM_ERROR_BACKEND_API_ERROR;

    auto* pipeline = new (std::nothrow) Pipeline();
    if (pipeline == nullptr)
        return FFXM_ERROR_OUT_OF_MEMORY;

    pipeline->graphics = false;
    wcsncpy(pipeline->name, pipelineDescription->name, 63);

    D3D12_COMPUTE_PIPELINE_STATE_DESC psoDesc = {};
    psoDesc.pRootSignature = backend->rootSignature;
    psoDesc.CS.pShaderBytecode = blob.data;
    psoDesc.CS.BytecodeLength = blob.size;

    if (FAILED(backend->device->CreateComputePipelineState(&psoDesc, IID_PPV_ARGS(&pipeline->computePso))))
    {
        delete pipeline;
        return FFXM_ERROR_BACKEND_API_ERROR;
    }

    pipeline->computePso->SetName(pipelineDescription->name);

    FillPipelineBindings(blob, outPipeline);
    outPipeline->rtCount = 0;
    outPipeline->rootSignature = backend->rootSignature;
    outPipeline->cmdSignature = nullptr;
    outPipeline->pipeline = pipeline;

    return FFXM_OK;
}

FfxmErrorCode CreateGraphicsPipelineDX12(FfxmInterface* backendInterface, FfxmEffect effect, FfxmPass pass,
                                         FfxmShaderQuality, FfxmUInt32 permutationOptions,
                                         const FfxmPipelineDescription* pipelineDescription, FfxmUInt32,
                                         FfxmPipelineState* outPipeline)
{
    Backend* backend = GetBackend(backendInterface);

    FfxmShaderBlob blob = {};
    FfxmShaderBlob vertexBlob = {};
    FfxmErrorCode error = ffxmGetPermutationBlobByIndexDX12(effect, pass, permutationOptions, &blob, &vertexBlob);
    if (error != FFXM_OK || blob.data == nullptr || blob.size == 0 || vertexBlob.data == nullptr ||
        vertexBlob.size == 0)
    {
        return FFXM_ERROR_BACKEND_API_ERROR;
    }

    auto* pipeline = new (std::nothrow) Pipeline();
    if (pipeline == nullptr)
        return FFXM_ERROR_OUT_OF_MEMORY;

    pipeline->graphics = true;
    pipeline->vsData = vertexBlob.data;
    pipeline->vsSize = vertexBlob.size;
    pipeline->psData = blob.data;
    pipeline->psSize = blob.size;
    wcsncpy(pipeline->name, pipelineDescription->name, 63);

    FillPipelineBindings(blob, outPipeline);
    outPipeline->rootSignature = backend->rootSignature;
    outPipeline->cmdSignature = nullptr;
    outPipeline->pipeline = pipeline;

    return FFXM_OK;
}

FfxmErrorCode DestroyPipelineDX12(FfxmInterface*, FfxmPipelineState* pipelineState, FfxmUInt32)
{
    if (pipelineState == nullptr)
        return FFXM_OK;

    auto* pipeline = static_cast<Pipeline*>(pipelineState->pipeline);

    if (pipeline != nullptr)
    {
        SafeRelease(pipeline->computePso);

        for (uint32_t i = 0; i < pipeline->graphicsPsoCount; ++i)
            SafeRelease(pipeline->graphicsPsos[i].pso);

        delete pipeline;
    }

    pipelineState->pipeline = nullptr;
    pipelineState->rootSignature = nullptr;

    return FFXM_OK;
}

ID3D12PipelineState* GetGraphicsPso(Backend* backend, Pipeline* pipeline, const DXGI_FORMAT* formats,
                                    uint32_t rtCount)
{
    for (uint32_t i = 0; i < pipeline->graphicsPsoCount; ++i)
    {
        GraphicsPso& cached = pipeline->graphicsPsos[i];

        if (cached.rtCount == rtCount && memcmp(cached.formats, formats, sizeof(DXGI_FORMAT) * rtCount) == 0)
            return cached.pso;
    }

    D3D12_GRAPHICS_PIPELINE_STATE_DESC psoDesc = {};
    psoDesc.pRootSignature = backend->rootSignature;
    psoDesc.VS.pShaderBytecode = pipeline->vsData;
    psoDesc.VS.BytecodeLength = pipeline->vsSize;
    psoDesc.PS.pShaderBytecode = pipeline->psData;
    psoDesc.PS.BytecodeLength = pipeline->psSize;

    psoDesc.BlendState.AlphaToCoverageEnable = FALSE;
    psoDesc.BlendState.IndependentBlendEnable = FALSE;
    for (uint32_t i = 0; i < D3D12_SIMULTANEOUS_RENDER_TARGET_COUNT; ++i)
    {
        psoDesc.BlendState.RenderTarget[i].BlendEnable = FALSE;
        psoDesc.BlendState.RenderTarget[i].LogicOpEnable = FALSE;
        psoDesc.BlendState.RenderTarget[i].SrcBlend = D3D12_BLEND_ONE;
        psoDesc.BlendState.RenderTarget[i].DestBlend = D3D12_BLEND_ZERO;
        psoDesc.BlendState.RenderTarget[i].BlendOp = D3D12_BLEND_OP_ADD;
        psoDesc.BlendState.RenderTarget[i].SrcBlendAlpha = D3D12_BLEND_ONE;
        psoDesc.BlendState.RenderTarget[i].DestBlendAlpha = D3D12_BLEND_ZERO;
        psoDesc.BlendState.RenderTarget[i].BlendOpAlpha = D3D12_BLEND_OP_ADD;
        psoDesc.BlendState.RenderTarget[i].LogicOp = D3D12_LOGIC_OP_NOOP;
        psoDesc.BlendState.RenderTarget[i].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL;
    }

    psoDesc.SampleMask = UINT_MAX;

    psoDesc.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
    psoDesc.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
    psoDesc.RasterizerState.FrontCounterClockwise = FALSE;
    psoDesc.RasterizerState.DepthBias = 0;
    psoDesc.RasterizerState.DepthBiasClamp = 0.0f;
    psoDesc.RasterizerState.SlopeScaledDepthBias = 0.0f;
    psoDesc.RasterizerState.DepthClipEnable = TRUE;
    psoDesc.RasterizerState.MultisampleEnable = FALSE;
    psoDesc.RasterizerState.AntialiasedLineEnable = FALSE;
    psoDesc.RasterizerState.ForcedSampleCount = 0;
    psoDesc.RasterizerState.ConservativeRaster = D3D12_CONSERVATIVE_RASTERIZATION_MODE_OFF;

    psoDesc.DepthStencilState.DepthEnable = FALSE;
    psoDesc.DepthStencilState.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ZERO;
    psoDesc.DepthStencilState.DepthFunc = D3D12_COMPARISON_FUNC_ALWAYS;
    psoDesc.DepthStencilState.StencilEnable = FALSE;

    psoDesc.InputLayout.NumElements = 0;
    psoDesc.InputLayout.pInputElementDescs = nullptr;
    psoDesc.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
    psoDesc.NumRenderTargets = rtCount;

    for (uint32_t i = 0; i < rtCount; ++i)
        psoDesc.RTVFormats[i] = formats[i];

    psoDesc.DSVFormat = DXGI_FORMAT_UNKNOWN;
    psoDesc.SampleDesc.Count = 1;
    psoDesc.SampleDesc.Quality = 0;

    ID3D12PipelineState* pso = nullptr;
    if (FAILED(backend->device->CreateGraphicsPipelineState(&psoDesc, IID_PPV_ARGS(&pso))))
        return nullptr;

    pso->SetName(pipeline->name);

    // Keep the newest ones when full
    if (pipeline->graphicsPsoCount == kMaxGraphicsPsos)
    {
        SafeRelease(pipeline->graphicsPsos[0].pso);

        for (uint32_t i = 1; i < kMaxGraphicsPsos; ++i)
            pipeline->graphicsPsos[i - 1] = pipeline->graphicsPsos[i];

        pipeline->graphicsPsoCount--;
    }

    GraphicsPso& entry = pipeline->graphicsPsos[pipeline->graphicsPsoCount++];
    entry.rtCount = rtCount;
    memcpy(entry.formats, formats, sizeof(DXGI_FORMAT) * rtCount);
    entry.pso = pso;

    return pso;
}

FfxmErrorCode ScheduleGpuJobDX12(FfxmInterface* backendInterface, const FfxmGpuJobDescription* job)
{
    Backend* backend = GetBackend(backendInterface);

    if (!backend->jobs || backend->jobCount >= FFXM_MAX_GPU_JOBS)
        return FFXM_ERROR_OUT_OF_MEMORY;

    backend->jobs[backend->jobCount++] = *job;
    return FFXM_OK;
}

FfxmErrorCode ExecuteComputeJob(Backend* backend, const FfxmComputeJobDescription& job,
                                ID3D12GraphicsCommandList* commandList)
{
    auto* pipeline = static_cast<Pipeline*>(job.pipeline.pipeline);
    if (pipeline == nullptr || pipeline->computePso == nullptr)
        return FFXM_ERROR_BACKEND_API_ERROR;

    for (uint32_t i = 0; i < job.pipeline.srvTextureCount; ++i)
        AddBarrier(backend, job.srvTextures[i].internalIndex, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

    for (uint32_t i = 0; i < job.pipeline.uavTextureCount; ++i)
        AddBarrier(backend, job.uavTextures[i].internalIndex, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

    FlushBarriers(backend, commandList);

    const uint32_t base =
        PrepareDescriptorTables(backend, job.pipeline, job.srvTextures, job.uavTextures, job.uavTextureMips);

    commandList->SetComputeRootSignature(backend->rootSignature);
    commandList->SetComputeRootDescriptorTable(RootSrvTable,
                                               GpuHandle(backend->gpuHeap, backend->csuIncrement, base));
    commandList->SetComputeRootDescriptorTable(RootUavTable,
                                               GpuHandle(backend->gpuHeap, backend->csuIncrement, base + kTableSize));
    SetConstants(backend, commandList, job.pipeline, job.cbs, false);

    commandList->SetPipelineState(pipeline->computePso);
    commandList->Dispatch(job.dimensions[0], job.dimensions[1], job.dimensions[2]);

    return FFXM_OK;
}

FfxmErrorCode ExecuteFragmentJob(Backend* backend, const FfxmFragmentJobDescription& job,
                                 ID3D12GraphicsCommandList* commandList)
{
    const FfxmPipelineState* pipelineState = job.pipeline;
    if (pipelineState == nullptr)
        return FFXM_ERROR_BACKEND_API_ERROR;

    auto* pipeline = static_cast<Pipeline*>(pipelineState->pipeline);
    if (pipeline == nullptr || !pipeline->graphics)
        return FFXM_ERROR_BACKEND_API_ERROR;

    for (uint32_t i = 0; i < pipelineState->srvTextureCount; ++i)
        AddBarrier(backend, job.srvTextures[i].internalIndex, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);

    for (uint32_t i = 0; i < pipelineState->uavTextureCount; ++i)
        AddBarrier(backend, job.uavTextures[i].internalIndex, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

    // Render targets by SV_TARGET index
    uint32_t rtCount = 0;
    int32_t rtResources[FFXM_MAX_NUM_RTS];
    for (int32_t& r : rtResources)
        r = -1;

    for (uint32_t i = 0; i < pipelineState->rtCount; ++i)
    {
        const uint32_t slot = pipelineState->rtBindings[i].slotIndex;
        if (slot >= FFXM_MAX_NUM_RTS)
            continue;

        rtResources[slot] = job.rtTextures[i].internalIndex;
        rtCount = std::max(rtCount, slot + 1);

        AddBarrier(backend, job.rtTextures[i].internalIndex, D3D12_RESOURCE_STATE_RENDER_TARGET);
    }

    FlushBarriers(backend, commandList);

    DXGI_FORMAT formats[FFXM_MAX_NUM_RTS] = {};
    const uint32_t rtvBase = AllocateRtvs(backend, std::max(rtCount, 1u));

    for (uint32_t slot = 0; slot < rtCount; ++slot)
    {
        ID3D12Resource* resource = rtResources[slot] > 0 ? backend->resources[rtResources[slot]].resource : nullptr;

        // A gap or a missing target, can't draw
        if (resource == nullptr)
            return FFXM_ERROR_BACKEND_API_ERROR;

        formats[slot] = ffxmDX12RtvFormat(resource->GetDesc().Format);
        CreateRtv(backend, resource, CpuHandle(backend->rtvHeap, backend->rtvIncrement, rtvBase + slot));
    }

    ID3D12PipelineState* pso = GetGraphicsPso(backend, pipeline, formats, rtCount);
    if (pso == nullptr)
        return FFXM_ERROR_BACKEND_API_ERROR;

    const uint32_t base =
        PrepareDescriptorTables(backend, *pipelineState, job.srvTextures, job.uavTextures, job.uavTextureMips);

    commandList->SetGraphicsRootSignature(backend->rootSignature);
    commandList->SetGraphicsRootDescriptorTable(RootSrvTable,
                                                GpuHandle(backend->gpuHeap, backend->csuIncrement, base));
    commandList->SetGraphicsRootDescriptorTable(RootUavTable,
                                                GpuHandle(backend->gpuHeap, backend->csuIncrement, base + kTableSize));
    SetConstants(backend, commandList, *pipelineState, job.cbs, true);

    const D3D12_CPU_DESCRIPTOR_HANDLE rtvStart = CpuHandle(backend->rtvHeap, backend->rtvIncrement, rtvBase);
    commandList->OMSetRenderTargets(rtCount, &rtvStart, TRUE, nullptr);

    D3D12_VIEWPORT viewport = {};
    viewport.TopLeftX = 0.0f;
    viewport.TopLeftY = 0.0f;
    viewport.Width = (float) job.viewport[0];
    viewport.Height = (float) job.viewport[1];
    viewport.MinDepth = 0.0f;
    viewport.MaxDepth = 1.0f;
    commandList->RSSetViewports(1, &viewport);

    D3D12_RECT scissor = { 0, 0, (LONG) job.viewport[0], (LONG) job.viewport[1] };
    commandList->RSSetScissorRects(1, &scissor);

    commandList->SetPipelineState(pso);
    commandList->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    commandList->DrawInstanced(3, 1, 0, 0);

    return FFXM_OK;
}

FfxmErrorCode ExecuteCopyJob(Backend* backend, const FfxmCopyJobDescription& job,
                             ID3D12GraphicsCommandList* commandList)
{
    Resource& src = backend->resources[job.src.internalIndex];
    Resource& dst = backend->resources[job.dst.internalIndex];

    if (src.resource == nullptr || dst.resource == nullptr)
        return FFXM_OK;

    AddBarrier(backend, job.src.internalIndex, D3D12_RESOURCE_STATE_COPY_SOURCE);
    AddBarrier(backend, job.dst.internalIndex, D3D12_RESOURCE_STATE_COPY_DEST);
    FlushBarriers(backend, commandList);

    const bool srcIsBuffer = src.resource->GetDesc().Dimension == D3D12_RESOURCE_DIMENSION_BUFFER;
    const bool dstIsBuffer = dst.resource->GetDesc().Dimension == D3D12_RESOURCE_DIMENSION_BUFFER;

    if (srcIsBuffer && !dstIsBuffer)
    {
        D3D12_TEXTURE_COPY_LOCATION dstLocation = {};
        dstLocation.pResource = dst.resource;
        dstLocation.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
        dstLocation.SubresourceIndex = 0;

        D3D12_TEXTURE_COPY_LOCATION srcLocation = {};
        srcLocation.pResource = src.resource;
        srcLocation.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
        srcLocation.PlacedFootprint = src.footprint;

        commandList->CopyTextureRegion(&dstLocation, 0, 0, 0, &srcLocation, nullptr);
    }
    else
    {
        commandList->CopyResource(dst.resource, src.resource);
    }

    return FFXM_OK;
}

FfxmErrorCode ExecuteClearJob(Backend* backend, const FfxmClearFloatJobDescription& job,
                              ID3D12GraphicsCommandList* commandList)
{
    const uint32_t index = (uint32_t) job.target.internalIndex;
    if (index == 0 || index >= kMaxResources)
        return FFXM_OK;

    Resource& res = backend->resources[index];
    if (res.resource == nullptr)
        return FFXM_OK;

    const D3D12_RESOURCE_DESC desc = res.resource->GetDesc();

    if (desc.Flags & D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET)
    {
        AddBarrier(backend, index, D3D12_RESOURCE_STATE_RENDER_TARGET);
        FlushBarriers(backend, commandList);

        for (uint32_t mip = 0; mip < desc.MipLevels; ++mip)
        {
            const uint32_t rtv = AllocateRtvs(backend, 1);
            D3D12_CPU_DESCRIPTOR_HANDLE handle = CpuHandle(backend->rtvHeap, backend->rtvIncrement, rtv);

            D3D12_RENDER_TARGET_VIEW_DESC rtvDesc = {};
            rtvDesc.Format = ffxmDX12RtvFormat(desc.Format);
            rtvDesc.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE2D;
            rtvDesc.Texture2D.MipSlice = mip;
            backend->device->CreateRenderTargetView(res.resource, &rtvDesc, handle);

            commandList->ClearRenderTargetView(handle, job.color, 0, nullptr);
        }

        return FFXM_OK;
    }

    if (desc.Flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS)
    {
        AddBarrier(backend, index, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        FlushBarriers(backend, commandList);

        const bool isUint = IsUintFormat(ffxmDX12UavFormat(desc.Format));

        for (uint32_t mip = 0; mip < desc.MipLevels; ++mip)
        {
            const uint32_t cpuIndex = AllocateCpuDescriptor(backend);
            const uint32_t gpuIndex = AllocateGpuDescriptors(backend, 1);

            D3D12_CPU_DESCRIPTOR_HANDLE cpuHandle = CpuHandle(backend->cpuHeap, backend->csuIncrement, cpuIndex);
            CreateUav(backend, res.resource, mip, cpuHandle);
            CreateUav(backend, res.resource, mip, CpuHandle(backend->gpuHeap, backend->csuIncrement, gpuIndex));

            D3D12_GPU_DESCRIPTOR_HANDLE gpuHandle = GpuHandle(backend->gpuHeap, backend->csuIncrement, gpuIndex);

            if (isUint)
            {
                const UINT values[4] = { (UINT) job.color[0], (UINT) job.color[1], (UINT) job.color[2],
                                         (UINT) job.color[3] };
                commandList->ClearUnorderedAccessViewUint(gpuHandle, cpuHandle, res.resource, values, 0, nullptr);
            }
            else
            {
                commandList->ClearUnorderedAccessViewFloat(gpuHandle, cpuHandle, res.resource, job.color, 0,
                                                           nullptr);
            }
        }
    }

    return FFXM_OK;
}

FfxmErrorCode ExecuteGpuJobsDX12(FfxmInterface* backendInterface, FfxmCommandList commandList)
{
    Backend* backend = GetBackend(backendInterface);
    auto* cmdList = static_cast<ID3D12GraphicsCommandList*>(commandList);

    if (cmdList == nullptr)
        return FFXM_ERROR_INVALID_POINTER;

    ID3D12DescriptorHeap* heaps[] = { backend->gpuHeap };
    cmdList->SetDescriptorHeaps(1, heaps);

    FfxmErrorCode result = FFXM_OK;

    for (uint32_t i = 0; i < backend->jobCount && result == FFXM_OK; ++i)
    {
        const FfxmGpuJobDescription& job = backend->jobs[i];

        switch (job.jobType)
        {
        case FFXM_GPU_JOB_CLEAR_FLOAT:
            result = ExecuteClearJob(backend, job.clearJobDescriptor, cmdList);
            break;
        case FFXM_GPU_JOB_COPY:
            result = ExecuteCopyJob(backend, job.copyJobDescriptor, cmdList);
            break;
        case FFXM_GPU_JOB_COMPUTE:
            result = ExecuteComputeJob(backend, job.computeJobDescriptor, cmdList);
            break;
        case FFXM_GPU_JOB_FRAGMENT:
            result = ExecuteFragmentJob(backend, job.fragmentJobDescription, cmdList);
            break;
        default:
            break;
        }
    }

    FlushBarriers(backend, cmdList);
    backend->jobCount = 0;

    return result == FFXM_OK ? FFXM_OK : FFXM_ERROR_BACKEND_API_ERROR;
}

} // namespace

//////////////////////////////////////////////////////////////////////////
// Public API

DXGI_FORMAT ffxmDX12SrvFormat(DXGI_FORMAT format, bool isDepth)
{
    switch (format)
    {
    case DXGI_FORMAT_R32G32B32A32_TYPELESS:
        return DXGI_FORMAT_R32G32B32A32_FLOAT;
    case DXGI_FORMAT_R32G32B32_TYPELESS:
        return DXGI_FORMAT_R32G32B32_FLOAT;
    case DXGI_FORMAT_R16G16B16A16_TYPELESS:
        return DXGI_FORMAT_R16G16B16A16_FLOAT;
    case DXGI_FORMAT_R32G32_TYPELESS:
        return DXGI_FORMAT_R32G32_FLOAT;
    case DXGI_FORMAT_R32G8X24_TYPELESS:
    case DXGI_FORMAT_D32_FLOAT_S8X24_UINT:
        return DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS;
    case DXGI_FORMAT_R10G10B10A2_TYPELESS:
        return DXGI_FORMAT_R10G10B10A2_UNORM;
    case DXGI_FORMAT_R8G8B8A8_TYPELESS:
        return DXGI_FORMAT_R8G8B8A8_UNORM;
    case DXGI_FORMAT_R16G16_TYPELESS:
        return DXGI_FORMAT_R16G16_FLOAT;
    case DXGI_FORMAT_R32_TYPELESS:
    case DXGI_FORMAT_D32_FLOAT:
        return DXGI_FORMAT_R32_FLOAT;
    case DXGI_FORMAT_R24G8_TYPELESS:
    case DXGI_FORMAT_D24_UNORM_S8_UINT:
        return DXGI_FORMAT_R24_UNORM_X8_TYPELESS;
    case DXGI_FORMAT_R8G8_TYPELESS:
        return DXGI_FORMAT_R8G8_UNORM;
    case DXGI_FORMAT_R16_TYPELESS:
        return isDepth ? DXGI_FORMAT_R16_UNORM : DXGI_FORMAT_R16_FLOAT;
    case DXGI_FORMAT_D16_UNORM:
        return DXGI_FORMAT_R16_UNORM;
    case DXGI_FORMAT_R8_TYPELESS:
        return DXGI_FORMAT_R8_UNORM;
    case DXGI_FORMAT_B8G8R8A8_TYPELESS:
        return DXGI_FORMAT_B8G8R8A8_UNORM;
    case DXGI_FORMAT_B8G8R8X8_TYPELESS:
        return DXGI_FORMAT_B8G8R8X8_UNORM;
    default:
        return format;
    }
}

DXGI_FORMAT ffxmDX12UavFormat(DXGI_FORMAT format)
{
    switch (format)
    {
    case DXGI_FORMAT_R8G8B8A8_UNORM_SRGB:
        return DXGI_FORMAT_R8G8B8A8_UNORM;
    case DXGI_FORMAT_B8G8R8A8_UNORM_SRGB:
        return DXGI_FORMAT_B8G8R8A8_UNORM;
    case DXGI_FORMAT_B8G8R8X8_UNORM_SRGB:
        return DXGI_FORMAT_B8G8R8X8_UNORM;
    default:
        return ffxmDX12SrvFormat(format, false);
    }
}

DXGI_FORMAT ffxmDX12RtvFormat(DXGI_FORMAT format)
{
    // Same values as the UAV writes of the other upscalers, no sRGB encoding
    return ffxmDX12UavFormat(format);
}

size_t ffxmGetScratchMemorySizeDX12() { return sizeof(Backend); }

FfxmErrorCode ffxmGetInterfaceDX12(FfxmInterface* backendInterface, ID3D12Device* device, void* scratchBuffer,
                                   size_t scratchBufferSize)
{
    FFXM_RETURN_ON_ERROR(backendInterface, FFXM_ERROR_INVALID_POINTER);
    FFXM_RETURN_ON_ERROR(device, FFXM_ERROR_INVALID_POINTER);
    FFXM_RETURN_ON_ERROR(scratchBuffer, FFXM_ERROR_INVALID_POINTER);
    FFXM_RETURN_ON_ERROR(scratchBufferSize >= ffxmGetScratchMemorySizeDX12(), FFXM_ERROR_INSUFFICIENT_MEMORY);
    FFXM_RETURN_ON_ERROR(((uintptr_t) scratchBuffer % alignof(Backend)) == 0, FFXM_ERROR_INVALID_ALIGNMENT);

    auto* backend = new (scratchBuffer) Backend();
    backend->device = device;

    backendInterface->fpGetSDKVersion = GetSDKVersionDX12;
    backendInterface->fpCreateBackendContext = CreateBackendContextDX12;
    backendInterface->fpGetDeviceCapabilities = GetDeviceCapabilitiesDX12;
    backendInterface->fpDestroyBackendContext = DestroyBackendContextDX12;
    backendInterface->fpCreateResource = CreateResourceDX12;
    backendInterface->fpRegisterResource = RegisterResourceDX12;
    backendInterface->fpGetResource = GetResourceDX12;
    backendInterface->fpUnregisterResources = UnregisterResourcesDX12;
    backendInterface->fpGetResourceDescription = GetResourceDescriptionDX12;
    backendInterface->fpDestroyResource = DestroyResourceDX12;
    backendInterface->fpCreateComputePipeline = CreateComputePipelineDX12;
    backendInterface->fpCreateGraphicsPipeline = CreateGraphicsPipelineDX12;
    backendInterface->fpDestroyPipeline = DestroyPipelineDX12;
    backendInterface->fpScheduleGpuJob = ScheduleGpuJobDX12;
    backendInterface->fpExecuteGpuJobs = ExecuteGpuJobsDX12;

    backendInterface->scratchBuffer = scratchBuffer;
    backendInterface->scratchBufferSize = scratchBufferSize;
    backendInterface->device = device;

    return FFXM_OK;
}

void ffxmReleaseInterfaceDX12(FfxmInterface* backendInterface)
{
    if (backendInterface == nullptr || backendInterface->scratchBuffer == nullptr)
        return;

    Backend* backend = GetBackend(backendInterface);
    ReleaseDeviceObjects(backend);
    backend->~Backend();

    backendInterface->scratchBuffer = nullptr;
}

FfxmDevice ffxmGetDeviceDX12(ID3D12Device* device) { return reinterpret_cast<FfxmDevice>(device); }

FfxmCommandList ffxmGetCommandListDX12(ID3D12GraphicsCommandList* commandList)
{
    return reinterpret_cast<FfxmCommandList>(commandList);
}

FfxmResourceDescription ffxmGetResourceDescriptionDX12(ID3D12Resource* resource)
{
    FfxmResourceDescription description = {};

    if (resource == nullptr)
        return description;

    const D3D12_RESOURCE_DESC desc = resource->GetDesc();

    description.flags = FFXM_RESOURCE_FLAGS_NONE;
    description.usage = FFXM_RESOURCE_USAGE_READ_ONLY;

    if (desc.Flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS)
        description.usage = (FfxmResourceUsage) (description.usage | FFXM_RESOURCE_USAGE_UAV);

    if (desc.Flags & D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET)
        description.usage = (FfxmResourceUsage) (description.usage | FFXM_RESOURCE_USAGE_RENDERTARGET);

    if (desc.Flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL)
        description.usage = (FfxmResourceUsage) (description.usage | FFXM_RESOURCE_USAGE_DEPTHTARGET);

    if (desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER)
    {
        description.type = FFXM_RESOURCE_TYPE_BUFFER;
        description.size = (uint32_t) desc.Width;
        description.stride = 0;
        description.alignment = 0;
        return description;
    }

    description.type = desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE1D ? FFXM_RESOURCE_TYPE_TEXTURE1D
                                                                             : FFXM_RESOURCE_TYPE_TEXTURE2D;
    description.format = ToFfxmFormat(desc.Format);
    description.width = (uint32_t) desc.Width;
    description.height = desc.Height;
    description.depth = desc.DepthOrArraySize;
    description.mipCount = desc.MipLevels;

    return description;
}

FfxmResource ffxmGetResourceDX12(ID3D12Resource* resource, const wchar_t* name, FfxmResourceStates state)
{
    FfxmResource ffxmResource = {};
    ffxmResource.resource = resource;
    ffxmResource.state = state;
    ffxmResource.description = ffxmGetResourceDescriptionDX12(resource);

    if (name != nullptr)
        wcsncpy(ffxmResource.name, name, FFXM_RESOURCE_NAME_SIZE - 1);

    return ffxmResource;
}

} // namespace arm
