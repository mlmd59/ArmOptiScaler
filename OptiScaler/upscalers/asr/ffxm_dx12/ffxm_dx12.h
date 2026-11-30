#pragma once

// DirectX 12 backend for Arm Accuracy Super Resolution (Arm ASR).
//
// Arm only ships a Vulkan backend for ASR. This one implements the same FfxmInterface on D3D12 so the unmodified
// ASR host code (src/components/fsr2) can run on DX12 games. Compute jobs become dispatches, fragment jobs become
// full screen triangles drawn into render targets, exactly like the Vulkan backend.
//
// One backend instance serves one ASR context.
//
// Written for OptiScaler. Arm ASR: Copyright (c) 2024-2025 Arm Limited.
// SPDX-License-Identifier: MIT

#include <d3d12.h>
#include <host/ffxm_interface.h>

namespace arm
{

// Size of the scratch buffer to give to ffxmGetInterfaceDX12
size_t ffxmGetScratchMemorySizeDX12();

// Fills the interface with the DX12 callbacks. The scratch buffer must stay alive until the context is destroyed.
FfxmErrorCode ffxmGetInterfaceDX12(FfxmInterface* backendInterface, ID3D12Device* device, void* scratchBuffer,
                                   size_t scratchBufferSize);

// Releases what ffxmGetInterfaceDX12 built in the scratch buffer, call after ffxmFsr2ContextDestroy
void ffxmReleaseInterfaceDX12(FfxmInterface* backendInterface);

FfxmDevice ffxmGetDeviceDX12(ID3D12Device* device);
FfxmCommandList ffxmGetCommandListDX12(ID3D12GraphicsCommandList* commandList);

// Describes a game resource for a dispatch. State is the state the resource is in, and is left in afterwards.
FfxmResource ffxmGetResourceDX12(ID3D12Resource* resource, const wchar_t* name = nullptr,
                                 FfxmResourceStates state = FFXM_RESOURCE_STATE_COMPUTE_READ);

FfxmResourceDescription ffxmGetResourceDescriptionDX12(ID3D12Resource* resource);

// Typed formats for views of typeless and depth resources
DXGI_FORMAT ffxmDX12SrvFormat(DXGI_FORMAT format, bool isDepth);
DXGI_FORMAT ffxmDX12UavFormat(DXGI_FORMAT format);
DXGI_FORMAT ffxmDX12RtvFormat(DXGI_FORMAT format);

} // namespace arm
