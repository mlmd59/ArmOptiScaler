#pragma once

// Copyright (c) 2024-2025 Arm Limited.
// SPDX-License-Identifier: MIT

#include <stdint.h>
#include <host/ffxm_interface.h>

namespace arm
{

struct FfxmShaderBlob;

// DX12 counterpart of ffxmGetPermutationBlobByIndex, the blobs are DXIL and the bindings D3D12 registers
FfxmErrorCode ffxmGetPermutationBlobByIndexDX12(FfxmEffect effectId, FfxmPass passId, uint32_t permutationOptions,
                                                FfxmShaderBlob* outBlob, FfxmShaderBlob* outVertBlob = nullptr);

} // namespace arm
