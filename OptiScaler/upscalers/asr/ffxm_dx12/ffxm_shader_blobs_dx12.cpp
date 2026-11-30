// DX12 shader blob accessor for Arm ASR, replaces src/backends/shared/ffxm_shader_blobs.cpp and
// blob_accessors/ffxm_fsr2_shaderblobs.cpp of the Vulkan backend.
//
// The permutation tables come from tools/gen_dx12_permutations.py, the DXIL blobs from build_asr_dx12_shaders.bat.
//
// Copyright (c) 2023 Advanced Micro Devices, Inc.
// Copyright (c) 2024-2025 Arm Limited.
// SPDX-License-Identifier: MIT

#include <host/ffxm_interface.h>
#include <host/ffxm_util.h>
#include <host/ffxm_fsr2.h>
#include <src/components/fsr2/ffxm_fsr2_private.h>

#include "ffxm_shader_blobs_dx12.h"

#include "permutations/ffxm_fsr2_accumulate_pass_fs_16bit_dx12.h"
#include "permutations/ffxm_fsr2_autogen_reactive_pass_fs_16bit_dx12.h"
#include "permutations/ffxm_fsr2_compute_luminance_pyramid_pass_16bit_dx12.h"
#include "permutations/ffxm_fsr2_depth_clip_pass_fs_16bit_dx12.h"
#include "permutations/ffxm_fsr2_lock_pass_16bit_dx12.h"
#include "permutations/ffxm_fsr2_rcas_pass_fs_16bit_dx12.h"
#include "permutations/ffxm_fsr2_reconstruct_previous_depth_pass_fs_16bit_dx12.h"
#include "permutations/ffxm_fsr2_vs_16bit_dx12.h"

#include <string.h>

namespace arm
{

#define FFXM_DX12_POPULATE_KEY(options, key)                                                                           \
    key.index = 0;                                                                                                     \
    key.FFXM_FSR2_OPTION_HDR_COLOR_INPUT = FFXM_CONTAINS_FLAG(options, FSR2_SHADER_PERMUTATION_HDR_COLOR_INPUT);       \
    key.FFXM_FSR2_OPTION_LOW_RESOLUTION_MOTION_VECTORS =                                                               \
        FFXM_CONTAINS_FLAG(options, FSR2_SHADER_PERMUTATION_LOW_RES_MOTION_VECTORS);                                   \
    key.FFXM_FSR2_OPTION_JITTERED_MOTION_VECTORS =                                                                     \
        FFXM_CONTAINS_FLAG(options, FSR2_SHADER_PERMUTATION_JITTER_MOTION_VECTORS);                                    \
    key.FFXM_FSR2_OPTION_INVERTED_DEPTH = FFXM_CONTAINS_FLAG(options, FSR2_SHADER_PERMUTATION_DEPTH_INVERTED);         \
    key.FFXM_FSR2_OPTION_APPLY_SHARPENING = FFXM_CONTAINS_FLAG(options, FSR2_SHADER_PERMUTATION_ENABLE_SHARPENING);    \
    key.FFXM_FSR2_OPTION_SHADER_OPT_BALANCED = FFXM_CONTAINS_FLAG(options, FSR2_SHADER_PERMUTATION_APPLY_BALANCED_OPT); \
    key.FFXM_FSR2_OPTION_SHADER_OPT_PERFORMANCE =                                                                      \
        FFXM_CONTAINS_FLAG(options, FSR2_SHADER_PERMUTATION_APPLY_PERFORMANCE_OPT);                                    \
    key.FFXM_FSR2_OPTION_SHADER_OPT_ULTRA_PERFORMANCE =                                                                \
        FFXM_CONTAINS_FLAG(options, FSR2_SHADER_PERMUTATION_APPLY_ULTRA_PERFORMANCE_OPT);

#define FFXM_DX12_BLOB(stem, options)                                                                                  \
    [&]() -> FfxmShaderBlob                                                                                            \
    {                                                                                                                  \
        stem##_dx12_PermutationKey key;                                                                                \
        FFXM_DX12_POPULATE_KEY(options, key);                                                                          \
        const uint32_t tableIndex = g_##stem##_dx12_IndirectionTable[key.index];                                       \
        return POPULATE_SHADER_BLOB_FFX(g_##stem##_dx12_PermutationInfo, tableIndex);                                  \
    }()

static FfxmErrorCode fsr2GetPermutationBlobByIndexDX12(FfxmFsr2Pass passId, uint32_t permutationOptions,
                                                       FfxmShaderBlob* outBlob, FfxmShaderBlob* outVertBlob)
{
    // All the fragment passes share the same vertex shader
    if (outVertBlob)
    {
        FfxmShaderBlob blob = FFXM_DX12_BLOB(ffxm_fsr2_vs_16bit, permutationOptions);
        memcpy(outVertBlob, &blob, sizeof(FfxmShaderBlob));
    }

    switch (passId)
    {
    case FFXM_FSR2_PASS_DEPTH_CLIP:
    {
        FfxmShaderBlob blob = FFXM_DX12_BLOB(ffxm_fsr2_depth_clip_pass_fs_16bit, permutationOptions);
        memcpy(outBlob, &blob, sizeof(FfxmShaderBlob));
        return FFXM_OK;
    }

    case FFXM_FSR2_PASS_RECONSTRUCT_PREVIOUS_DEPTH:
    {
        FfxmShaderBlob blob = FFXM_DX12_BLOB(ffxm_fsr2_reconstruct_previous_depth_pass_fs_16bit, permutationOptions);
        memcpy(outBlob, &blob, sizeof(FfxmShaderBlob));
        return FFXM_OK;
    }

    case FFXM_FSR2_PASS_LOCK:
    {
        FfxmShaderBlob blob = FFXM_DX12_BLOB(ffxm_fsr2_lock_pass_16bit, permutationOptions);
        memcpy(outBlob, &blob, sizeof(FfxmShaderBlob));
        return FFXM_OK;
    }

    case FFXM_FSR2_PASS_ACCUMULATE:
    case FFXM_FSR2_PASS_ACCUMULATE_SHARPEN:
    {
        FfxmShaderBlob blob = FFXM_DX12_BLOB(ffxm_fsr2_accumulate_pass_fs_16bit, permutationOptions);
        memcpy(outBlob, &blob, sizeof(FfxmShaderBlob));
        return FFXM_OK;
    }

    case FFXM_FSR2_PASS_RCAS:
    {
        FfxmShaderBlob blob = FFXM_DX12_BLOB(ffxm_fsr2_rcas_pass_fs_16bit, permutationOptions);
        memcpy(outBlob, &blob, sizeof(FfxmShaderBlob));
        return FFXM_OK;
    }

    case FFXM_FSR2_PASS_COMPUTE_LUMINANCE_PYRAMID:
    {
        FfxmShaderBlob blob = FFXM_DX12_BLOB(ffxm_fsr2_compute_luminance_pyramid_pass_16bit, permutationOptions);
        memcpy(outBlob, &blob, sizeof(FfxmShaderBlob));
        return FFXM_OK;
    }

    case FFXM_FSR2_PASS_GENERATE_REACTIVE:
    {
        FfxmShaderBlob blob = FFXM_DX12_BLOB(ffxm_fsr2_autogen_reactive_pass_fs_16bit, permutationOptions);
        memcpy(outBlob, &blob, sizeof(FfxmShaderBlob));
        return FFXM_OK;
    }

    default:
        break;
    }

    return FFXM_ERROR_INVALID_ARGUMENT;
}

FfxmErrorCode ffxmGetPermutationBlobByIndexDX12(FfxmEffect effectId, FfxmPass passId, uint32_t permutationOptions,
                                                FfxmShaderBlob* outBlob, FfxmShaderBlob* outVertBlob)
{
    if (effectId == FFXM_EFFECT_FSR2)
        return fsr2GetPermutationBlobByIndexDX12((FfxmFsr2Pass) passId, permutationOptions, outBlob, outVertBlob);

    return FFXM_ERROR_INVALID_ARGUMENT;
}

} // namespace arm
