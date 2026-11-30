# Arm ASR in OptiScaler

Vendored from https://github.com/arm/accuracy-super-resolution-generic-library (MIT, see LICENSES/MIT.txt),
commit in UPSTREAM_COMMIT.txt. Only the host code, the GPU headers and the HLSL shaders are kept.

Local changes:
- `include/host/ffxm_types.h`: `FFXM_API` is empty on MSVC too, ASR is linked statically into OptiScaler and
  must not add exports to the proxy dll.

The DirectX 12 backend that runs ASR on DX12 lives in `OptiScaler/upscalers/asr/ffxm_dx12`. Its DXIL shaders are
compiled from `src/backends/vk/shaders/fsr2/hlsl` by `build_asr_dx12_shaders.bat` (a pre-build step).
