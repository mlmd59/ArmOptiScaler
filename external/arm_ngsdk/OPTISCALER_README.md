# Arm Neural Graphics SDK (NFRU DX12 provider)

Subset of https://github.com/arm/neural-graphics-sdk-for-game-engines as repacked by the community
fork https://github.com/slopcoder20-eng/NSS-OFG_optiscaler (commit 01c465a1718f6a2f43adc7cbc71ae5412f8703ee,
`source/NSS`). Only the files needed to build `ngsdk_dx12_windows_x64.dll` (frame interpolation +
optical flow, DX12 backend) are kept. Not an official Arm release; Arm does not endorse it.

Changes in this repository: `build/Release/Release/ffx_graphs` moved to `ffx_graphs` (the old path is
git-ignored here) and the include path in `harness/nfru_dx12/build_ngsdk_dx12.bat` updated.

Code: MIT (`LICENSES/MIT.txt`) unless a file says otherwise. The NFRU / NSS network weights and
generated graph headers are Arm model material under the Arm AI Model Community License v1.0,
see `external/arm_nss/README.md`.
