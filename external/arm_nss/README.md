# Arm Neural Super Sampling (NSS) - D3D12 port

`OptiScaler/upscalers/nss/` comes from the community fork
https://github.com/slopcoder20-eng/NSS-OFG_optiscaler (commit 01c465a1718f6a2f43adc7cbc71ae5412f8703ee),
which ports Arm NSS (https://github.com/arm/neural-graphics-sdk-for-game-engines) to a native
D3D12 DP4a path. This is not an official Arm release and Arm does not endorse it.

## Licenses

- NSS SDK code and the port: MIT, see `LICENSE-MIT.txt`.
- Arm NSS model material (the quantized weights in `upscalers/nss/dx12/nss_model_high_data.h`
  and the compiled network shaders in `nss_dx12_shaders.h`) is NOT covered by MIT. It is governed
  by the **Arm AI Model Community License, Version 1.0 (August 2025), PRE-1154**:
  https://huggingface.co/Arm/neural-frame-rate-upscaling/blob/main/Arm_AI_Model_Community_License_v1_0_PRE-1154.pdf
  The build workflow downloads this agreement and ships it in `Licenses/` next to OptiScaler.dll.

## Modifications (as required by the model license)

- Model weights were quantized/re-tiled and embedded as C headers by the upstream port.
- In this repository the files are used unchanged; only the OptiScaler integration
  (menu entry, config, feature provider) was added.

## Notice to recipients

Use and redistribution of the Arm model material are subject to the Arm AI Model Community
License, including its Clause 4 (Acceptable Use), which applies to you as a recipient.
Read the full agreement at the link above before using or redistributing it.
