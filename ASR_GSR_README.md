# OptiScaler + Arm ASR + Snapdragon GSR (DX12)

Ce mod ajoute trois upscalers DirectX 12 à OptiScaler :

| Valeur `Dx12Upscaler` | Upscaler | Type |
|---|---|---|
| `asr` | Arm Accuracy Super Resolution (25.06) | Temporel, dérivé de FSR 2.2.2 |
| `sgsr1` | Snapdragon Game Super Resolution 1 (1.1.0) | Spatial, une passe |
| `sgsr2` | Snapdragon Game Super Resolution 2 (2.0.0, variante 3 passes) | Temporel |

Ils prennent les mêmes entrées que les autres upscalers d'OptiScaler (DLSS, FSR 2/3/4, XeSS) et apparaissent dans
le menu, dans un groupe séparé en bas de la liste des upscalers.

## Compilation (Visual Studio 2022)

1. Cloner OptiScaler **avec ses sous-modules** au commit de base indiqué dans `BASE_COMMIT.txt` :
   ```
   git clone --recurse-submodules https://github.com/optiscaler/OptiScaler.git
   cd OptiScaler
   git checkout <commit de BASE_COMMIT.txt>
   git submodule update --init --recursive
   ```
2. Appliquer le patch : `git apply optiscaler-asr-gsr.patch`
   (ou copier par-dessus les fichiers de l'archive, en gardant l'arborescence).
3. Ouvrir `OptiScaler.sln`, configuration **Release | x64**, puis Générer.

La première compilation lance `OptiScaler/upscalers/asr/ffxm_dx12/build_asr_dx12_shaders.bat` en pré-build :
il compile les 138 permutations DXIL d'Arm ASR avec le `dxc.exe` déjà fourni par OptiScaler
(`OptiScaler/shaders/shader_tools`). Compter une à deux minutes, les compilations suivantes sont instantanées
(fichier `dxil/.stamp`). Si une permutation échoue, son journal s'affiche dans la sortie de génération.

Les shaders de Snapdragon GSR sont compilés au lancement du jeu (D3DCompile), comme les autres shaders internes
d'OptiScaler : rien à faire de ce côté.

## Utilisation

Dans `OptiScaler.ini` :
```ini
[Upscalers]
Dx12Upscaler=asr        ; ou sgsr1, sgsr2

[ASR]
ShaderQuality=1         ; 1 Quality, 2 Balanced, 3 Performance, 4 Ultra Performance

[SGSR]
EdgeDirection=true      ; SGSR 1 seulement
```
On peut aussi basculer en jeu depuis le menu OptiScaler (Insert). ASR et SGSR 2 utilisent les valeurs caméra
(near, far, FOV) de la section FSR.

## Ce qu'il faut savoir

- **Arm ASR** n'a officiellement qu'un backend Vulkan. Ce mod lui ajoute un backend DX12
  (`upscalers/asr/ffxm_dx12`) : les passes compute deviennent des dispatchs, les passes « fragment » des triangles
  plein écran dans des render targets, comme sur Vulkan. Il faut le shader model 6.2 et les opérations 16 bits
  natives (toutes les RTX en ont). Sinon OptiScaler retombe sur FSR 2.1.2.
- ASR dessine dans des render targets : il modifie donc l'état graphique de la command list (render targets,
  viewport), ce que DLSS, FSR et XeSS (100 % compute) ne font pas. Si un jeu affiche des artefacts d'interface juste
  après l'upscale, c'est la cause probable.
- **SGSR 2** est adapté aux motion vectors des jeux PC : le shader « convert » d'origine attend des vélocités encodées
  et une matrice de reprojection, ici il lit directement les motion vectors en pixels. La profondeur inversée est
  gérée, et le masque réactif (s'il existe) remplace le masque alpha « opaque only ».
- **SGSR 1** est spatial : il compense le jitter de la caméra, et un tonemap réversible le rend utilisable
  sur des couleurs HDR.
- Sur une RTX, la qualité sera inférieure au DLSS ; l'intérêt est la comparaison ou l'expérimentation.

## Fichiers

- `external/arm_asr/` : code hôte et shaders HLSL d'Arm ASR (MIT), voir `OPTISCALER_CHANGES.md`
- `OptiScaler/upscalers/asr/` : backend DX12, tables de permutations générées, feature OptiScaler
- `OptiScaler/upscalers/sgsr/` : shaders SGSR 1/2 portés en compute HLSL et features OptiScaler
- `OptiScaler/upscalers/asr/ffxm_dx12/tools/gen_dx12_permutations.py` : régénère les tables de permutations et le
  `.bat` à partir du dépôt d'Arm (seulement utile pour mettre à jour ASR)

Licences : Arm ASR sous MIT (Arm / AMD), Snapdragon GSR sous BSD 3-Clause (Qualcomm), OptiScaler sous GPL-3.0.
