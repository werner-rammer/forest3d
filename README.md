# forest3d

`libforest3d` is a fast, self-contained C++17 / Qt6 / OpenGL 4.5 real-time 3D forest landscape rendering library built primarily for [iLand](https://github.com/edfm-tum/iland-model) ([iland-model.org](https://iland-model.org)) and compatible with EcoViz.

## Relationship to iLand

Because active development is driven primarily by iLand, the C++ library subset (`forest3d.pri`, `include/forest3d/`, and `src/`) is vendored directly into [`iland-model/src/3rdparty/forest3d`](https://github.com/edfm-tum/iland-model) so iLand contributors get zero-friction, single-repo builds without Git submodules.

This repository hosts:
- the canonical `libforest3d` library source and CMake build (`CMakeLists.txt`),
- the `qmake6` integration file (`forest3d.pri`),
- the standalone `forest3d-viewer` desktop and headless rendering app (`viewer/`),
- the offline asset baker (`tools/bake_assets.py` + `tools/bake_native.cpp`),
- unit tests (`tests/`), and
- versioned `trees.pak` asset pack releases via GitHub Releases.

## Features

- **4-tier LODs & impostors**: decimated branches and alpha-cutout foliage cards (LOD0–1), crown slices (LOD2), and 8×8 hemisphere octahedral impostor atlases with parallax and dynamic relighting (LOD3).
- **Large-scale GPU pipeline**: 16-byte `TreeInstance` structs in 500 m quantized tiles, GPU compute frustum/Hi-Z occlusion culling, `glMultiDrawElementsIndirect`, and dithered cross-fades across trees, saplings, snags, lying deadwood, and future 2×2 m understory PFT grids.
- **2×2 m regeneration scatter**: Reineke-scaled multi-stem sapling scatter with staggered smooth per-stem distance fades and terrain far-field tinting.
- **Lighting & export**: 3-cascade Cascaded Shadow Maps (CSM), half-res SSAO, procedural sky and aerial fog, ACES filmic tonemapping, per-instance 32-slot color tinting, gentle vertex wind (skipped on deadwood), high-quality multi-sample stills, and direct `ffmpeg` MP4 recording.
- **Interactive camera**: Orbit and WASD/Arrow Flyover modes with terrain ground-collision clamping, double-left-click **Step In** to eye level (~1.85 m), and `Backspace` / **Step Out** back to the previous aerial viewpoint.

## Asset Pack (`trees.pak`) via GitHub Releases

The baked binary asset pack (`testdata/trees.pak`, ~181 MB) and raw `.serialized` / `.elvb` / `.pdb` inputs are excluded from Git (see `.gitignore`) and distributed through **GitHub Releases**.

### Using `trees.pak`
1. Download `trees.pak` (and optional `trees.pak.sha256`) from the latest release on this repository's **Releases** page.
2. Verify checksum if desired:
   ```bash
   sha256sum -c trees.pak.sha256
   ```
3. Point your app to the file:
   - **iLand GUI**: open **View → 3D Setup...** and select `trees.pak` (saved per-machine in `iLand.ini`), or set the environment variable `ILAND_FOREST3D_PAK=/path/to/trees.pak`.
   - **`forest3d-viewer`**: pass `--pak /path/to/trees.pak`.

### Publishing a New Asset Pack Release (Maintainers)
Rebake `trees.pak` from EcoViz `ModelSpecies`:
```bash
python3 tools/bake_assets.py --species-dir /path/to/EcoViz/resources/mitsuba/ModelSpecies --output testdata/trees.pak --no-previews
```
Generate the SHA-256 checksum and publish a GitHub Release using the GitHub CLI:
```bash
sha256sum testdata/trees.pak > testdata/trees.pak.sha256
gh release create v1.0.0 testdata/trees.pak testdata/trees.pak.sha256 \
  --title "forest3d assets v1.0.0" \
  --notes "Baked trees.pak (151 prototypes: living trees, saplings, standing snags, lying deadwood, understory PFTs)."
```

## Building & Testing

### Dependencies
- C++17 compiler, CMake ≥ 3.16 (or `qmake6` via `forest3d.pri`)
- Qt6 (`Core`, `Gui`, `Widgets`, `OpenGL`, `OpenGLWidgets`)
- OpenGL 4.5 Core Profile driver (Linux or Windows; macOS is excluded due to OpenGL 4.1 cap)
- GLM, `libzstd`
- Optional: `ffmpeg` on `PATH` for MP4 video export

### CMake Build (Linux)
```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j$(nproc)
ctest --test-dir build --output-on-failure
```

### Headless Rendering
```bash
QT_QPA_PLATFORM=offscreen ./build/forest3d-viewer \
  --headless --scene gallery --pak testdata/trees.pak \
  --out preview.png --width 1280 --height 720
```

## Syncing Library Updates to iLand

Copy only the runtime library subset into `iland-model/src/3rdparty/forest3d/`:
```bash
cp forest3d.pri /path/to/iland-model/src/3rdparty/forest3d/
cp include/forest3d/*.h /path/to/iland-model/src/3rdparty/forest3d/include/forest3d/
cp src/*.h src/*.cpp /path/to/iland-model/src/3rdparty/forest3d/src/
```
Record the synced commit SHA in `iland-model/src/3rdparty/forest3d/README.md`, then rebuild `iland` with `qmake6 ../../iland.pro && make -j$(nproc)`.
