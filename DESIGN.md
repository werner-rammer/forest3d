# `libforest3d` — Design & Architecture Specification

> Prior design discussion & Mitsuba 3 profiling context: conversation `2d6354a7-58fb-4315-88e9-ab8457f5f6ee`.

## 1. Goal & Scope

`libforest3d` is a self-contained **C++17 / Qt6** real-time 3D forest landscape rendering library (targeting **Linux + Windows**, OpenGL 4.5 + GLM) paired with a minimal standalone viewer/benchmark binary (`forest3d-viewer`).

It is engineered from day one to eliminate offline export/copy/BVH bottlenecks (such as 300 MB JSON instance files and multi-minute Mitsuba startup/VRAM overflows on 1M+ tree scenes) and to embed cleanly into **both**:

1. **iLand** (`qmake6`, via `forest3d.pri` included **only** in `src/iland/iland.pro`, keeping headless `src/ilandc/ilandc.pro` untouched and lightweight for clusters).
2. **EcoViz** (`CMakeLists.txt`, preserving EcoViz's linked side-by-side scenario comparison from `.pdbb` files).

---

## 2. Existing EcoViz Assets & Empirical Measurements

All source prototypes and reference data currently live in `/home/werner/dev/EcoViz`:

- **Species catalog**: `/home/werner/dev/EcoViz/resources/mitsuba/ModelSpecies/Species.json`
  - **109** height / open-canopy prototypes across **11** European tree species.
  - **307** unique deduplicated `.serialized` zlib-compressed submeshes (**748.4 MB** on disk).
  - **104** coplanar duplicate submesh references exist across the JSONs imported by `Species.json` (must be deduplicated when baking — do not bake doubled foliage).
  - **39,478,697** total vertices / **33,927,713** total triangles across all 109 prototypes.
  - Average **311,263** triangles per tree prototype; largest single submesh is `LarixDecidua_29_3m-o_TheGroveBranches.serialized` (**2,953,911** triangles / **2,378,654** vertices).
  - **37** unique bark/leaf/opacity/normal textures (**23.9 MB** on disk).
- **Binary `.serialized` parser reference**: `/home/werner/dev/EcoViz/resources/mitsuba/tree_viewer.py` (`read_serialized()`).
- **Terrain textures**: `/home/werner/dev/EcoViz/resources/mitsuba/Terrain/Textures/` (165 MB, including 4K grass/rock diffuse & normal maps).
- **Landscape file format specification**: `/home/werner/dev/EcoViz/README-FileFormat.md` (`.elv`/`.elvb` DEM elevation grids and `.pdb`/`.pdbb` individual trees + sapling cohorts).
- **Sample landscape dataset**: `/home/werner/dev/EcoViz/data/test2` (optional larger real-world test dataset: `test_bgd`, ~1.14M tree instances).

---

## 3. Repository Layout (`/home/werner/dev/forest3d`)

```text
/home/werner/dev/forest3d/
├── DESIGN.md                   # This specification
├── CMakeLists.txt              # Builds libforest3d + forest3d-viewer (used by EcoViz & standalone dev)
├── forest3d.pri                # Direct qmake6 inclusion for iLand (src/iland/iland.pro)
├── tools/
│   └── bake_assets.py          # Offline baker: ModelSpecies/*.serialized -> compact trees.pak
├── include/forest3d/
│   ├── Types.h                 # 16-byte TreeInstance, UnderstoryCell, CameraKeyframe, RenderSettings
│   ├── ForestRenderer.h        # Core GPU renderer (OpenGL 4.5, compute culling, shadows, sky, video)
│   └── ForestWidget.h          # Drop-in Qt6 QOpenGLWidget for iLand & EcoViz
├── src/                        # Library implementation & GLSL 4.50 shaders
├── viewer/                     # Minimal Qt6 desktop + --headless EGL CLI test/benchmark app
└── testdata/                   # Baked trees.pak + sample .elvb/.pdbb landscapes
```

*Cross-platform note*: Linux + Windows use OpenGL 4.5 compute shaders natively across NVIDIA, AMD, and Intel GPUs. If macOS support is added later (macOS caps OpenGL at 4.1 without compute shaders), either add a CPU/vertex culling fallback or port the backend to Qt 6 `QRhi` (Vulkan / D3D12 / Metal).

---

## 4. Asset Pack & 4-Tier LOD Architecture (`trees.pak`)

### Offline Baker (`tools/bake_assets.py`)
Converts the 109 `Species.json` prototypes (deduplicating the 104 repeated submesh references) into a single zstd-compressed binary pack (`trees.pak`) with **4 LOD tiers**:

| LOD Tier | Distance Range | Geometry / Representation | Target Budget per Prototype |
| :--- | :--- | :--- | :--- |
| **LOD 0** | `0 – 40 m` | Decimated branch cylinders + crisp alpha-cutout leaf/needle cards; quantized **16-byte vertices** (`float16` pos/UV + `snorm8` normal/tangent) | **~25k – 50k tris** (10× lighter than raw) |
| **LOD 1** | `40 – 150 m` | Simplified trunk/primary limbs + merged foliage clusters | **~2.5k – 4k tris** |
| **LOD 2** | `150 – 450 m` | Lightweight 3D crown slices (preserves 3D parallax & volumetric canopy shadows) | **~150 – 350 tris** |
| **LOD 3** | `450 m – 25+ km` | **8×8 hemisphere octahedral 3D impostor atlas** (64 views in `1024×1024`; `512×512` for small saplings) storing **Albedo+Alpha** and **Normal+Depth** (BC7/KTX2). Enables 3D parallax blending across 3 nearest views and **dynamic sun/sky relighting** against live terrain/cloud shadows. Optional: render the 64 atlas views with Mitsuba offline to bake multi-bounce canopy self-shadowing. | **2 tris (1 quad)** |

### Estimated Dataset & Runtime VRAM Budget

| Component (All 109 Species/Height Prototypes) | Disk Size (Compressed) | GPU VRAM at Runtime |
| :--- | :---: | :---: |
| **LOD 0 + LOD 1 + LOD 2 Geometry** (~3.6M tris total, 16 B/vert) | **~40 MB** (zstd) | **~105 MB** |
| **37 Shared Bark & Leaf Textures** (mipmapped BC7/KTX2) | **~45 MB** | **~45 MB** |
| **LOD 3 Octahedral Impostor Atlases** (109 models, Albedo+Alpha & Normal+Depth, BC7) | **~140 – 170 MB** | **~150 – 180 MB** |
| **Total Reusable Tree Asset Pack (`trees.pak`)** | **~225 – 255 MB** | **~300 – 330 MB** |
| *Per Landscape (e.g. `test_bgd`: DEM + terrain textures + 1.14M instances + FBOs)* | *(already in `.elvb`/`.pdbb` or iLand RAM)* | **+ ~200 – 350 MB** |
| **Grand Total Running a 2,500 ha / 1.14M-Tree Scene** | **~250 MB asset pack** | **~500 – 680 MB VRAM** |

*Reference comparison*: `trees.pak` (~250 MB) is roughly **3× smaller on disk** than raw `ModelSpecies` (748.4 MB), and a 1.14M-tree landscape fits in **< 700 MB VRAM** (60–120+ FPS on RTX 4070/4080; 30–60 FPS on modern integrated GPUs).

---

## 5. Runtime Rendering Pipeline (`libforest3d`)

### Compact GPU Instance Format (`TreeInstance`, 16 bytes)
```cpp
struct TreeInstance {
    uint16_t qx, qy, qz;  //  6 B quantized position relative to tile/landscape origin (or float32 in a 20 B / SoA layout)
    uint16_t height_f16;  //  2 B tree height (IEEE float16)
    uint16_t radius_f16;  //  2 B crown radius (IEEE float16)
    uint8_t  model_id;    //  1 B prototype index (0..108, expandable via flags)
    uint8_t  yaw_u8;      //  1 B yaw rotation (0..255 -> 0..360 deg)
    uint16_t flags;       //  2 B alive/dead, snag/fallen, beetle stage, tint, selection
    uint16_t pad;         //  2 B reserved (e.g. lean/tilt or DBH ratio)
};
static_assert(sizeof(TreeInstance) == 16);
```
*(Alternative: full `float x, y, z` + packed `uint32_t` metadata = 20 B/tree, or 16 B/tree using chunk-local `uint16_t` coordinates per tile with sub-centimeter precision on 500 m tiles.)*
- Exact footprint at 16 B/tree: **1.14M trees = 18.3 MB** in a single SSBO (uploads in **< 5 ms**).
- Reserve `flags` bits for: alive/dead, standing snag vs. fallen deadwood, bark-beetle red/grey stage, species/autumn tint, and selection highlight.

### Per-Frame GPU Pipeline
1. **GPU Compute Culling & LOD Pass (< 0.3 ms/frame)**:
   - Reads the flat `TreeInstance` SSBO.
   - Performs camera frustum culling + **Hierarchical Depth Buffer (Hi-Z)** occlusion culling (skips occluded stands behind mountain ridges or dense canopies).
   - Selects `LOD 0..3` by camera distance with **dithered alpha-to-coverage cross-fades** (no LOD popping).
   - Writes per-LOD indirect draw commands & compacted visible-instance buffers on the GPU.
2. **Geometry & Impostor Passes (2–3 draw calls total)**:
   - `glMultiDrawElementsIndirect` for all visible LOD 0, LOD 1, and LOD 2 3D trees.
   - One instanced draw for all visible LOD 3 octahedral impostors (depth-offset parallax + normal-map lighting).
   - Heightmap terrain mesh with slope/elevation texture blending and optional 2D GIS overlay draping.
3. **Lighting, Atmosphere & Video Output**:
   - **Cascaded Shadow Maps (CSM)** for directional sun shadows on terrain & trunks.
   - **SSAO / GTAO** for grounded sub-canopy interior shading.
   - **Procedural sky & aerial perspective fog** + subtle vertex wind sway.
   - **Cameras**: Orbit mode + WASD Flyover mode + Catmull-Rom keyframe spline playback.
   - **Direct Video Recording**: Pipes rendered frames directly into `ffmpeg` at 30–60 FPS (a 10-second 1080p/4K flythrough encodes in ~5–10 seconds).

### Future Direct iLand Coupling (`src/iland/`)
- **Zero File I/O**: Double-buffered snapshot at the end of `Model::runYear()` copies `ResourceUnit::trees()` (`QVector<Tree>`) and `DeadTree` (standing snags vs. fallen logs + decay classes) safely to the GUI thread (~3 ms for ~1M trees) with no races against iLand's `ThreadRunner`.
- **50M+ Procedural Understory Plants (Near-Zero RAM)**: Upload iLand's native **`2 × 2 m`** `ResourceUnit::mSaplings` (`SaplingCell[2500]`), `GrassCover`, and `Model::mGrid` LIF light field as compact 2D GPU textures (~15–30 MB for 2,500 ha). A GPU compute shader scatters saplings, ferns, grasses, and shrubs procedurally within ~150 m of the camera.
- **Process Visualization & Interactivity**: Phenology-driven autumn deciduous color shifts, bark-beetle red→grey transitions, windthrow gaps, 2D GIS grid draping (LIF, soil water, stand IDs, beetle risk, BITE agents), raycast tree picking (`id`, `dbh`, `LRI`, `stress`, `age`), and optional `QJSEngine` hook (`Globals.save3DScreenshot(...)`) for simulation time-lapse videos.

---

## 6. Autonomous Headless Testing (`forest3d-viewer --headless`)

Verified local Linux GPU environment:
- `/dev/dri/renderD128` (Intel Meteor Lake GPU, Mesa 26.2, OpenGL 4.6 & Vulkan 1.4).
- Qt6 headless EGL plugin (`QT_QPA_PLATFORM=minimalegl`), `qmake6`, `cmake`, and `ffmpeg` available locally.

`forest3d-viewer` should support:
1. **Built-in synthetic scenes**:
   - *"Species & LOD Gallery"*: all 11 species lined up across LOD 0 / 1 / 2 / 3 side-by-side for visual regression and lighting inspection.
   - *1.5M-tree mountain valley stress test* (+ optional 10M procedural understory) for compute-culling & VRAM profiling.
2. **Real `.elv`/`.elvb` + `.pdb`/`.pdbb` loader** (~80 lines C++, zero EcoViz dependency) to load `data/test2` and `test_bgd`.
3. **`--headless` CLI mode**: renders preset camera viewpoints and spline flythroughs offscreen via EGL, logs per-pass GPU timings (ms) and VRAM stats, and writes `.png` screenshots / `.mp4` videos so visual quality and regressions can be inspected autonomously after every change.

---

## 7. Implementation Milestones

| Milestone | Scope |
| :--- | :--- |
| **Milestone 1 — Offline Asset Baker** | `tools/bake_assets.py`: parse `Species.json` & `.serialized` meshes (deduplicating 104 repeated submeshes), decimate to LOD 0/1/2 with 16-byte quantized vertices, bake 8×8 octahedral impostor atlases (LOD 3: Albedo+Alpha, Normal+Depth), compress textures (BC7/KTX2), emit `trees.pak` (~250 MB) + inspection previews. |
| **Milestone 2 — `libforest3d` & `forest3d-viewer`** | Dual build (`CMakeLists.txt` + `forest3d.pri`), `Types.h` / `ForestRenderer` / `ForestWidget`, OpenGL 4.5 compute frustum/Hi-Z culling, `glMultiDrawElementsIndirect`, octahedral impostor shader with dithered LOD fades, CSM, SSAO/GTAO, sky/fog, wind, Orbit/WASD cameras, `ffmpeg` MP4 recorder, synthetic + `.elvb`/`.pdbb` loaders, and `--headless` visual/benchmark harness. |
| **Milestone 3 — Direct iLand & EcoViz Integration** | Embed `ForestWidget` via `forest3d.pri` in `src/iland/iland.pro` (`MainWindow` 3D dock, double-buffered `Model::runYear()` sync for `Tree` + `DeadTree` + 2m `SaplingCell`/grass/LIF GPU scatter, picking, GIS draping, `QJSEngine` capture hook), and optionally replace/augment EcoViz's viewport via `CMakeLists.txt`. |

---

## 8. Setup Checklist for Next Session

Before starting Milestone 1 in a fresh conversation opened in `/home/werner/dev/forest3d`:
- Ensure both `/home/werner/dev/forest3d` and `/home/werner/dev/EcoViz` are mounted as **Workspace Folders** (or hardlink `ModelSpecies`, `Terrain/Textures`, and `data/test2` into `/home/werner/dev/forest3d/testdata/` with `cp -al`).
- Verify read/write sandbox access to `/home/werner/dev/forest3d`, then plan and implement Milestone 1.
