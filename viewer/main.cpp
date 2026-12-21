#include "HeadlessEgl.h"
#include "MainWindow.h"
#include "SceneGenerators.h"

#include "forest3d/ForestRenderer.h"
#include "forest3d/VideoRecorder.h"

#include <QApplication>
#include <QDir>

#include <chrono>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <optional>
#include <string>

namespace {

struct CliOptions {
    bool                 headless = false;
    bool                 benchmark = false;
    bool                 closeup = false;
    bool                 hqStill = false;
    std::string          scene = "gallery";
    std::string          pakPath = "/home/werner/dev/forest3d/testdata/trees.pak";
    std::string          demPath = "/home/werner/dev/forest3d/testdata/dem.elvb";
    std::string          pdbPath = "/home/werner/dev/EcoViz/data/test2/ecoviz0.pdb";
    std::string          terrainTexDir = "/home/werner/dev/EcoViz/resources/mitsuba/Terrain/Textures";
    std::string          outPng;
    std::string          outVideo;
    int                  width = 1280;
    int                  height = 720;
    int                  samples = 16;
    int                  frames = 60;
    int                  fps = 30;
    size_t               valleyTrees = 1500000;
    std::optional<float> sunAz;
    std::optional<float> sunEl;
    std::optional<float> season;
    std::optional<float> lodBias;
    std::optional<float> exposure;
    std::optional<float> contrast;
    std::optional<float> saturation;
    std::optional<float> fog;
    std::optional<float> fogFalloff;
    std::optional<float> turbidity;
    std::optional<float> sunIntensity;
    std::optional<float> ambientIntensity;
    std::optional<float> shadowStrength;
    std::optional<float> ssaoStrength;
    std::optional<float> foliageWarmth;
    int                  forceLod = -1;
};

void printUsage(const char* prog) {
    std::cout << "Usage: " << prog << " [options]\n"
              << "  --headless                 Run offscreen via direct EGL 1.5 (no display server)\n"
              << "  --hq-still                 Render multi-sample accumulation high-quality still PNG\n"
              << "  --samples <N>              HQ still sample count (default 16)\n"
              << "  --scene <gallery|valley|dataset>\n"
              << "  --pak <path>               Path to trees.pak\n"
              << "  --dem <path>               Path to .elv/.elvb DEM\n"
              << "  --pdb <path>               Path to .pdb/.pdbb vegetation file\n"
              << "  --terrain-tex-dir <dir>    Directory containing terrain textures\n"
              << "  --width <px> --height <px> Output resolution (default 1280x720)\n"
              << "  --out <file.png>           Output PNG path (headless)\n"
              << "  --video <file.mp4>         Output MP4 flythrough via ffmpeg (headless)\n"
              << "  --frames <N> --fps <F>     Video frame count and FPS\n"
              << "  --closeup                  Use scene closeup camera preset\n"
              << "  --sun-az <deg> --sun-el <deg>\n"
              << "  --sun-intensity <f> --ambient-intensity <f>\n"
              << "  --shadow-strength <f> --ssao-strength <f>\n"
              << "  --fog <f> --fog-falloff <f> --turbidity <f>\n"
              << "  --exposure <f> --contrast <f> --saturation <f> --foliage-warmth <f>\n"
              << "  --season <1..365>          Day of year (autumn ~285..305, winter ~15)\n"
              << "  --lod-bias <f>             LOD distance multiplier\n"
              << "  --force-lod <0..3>         Force all trees to a single LOD\n"
              << "  --trees <N>                Valley tree count (default 1500000)\n"
              << "  --benchmark                Print per-pass GPU timings & VRAM breakdown\n";
}

CliOptions parseArgs(int argc, char** argv) {
    CliOptions o;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto needVal = [&](const char* flag) -> const char* {
            if (i + 1 >= argc) {
                std::cerr << "Missing value for " << flag << "\n";
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "--help" || a == "-h") { printUsage(argv[0]); std::exit(0); }
        else if (a == "--headless") o.headless = true;
        else if (a == "--benchmark") o.benchmark = true;
        else if (a == "--closeup") o.closeup = true;
        else if (a == "--hq-still") o.hqStill = true;
        else if (a == "--samples") o.samples = std::stoi(needVal("--samples"));
        else if (a == "--scene") o.scene = needVal("--scene");
        else if (a == "--pak") o.pakPath = needVal("--pak");
        else if (a == "--dem") o.demPath = needVal("--dem");
        else if (a == "--pdb") o.pdbPath = needVal("--pdb");
        else if (a == "--terrain-tex-dir") o.terrainTexDir = needVal("--terrain-tex-dir");
        else if (a == "--out") o.outPng = needVal("--out");
        else if (a == "--video") o.outVideo = needVal("--video");
        else if (a == "--width") o.width = std::stoi(needVal("--width"));
        else if (a == "--height") o.height = std::stoi(needVal("--height"));
        else if (a == "--frames") o.frames = std::stoi(needVal("--frames"));
        else if (a == "--fps") o.fps = std::stoi(needVal("--fps"));
        else if (a == "--sun-az") o.sunAz = std::stof(needVal("--sun-az"));
        else if (a == "--sun-el") o.sunEl = std::stof(needVal("--sun-el"));
        else if (a == "--season") o.season = std::stof(needVal("--season"));
        else if (a == "--lod-bias") o.lodBias = std::stof(needVal("--lod-bias"));
        else if (a == "--exposure") o.exposure = std::stof(needVal("--exposure"));
        else if (a == "--contrast") o.contrast = std::stof(needVal("--contrast"));
        else if (a == "--saturation") o.saturation = std::stof(needVal("--saturation"));
        else if (a == "--fog") o.fog = std::stof(needVal("--fog"));
        else if (a == "--fog-falloff") o.fogFalloff = std::stof(needVal("--fog-falloff"));
        else if (a == "--turbidity") o.turbidity = std::stof(needVal("--turbidity"));
        else if (a == "--sun-intensity") o.sunIntensity = std::stof(needVal("--sun-intensity"));
        else if (a == "--ambient-intensity") o.ambientIntensity = std::stof(needVal("--ambient-intensity"));
        else if (a == "--shadow-strength") o.shadowStrength = std::stof(needVal("--shadow-strength"));
        else if (a == "--ssao-strength") o.ssaoStrength = std::stof(needVal("--ssao-strength"));
        else if (a == "--foliage-warmth") o.foliageWarmth = std::stof(needVal("--foliage-warmth"));
        else if (a == "--force-lod") o.forceLod = std::stoi(needVal("--force-lod"));
        else if (a == "--trees") o.valleyTrees = static_cast<size_t>(std::stoull(needVal("--trees")));
    }
    return o;
}

void printStats(const std::string& label, const forest3d::FrameStats& st) {
    auto mb = [](uint64_t b) { return static_cast<double>(b) / (1024.0 * 1024.0); };
    std::cout << std::fixed << std::setprecision(2)
              << "=== Frame Stats (" << label << ") ===\n"
              << "  Instances: static=" << st.totalInstances
              << " scattered=" << st.scatteredInstances
              << " visible=" << st.visibleTotal
              << " [LOD0=" << st.visibleLod[0]
              << " LOD1=" << st.visibleLod[1]
              << " LOD2=" << st.visibleLod[2]
              << " LOD3=" << st.visibleLod[3] << "]"
              << " patches=" << st.terrainPatches << "\n"
              << "  GPU (ms):  total=" << st.totalGpuMs
              << " | terrain=" << st.terrainMs
              << " hiz=" << st.hizMs
              << " cull=" << st.cullMs
              << " shadow=" << st.shadowMs
              << " treeGeom=" << st.treeGeomMs
              << " impostor=" << st.impostorMs
              << " ssao=" << st.ssaoMs
              << " skyPost=" << st.skyPostMs << "\n"
              << "  VRAM (MB): total=" << mb(st.vramTotalBytes)
              << " | geom=" << mb(st.vramGeometryBytes)
              << " tex=" << mb(st.vramTextureBytes)
              << " inst=" << mb(st.vramInstanceBytes)
              << " terrain=" << mb(st.vramTerrainBytes)
              << " grids=" << mb(st.vramGridBytes)
              << " rts=" << mb(st.vramRenderTargetBytes) << "\n";
}

int runHeadless(const CliOptions& opt) {
    forest3d::viewer::HeadlessEgl egl;
    std::string err;
    if (!egl.init(opt.width, opt.height, &err)) {
        std::cerr << "EGL init failed: " << err << "\n";
        return 1;
    }

    auto t0 = std::chrono::steady_clock::now();
    forest3d::PakAssetData pak;
    if (!pak.loadFromFile(opt.pakPath, &err, false)) {
        std::cerr << "Failed to load PAK: " << err << "\n";
        return 1;
    }
    auto t1 = std::chrono::steady_clock::now();
    std::cout << "[PAK] Loaded " << pak.prototypes.size() << " protos, "
              << pak.submeshes.size() << " submeshes, "
              << pak.textures.size() << " textures in "
              << std::chrono::duration<double>(t1 - t0).count() << " s\n";

    forest3d::SpeciesMapper mapper(pak);
    forest3d::SceneData scene;
    std::string warn;
    if (opt.scene == "gallery") {
        scene = forest3d::viewer::buildGalleryScene(pak, mapper);
    } else if (opt.scene == "valley") {
        scene = forest3d::viewer::buildValleyStressScene(pak, mapper, opt.valleyTrees);
    } else if (opt.scene == "dataset") {
        if (!forest3d::viewer::buildDatasetScene(pak, mapper, opt.demPath, opt.pdbPath, scene, &warn, &err)) {
            std::cerr << "Failed to load dataset: " << err << "\n";
            return 1;
        }
        if (!warn.empty()) std::cout << "[WARN] " << warn << "\n";
    } else {
        std::cerr << "Unknown scene: " << opt.scene << "\n";
        return 2;
    }
    auto t2 = std::chrono::steady_clock::now();
    std::cout << "[Scene] Built '" << scene.name << "' (" << scene.instances.size()
              << " tiled instances in " << scene.tiles.size() << " tiles, DEM "
              << scene.terrain.width << "x" << scene.terrain.height << ") in "
              << std::chrono::duration<double>(t2 - t1).count() << " s\n";

    forest3d::ForestRenderer renderer;
    renderer.setTerrainTextureDir(opt.terrainTexDir);
    if (!renderer.initialize(&forest3d::viewer::HeadlessEgl::getProcAddress, &err)) {
        std::cerr << "ForestRenderer init failed: " << err << "\n";
        return 1;
    }
    if (!renderer.loadAssetPack(pak, true, &err)) {
        std::cerr << "Asset pack GPU upload failed: " << err << "\n";
        return 1;
    }
    auto tUp0 = std::chrono::steady_clock::now();
    if (!renderer.loadScene(scene, &err)) {
        std::cerr << "Scene GPU upload failed: " << err << "\n";
        return 1;
    }
    auto tUp1 = std::chrono::steady_clock::now();
    std::cout << "[GPU] Uploaded scene in "
              << std::chrono::duration<double, std::milli>(tUp1 - tUp0).count() << " ms\n";

    auto& st = renderer.settings();
    if (opt.sunAz) st.sun_azimuth_deg = *opt.sunAz;
    if (opt.sunEl) st.sun_elevation_deg = *opt.sunEl;
    if (opt.season) st.season_day_of_yr = *opt.season;
    if (opt.lodBias) st.lod_bias = *opt.lodBias;
    if (opt.exposure) st.exposure = *opt.exposure;
    if (opt.contrast) st.contrast = *opt.contrast;
    if (opt.saturation) st.saturation = *opt.saturation;
    if (opt.fog) st.fog_density = *opt.fog;
    if (opt.fogFalloff) st.fog_height_falloff = *opt.fogFalloff;
    if (opt.turbidity) st.sky_turbidity = *opt.turbidity;
    if (opt.sunIntensity) st.sun_intensity = *opt.sunIntensity;
    if (opt.ambientIntensity) st.ambient_intensity = *opt.ambientIntensity;
    if (opt.shadowStrength) st.shadow_strength = *opt.shadowStrength;
    if (opt.ssaoStrength) st.ssao_strength = *opt.ssaoStrength;
    if (opt.foliageWarmth) st.foliage_warmth = *opt.foliageWarmth;
    if (opt.forceLod >= 0) renderer.setForceLod(opt.forceLod);

    const auto& preset = opt.closeup ? scene.closeupCamera : scene.defaultCamera;
    forest3d::CameraState cam{};
    std::memcpy(cam.pos, preset.pos, sizeof(cam.pos));
    std::memcpy(cam.target, preset.target, sizeof(cam.target));
    cam.fovDeg = preset.fov_deg;

    if (opt.hqStill && !opt.outPng.empty()) {
        QFileInfo fi(QString::fromStdString(opt.outPng));
        QDir().mkpath(fi.absolutePath());
        // Warm up once before timing HQ still
        renderer.renderFrame(cam, opt.width, opt.height, 0.0f, egl.fbo(), true);
        forest3d::HighQualityStillOptions hqOpts{};
        hqOpts.samples = opt.samples;
        const auto tHq0 = std::chrono::steady_clock::now();
        if (!renderer.saveHighQualityStillPng(cam, opt.width, opt.height, hqOpts, opt.outPng, 0.25f, &err)) {
            std::cerr << "Failed to render HQ still PNG: " << err << "\n";
            return 1;
        }
        const auto tHq1 = std::chrono::steady_clock::now();
        const double hqSec = std::chrono::duration<double>(tHq1 - tHq0).count();
        std::cout << std::fixed << std::setprecision(2)
                  << "[HQ-PNG] Wrote " << opt.outPng << " (" << opt.width << "x" << opt.height
                  << ", " << opt.samples << "x samples) in " << hqSec << " s\n";
    } else {
        // Warm-up frame + measured render
        renderer.renderFrame(cam, opt.width, opt.height, 0.0f, egl.fbo(), true);
        if (opt.benchmark || !opt.outPng.empty()) {
            renderer.renderFrame(cam, opt.width, opt.height, 0.25f, egl.fbo(), true);
            printStats(opt.scene + (opt.closeup ? " [closeup]" : " [overview]"), renderer.lastStats());
        }

        if (!opt.outPng.empty()) {
            QFileInfo fi(QString::fromStdString(opt.outPng));
            QDir().mkpath(fi.absolutePath());
            if (!egl.savePng(opt.outPng, &err)) {
                std::cerr << "Failed to save PNG: " << err << "\n";
                return 1;
            }
            std::cout << "[PNG] Wrote " << opt.outPng << " (" << opt.width << "x" << opt.height << ")\n";
        }
    }

    if (!opt.outVideo.empty()) {
        QFileInfo fi(QString::fromStdString(opt.outVideo));
        QDir().mkpath(fi.absolutePath());
        forest3d::VideoRecorder rec;
        if (!rec.start(opt.outVideo, opt.width, opt.height, opt.fps, 20, &err)) {
            std::cerr << "VideoRecorder start failed: " << err << "\n";
            return 1;
        }
        const float duration = scene.flythroughPath.empty() ? 2.0f : scene.flythroughPath.back().time_sec;
        std::vector<uint8_t> rgba;
        for (int f = 0; f < opt.frames; ++f) {
            const float u = (opt.frames > 1) ? static_cast<float>(f) / static_cast<float>(opt.frames - 1) : 0.0f;
            const float tSec = u * duration;
            forest3d::CameraState c = forest3d::evaluateCameraSpline(scene.flythroughPath, tSec);
            renderer.renderFrame(c, opt.width, opt.height, tSec, egl.fbo(), false);
            egl.readPixelsRgba(rgba);
            if (!rec.writeFrame(rgba.data(), opt.width, opt.height)) {
                std::cerr << "VideoRecorder writeFrame failed at frame " << f << "\n";
                rec.finish();
                return 1;
            }
        }
        if (!rec.finish()) {
            std::cerr << "ffmpeg exited with error\n";
            return 1;
        }
        std::cout << "[MP4] Wrote " << opt.outVideo << " (" << opt.frames << " frames @ " << opt.fps << " fps)\n";
    }

    renderer.shutdown();
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    const CliOptions opt = parseArgs(argc, argv);
    if (opt.headless) {
        return runHeadless(opt);
    }

    QApplication app(argc, argv);
    forest3d::viewer::MainWindow win(opt.pakPath, opt.terrainTexDir, opt.scene, opt.demPath, opt.pdbPath);
    win.show();
    return app.exec();
}
