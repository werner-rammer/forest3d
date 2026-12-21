#include "SceneGenerators.h"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <random>

namespace forest3d::viewer {

namespace {

uint32_t hash2(uint32_t x, uint32_t y) noexcept {
    uint32_t h = x * 374761393u + y * 668265263u;
    h = (h ^ (h >> 13u)) * 1274126177u;
    return h ^ (h >> 16u);
}

float valueNoise(float x, float z) noexcept {
    const int xi = static_cast<int>(std::floor(x));
    const int zi = static_cast<int>(std::floor(z));
    const float fx = x - xi;
    const float fz = z - zi;
    const float u = fx * fx * (3.0f - 2.0f * fx);
    const float v = fz * fz * (3.0f - 2.0f * fz);

    auto r = [](int a, int b) {
        return static_cast<float>(hash2(static_cast<uint32_t>(a), static_cast<uint32_t>(b)) & 0xFFFFu) / 65535.0f;
    };
    const float a = r(xi, zi);
    const float b = r(xi + 1, zi);
    const float c = r(xi, zi + 1);
    const float d = r(xi + 1, zi + 1);
    return (a + (b - a) * u) + ((c - a) + (a - b - c + d) * u) * v;
}

float fbm(float x, float z, int octaves) noexcept {
    float sum = 0.0f;
    float amp = 0.5f;
    float freq = 1.0f;
    float norm = 0.0f;
    for (int i = 0; i < octaves; ++i) {
        sum += valueNoise(x * freq, z * freq) * amp;
        norm += amp;
        amp *= 0.5f;
        freq *= 2.05f;
    }
    return sum / std::max(norm, 1e-6f);
}

}  // namespace

// =============================================================================
// (a) Species & LOD Gallery
// =============================================================================
SceneData buildGalleryScene(const PakAssetData& pak, const SpeciesMapper& mapper) {
    SceneData scene;
    scene.name = "Species & LOD Gallery";

    // Flat meadow terrain (420 x 260 m, 4 m cell)
    const int gw = 106, gh = 66;
    scene.terrain.width = gw;
    scene.terrain.height = gh;
    scene.terrain.cellSize = 4.0f;
    scene.terrain.elevations.assign(static_cast<size_t>(gw) * gh, 100.0f);
    for (int z = 0; z < gh; ++z) {
        for (int x = 0; x < gw; ++x) {
            const float wx = x * 4.0f;
            const float wz = z * 4.0f;
            // Subtle backdrop hill along north edge so sky/fog reads cleanly
            const float hill = (wz < 48.0f) ? std::pow((48.0f - wz) / 48.0f, 1.8f) * (18.0f + 8.0f * fbm(wx * 0.015f, wz * 0.015f, 3)) : 0.0f;
            scene.terrain.elevations[static_cast<size_t>(z) * gw + x] = 100.0f + hill + 0.15f * fbm(wx * 0.05f, wz * 0.05f, 2);
        }
    }
    scene.terrain.recomputeBounds();

    // Populate 2x2 m understory showcase strips in foreground
    scene.understory.width = 210;
    scene.understory.height = 130;
    scene.understory.cellSize = 2.0f;
    UnderstoryCell defaultCell{};
    defaultCell.lif_u8 = 235;
    defaultCell.flags_u8 = UNDERSTORY_CELL_VALID;
    scene.understory.cells.assign(210u * 130u, defaultCell);

    // Subtle meadow grass background
    for (int cz = 22; cz < 115; ++cz) {
        for (int cx = 10; cx < 200; ++cx) {
            const uint32_t h = hash2(cx, cz);
            if ((h % 10u) < 3u) {
                auto& c = scene.understory.cells[static_cast<size_t>(cz) * 210u + cx];
                c.lif_u8 = 235;
                c.flags_u8 = UNDERSTORY_CELL_VALID;
                c.layers[0] = packUnderstoryLayer(1, static_cast<uint8_t>((h >> 4) % 2), 0.45f);
            }
        }
    }

    // 6 dedicated PFT patches (grass, sedge, forb, fern, dwarf shrub, shrub) across size states 0..2
    std::vector<WorldTreeEntry> entries;
    const float yBase = 100.0f;
    const float frontZ = 205.0f;
    for (uint8_t pft = 1; pft <= 6; ++pft) {
        const float px = 38.0f + (pft - 1) * 58.0f;
        for (uint8_t sz = 0; sz < 3; ++sz) {
            const uint16_t pid = mapper.selectUnderstoryPrototype(pft, sz);
            if (pid == PAK_INVALID_INDEX_U16 || pid >= pak.prototypes.size()) continue;
            const auto& pr = pak.prototypes[pid];
            // Cluster of 4 plants per PFT/size state so it's clearly visible
            for (int k = 0; k < 4; ++k) {
                const float ox = (k % 2) * 2.2f - 1.1f;
                const float oz = (k / 2) * 2.2f - 1.1f;
                WorldTreeEntry e{};
                e.x = px + sz * 9.0f + ox;
                e.z = frontZ + oz;
                e.y = scene.terrain.sampleHeight(e.x, e.z) - 0.02f;
                e.height = pr.nominal_height * (0.95f + 0.12f * k);
                e.radius = pr.crown_radius * (0.95f + 0.10f * k);
                e.model_id = pid;
                e.yaw_u8 = static_cast<uint8_t>((pft * 53 + sz * 71 + k * 61) & 0xFF);
                e.aux_u8 = static_cast<uint8_t>((k * 55 + 40) & 0xFF);
                e.flags = packTreeFlags(LifeState::Alive);
                entries.push_back(e);
            }
        }
    }

    // All 11 species lined up left-to-right; Z rows show:
    //   Back row (Z=72):  Mature tree (forced LOD 0..3 via separate gallery clones below -> actually showcase LOD0 vs LOD1/2/3 in X or Z!)
    //   Actually, let's place ALL 11 species along X (spacing 32 m), and 4 depth rows:
    //   Z = 75:  LOD0-distance mature closed-canopy
    //   Z = 105: Mature open-canopy (-o)
    //   Z = 135: Sapling (< 4 m)
    //   Z = 165: Standing snag (conifer/broadleaf decay class 2 & 4) + Lying log (+X, decay class 2 & windthrow)
    //   WAIT: ForestRenderer forces ONE global LOD if forceLod >= 0, OR natural distance LOD.
    //   Let's arrange the gallery so all 11 species stand clearly in two crisp rows for overview/closeup/autumn,
    //   and we can also render forced-LOD shots (LOD0, LOD1, LOD2, LOD3) from the exact same camera for direct A/B comparison!
    const uint32_t nSp = static_cast<uint32_t>(pak.species.size());
    for (uint32_t i = 0; i < nSp; ++i) {
        const float x = 42.0f + i * 33.0f;
        const bool isCon = mapper.isConifer(static_cast<uint16_t>(i));

        // Row 1 (back, Z = 86): mature closed-canopy (~20-26 m)
        {
            const uint16_t pid = mapper.selectLivingPrototype(static_cast<uint16_t>(i), isCon ? 24.0f : 22.0f, 0.0f, false);
            const auto& pr = pak.prototypes[pid];
            WorldTreeEntry e{};
            e.x = x; e.z = 86.0f; e.y = scene.terrain.sampleHeight(e.x, e.z);
            e.height = pr.nominal_height; e.radius = pr.crown_radius;
            e.model_id = pid;
            e.yaw_u8 = static_cast<uint8_t>((i * 47) & 0xFF);
            e.aux_u8 = 128;
            e.flags = packTreeFlags(LifeState::Alive);
            entries.push_back(e);
        }

        // Row 2 (mid, Z = 128): open-canopy (-o) mature variant (~14-20 m)
        {
            const uint16_t pid = mapper.selectLivingPrototype(static_cast<uint16_t>(i), 16.0f, 0.0f, true);
            const auto& pr = pak.prototypes[pid];
            WorldTreeEntry e{};
            e.x = x; e.z = 128.0f; e.y = scene.terrain.sampleHeight(e.x, e.z);
            e.height = pr.nominal_height; e.radius = pr.crown_radius;
            e.model_id = pid;
            e.yaw_u8 = static_cast<uint8_t>((i * 89 + 30) & 0xFF);
            e.aux_u8 = 180;
            e.flags = packTreeFlags(LifeState::Alive);
            entries.push_back(e);
        }

        // Row 3 (front-mid, Z = 158): young sapling (< 4 m)
        {
            const uint16_t pid = mapper.selectLivingPrototype(static_cast<uint16_t>(i), 2.4f, 0.0f, false);
            const auto& pr = pak.prototypes[pid];
            WorldTreeEntry e{};
            e.x = x; e.z = 158.0f; e.y = scene.terrain.sampleHeight(e.x, e.z);
            e.height = pr.nominal_height; e.radius = pr.crown_radius;
            e.model_id = pid;
            e.yaw_u8 = static_cast<uint8_t>((i * 113 + 70) & 0xFF);
            e.aux_u8 = 95;
            e.flags = packTreeFlags(LifeState::Alive);
            entries.push_back(e);
        }
    }

    // Deadwood showcase row (Z = 180): standing snags (decay 1..5) + lying logs (decay 1..5 incl. root plate)
    for (int k = 0; k < 6; ++k) {
        const float sx = 55.0f + k * 28.0f;
        const uint8_t dc = static_cast<uint8_t>(std::min(k + 1, 5));
        const uint16_t spId = (k % 2 == 0) ? mapper.resolveSpeciesId("piab") : mapper.resolveSpeciesId("fasy");
        const bool broken = (k >= 3);
        const uint16_t pid = mapper.selectDeadStandingPrototype(spId, dc, broken);
        const auto& pr = pak.prototypes[pid];
        WorldTreeEntry e{};
        e.x = sx; e.z = 179.0f; e.y = scene.terrain.sampleHeight(e.x, e.z);
        e.height = pr.nominal_height; e.radius = pr.crown_radius;
        e.model_id = pid;
        e.yaw_u8 = static_cast<uint8_t>(k * 43);
        e.aux_u8 = 128;
        e.flags = packTreeFlags(LifeState::DeadStanding, dc, (k == 1) ? DeathReason::BarkBeetle : DeathReason::Normal, true);
        entries.push_back(e);
    }
    for (int k = 0; k < 6; ++k) {
        const float lx = 235.0f + k * 25.0f;
        const uint8_t dc = static_cast<uint8_t>(std::min(k + 1, 5));
        const uint16_t spId = (k % 2 == 0) ? mapper.resolveSpeciesId("piab") : mapper.resolveSpeciesId("fasy");
        const bool rootPlate = (k == 0 || k == 3);
        const uint16_t pid = mapper.selectDeadLyingPrototype(spId, dc, rootPlate);
        const auto& pr = pak.prototypes[pid];
        WorldTreeEntry e{};
        e.x = lx; e.z = 183.0f; e.y = scene.terrain.sampleHeight(e.x, e.z);
        e.height = pr.nominal_height; e.radius = pr.crown_radius;
        e.model_id = pid;
        e.yaw_u8 = static_cast<uint8_t>((k % 2 == 0) ? 20 : 210);
        e.aux_u8 = 128;
        e.flags = packTreeFlags(LifeState::DeadLying, dc, rootPlate ? DeathReason::Wind : DeathReason::Normal, true, true);
        entries.push_back(e);
    }

    tileWorldInstances(entries, 500.0f, scene.tiles, scene.instances);

    // Preset cameras
    scene.defaultCamera = {0.0f, {205.0f, yBase + 36.0f, 265.0f}, {205.0f, yBase + 11.0f, 130.0f}, 48.0f};
    scene.closeupCamera = {0.0f, {196.0f, yBase + 11.0f, 218.0f}, {205.0f, yBase + 8.0f, 128.0f}, 48.0f};
    scene.flythroughPath = {
        {0.0f,  { 30.0f, yBase + 38.0f, 260.0f}, {140.0f, yBase + 10.0f, 120.0f}, 48.0f},
        {4.0f,  {205.0f, yBase + 26.0f, 250.0f}, {205.0f, yBase + 10.0f, 130.0f}, 48.0f},
        {8.0f,  {380.0f, yBase + 38.0f, 260.0f}, {270.0f, yBase + 10.0f, 120.0f}, 48.0f},
    };
    scene.defaultSettings.fog_density = 0.00018f;
    scene.defaultSettings.sun_azimuth_deg = 152.0f;
    scene.defaultSettings.sun_elevation_deg = 34.0f;
    scene.defaultSettings.season_day_of_yr = 180.0f;
    scene.defaultSettings.wind_strength = 0.25f;
    return scene;
}

// =============================================================================
// (b) 1.5M-Tree Alpine Mountain Valley Stress Test
// =============================================================================
SceneData buildValleyStressScene(const PakAssetData& pak,
                                 const SpeciesMapper& mapper,
                                 size_t targetTreeCount) {
    SceneData scene;
    scene.name = "1.5M-Tree Alpine Valley";

    // 4000 x 4000 m procedural alpine U-shaped valley at 4 m DEM resolution (1001 x 1001)
    const int gw = 1001, gh = 1001;
    const float cs = 4.0f;
    scene.terrain.width = gw;
    scene.terrain.height = gh;
    scene.terrain.cellSize = cs;
    scene.terrain.elevations.resize(static_cast<size_t>(gw) * gh);

    for (int rz = 0; rz < gh; ++rz) {
        const float wz = rz * cs;
        const float nz = wz / 4000.0f;
        // Gently meandering valley trough running North-South along X ≈ 2000 m
        const float valleyCx = 2000.0f + 420.0f * std::sin(nz * 4.5f) + 180.0f * std::cos(nz * 9.0f);
        for (int rx = 0; rx < gw; ++rx) {
            const float wx = rx * cs;
            const float distV = std::fabs(wx - valleyCx) / 1450.0f;
            const float uProfile = std::pow(std::clamp(distV, 0.0f, 1.4f), 1.65f);
            const float ridge = fbm(wx * 0.00085f + 3.1f, wz * 0.00085f + 7.4f, 5);
            const float detail = fbm(wx * 0.0045f, wz * 0.0045f, 3);
            const float headwall = std::pow(std::clamp(1.0f - nz * 1.45f, 0.0f, 1.0f), 2.2f) * 620.0f;
            const float h = 840.0f + uProfile * 1180.0f + (ridge - 0.35f) * 480.0f * (0.3f + uProfile)
                          + detail * 42.0f + headwall + nz * 120.0f;
            scene.terrain.elevations[static_cast<size_t>(rz) * gw + rx] = h;
        }
    }
    scene.terrain.recomputeBounds();

    // Cache species IDs
    const uint16_t spFasy = mapper.resolveSpeciesId("fasy");
    const uint16_t spAcps = mapper.resolveSpeciesId("acps");
    const uint16_t spQupe = mapper.resolveSpeciesId("qupe");
    const uint16_t spBepe = mapper.resolveSpeciesId("bepe");
    const uint16_t spSoau = mapper.resolveSpeciesId("soau");
    const uint16_t spPiab = mapper.resolveSpeciesId("piab");
    const uint16_t spAbal = mapper.resolveSpeciesId("abal");
    const uint16_t spLade = mapper.resolveSpeciesId("lade");
    const uint16_t spPice = mapper.resolveSpeciesId("pice");
    const uint16_t spPimu = mapper.resolveSpeciesId("pimu");
    const uint16_t spPisy = mapper.resolveSpeciesId("pisy");

    // Precompute prototype buckets per (speciesId, 4 height bins) to generate 1.5M trees in ~1-2 sec
    struct ProtoCache {
        uint16_t living[16][5]{};
        uint16_t snag[16][2]{};
        uint16_t log[16][2]{};
    } pcache;
    for (uint16_t sp = 0; sp < static_cast<uint16_t>(std::min<size_t>(pak.species.size(), 16)); ++sp) {
        const float hs[5] = {2.5f, 8.0f, 15.0f, 24.0f, 34.0f};
        for (int b = 0; b < 5; ++b) {
            pcache.living[sp][b] = mapper.selectLivingPrototype(sp, hs[b], 0.0f, (b == 1 || b == 2) && (sp == spLade));
        }
        pcache.snag[sp][0] = mapper.selectDeadStandingPrototype(sp, 2, false);
        pcache.snag[sp][1] = mapper.selectDeadStandingPrototype(sp, 4, true);
        pcache.log[sp][0]  = mapper.selectDeadLyingPrototype(sp, 2, true);
        pcache.log[sp][1]  = mapper.selectDeadLyingPrototype(sp, 4, false);
    }

    // Generate 1,500,000 trees distributed realistically across elevation & slope belts
    std::vector<WorldTreeEntry> entries;
    entries.reserve(targetTreeCount);

    std::mt19937 rng(20261219u);
    std::uniform_real_distribution<float> u01(0.0f, 1.0f);
    std::uniform_real_distribution<float> uWorld(12.0f, 3988.0f);

    size_t attempts = 0;
    const size_t maxAttempts = targetTreeCount * 6;
    while (entries.size() < targetTreeCount && attempts < maxAttempts) {
        ++attempts;
        const float wx = uWorld(rng);
        const float wz = uWorld(rng);
        const float wy = scene.terrain.sampleHeight(wx, wz);

        // Treeline cutoff at ~1920 m + rocky ridge noise
        const float treeLine = 1860.0f + (fbm(wx * 0.002f, wz * 0.002f, 2) - 0.5f) * 180.0f;
        if (wy > treeLine) continue;

        float nx, ny, nz;
        scene.terrain.sampleNormal(wx, wz, nx, ny, nz);
        if (ny < 0.72f) continue;  // Skip sheer rock cliffs (> ~44 deg)

        // Small alpine meadows / valley floor clearing along stream
        const float meadow = fbm(wx * 0.0032f + 11.0f, wz * 0.0032f + 5.0f, 2);
        if (wy < 920.0f && meadow < 0.34f) continue;

        const float r = u01(rng);
        uint16_t spId = spPiab;
        if (wy < 1220.0f) {
            if (r < 0.30f) spId = spFasy;
            else if (r < 0.44f) spId = spAcps;
            else if (r < 0.52f) spId = spQupe;
            else if (r < 0.58f) spId = spBepe;
            else if (r < 0.62f) spId = spSoau;
            else if (r < 0.84f) spId = spPiab;
            else if (r < 0.94f) spId = spAbal;
            else spId = spPisy;
        } else if (wy < 1580.0f) {
            if (r < 0.56f) spId = spPiab;
            else if (r < 0.72f) spId = spAbal;
            else if (r < 0.86f) spId = spLade;
            else if (r < 0.94f) spId = spFasy;
            else spId = spSoau;
        } else {
            if (r < 0.38f) spId = spLade;
            else if (r < 0.66f) spId = spPice;
            else if (r < 0.86f) spId = spPimu;
            else spId = spPiab;
        }

        const float stateRoll = u01(rng);
        WorldTreeEntry e{};
        e.x = wx;
        e.y = wy;
        e.z = wz;
        e.yaw_u8 = static_cast<uint8_t>(u01(rng) * 255.0f);
        e.aux_u8 = static_cast<uint8_t>(u01(rng) * 255.0f);

        if (stateRoll < 0.025f && wy < treeLine - 60.0f) {
            // Standing snag
            const int broken = (u01(rng) < 0.5f) ? 1 : 0;
            const uint16_t pid = pcache.snag[spId][broken];
            const auto& pr = pak.prototypes[pid];
            e.model_id = pid;
            e.height = pr.nominal_height * (0.75f + 0.50f * u01(rng));
            e.radius = pr.crown_radius;
            const uint8_t dc = static_cast<uint8_t>(1 + (rng() % 5));
            e.flags = packTreeFlags(LifeState::DeadStanding, dc, (u01(rng) < 0.25f) ? DeathReason::BarkBeetle : DeathReason::Normal, true);
        } else if (stateRoll < 0.042f && wy < treeLine - 60.0f) {
            // Lying terrain-conforming deadwood log
            const int style = (u01(rng) < 0.4f) ? 0 : 1;
            const uint16_t pid = pcache.log[spId][style];
            const auto& pr = pak.prototypes[pid];
            e.model_id = pid;
            e.height = pr.nominal_height * (0.70f + 0.55f * u01(rng));
            e.radius = pr.crown_radius * (0.85f + 0.35f * u01(rng));
            const uint8_t dc = static_cast<uint8_t>(1 + (rng() % 5));
            e.flags = packTreeFlags(LifeState::DeadLying, dc, style == 0 ? DeathReason::Wind : DeathReason::Normal, true, true);
        } else {
            // Living tree scaled by altitude (dwarf krummholz near treeline)
            const float elevFactor = std::clamp((treeLine - wy) / 480.0f, 0.25f, 1.0f);
            float hM = (4.5f + 27.0f * std::pow(u01(rng), 1.35f)) * elevFactor;
            if (spId == spPimu) hM = 1.2f + 2.6f * u01(rng);
            int hBin = (hM < 4.0f) ? 0 : (hM < 11.0f ? 1 : (hM < 19.0f ? 2 : (hM < 29.0f ? 3 : 4)));
            const uint16_t pid = pcache.living[spId][hBin];
            const auto& pr = pak.prototypes[pid];
            e.model_id = pid;
            e.height = hM;
            e.radius = pr.crown_radius * (hM / std::max(pr.nominal_height, 0.2f)) * (0.85f + 0.30f * u01(rng));
            e.flags = packTreeFlags(LifeState::Alive);
        }
        entries.push_back(e);
    }

    tileWorldInstances(entries, 500.0f, scene.tiles, scene.instances);

    // Populate 2x2 m UnderstoryCell (1000 x 1000 at 4 m = 8 MB, lightweight & full coverage;
    // wait: use 2000 x 2000 at 2 m = 32 MB to match spec!)
    scene.understory.width = 2000;
    scene.understory.height = 2000;
    scene.understory.cellSize = 2.0f;
    scene.understory.cells.resize(2000u * 2000u);
    for (int rz = 0; rz < 2000; ++rz) {
        const float wz = (rz + 0.5f) * 2.0f;
        for (int rx = 0; rx < 2000; ++rx) {
            const float wx = (rx + 0.5f) * 2.0f;
            const float h = scene.terrain.sampleHeight(wx, wz);
            UnderstoryCell cell{};
            const uint32_t hv = hash2(rx, rz);
            if (h < 1920.0f) {
                cell.flags_u8 = UNDERSTORY_CELL_VALID;
                const float lif = (h > 1750.0f || h < 920.0f) ? 0.85f : 0.48f;
                cell.lif_u8 = static_cast<uint8_t>(std::lround(lif * 255.0f));
                const uint8_t pft0 = (h < 1500.0f) ? 1u : ((h < 1750.0f) ? 2u : 5u);
                const float cov = 0.35f + 0.55f * (static_cast<float>(hv & 0xFFu) / 255.0f);
                cell.layers[0] = packUnderstoryLayer(pft0, static_cast<uint8_t>((hv >> 8) % 3), cov);
                if ((hv & 0x3000u) == 0u) {
                    const uint8_t pft1 = (h < 1300.0f) ? 4u : 3u;
                    cell.layers[1] = packUnderstoryLayer(pft1, static_cast<uint8_t>((hv >> 14) % 3), 0.55f);
                }
                if ((hv & 0xF0000u) == 0u && h < 1650.0f) {
                    cell.layers[2] = packUnderstoryLayer(6u, static_cast<uint8_t>((hv >> 20) % 2), 0.60f);
                }
            }
            scene.understory.cells[static_cast<size_t>(rz) * 2000u + rx] = cell;
        }
    }

    // Populate sparse 2x2 m SaplingCellGPU grid (2000 x 2000 = 32 MB)
    scene.saplings.width = 2000;
    scene.saplings.height = 2000;
    scene.saplings.cellSize = 2.0f;
    scene.saplings.cells.resize(2000u * 2000u);
    for (int rz = 0; rz < 2000; ++rz) {
        for (int rx = 0; rx < 2000; ++rx) {
            const uint32_t hv = hash2(rx + 997, rz + 521);
            if ((hv & 0x1Fu) != 0u) continue;
            const float h = scene.terrain.sampleHeight((rx + 0.5f) * 2.0f, (rz + 0.5f) * 2.0f);
            if (h > 1860.0f) continue;
            const uint16_t spId = (h < 1200.0f) ? spFasy : ((h < 1600.0f) ? spPiab : spLade);
            const float sH = 0.6f + 2.8f * (static_cast<float>((hv >> 8) & 0xFFu) / 255.0f);
            scene.saplings.cells[static_cast<size_t>(rz) * 2000u + rx].slots[0] =
                packSaplingSlot(static_cast<uint8_t>(spId + 1), sH);
        }
    }

    const float eyeX = 2050.0f, eyeZ = 3380.0f;
    const float tgtX = 1980.0f, tgtZ = 1850.0f;
    const float eyeY = scene.terrain.sampleHeight(eyeX, eyeZ) + 210.0f;
    const float tgtY = scene.terrain.sampleHeight(tgtX, tgtZ) + 45.0f;
    scene.defaultCamera = {0.0f, {eyeX, eyeY, eyeZ}, {tgtX, tgtY, tgtZ}, 52.0f};

    const float cX = 2080.0f, cZ = 2520.0f;
    const float cTgtX = 2030.0f, cTgtZ = 2400.0f;
    scene.closeupCamera = {
        0.0f,
        {cX, scene.terrain.sampleHeight(cX, cZ) + 18.0f, cZ},
        {cTgtX, scene.terrain.sampleHeight(cTgtX, cTgtZ) + 10.0f, cTgtZ},
        52.0f
    };

    scene.flythroughPath = {
        {0.0f,  {2050.0f, scene.terrain.sampleHeight(2050.0f, 3450.0f) + 240.0f, 3450.0f}, {1980.0f, 1020.0f, 2100.0f}, 52.0f},
        {3.5f,  {2120.0f, scene.terrain.sampleHeight(2120.0f, 2750.0f) + 110.0f, 2750.0f}, {1960.0f, 1000.0f, 1650.0f}, 52.0f},
        {7.0f,  {1840.0f, scene.terrain.sampleHeight(1840.0f, 1950.0f) + 150.0f, 1950.0f}, {2100.0f, 1140.0f,  950.0f}, 52.0f},
    };

    scene.defaultSettings.fog_density = 0.00018f;
    scene.defaultSettings.sun_azimuth_deg = 128.0f;
    scene.defaultSettings.sun_elevation_deg = 32.0f;
    scene.defaultSettings.season_day_of_yr = 180.0f;
    return scene;
}

// =============================================================================
// (c) Real .elv/.elvb + .pdb/.pdbb Dataset Loader
// =============================================================================
bool buildDatasetScene(const PakAssetData&,
                       const SpeciesMapper& mapper,
                       const std::string& demPath,
                       const std::string& pdbPath,
                       SceneData& outScene,
                       std::string* outWarning,
                       std::string* outError) {
    outScene = SceneData{};
    outScene.name = "EcoViz Dataset";

    if (!loadElevationFile(demPath, outScene.terrain, outError)) {
        return false;
    }
    PdbDataset pdb;
    if (!loadPdbFile(pdbPath, pdb, outError)) {
        return false;
    }

    float anchorX = outScene.terrain.worldWidth() * 0.5f;
    float anchorZ = outScene.terrain.worldDepth() * 0.5f;
    buildInstancesFromPdb(pdb, outScene.terrain, mapper,
                          outScene.tiles, outScene.instances, outScene.saplings,
                          outWarning, &anchorX, &anchorZ);

    const float tgtY = outScene.terrain.sampleHeight(anchorX, anchorZ);
    const float eyeX = anchorX + 1150.0f;
    const float eyeZ = anchorZ + 1250.0f;
    const float eyeY = std::max(outScene.terrain.sampleHeight(eyeX, eyeZ) + 320.0f, tgtY + 420.0f);
    outScene.defaultCamera = {0.0f, {eyeX, eyeY, eyeZ}, {anchorX, tgtY + 25.0f, anchorZ}, 50.0f};

    const float cx = anchorX + 120.0f;
    const float cz = anchorZ + 165.0f;
    outScene.closeupCamera = {
        0.0f,
        {cx, outScene.terrain.sampleHeight(cx, cz) + 28.0f, cz},
        {anchorX, tgtY + 14.0f, anchorZ},
        50.0f
    };
    outScene.flythroughPath = {
        outScene.defaultCamera,
        {3.0f, {anchorX + 480.0f, std::max(outScene.terrain.sampleHeight(anchorX + 480.0f, anchorZ + 600.0f) + 120.0f, tgtY + 140.0f), anchorZ + 600.0f}, {anchorX, tgtY + 20.0f, anchorZ}, 50.0f},
        {6.0f, {anchorX - 380.0f, std::max(outScene.terrain.sampleHeight(anchorX - 380.0f, anchorZ + 480.0f) + 160.0f, tgtY + 190.0f), anchorZ + 480.0f}, {anchorX, tgtY + 20.0f, anchorZ}, 50.0f},
    };
    outScene.defaultSettings.fog_density = 0.00014f;
    outScene.defaultSettings.sun_azimuth_deg = 138.0f;
    outScene.defaultSettings.sun_elevation_deg = 34.0f;
    return true;
}

}  // namespace forest3d::viewer
