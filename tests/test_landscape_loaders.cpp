#include "forest3d/PakLoader.h"
#include "forest3d/SceneData.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

static int g_failures = 0;

static void check(bool cond, const char* expr, int line) {
    if (!cond) {
        std::cerr << "[FAIL] line " << line << ": " << expr << "\n";
        ++g_failures;
    }
}

#define CHECK(expr) check((expr), #expr, __LINE__)

int main(int argc, char** argv) {
    if (argc < 4) {
        std::cerr << "Usage: test_landscape_loaders <trees.pak> <dem.elvb> <ecoviz0.pdb>\n";
        return 2;
    }
    const std::string pakPath = argv[1];
    const std::string demPath = argv[2];
    const std::string pdbPath = argv[3];

    // 1. Load trees.pak header & metadata + verify SpeciesMapper overrides & European codes
    forest3d::PakHeader hdr{};
    std::string err;
    CHECK(forest3d::PakAssetData::readHeader(pakPath, hdr, &err));
    CHECK(hdr.prototype_count == 151);
    CHECK(hdr.species_count >= 11);

    forest3d::PakAssetData pak;
    CHECK(pak.loadFromFile(pakPath, &err, false));
    if (!err.empty()) std::cerr << "pak err: " << err << "\n";
    CHECK(pak.prototypes.size() == 151);
    CHECK(pak.submeshes.size() >= 822);
    CHECK(pak.textures.size() >= 304);

    forest3d::SpeciesMapper mapper(pak);
    CHECK(mapper.availablePakSpecies().size() == pak.species.size());
    const auto directPiab = mapper.resolveSpeciesDetailed("piab");
    CHECK(directPiab.matchKind == forest3d::SpeciesMatchKind::Direct && directPiab.pakCode == "piab");
    const auto fbAcpl = mapper.resolveSpeciesDetailed("acpl");
    CHECK(fbAcpl.matchKind == forest3d::SpeciesMatchKind::BuiltInFallback && fbAcpl.pakCode == "acps");
    const auto unkRes = mapper.resolveSpeciesDetailed("xxxx");
    CHECK(unkRes.matchKind == forest3d::SpeciesMatchKind::DefaultFallback);

    // Runtime species overrides take precedence over both direct and fallback mappings
    CHECK(mapper.setSpeciesOverride("xxxx", "fasy"));
    const auto ovUnk = mapper.resolveSpeciesDetailed("XXXX");
    CHECK(ovUnk.matchKind == forest3d::SpeciesMatchKind::UserOverride && ovUnk.pakCode == "fasy");
    CHECK(mapper.setSpeciesOverride("piab", "qupe"));
    const auto ovDir = mapper.resolveSpeciesDetailed("piab");
    CHECK(ovDir.matchKind == forest3d::SpeciesMatchKind::UserOverride && ovDir.pakCode == "qupe");
    // Invalid target code must return false WITHOUT erasing existing valid overrides
    CHECK(!mapper.setSpeciesOverride("piab", "nonexistent_code"));
    const auto ovPreserved = mapper.resolveSpeciesDetailed("piab");
    CHECK(ovPreserved.matchKind == forest3d::SpeciesMatchKind::UserOverride && ovPreserved.pakCode == "qupe");
    CHECK(!mapper.setSpeciesOverride("xxxx", "nonexistent_code"));
    CHECK(mapper.resolveSpeciesDetailed("xxxx").pakCode == "fasy");
    mapper.clearSpeciesOverrides();
    CHECK(mapper.resolveSpeciesDetailed("piab").matchKind == forest3d::SpeciesMatchKind::Direct);
    CHECK(forest3d::packTintRgba(0x12, 0x34, 0x56, 0x78) == 0x12345678u);
    const char* test2Species[] = {"abal", "acpl", "acps", "algl", "alin", "alvi", "fasy",
                                  "frex", "lade", "piab", "soar", "soau", "tico", "ulgl"};
    for (const char* code : test2Species) {
        bool known = false;
        const uint16_t sid = mapper.resolveSpeciesId(code, &known);
        CHECK(known);
        CHECK(sid < pak.species.size());
    }

    // Living tree vs sapling selection
    const uint16_t sapId = mapper.selectLivingPrototype("piab", 1.8f);
    CHECK(static_cast<forest3d::AssetCategory>(pak.prototypes[sapId].category) == forest3d::AssetCategory::Sapling);
    const uint16_t trId = mapper.selectLivingPrototype("piab", 24.0f);
    CHECK(static_cast<forest3d::AssetCategory>(pak.prototypes[trId].category) == forest3d::AssetCategory::Tree);
    const uint16_t snId = mapper.selectDeadStandingPrototype("piab", 3, true);
    CHECK(static_cast<forest3d::AssetCategory>(pak.prototypes[snId].category) == forest3d::AssetCategory::DeadStanding);
    const uint16_t lgId = mapper.selectDeadLyingPrototype("fasy", 2, true);
    CHECK(static_cast<forest3d::AssetCategory>(pak.prototypes[lgId].category) == forest3d::AssetCategory::DeadLying);
    for (uint8_t pft = 1; pft <= 6; ++pft) {
        const uint16_t up = mapper.selectUnderstoryPrototype(pft, 1);
        CHECK(up != forest3d::PAK_INVALID_INDEX_U16 && up < pak.prototypes.size());
    }

    // 2. Load dem.elvb & check dimensions / height bounds / bilinear sampling
    forest3d::TerrainData dem;
    CHECK(forest3d::loadElvBinary(demPath, dem, &err));
    if (!err.empty()) std::cerr << "dem err: " << err << "\n";
    CHECK(dem.width == 7265);
    CHECK(dem.height == 9506);
    CHECK(dem.minElev >= 599.0f && dem.maxElev > 2600.0f);
    const float hMid = dem.sampleHeight(dem.worldWidth() * 0.5f, dem.worldDepth() * 0.5f);
    CHECK(std::isfinite(hMid) && hMid >= dem.minElev && hMid <= dem.maxElev);
    float nx, ny, nz;
    dem.sampleNormal(dem.worldWidth() * 0.5f, dem.worldDepth() * 0.5f, nx, ny, nz);
    CHECK(std::fabs(nx * nx + ny * ny + nz * nz - 1.0f) < 1e-4f && ny > 0.0f);

    // 3. Load text ecoviz0.pdb
    forest3d::PdbDataset pdb;
    CHECK(forest3d::loadPdb(pdbPath, pdb, &err));
    if (!err.empty()) std::cerr << "pdb err: " << err << "\n";
    CHECK(pdb.trees.size() == 423947);
    CHECK(pdb.cohorts.size() == 398956);

    // 4. Synthetic .pdbb round-trip test
    const std::string tmpPdbb = "/tmp/test_roundtrip.pdbb";
    {
        std::ofstream ofs(tmpPdbb, std::ios::binary);
        const std::string ver = "3.0";
        const int32_t slen = static_cast<int32_t>(ver.size());
        const int64_t ox = 1000, oy = 2000;
        const int32_t ts = 7, nt = 1, nc = 1;
        ofs.write(reinterpret_cast<const char*>(&slen), 4);
        ofs.write(ver.data(), slen);
        ofs.write(reinterpret_cast<const char*>(&ox), 8);
        ofs.write(reinterpret_cast<const char*>(&oy), 8);
        ofs.write(reinterpret_cast<const char*>(&ts), 4);
        ofs.write(reinterpret_cast<const char*>(&nt), 4);
        struct { int32_t id; char c[4]; int32_t x, y; float h, r, d; int32_t st; } a{42, {'p','i','a','b'}, 10, 20, 22.5f, 3.1f, 35.0f, 1};
        ofs.write(reinterpret_cast<const char*>(&a), sizeof(a));
        ofs.write(reinterpret_cast<const char*>(&nc), 4);
        struct { int32_t xs, ys; char c[4]; float d, h, n; } b{12, 24, {'f','a','s','y'}, 0.5f, 1.8f, 6.0f};
        ofs.write(reinterpret_cast<const char*>(&b), sizeof(b));
    }
    forest3d::PdbDataset pdbb;
    CHECK(forest3d::loadPdbBinary(tmpPdbb, pdbb, &err));
    std::remove(tmpPdbb.c_str());
    CHECK(pdbb.originX == 1000 && pdbb.originY == 2000 && pdbb.timestep == 7);
    CHECK(pdbb.trees.size() == 1 && std::strcmp(pdbb.trees[0].speciesCode, "piab") == 0 && pdbb.trees[0].status == 1);
    CHECK(pdbb.cohorts.size() == 1 && std::strcmp(pdbb.cohorts[0].speciesCode, "fasy") == 0 && std::fabs(pdbb.cohorts[0].height - 1.8f) < 1e-4f);

    // 5. Quantization round-trip via tileWorldInstances
    std::vector<forest3d::WorldTreeEntry> entries;
    entries.push_back({123.45f, 987.65f, 456.78f, 21.5f, 3.2f, trId, 64, 128, forest3d::packTreeFlags(forest3d::LifeState::Alive)});
    entries.push_back({612.34f, 1002.1f, 912.55f, 14.0f, 2.1f, snId, 200, 50, forest3d::packTreeFlags(forest3d::LifeState::DeadStanding, 3)});
    std::vector<forest3d::TreeTileHeader> tiles;
    std::vector<forest3d::TreeInstance> insts;
    forest3d::tileWorldInstances(entries, 500.0f, tiles, insts);
    CHECK(tiles.size() == 2 && insts.size() == 2);
    const float rx0 = forest3d::dequantizeCoord16(insts[0].qx, tiles[0].origin[0], tiles[0].extent[0]);
    const float ry0 = forest3d::dequantizeCoord16(insts[0].qy, tiles[0].origin[1], tiles[0].extent[1]);
    const float rz0 = forest3d::dequantizeCoord16(insts[0].qz, tiles[0].origin[2], tiles[0].extent[2]);
    CHECK(std::fabs(rx0 - 123.45f) < 0.02f && std::fabs(ry0 - 987.65f) < 0.02f && std::fabs(rz0 - 456.78f) < 0.02f);

    // 6. Build instances from real dem.elvb + ecoviz0.pdb (auto-center fallback test)
    std::vector<forest3d::TreeTileHeader> dTiles;
    std::vector<forest3d::TreeInstance> dInsts;
    forest3d::SaplingGridData dSaps;
    std::string warn;
    forest3d::buildInstancesFromPdb(pdb, dem, mapper, dTiles, dInsts, dSaps, &warn);
    std::cout << "Dataset warn: " << warn << "\n";
    std::cout << "Dataset placed: " << dInsts.size() << " trees in " << dTiles.size()
              << " tiles, sapling grid " << dSaps.width << "x" << dSaps.height << "\n";
    CHECK(dInsts.size() > 350000);
    CHECK(!dTiles.empty());
    CHECK(dSaps.isValid());

    if (g_failures == 0) {
        std::cout << "ALL LANDSCAPE LOADER TESTS PASSED!\n";
        return 0;
    }
    std::cerr << g_failures << " test(s) FAILED.\n";
    return 1;
}
