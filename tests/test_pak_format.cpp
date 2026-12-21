// =============================================================================
// forest3d — C++17 Verification Test Suite for PakFormat.h, Types.h & trees.pak
// =============================================================================
// Compile & run:
//   g++ -O2 -std=c++17 -Wall -Wextra -Iinclude tests/test_pak_format.cpp -lzstd -o /tmp/test_pak_format
//   /tmp/test_pak_format testdata/trees.pak
// =============================================================================

#include "forest3d/PakFormat.h"
#include "forest3d/Types.h"

#include <zstd.h>

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <set>
#include <string>
#include <vector>

using namespace forest3d;

static int g_failures = 0;

#define CHECK(cond, ...)                                            \
    do {                                                            \
        if (!(cond)) {                                              \
            std::fprintf(stderr, "[FAIL] %s:%d: ", __FILE__, __LINE__); \
            std::fprintf(stderr, __VA_ARGS__);                      \
            std::fputc('\n', stderr);                               \
            ++g_failures;                                           \
        }                                                           \
    } while (0)

// Standard IEEE 802.3 CRC32 (matches Python zlib.crc32)
static uint32_t calcCRC32(const uint8_t* data, size_t len) {
    static uint32_t table[256];
    static bool init = false;
    if (!init) {
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = i;
            for (int k = 0; k < 8; ++k) {
                c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
            }
            table[i] = c;
        }
        init = true;
    }
    uint32_t c = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; ++i) {
        c = table[(c ^ data[i]) & 0xFFu] ^ (c >> 8);
    }
    return c ^ 0xFFFFFFFFu;
}

static void testMathAndTypes() {
    // 1. Hemi-octahedral bijection round-trip (corners, pole, interior, clamped equator)
    const float testPts[][2] = {
        {0.0f, 0.0f}, {1.0f, 0.0f}, {0.0f, 1.0f}, {1.0f, 1.0f},
        {0.5f, 0.5f}, {0.25f, 0.75f}, {0.8f, 0.2f}, {0.13f, 0.41f},
    };
    for (const auto& pt : testPts) {
        float dx, dy, dz, s2, t2;
        hemiOctahedralGridToDir(pt[0], pt[1], dx, dy, dz);
        float len = std::sqrt(dx * dx + dy * dy + dz * dz);
        CHECK(std::fabs(len - 1.0f) < 1e-5f, "Non-unit hemi-oct dir: len=%f", len);
        CHECK(dy >= -1e-6f, "Negative Y on upper hemisphere: %f", dy);
        dirToHemiOctahedralGrid(dx, dy, dz, s2, t2);
        CHECK(std::fabs(s2 - pt[0]) < 1e-5f && std::fabs(t2 - pt[1]) < 1e-5f,
              "Hemi-oct round-trip failed: (%f,%f) -> (%f,%f)", pt[0], pt[1], s2, t2);
    }
    // Check negative dy clamps safely to equator
    {
        float s, t;
        dirToHemiOctahedralGrid(1.0f, -0.5f, 0.0f, s, t);
        CHECK(std::fabs(s - 1.0f) < 1e-5f && std::fabs(t - 0.0f) < 1e-5f, "Negative dy clamp failed");
    }

    // 2. float16 round-trip edge cases (including odd/even exponent mantissa round-up boundaries!)
    const float fVals[] = {
        0.0f, -0.0f, 0.05f, 0.4f, 0.9999f, 1.3f, 1.9996f, 3.95f, 3.999f,
        7.999f, 15.995f, 25.0f, 31.995f, 42.5f, 63.99f, 0.0001f
    };
    for (float v : fVals) {
        uint16_t h = floatToHalf(v);
        float back = halfToFloat(h);
        CHECK(std::fabs(back - v) <= std::max(1e-4f, std::fabs(v) * 2e-3f),
              "float16 round-trip failed: %f -> 0x%04x -> %f", v, h, back);
    }
    CHECK(std::isinf(halfToFloat(floatToHalf(65520.0f))), "Max-half round-up overflow should become Inf");
    CHECK(std::isinf(halfToFloat(floatToHalf(1e9f))), "Overflow should become Inf");
    CHECK(std::isnan(halfToFloat(floatToHalf(NAN))), "NaN should stay NaN");

    // 3. TreeInstance flags & coordinate quantization
    for (int st = 0; st < 4; ++st) {
        for (uint8_t dc = 0; dc <= 5; ++dc) {
            for (int r = 0; r <= 5; ++r) {
                uint16_t fl = packTreeFlags(static_cast<LifeState>(st), dc,
                                            static_cast<DeathReason>(r),
                                            (st & 1) != 0, (st == 2), (dc == 3),
                                            static_cast<uint8_t>((st * 7 + dc) & 31));
                CHECK(static_cast<int>(treeFlagLifeState(fl)) == st, "LifeState unpack mismatch");
                CHECK(treeFlagDecayClass(fl) == dc, "DecayClass unpack mismatch");
                CHECK(static_cast<int>(treeFlagDeathReason(fl)) == r, "DeathReason unpack mismatch");
                CHECK(((fl & TREE_FLAG_WOOD_ONLY) != 0) == ((st & 1) != 0), "woodOnly mismatch");
                CHECK(((fl & TREE_FLAG_CONFORM_TERRAIN) != 0) == (st == 2), "conformTerrain mismatch");
                CHECK(((fl & TREE_FLAG_SELECTED) != 0) == (dc == 3), "selected mismatch");
                CHECK(treeFlagTintId(fl) == ((st * 7 + dc) & 31), "tintId mismatch");
            }
        }
    }
    // Quantize precision on 500 m tile (< 1 cm) + boundary clamping
    {
        uint16_t q0 = quantizeCoord16(-10.0f, 0.0f, 500.0f);
        uint16_t q1 = quantizeCoord16(600.0f, 0.0f, 500.0f);
        CHECK(q0 == 0 && q1 == 65535, "Coord clamp failed: q0=%u q1=%u", q0, q1);
        CHECK(quantizeCoord16(5.0f, 0.0f, 0.0f) == 0, "Zero extent must not divide by zero");
        float orig = 237.418f;
        float back = dequantizeCoord16(quantizeCoord16(orig, 0.0f, 500.0f), 0.0f, 500.0f);
        CHECK(std::fabs(back - orig) < 0.005f, "500 m tile quantization error too large: %f", std::fabs(back - orig));
    }

    // 4. UnderstoryCell 3-layer packing & legacy grass adapter
    {
        uint16_t packed = packUnderstoryLayer(6, 2, 0.75f);
        uint8_t pft = 0, sz = 0;
        float cov = 0.0f;
        unpackUnderstoryLayer(packed, pft, sz, cov);
        CHECK(pft == 6 && sz == 2 && std::fabs(cov - 0.75f) < 0.01f,
              "Understory layer unpack failed: pft=%u sz=%u cov=%f", pft, sz, cov);

        UnderstoryCell legacyEmpty = makeLegacyGrassCell(0.0f, 0.8f);
        CHECK(legacyEmpty.layers[0] == 0 && (legacyEmpty.flags_u8 & UNDERSTORY_CELL_VALID),
              "Empty legacy grass cell mismatch");
        UnderstoryCell legacyDense = makeLegacyGrassCell(0.95f, 1.0f, 1);
        unpackUnderstoryLayer(legacyDense.layers[0], pft, sz, cov);
        CHECK(pft == 1 && sz == 2 && cov > 0.9f, "Dense legacy grass cell mismatch");
        // Out-of-range PFT ID must clamp to 63 (never wrap 64 -> 0 empty), NaN cover -> empty
        uint16_t clampLayer = packUnderstoryLayer(64, 9, 0.5f);
        unpackUnderstoryLayer(clampLayer, pft, sz, cov);
        CHECK(pft == 63 && sz == 7, "Understory layer clamp failed: pft=%u sz=%u", pft, sz);
        CHECK(packUnderstoryLayer(1, 0, NAN) == 0, "NaN cover should pack to empty");
    }

    // 5. SaplingCellGPU packing (< 4m saplings)
    {
        uint16_t s0 = packSaplingSlot(0, 1.5f);
        CHECK(s0 == 0, "Species 0 should pack to empty slot");
        CHECK(packSaplingSlot(1, NAN) == 0, "NaN height should pack to empty slot");
        uint16_t s1 = packSaplingSlot(11, 3.85f, true, false, true);
        uint8_t sp = 0, fl = 0;
        float h = 0.0f;
        unpackSaplingSlot(s1, sp, h, fl);
        CHECK(sp == 11 && std::fabs(h - 3.85f) < 0.03f && fl == 5,
              "Sapling slot unpack mismatch: sp=%u h=%f fl=%u", sp, h, fl);
        uint16_t sClamp = packSaplingSlot(64, 2.0f);
        unpackSaplingSlot(sClamp, sp, h, fl);
        CHECK(sp == 63, "Sapling species 64 must clamp to 63, not wrap to 0: got %u", sp);
    }
}

static void testPakFile(const std::string& pakPath) {
    std::ifstream f(pakPath, std::ios::binary | std::ios::ate);
    CHECK(f.is_open(), "Cannot open pak file: %s", pakPath.c_str());
    if (!f.is_open()) return;

    const uint64_t fileSize = static_cast<uint64_t>(f.tellg());
    f.seekg(0, std::ios::beg);
    std::vector<uint8_t> raw(fileSize);
    f.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(fileSize));
    CHECK(f.good(), "Failed reading pak bytes");

    CHECK(fileSize >= sizeof(PakHeader), "Pak file too small");
    PakHeader hdr{};
    std::memcpy(&hdr, raw.data(), sizeof(PakHeader));

    CHECK(hdr.magic == PAK_MAGIC, "Bad magic: 0x%08x", hdr.magic);
    CHECK(hdr.version_major == PAK_VERSION_MAJOR && hdr.version_minor == PAK_VERSION_MINOR,
          "Unexpected version %u.%u", hdr.version_major, hdr.version_minor);
    CHECK(hdr.header_size == sizeof(PakHeader), "Bad header_size: %u", hdr.header_size);
    CHECK(hdr.total_file_size == fileSize, "File size mismatch: hdr=%llu actual=%llu",
          (unsigned long long)hdr.total_file_size, (unsigned long long)fileSize);
    CHECK((hdr.flags & PAK_FLAG_HAS_DEADWOOD) != 0, "Missing HAS_DEADWOOD flag");
    CHECK((hdr.flags & PAK_FLAG_HAS_UNDERSTORY) != 0, "Missing HAS_UNDERSTORY flag");
    CHECK((hdr.flags & PAK_FLAG_HAS_SAPLINGS) != 0, "Missing HAS_SAPLINGS flag");

    auto loadTable = [&](uint64_t offset, uint32_t count, size_t elemSize, auto& vec) {
        CHECK(offset + static_cast<uint64_t>(count) * elemSize <= fileSize,
              "Table out of file bounds (off=%llu cnt=%u elem=%zu)",
              (unsigned long long)offset, count, elemSize);
        vec.resize(count);
        if (count > 0) {
            std::memcpy(vec.data(), raw.data() + offset, static_cast<size_t>(count) * elemSize);
        }
    };

    std::vector<PakSpeciesDesc> species;
    std::vector<PakUnderstoryPftDesc> pfts;
    std::vector<PakPrototypeDesc> protos;
    std::vector<PakSubmeshDesc> submeshes;
    std::vector<PakMaterialDesc> materials;
    std::vector<PakTextureDesc> textures;
    std::vector<PakBlobDesc> blobs;

    loadTable(hdr.species_offset, hdr.species_count, sizeof(PakSpeciesDesc), species);
    loadTable(hdr.pft_offset, hdr.pft_count, sizeof(PakUnderstoryPftDesc), pfts);
    loadTable(hdr.prototype_offset, hdr.prototype_count, sizeof(PakPrototypeDesc), protos);
    loadTable(hdr.submesh_offset, hdr.submesh_count, sizeof(PakSubmeshDesc), submeshes);
    loadTable(hdr.material_offset, hdr.material_count, sizeof(PakMaterialDesc), materials);
    loadTable(hdr.texture_offset, hdr.texture_count, sizeof(PakTextureDesc), textures);
    loadTable(hdr.blob_offset, hdr.blob_count, sizeof(PakBlobDesc), blobs);

    // Verify FNV-1a table checksum matches Python baker byte-for-byte
    uint64_t chk = fnv1a64(species.data(), species.size() * sizeof(PakSpeciesDesc));
    chk = fnv1a64(pfts.data(), pfts.size() * sizeof(PakUnderstoryPftDesc), chk);
    chk = fnv1a64(protos.data(), protos.size() * sizeof(PakPrototypeDesc), chk);
    chk = fnv1a64(submeshes.data(), submeshes.size() * sizeof(PakSubmeshDesc), chk);
    chk = fnv1a64(materials.data(), materials.size() * sizeof(PakMaterialDesc), chk);
    chk = fnv1a64(textures.data(), textures.size() * sizeof(PakTextureDesc), chk);
    chk = fnv1a64(blobs.data(), blobs.size() * sizeof(PakBlobDesc), chk);
    CHECK(chk == hdr.table_checksum, "Table checksum mismatch: computed=0x%016llx hdr=0x%016llx",
          (unsigned long long)chk, (unsigned long long)hdr.table_checksum);

    // 1. Validate Species table
    CHECK(species.size() == 11, "Expected 11 European species, got %zu", species.size());
    std::set<std::string> spCodes;
    for (const auto& sp : species) {
        spCodes.insert(std::string(sp.code));
        CHECK(sp.living_proto_count > 0, "Species %s has 0 living protos", sp.code);
        CHECK(sp.dead_standing_proto_count > 0, "Species %s has 0 dead standing protos", sp.code);
        CHECK(sp.dead_lying_proto_count > 0, "Species %s has 0 dead lying protos", sp.code);
        CHECK(sp.living_proto_start + sp.living_proto_count <= protos.size(), "Living range OOB");
        CHECK(sp.dead_standing_proto_start + sp.dead_standing_proto_count <= protos.size(), "Snag range OOB");
        CHECK(sp.dead_lying_proto_start + sp.dead_lying_proto_count <= protos.size(), "Log range OOB");
    }
    for (const char* req : {"piab", "fasy", "lade", "abal", "acps", "bepe", "pice", "pimu", "pisy", "qupe", "soau"}) {
        CHECK(spCodes.count(req) == 1, "Missing species code: %s", req);
    }

    // 2. Validate Understory PFT table
    CHECK(pfts.size() >= 6, "Expected >= 6 understory PFTs, got %zu", pfts.size());
    for (const auto& pft : pfts) {
        CHECK(pft.num_size_states >= 3 && pft.num_size_states <= PAK_MAX_PFT_SIZE_STATES,
              "Bad num_size_states for PFT %s: %u", pft.code, pft.num_size_states);
        CHECK(pft.density_per_m2 > 0.0f && pft.max_render_dist > 10.0f, "Bad PFT metrics for %s", pft.code);
        float prevH = 0.0f;
        for (uint8_t s = 0; s < pft.num_size_states; ++s) {
            uint16_t pid = pft.prototype_ids[s];
            CHECK(pid < protos.size(), "PFT %s state %u proto_id OOB: %u", pft.code, s, pid);
            if (pid < protos.size()) {
                CHECK(protos[pid].category == static_cast<uint8_t>(AssetCategory::Understory),
                      "PFT proto %s wrong category", protos[pid].name);
                CHECK(protos[pid].size_state == s, "PFT proto %s wrong size_state", protos[pid].name);
            }
            CHECK(pft.size_state_heights[s] > prevH, "Non-monotonic PFT size state heights for %s", pft.code);
            prevH = pft.size_state_heights[s];
        }
    }

    // 3. Decompress and verify CRC32 of EVERY SINGLE BLOB
    std::vector<std::vector<uint8_t>> decompBlobs(blobs.size());
    for (size_t i = 0; i < blobs.size(); ++i) {
        const auto& b = blobs[i];
        CHECK(b.file_offset + b.compressed_size <= fileSize, "Blob %zu out of file bounds", i);
        decompBlobs[i].resize(b.uncompressed_size);
        if (b.codec == static_cast<uint8_t>(CompressionCodec::Zstd)) {
            size_t r = ZSTD_decompress(decompBlobs[i].data(), b.uncompressed_size,
                                       raw.data() + b.file_offset, b.compressed_size);
            CHECK(!ZSTD_isError(r) && r == b.uncompressed_size,
                  "ZSTD_decompress failed on blob %zu: %s", i, ZSTD_getErrorName(r));
        } else {
            CHECK(b.compressed_size == b.uncompressed_size, "Uncompressed blob %zu size mismatch", i);
            std::memcpy(decompBlobs[i].data(), raw.data() + b.file_offset, b.uncompressed_size);
        }
        uint32_t crc = calcCRC32(decompBlobs[i].data(), decompBlobs[i].size());
        CHECK(crc == b.crc32, "CRC32 mismatch on blob %zu: got 0x%08x expected 0x%08x", i, crc, b.crc32);
    }

    // 4. Verify EVERY Texture mip byte size (full OpenGL mipchain down to 1x1)
    for (size_t i = 0; i < textures.size(); ++i) {
        const auto& tx = textures[i];
        CHECK(tx.blob_id < blobs.size(), "Texture %zu bad blob_id", i);
        CHECK(tx.width >= 4 && tx.height >= 4 && tx.mip_count >= 1, "Texture %zu bad dims", i);
        uint32_t expectedBytes = 0;
        uint32_t mw = tx.width, mh = tx.height;
        uint32_t lastW = mw, lastH = mh;
        for (uint8_t m = 0; m < tx.mip_count; ++m) {
            expectedBytes += calcMipByteSize(static_cast<TexFormat>(tx.format), mw, mh);
            lastW = mw;
            lastH = mh;
            mw = std::max(1u, mw >> 1);
            mh = std::max(1u, mh >> 1);
        }
        CHECK(lastW == 1 && lastH == 1,
              "Texture %zu (%s) mipchain did not reach 1x1 (ended at %ux%u)", i, tx.name, lastW, lastH);
        CHECK(expectedBytes == tx.uncompressed_size,
              "Texture %zu (%s) mip chain bytes mismatch: expected=%u got=%u",
              i, tx.name, expectedBytes, tx.uncompressed_size);
        if (tx.blob_id < blobs.size()) {
            CHECK(blobs[tx.blob_id].uncompressed_size == tx.uncompressed_size,
                  "Texture %zu blob size mismatch", i);
        }
    }

    // 5. Verify EVERY Prototype and EVERY Submesh vertex/index integrity
    int catCounts[5] = {0, 0, 0, 0, 0};
    std::set<uint8_t> snagDecays, logDecays;
    bool hasRootPlateLog = false;
    uint64_t totalVertsChecked = 0, totalTrisChecked = 0;

    for (size_t i = 0; i < protos.size(); ++i) {
        const auto& pr = protos[i];
        CHECK(pr.prototype_id == i, "Prototype id mismatch at %zu", i);
        CHECK(pr.category <= 4, "Invalid category %u on %s", pr.category, pr.name);
        if (pr.category <= 4) ++catCounts[pr.category];

        if (pr.category == static_cast<uint8_t>(AssetCategory::Tree)) {
            CHECK(pr.nominal_height >= 4.0f, "Tree %s height < 4m: %f", pr.name, pr.nominal_height);
        } else if (pr.category == static_cast<uint8_t>(AssetCategory::Sapling)) {
            CHECK(pr.nominal_height > 0.0f && pr.nominal_height < 4.0f, "Sapling %s height out of (0,4): %f", pr.name, pr.nominal_height);
        } else if (pr.category == static_cast<uint8_t>(AssetCategory::DeadStanding)) {
            CHECK(pr.decay_class >= 1 && pr.decay_class <= 5, "Snag %s bad decay_class", pr.name);
            snagDecays.insert(pr.decay_class);
            if (pr.decay_class == 5) {
                CHECK(pr.nominal_height < 5.0f && (pr.variant_flags & PROTO_SHALLOW_CULL) != 0,
                      "DC5 stump %s should be <5m and shallow-culled (h=%f)", pr.name, pr.nominal_height);
            }
        } else if (pr.category == static_cast<uint8_t>(AssetCategory::DeadLying)) {
            CHECK(pr.decay_class >= 1 && pr.decay_class <= 5, "Log %s bad decay_class", pr.name);
            logDecays.insert(pr.decay_class);
            if (pr.variant_flags & PROTO_ROOT_PLATE) hasRootPlateLog = true;
            // Canonical +X orientation & resting on Y >= 0
            CHECK((pr.aabb_max[0] - pr.aabb_min[0]) > (pr.aabb_max[1] - pr.aabb_min[1]),
                  "Lying log %s not elongated along +X", pr.name);
            CHECK(pr.aabb_min[1] >= -0.05f, "Lying log %s sinks below Y=0: %f", pr.name, pr.aabb_min[1]);
        } else if (pr.category == static_cast<uint8_t>(AssetCategory::Understory)) {
            CHECK(pr.pft_id >= 1 && pr.pft_id <= pfts.size() && pfts[pr.pft_id - 1].pft_id == pr.pft_id,
                  "Understory proto %s has invalid 1-based pft_id=%u", pr.name, pr.pft_id);
        }

        for (int a = 0; a < 3; ++a) {
            CHECK(std::isfinite(pr.aabb_min[a]) && std::isfinite(pr.aabb_max[a]) && pr.aabb_min[a] <= pr.aabb_max[a],
                  "Invalid AABB on %s", pr.name);
        }
        CHECK(pr.lod_distances[0] < pr.lod_distances[1] &&
              pr.lod_distances[1] < pr.lod_distances[2] &&
              pr.lod_distances[2] < pr.lod_distances[3],
              "Non-monotonic LOD distances on %s", pr.name);

        if (pr.variant_flags & PROTO_HAS_IMPOSTOR) {
            CHECK(pr.impostor.albedo_alpha_tex_id < textures.size(), "Bad impostor albedo tex on %s", pr.name);
            CHECK(pr.impostor.normal_depth_tex_id < textures.size(), "Bad impostor normal tex on %s", pr.name);
            CHECK(pr.impostor.grid_size == 8 && pr.impostor.sphere_radius > 0.0f, "Bad impostor meta on %s", pr.name);
        }

        // Validate LOD 0..2 submeshes, vertices & triangle indices
        for (int lod = 0; lod < 3; ++lod) {
            const auto& lr = pr.lods[lod];
            CHECK(lr.submesh_start + lr.submesh_count <= submeshes.size(), "Submesh range OOB on %s LOD%d", pr.name, lod);
            uint32_t sumV = 0, sumT = 0;
            for (uint32_t s = 0; s < lr.submesh_count; ++s) {
                const auto& sm = submeshes[lr.submesh_start + s];
                CHECK(sm.material_id < materials.size(), "Bad material_id on %s", pr.name);
                CHECK(sm.blob_id < blobs.size(), "Bad blob_id on %s", pr.name);
                CHECK(sm.index_count % 3 == 0, "Index count not multiple of 3 on %s", pr.name);
                // Any submesh with UVs outside [0, 1] MUST reference a texture with TEX_FLAG_WRAP_REPEAT
                if (sm.material_id < materials.size()) {
                    const uint32_t tid = materials[sm.material_id].albedo_tex_id;
                    if (tid < textures.size()) {
                        const bool uvOut = (sm.uv_min[0] < -0.005f || sm.uv_min[1] < -0.005f ||
                                            sm.uv_max[0] >  1.005f || sm.uv_max[1] >  1.005f);
                        if (uvOut) {
                            CHECK((textures[tid].flags & TEX_FLAG_WRAP_REPEAT) != 0,
                                  "Submesh on %s LOD%d has out-of-[0,1] UVs [(%.2f,%.2f)..(%.2f,%.2f)] "
                                  "but texture %s lacks TEX_FLAG_WRAP_REPEAT!",
                                  pr.name, lod, sm.uv_min[0], sm.uv_min[1], sm.uv_max[0], sm.uv_max[1],
                                  textures[tid].name);
                        }
                    }
                }
                const auto& data = decompBlobs[sm.blob_id];
                const size_t vBytes = static_cast<size_t>(sm.vertex_count) * sizeof(PakVertex);
                const size_t idxStride = (sm.index_format == static_cast<uint8_t>(IndexFormat::UInt16)) ? 2u : 4u;
                const size_t iBytes = static_cast<size_t>(sm.index_count) * idxStride;
                CHECK(sm.vertex_byte_offset + vBytes <= data.size(), "Vertex slice OOB on %s", pr.name);
                CHECK(sm.index_byte_offset + iBytes <= data.size(), "Index slice OOB on %s", pr.name);

                // Validate indices < vertex_count
                if (sm.index_format == static_cast<uint8_t>(IndexFormat::UInt16)) {
                    const auto* idx16 = reinterpret_cast<const uint16_t*>(data.data() + sm.index_byte_offset);
                    for (uint32_t k = 0; k < sm.index_count; ++k) {
                        if (idx16[k] >= sm.vertex_count) {
                            CHECK(false, "UInt16 index OOB (%u >= %u) on %s", idx16[k], sm.vertex_count, pr.name);
                            break;
                        }
                    }
                } else {
                    const auto* idx32 = reinterpret_cast<const uint32_t*>(data.data() + sm.index_byte_offset);
                    for (uint32_t k = 0; k < sm.index_count; ++k) {
                        if (idx32[k] >= sm.vertex_count) {
                            CHECK(false, "UInt32 index OOB (%u >= %u) on %s", idx32[k], sm.vertex_count, pr.name);
                            break;
                        }
                    }
                }
                sumV += sm.vertex_count;
                sumT += sm.index_count / 3;
            }
            CHECK(sumV == lr.total_verts && sumT == lr.total_tris,
                  "LOD%d counts mismatch on %s", lod, pr.name);
            totalVertsChecked += sumV;
            totalTrisChecked += sumT;
        }
    }

    CHECK(catCounts[0] == 66, "Expected 66 living trees >=4m, got %d", catCounts[0]);
    CHECK(catCounts[1] == 43, "Expected 43 living saplings <4m, got %d", catCounts[1]);
    CHECK(catCounts[2] == 12, "Expected 12 standing snags, got %d", catCounts[2]);
    CHECK(catCounts[3] == 12, "Expected 12 lying logs, got %d", catCounts[3]);
    CHECK(catCounts[4] == 18, "Expected 18 understory PFTxsize protos, got %d", catCounts[4]);
    CHECK(snagDecays.size() == 5, "Expected standing snags for all 5 decay classes, got %zu", snagDecays.size());
    CHECK(logDecays.size() == 5, "Expected lying logs for all 5 decay classes, got %zu", logDecays.size());
    CHECK(hasRootPlateLog, "Expected at least one windthrow lying log with root plate");

    std::printf("Verified %s:\n", pakPath.c_str());
    std::printf("  File size      : %.2f MB\n", static_cast<double>(fileSize) / (1024.0 * 1024.0));
    std::printf("  Categories     : Trees=%d, Saplings(<4m)=%d, DeadStanding=%d, DeadLying=%d, Understory=%d\n",
                catCounts[0], catCounts[1], catCounts[2], catCounts[3], catCounts[4]);
    std::printf("  Tables         : Species=%zu, PFTs=%zu, Protos=%zu, Submeshes=%zu, Mats=%zu, Tex=%zu, Blobs=%zu\n",
                species.size(), pfts.size(), protos.size(), submeshes.size(), materials.size(), textures.size(), blobs.size());
    std::printf("  Geometry check : %llu verts, %llu tris verified (100%% CRC32 + Zstd + index bounds OK)\n",
                (unsigned long long)totalVertsChecked, (unsigned long long)totalTrisChecked);
}

int main(int argc, char** argv) {
    testMathAndTypes();
    if (argc > 1) {
        testPakFile(argv[1]);
    } else {
        std::fprintf(stderr, "Usage: %s <path/to/trees.pak>\n", argv[0]);
        return 2;
    }
    if (g_failures > 0) {
        std::fprintf(stderr, "FAILED with %d error(s).\n", g_failures);
        return 1;
    }
    std::printf("ALL C++ VERIFICATION TESTS PASSED!\n");
    return 0;
}
