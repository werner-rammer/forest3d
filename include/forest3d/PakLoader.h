#pragma once

// =============================================================================
// forest3d — Binary Asset Pack Loader & Species/Prototype Mapper
// =============================================================================

#include "forest3d/PakFormat.h"
#include "forest3d/Types.h"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace forest3d {

struct LoadedSubmesh {
    PakSubmeshDesc desc{};
    uint32_t       baseVertex = 0;  // Offset in PakAssetData::vertices
    uint32_t       firstIndex = 0;  // Offset in PakAssetData::indices
    uint16_t       prototypeId = 0;
    uint8_t        lod = 0;
};

struct LoadedTexture {
    PakTextureDesc       desc{};
    std::vector<uint8_t> data;  // Full concatenated mipchain (decompressed)
};

struct PakAssetData {
    PakHeader                         header{};
    std::vector<PakSpeciesDesc>       species;
    std::vector<PakUnderstoryPftDesc> pfts;
    std::vector<PakPrototypeDesc>     prototypes;
    std::vector<PakMaterialDesc>      materials;
    std::vector<LoadedSubmesh>        submeshes;
    std::vector<LoadedTexture>        textures;

    // Flat GPU-ready geometry buffers (shared by all submeshes across LOD 0..2)
    std::vector<PakVertex>            vertices;
    std::vector<uint32_t>             indices;

    bool isLoaded() const noexcept { return !prototypes.empty(); }

    // Load and validate trees.pak from disk. Decompresses zstd blobs into CPU memory.
    bool loadFromFile(const std::string& path, std::string* outError = nullptr, bool verifyCrc = false);

    // Free bulky CPU payload arrays after GPU upload (metadata tables remain).
    void releasePayloads();

    // Estimate CPU/GPU raw geometry + texture bytes.
    uint64_t totalGeometryBytes() const noexcept {
        return static_cast<uint64_t>(vertices.size()) * sizeof(PakVertex) +
               static_cast<uint64_t>(indices.size()) * sizeof(uint32_t);
    }
    uint64_t totalTextureBytes() const noexcept {
        uint64_t sum = 0;
        for (const auto& t : textures) sum += t.desc.uncompressed_size;
        return sum;
    }
};

// -----------------------------------------------------------------------------
// Species & Prototype Selector (with European ecological fallback mapping)
// -----------------------------------------------------------------------------
class SpeciesMapper {
public:
    SpeciesMapper() = default;
    explicit SpeciesMapper(const PakAssetData& pak);

    void init(const PakAssetData& pak);

    // Resolves a 4-char iLand/EcoViz species code (case-insensitive) to a 0-based
    // PakSpeciesDesc index, applying built-in European fallback mappings.
    // Returns false (with a reasonable fallback index still returned) if unknown.
    uint16_t resolveSpeciesId(const std::string& code, bool* outExactOrKnown = nullptr) const;

    bool isConifer(uint16_t speciesId) const;
    bool isDeciduous(uint16_t speciesId) const;

    // Select best living prototype (Sapling if heightM < 4.0f, Tree otherwise).
    uint16_t selectLivingPrototype(const std::string& speciesCode,
                                   float heightM,
                                   float crownRadiusM = 0.0f,
                                   bool preferOpenCanopy = false) const;
    uint16_t selectLivingPrototype(uint16_t speciesId,
                                   float heightM,
                                   float crownRadiusM = 0.0f,
                                   bool preferOpenCanopy = false) const;

    // Select standing snag or lying log prototype for decay class 1..5.
    uint16_t selectDeadStandingPrototype(const std::string& speciesCode,
                                         uint8_t decayClass,
                                         bool brokenTop = false) const;
    uint16_t selectDeadStandingPrototype(uint16_t speciesId,
                                         uint8_t decayClass,
                                         bool brokenTop = false) const;

    uint16_t selectDeadLyingPrototype(const std::string& speciesCode,
                                      uint8_t decayClass,
                                      bool rootPlate = false) const;
    uint16_t selectDeadLyingPrototype(uint16_t speciesId,
                                      uint8_t decayClass,
                                      bool rootPlate = false) const;

    // Select understory prototype from 1-based pft_id (1..63) and size_state (0..7).
    uint16_t selectUnderstoryPrototype(uint8_t pftId1Based, uint8_t sizeState) const;

    // Helper: pick species index by canonical code without fallback.
    int findDirectSpeciesIndex(const std::string& code) const;

private:
    std::vector<PakSpeciesDesc>       m_species;
    std::vector<PakUnderstoryPftDesc> m_pfts;
    std::vector<PakPrototypeDesc>     m_prototypes;
    std::unordered_map<std::string, uint16_t> m_directMap;
    std::unordered_map<std::string, uint16_t> m_fallbackMap;
    uint16_t m_defaultSpeciesId = 0;
};

}  // namespace forest3d
