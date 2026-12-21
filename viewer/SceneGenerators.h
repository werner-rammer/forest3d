#pragma once

// =============================================================================
// forest3d-viewer — Synthetic Scene Generators (Gallery & 1.5M-Tree Valley)
// =============================================================================

#include "forest3d/PakLoader.h"
#include "forest3d/SceneData.h"

#include <string>

namespace forest3d::viewer {

// (a) "Species & LOD Gallery": all 11 species across LOD 0/1/2/3 + deadwood + understory
SceneData buildGalleryScene(const PakAssetData& pak, const SpeciesMapper& mapper);

// (b) 1.5M-tree alpine mountain valley stress test (+ 2x2 m understory & sapling grids)
SceneData buildValleyStressScene(const PakAssetData& pak,
                                 const SpeciesMapper& mapper,
                                 size_t targetTreeCount = 1500000);

// (c) Real .elv/.elvb + .pdb/.pdbb landscape dataset loader
bool buildDatasetScene(const PakAssetData& pak,
                       const SpeciesMapper& mapper,
                       const std::string& demPath,
                       const std::string& pdbPath,
                       SceneData& outScene,
                       std::string* outWarning,
                       std::string* outError);

}  // namespace forest3d::viewer
