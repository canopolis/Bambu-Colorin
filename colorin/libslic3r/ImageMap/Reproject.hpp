#ifndef slic3r_ImageMap_Reproject_hpp_
#define slic3r_ImageMap_Reproject_hpp_

// Bambu Colorin: the colour of an imported model is an image placed on its triangles. Simplify, repair, cut, split, merge and the
// like build new triangles, so the image has to be placed again on them; otherwise the model lost its colours.

#include "VolumeData.hpp"

#include <memory>
#include <vector>

namespace Slic3r::ImageMap {

struct ReprojectSource
{
    std::shared_ptr<const TriangleMesh> mesh;
    std::shared_ptr<const VolumeData>   data;
    // From the coordinates of this mesh to the ones of the new mesh.
    Transform3d                         to_destination{Transform3d::Identity()};
};

// Colour data for new_mesh taken from the surface of the sources. Triangles which lie on one of the old triangles keep the original
// image; the rest get a small image of their own, drawn from the nearest old surface.
// source_triangles: optional, old triangle of every new one (only with a single source), -1 when unknown.
// Returns null when no source has colours.
std::shared_ptr<const VolumeData> reproject(const std::vector<ReprojectSource>& sources,
                                            const TriangleMesh&                 new_mesh,
                                            const std::vector<int>*             source_triangles = nullptr);

} // namespace Slic3r::ImageMap

#endif
