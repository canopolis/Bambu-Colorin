#include "Reproject.hpp"

#include "Sampling.hpp"
#include "../AABBTreeIndirect.hpp"
#include "../TriangleMesh.hpp"

#include <tbb/blocked_range.h>
#include <tbb/parallel_for.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

#include <boost/log/trivial.hpp>

namespace Slic3r::ImageMap {
namespace {

constexpr uint32_t NO_ZONE = std::numeric_limits<uint32_t>::max();

struct Source
{
    const ReprojectSource*                                               input{nullptr};
    std::vector<Vec3f>                                                   vertices; // in the coordinates of the new mesh
    AABBTreeIndirect::Tree<3, float>                                     tree;
    std::vector<uint32_t>                                                first_binding; // per triangle, size + 1
    std::vector<uint32_t>                                                bindings;      // indices into data->triangle_bindings
    std::vector<uint32_t>                                                zone_map;
    std::vector<int32_t>                                                 asset_map;
    bool                                                                 mirrored{false};

    const std::vector<stl_triangle_vertex_indices>& faces() const { return input->mesh->its.indices; }
    Vec3f normal(size_t face) const
    {
        const auto& f = faces()[face];
        const Vec3f n = (vertices[f[1]] - vertices[f[0]]).cross(vertices[f[2]] - vertices[f[0]]);
        const float l = n.norm();
        return l > 0.f ? Vec3f(n * ((mirrored ? -1.f : 1.f) / l)) : Vec3f(Vec3f::Zero());
    }
    Vec3f barycentric(size_t face, const Vec3f& point) const
    {
        // Not clamped, and good for tiny triangles too (models in metres).
        const auto&  f = faces()[face];
        const Vec3d  a = vertices[f[0]].cast<double>(), v0 = vertices[f[1]].cast<double>() - a, v1 = vertices[f[2]].cast<double>() - a;
        const Vec3d  v2 = point.cast<double>() - a;
        const double d00 = v0.dot(v0), d01 = v0.dot(v1), d11 = v1.dot(v1), d20 = v2.dot(v0), d21 = v2.dot(v1);
        const double area = d00 * d11 - d01 * d01;
        if (!(area > 1e-12 * d00 * d11))
            return Vec3f(NAN, NAN, NAN);
        const double v = (d11 * d20 - d01 * d21) / area, w = (d00 * d21 - d01 * d20) / area;
        return Vec3f(float(1. - v - w), float(v), float(w));
    }
};

struct Hit
{
    int    source{-1};
    size_t face{0};
    Vec3f  point{Vec3f::Zero()};
    float  distance2{std::numeric_limits<float>::max()};
};

Hit nearest(const std::vector<Source>& sources, const Vec3f& point)
{
    Hit best;
    for (size_t i = 0; i < sources.size(); ++i) {
        size_t      face = 0;
        Vec3f       hit  = Vec3f::Zero();
        const float d2   = AABBTreeIndirect::squared_distance_to_indexed_triangle_set(sources[i].vertices, sources[i].faces(),
                                                                                    sources[i].tree, point, face, hit);
        if (d2 >= 0.f && d2 < best.distance2)
            best = {int(i), face, hit, d2};
    }
    return best;
}

// In thin parts (wings, clothes) the nearest old surface may be the opposite side: then look again from a bit further out.
Hit nearest_facing(const std::vector<Source>& sources, const Vec3f& point, const Vec3f& normal, float reach)
{
    const Hit first = nearest(sources, point);
    if (first.source < 0 || sources[first.source].normal(first.face).dot(normal) >= 0.f)
        return first;
    for (const float step : {reach, 3.f * reach}) {
        const Hit other = nearest(sources, point + normal * step);
        if (other.source >= 0 && sources[other.source].normal(other.face).dot(normal) > 0.f)
            return other;
    }
    return first;
}

uint8_t to_byte(float value) { return uint8_t(std::clamp(int(std::lround(value * 255.f)), 0, 255)); }

bool same_zone(const Zone& a, const Zone& b)
{
    VolumeData lhs, rhs;
    lhs.zones = {a};
    rhs.zones = {b};
    return lhs.content_equals(rhs);
}

template<class List> std::string free_id(const List& list, const std::string& id)
{
    const auto used = [&list](const std::string& name) {
        return std::any_of(list.begin(), list.end(), [&name](const auto& item) { return item.stable_id == name; });
    };
    std::string name = id;
    for (int n = 2; used(name); ++n)
        name = id + "-" + std::to_string(n);
    return name;
}

} // namespace

std::shared_ptr<const VolumeData> reproject(const std::vector<ReprojectSource>& inputs, const TriangleMesh& new_mesh,
                                            const std::vector<int>* source_triangles)
{
    const indexed_triangle_set& its = new_mesh.its;
    if (its.indices.empty())
        return nullptr;
    if (inputs.size() != 1 || (source_triangles != nullptr && source_triangles->size() != its.indices.size()))
        source_triangles = nullptr;

    VolumeData          out;
    std::vector<Source> sources;
    bool                any_colour = false;
    for (const ReprojectSource& input : inputs) {
        if (!input.mesh || input.mesh->its.indices.empty())
            continue;
        Source source;
        source.input    = &input;
        source.mirrored = input.to_destination.linear().determinant() < 0.;
        source.vertices.reserve(input.mesh->its.vertices.size());
        const Transform3f trafo = input.to_destination.cast<float>();
        for (const Vec3f& vertex : input.mesh->its.vertices)
            source.vertices.emplace_back(trafo * vertex);
        const size_t faces = input.mesh->its.indices.size();
        source.first_binding.assign(faces + 1, 0);
        if (input.data && !input.data->empty()) {
            any_colour = true;
            const VolumeData& data = *input.data;
            for (const TriangleBinding& binding : data.triangle_bindings)
                if (binding.triangle_index < faces && binding.zone_index < data.zones.size())
                    ++source.first_binding[binding.triangle_index + 1];
            for (size_t face = 0; face < faces; ++face)
                source.first_binding[face + 1] += source.first_binding[face];
            source.bindings.resize(source.first_binding.back());
            std::vector<uint32_t> next(source.first_binding.begin(), source.first_binding.end() - 1);
            for (size_t i = 0; i < data.triangle_bindings.size(); ++i) {
                const TriangleBinding& binding = data.triangle_bindings[i];
                if (binding.triangle_index < faces && binding.zone_index < data.zones.size())
                    source.bindings[next[binding.triangle_index]++] = uint32_t(i);
            }
            for (const Zone& zone : data.zones) {
                const auto same = std::find_if(out.zones.begin(), out.zones.end(), [&zone](const Zone& other) { return same_zone(zone, other); });
                source.zone_map.emplace_back(uint32_t(same - out.zones.begin()));
                if (same == out.zones.end()) {
                    Zone copy      = zone;
                    copy.stable_id = free_id(out.zones, zone.stable_id);
                    out.zones.emplace_back(std::move(copy));
                }
            }
            source.asset_map.assign(data.texture_assets.size(), -1);
        }
        sources.emplace_back(std::move(source));
    }
    if (!any_colour)
        return nullptr;
    if (source_triangles == nullptr)
        for (Source& source : sources)
            source.tree = AABBTreeIndirect::build_aabb_tree_over_indexed_triangle_set(source.vertices, source.faces());

    Vec3f box_min = its.vertices.front(), box_max = box_min;
    for (const Vec3f& vertex : its.vertices) {
        box_min = box_min.cwiseMin(vertex);
        box_max = box_max.cwiseMax(vertex);
    }
    const float diagonal  = std::max((box_max - box_min).norm(), 1e-6f);
    const float tolerance = diagonal * 2e-5f;
    const float reach     = diagonal * 0.003f;

    // 1. Where every new triangle comes from, and whether it lies on one single old triangle.
    struct Origin
    {
        int   source{-1};
        int   face{-1};
        bool  exact{false};
        Vec3f corners[3]; // barycentric coordinates on the old triangle
    };
    std::vector<Origin> origins(its.indices.size());
    tbb::parallel_for(tbb::blocked_range<size_t>(0, its.indices.size(), 512), [&](const tbb::blocked_range<size_t>& range) {
        for (size_t i = range.begin(); i < range.end(); ++i) {
            const auto&  f = its.indices[i];
            const Vec3f& a = its.vertices[f[0]];
            const Vec3f& b = its.vertices[f[1]];
            const Vec3f& c = its.vertices[f[2]];
            Origin&      origin = origins[i];
            if (source_triangles != nullptr) {
                const int face = (*source_triangles)[i];
                if (face < 0 || size_t(face) >= sources.front().faces().size())
                    continue;
                origin.source = 0;
                origin.face   = face;
            } else {
                Vec3f       normal = (b - a).cross(c - a);
                const float length = normal.norm();
                normal = length > 0.f ? Vec3f(normal / length) : Vec3f(Vec3f::Zero());
                const Hit hit = nearest_facing(sources, (a + b + c) / 3.f, normal, reach);
                if (hit.source < 0)
                    continue;
                origin.source = hit.source;
                origin.face   = int(hit.face);
            }
            const Source& source = sources[origin.source];
            const auto&   face   = source.faces()[origin.face];
            origin.exact = true;
            for (int k = 0; k < 3; ++k) {
                const Vec3f& vertex = its.vertices[f[k]];
                Vec3f        bary   = Vec3f::Zero();
                // A corner of the old triangle: no rounding, also in very thin triangles.
                for (int j = 0; j < 3; ++j)
                    if ((source.vertices[face[j]] - vertex).squaredNorm() <= tolerance * tolerance * 0.01f) {
                        bary[j] = 1.f;
                        break;
                    }
                if (bary == Vec3f::Zero()) {
                    bary = source.barycentric(origin.face, vertex);
                    const Vec3f back = source.vertices[face[0]] * bary[0] + source.vertices[face[1]] * bary[1] + source.vertices[face[2]] * bary[2];
                    if (!bary.allFinite() || bary.minCoeff() < -0.02f || (back - vertex).squaredNorm() > tolerance * tolerance) {
                        origin.exact = false;
                        break;
                    }
                }
                origin.corners[k] = bary;
            }
        }
    });

    size_t old_pixels = 0;
    for (const Source& source : sources)
        if (source.input->data)
            for (const TextureAsset& asset : source.input->data->texture_assets)
                old_pixels += size_t(asset.width) * size_t(asset.height);
    // A small piece must not carry a copy of a huge image: a model split in many parts would fill the memory.
    size_t old_faces = 0;
    for (const Source& source : sources)
        old_faces += source.faces().size();
    const bool small_piece = old_pixels > size_t(2048) * 2048 && its.indices.size() * 4 < old_faces;

    // 2. Triangles on one old triangle keep the original image.
    struct Baked
    {
        uint32_t triangle;
        uint32_t zone;
    };
    std::vector<Baked> baked;
    size_t             kept = 0;
    for (size_t i = 0; i < its.indices.size(); ++i) {
        const Origin& origin = origins[i];
        if (origin.source < 0)
            continue;
        Source&           source = sources[origin.source];
        const VolumeData* data   = source.input->data.get();
        for (uint32_t n = source.first_binding[origin.face]; n < source.first_binding[origin.face + 1]; ++n) {
            const TriangleBinding& old  = data->triangle_bindings[source.bindings[n]];
            const uint32_t         zone = source.zone_map[old.zone_index];
            const bool             flat = old.source.kind != SourceKind::Texture;
            if (!origin.exact || (small_piece && !flat)) {
                baked.push_back({uint32_t(i), zone});
                continue;
            }
            TriangleBinding binding;
            binding.triangle_index = uint32_t(i);
            binding.zone_index     = zone;
            binding.source         = old.source;
            for (int k = 0; k < 3; ++k) {
                const Vec3f& bary = origin.corners[k];
                binding.source.uvs[k] = old.source.uvs[0] * bary[0] + old.source.uvs[1] * bary[1] + old.source.uvs[2] * bary[2];
                for (size_t channel = 0; channel < 4; ++channel)
                    binding.source.corner_colors[k][channel] = std::clamp(old.source.corner_colors[0][channel] * bary[0] +
                                                                              old.source.corner_colors[1][channel] * bary[1] +
                                                                              old.source.corner_colors[2][channel] * bary[2],
                                                                          0.f, 1.f);
            }
            if (!flat && old.source.texture_asset_index >= 0 && size_t(old.source.texture_asset_index) < source.asset_map.size()) {
                int32_t& asset = source.asset_map[old.source.texture_asset_index];
                if (asset < 0) {
                    const TextureAsset& image = data->texture_assets[old.source.texture_asset_index];
                    const auto same = std::find_if(out.texture_assets.begin(), out.texture_assets.end(), [&image](const TextureAsset& other) {
                        return other.width == image.width && other.height == image.height && other.rgba == image.rgba;
                    });
                    asset = int32_t(same - out.texture_assets.begin());
                    if (same == out.texture_assets.end()) {
                        TextureAsset copy = image;
                        copy.stable_id    = free_id(out.texture_assets, image.stable_id);
                        out.texture_assets.emplace_back(std::move(copy));
                    }
                }
                binding.source.texture_asset_index = asset;
            }
            out.triangle_bindings.emplace_back(std::move(binding));
            ++kept;
        }
    }

    // 3. The others get their own piece of a new image, two triangles in every square.
    if (!baked.empty()) {
        const size_t columns = size_t(std::ceil(std::sqrt(double((baked.size() + 1) / 2))));
        const size_t cell    = std::clamp<size_t>(4096 / columns, 8, 64);
        const size_t rows    = ((baked.size() + 1) / 2 + columns - 1) / columns;
        TextureAsset image;
        image.stable_id    = free_id(out.texture_assets, "colorin-baked");
        image.display_name = "colorin-baked"; // the only name a saved project keeps, see stitch_perimeter_modulation_uv_cracks()
        image.width        = uint32_t(columns * cell);
        image.height       = uint32_t(rows * cell);
        image.rgba.assign(size_t(image.width) * size_t(image.height) * 4, 255);
        const int32_t asset_index = int32_t(out.texture_assets.size());
        const float   side        = float(cell);
        const Vec2f   lower[3]{{1.f, 1.f}, {side - 3.f, 1.f}, {1.f, side - 3.f}};
        const Vec2f   upper[3]{{side - 1.f, side - 1.f}, {3.f, side - 1.f}, {side - 1.f, 3.f}};

        const bool coarse = cell == 8 && baked.size() > 300000;
        std::vector<TriangleBinding> bindings(baked.size());
        tbb::parallel_for(tbb::blocked_range<size_t>(0, baked.size(), 64), [&](const tbb::blocked_range<size_t>& range) {
            for (size_t n = range.begin(); n < range.end(); ++n) {
                const Baked&  item   = baked[n];
                const Origin& origin = origins[item.triangle];
                const auto&   f      = its.indices[item.triangle];
                const Vec3f   p[3]{its.vertices[f[0]], its.vertices[f[1]], its.vertices[f[2]]};
                Vec3f         normal = (p[1] - p[0]).cross(p[2] - p[0]);
                const float   length = normal.norm();
                normal = length > 0.f ? Vec3f(normal / length) : Vec3f(Vec3f::Zero());

                const bool   first = (n & 1) == 0;
                const size_t left  = ((n / 2) % columns) * cell, top = ((n / 2) / columns) * cell;
                const Vec2f* corner = first ? lower : upper;
                const Vec2f  u = corner[1] - corner[0], v = corner[2] - corner[0];

                // Colour of a point of the old surface in this zone; raw, the zone settings are applied later as always.
                const auto colour = [&](int source_index, size_t face, const Vec3f& bary, RGBA& result) {
                    const Source& source = sources[source_index];
                    if (!source.input->data)
                        return false;
                    for (uint32_t k = source.first_binding[face]; k < source.first_binding[face + 1]; ++k) {
                        TriangleBinding old = source.input->data->triangle_bindings[source.bindings[k]];
                        if (source.zone_map[old.zone_index] != item.zone)
                            continue;
                        old.zone_index = NO_ZONE;
                        result = sample_source(*source.input->data, old, bary);
                        return true;
                    }
                    return false;
                };
                const auto inside = [](Vec3f bary) {
                    if (!bary.allFinite())
                        return Vec3f(1.f / 3.f, 1.f / 3.f, 1.f / 3.f);
                    bary = bary.cwiseMax(0.f);
                    const float sum = bary.sum();
                    return sum > 0.f ? Vec3f(bary / sum) : Vec3f(1.f / 3.f, 1.f / 3.f, 1.f / 3.f);
                };
                RGBA fallback{1.f, 1.f, 1.f, 1.f};
                colour(origin.source, origin.face, Vec3f(1.f / 3.f, 1.f / 3.f, 1.f / 3.f), fallback);
                std::array<bool, 16>                   sampled{};
                std::array<std::array<uint8_t, 3>, 16> samples{};
                for (size_t y = 0; y < cell; ++y)
                    for (size_t x = 0; x < cell; ++x) {
                        if ((x + y + 1 < cell) != first)
                            continue;
                        // With so many triangles four pixels share one sample: the search of the surface is what takes the time.
                        const size_t block = y / 2 * (cell / 2) + x / 2;
                        uint8_t*     pixel = image.rgba.data() + ((top + y) * size_t(image.width) + left + x) * 4;
                        if (coarse && sampled[block]) {
                            std::copy_n(samples[block].begin(), 3, pixel);
                            continue;
                        }
                        const Vec2f d = Vec2f(float(x) + 0.5f, float(y) + 0.5f) - corner[0];
                        const float b = (d.x() * v.y() - d.y() * v.x()) / (u.x() * v.y() - u.y() * v.x());
                        const float c = (u.x() * d.y() - u.y() * d.x()) / (u.x() * v.y() - u.y() * v.x());
                        const Vec3f bary = inside(Vec3f(1.f - b - c, b, c));
                        RGBA        value = fallback;
                        if (origin.exact)
                            colour(origin.source, origin.face, inside(origin.corners[0] * bary[0] + origin.corners[1] * bary[1] + origin.corners[2] * bary[2]), value);
                        else {
                            const Vec3f point = p[0] * bary[0] + p[1] * bary[1] + p[2] * bary[2];
                            const Hit   hit   = source_triangles == nullptr ? nearest_facing(sources, point, normal, reach) : Hit{};
                            if (hit.source >= 0)
                                colour(hit.source, hit.face, inside(sources[hit.source].barycentric(hit.face, hit.point)), value);
                        }
                        for (size_t channel = 0; channel < 3; ++channel)
                            pixel[channel] = to_byte(value[channel]);
                        if (coarse) {
                            sampled[block] = true;
                            std::copy_n(pixel, 3, samples[block].begin());
                        }
                    }

                TriangleBinding& binding = bindings[n];
                binding.triangle_index             = item.triangle;
                binding.zone_index                 = item.zone;
                binding.source.kind                = SourceKind::Texture;
                binding.source.texture_asset_index = asset_index;
                binding.source.wrap_u = binding.source.wrap_v = WrapMode::Clamp;
                binding.source.corner_colors.fill(fallback);
                for (int k = 0; k < 3; ++k) // the samplers put pixel centres at uv * (size - 1)
                    binding.source.uvs[k] = Vec2f((float(left) + corner[k].x() - 0.5f) / float(image.width - 1),
                                                  (float(top) + corner[k].y() - 0.5f) / float(image.height - 1));
            }
        });
        out.texture_assets.emplace_back(std::move(image));
        out.triangle_bindings.insert(out.triangle_bindings.end(), std::make_move_iterator(bindings.begin()), std::make_move_iterator(bindings.end()));
    }
    if (out.triangle_bindings.empty())
        return nullptr;

    std::sort(out.triangle_bindings.begin(), out.triangle_bindings.end(), [](const TriangleBinding& a, const TriangleBinding& b) {
        return a.triangle_index != b.triangle_index ? a.triangle_index < b.triangle_index : a.zone_index < b.zone_index;
    });
    out.triangle_bindings.erase(std::unique(out.triangle_bindings.begin(), out.triangle_bindings.end(),
                                            [](const TriangleBinding& a, const TriangleBinding& b) {
                                                return a.triangle_index == b.triangle_index && a.zone_index == b.zone_index;
                                            }),
                                out.triangle_bindings.end());
    out.topology_fingerprint = topology_fingerprint(new_mesh);
    BOOST_LOG_TRIVIAL(info) << "Bambu Colorin: colours placed on the new mesh, " << its.indices.size() << " triangles, " << kept
                            << " with the original image, " << baked.size() << " redrawn";
    if (const ValidationResult valid = out.validate(new_mesh); !valid) {
        BOOST_LOG_TRIVIAL(error) << "Bambu Colorin: colours of the new mesh are not valid: " << (valid.errors.empty() ? std::string() : valid.errors.front());
        return nullptr;
    }
    return std::make_shared<const VolumeData>(std::move(out));
}

} // namespace Slic3r::ImageMap
