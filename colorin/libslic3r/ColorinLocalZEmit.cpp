// Bambu Colorin: Local-Z passes. The clipping and the scheduler come from Snapmaker Orca FullSpectrum 0.9.18 (GCode.cpp).
#include "ColorinLocalZEmit.hpp"
#include "ClipperUtils.hpp"
#include "Layer.hpp"
#include "LocalZOrderOptimizer.hpp"
#include <algorithm>
#include <limits>
#include <map>
#include <boost/log/trivial.hpp>
#include <tbb/parallel_for.h>

namespace Slic3r {

// Height of a thin pass, and the nominal layer height it was cut from. Bridge flow is thicker than its layer: scaling it by
// its own height, as Orca does, loses material.
struct ColorinPassHeight
{
    double flow { 0. };
    double nominal { 0. };
    operator double() const { return flow; }
};

static inline void apply_local_z_flow_height_override(ExtrusionPath& path, const ColorinPassHeight flow_height_override)
{
    if (flow_height_override <= EPSILON)
        return;
    if (path.height > EPSILON) {
        const double ratio = flow_height_override.flow / (flow_height_override.nominal > EPSILON ? std::min<double>(path.height, flow_height_override.nominal) : path.height);
        path.mm3_per_mm *= ratio;
    }
    path.height = float(flow_height_override);
}

static inline void append_clipped_path(const ExtrusionPath& src_path,
                                       const ExPolygons*    include_masks,
                                       const ExPolygons*    exclude_masks,
                                       const ColorinPassHeight         flow_height_override,
                                       ExtrusionEntityCollection& dst)
{
    Polylines segments{src_path.polyline};
    if (include_masks != nullptr && !include_masks->empty())
        segments = intersection_pl(std::move(segments), *include_masks);
    if (exclude_masks != nullptr && !exclude_masks->empty())
        segments = diff_pl(std::move(segments), *exclude_masks);

    for (Polyline& segment : segments) {
        if (!segment.is_valid())
            continue;
        ExtrusionPath clipped(segment, src_path);
        apply_local_z_flow_height_override(clipped, flow_height_override);
        dst.append(std::move(clipped));
    }
}

static inline bool local_z_clipping_keeps_path_complete(const ExtrusionPath& src_path,
                                                        const ExPolygons*    include_masks,
                                                        const ExPolygons*    exclude_masks)
{
    if (include_masks != nullptr && !include_masks->empty()) {
        const Polylines outside = diff_pl(Polylines{src_path.polyline}, *include_masks);
        if (std::any_of(outside.begin(), outside.end(), [](const Polyline& segment) { return segment.is_valid(); }))
            return false;
    }

    if (exclude_masks != nullptr && !exclude_masks->empty()) {
        const Polylines excluded = intersection_pl(Polylines{src_path.polyline}, *exclude_masks);
        if (std::any_of(excluded.begin(), excluded.end(), [](const Polyline& segment) { return segment.is_valid(); }))
            return false;
    }

    return true;
}

static inline void append_clipped_loop(const ExtrusionLoop&       src_loop,
                                       const ExPolygons*          include_masks,
                                       const ExPolygons*          exclude_masks,
                                       const ColorinPassHeight               flow_height_override,
                                       ExtrusionEntityCollection& dst)
{
    if (src_loop.paths.empty())
        return;

    const bool loop_is_complete = std::all_of(src_loop.paths.begin(), src_loop.paths.end(),
                                              [include_masks, exclude_masks](const ExtrusionPath& path) {
                                                  return local_z_clipping_keeps_path_complete(path, include_masks, exclude_masks);
                                              });

    if (loop_is_complete) {
        ExtrusionLoop preserved_loop(src_loop);
        for (ExtrusionPath& path : preserved_loop.paths)
            apply_local_z_flow_height_override(path, flow_height_override);
        dst.append(std::move(preserved_loop));
        return;
    }

    // Once a mask cuts a loop, the resulting open path endpoints are physical
    // material boundaries and cannot be moved by the regular seam placer.
    for (const ExtrusionPath& path : src_loop.paths)
        append_clipped_path(path, include_masks, exclude_masks, flow_height_override, dst);
}

static inline ExPolygons local_z_compensate_masks(const ExPolygons& src_masks,
                                                  const float       delta_scaled,
                                                  const bool        fallback_to_source)
{
    if (src_masks.empty() || std::abs(delta_scaled) <= EPSILON)
        return src_masks;

    ExPolygons compensated = offset_ex(src_masks, delta_scaled);
    if (!compensated.empty() && compensated.size() > 1)
        compensated = union_ex(compensated);

    if (compensated.empty() && fallback_to_source)
        return src_masks;
    return compensated;
}

enum class LocalZClipRoleScope
{
    All,
    ExternalPerimeters,
    AllExceptInnerPerimeters
};

static inline bool local_z_role_matches(ExtrusionRole role, LocalZClipRoleScope scope)
{
    return scope == LocalZClipRoleScope::All ||
           (scope == LocalZClipRoleScope::ExternalPerimeters && role == erExternalPerimeter) ||
           (scope == LocalZClipRoleScope::AllExceptInnerPerimeters && role != erPerimeter);
}

static std::unique_ptr<ExtrusionEntityCollection> clip_extrusion_collection_for_local_z(
    const ExtrusionEntityCollection& source,
    const ExPolygons*                include_masks,
    const ExPolygons*                exclude_masks,
    const ColorinPassHeight                     flow_height_override,
    const LocalZClipRoleScope         role_scope,
    const ExPolygons*                non_external_exclude_masks = nullptr)
{
    if (source.entities.empty())
        return nullptr;

    if ((include_masks == nullptr || include_masks->empty()) &&
        (exclude_masks == nullptr || exclude_masks->empty()) &&
        (non_external_exclude_masks == nullptr || non_external_exclude_masks->empty()) &&
        flow_height_override <= EPSILON && role_scope == LocalZClipRoleScope::All) {
        return std::make_unique<ExtrusionEntityCollection>(source);
    }

    auto out = std::make_unique<ExtrusionEntityCollection>();
    out->no_sort = source.no_sort;

    ExtrusionEntityCollection flattened = source.flatten(false);
    for (const ExtrusionEntity* entity : flattened.entities) {
        if (const auto* path = dynamic_cast<const ExtrusionPath*>(entity)) {
            if (local_z_role_matches(path->role(), role_scope)) {
                const ExPolygons* path_exclude_masks =
                    non_external_exclude_masks != nullptr && path->role() != erExternalPerimeter ? non_external_exclude_masks : exclude_masks;
                append_clipped_path(*path, include_masks, path_exclude_masks, flow_height_override, *out);
            }
        } else if (const auto* multipath = dynamic_cast<const ExtrusionMultiPath*>(entity)) {
            const bool all_matching = std::all_of(multipath->paths.begin(), multipath->paths.end(), [role_scope](const ExtrusionPath& path) {
                return local_z_role_matches(path.role(), role_scope);
            });
            const bool none_matching = std::none_of(multipath->paths.begin(), multipath->paths.end(), [role_scope](const ExtrusionPath& path) {
                return local_z_role_matches(path.role(), role_scope);
            });
            if (none_matching)
                continue;
            const bool all_external = std::all_of(multipath->paths.begin(), multipath->paths.end(), [](const ExtrusionPath& path) {
                return path.role() == erExternalPerimeter;
            });
            const bool all_non_external = std::none_of(multipath->paths.begin(), multipath->paths.end(), [](const ExtrusionPath& path) {
                return path.role() == erExternalPerimeter;
            });
            if (all_matching && (all_external || all_non_external)) {
                const ExPolygons* path_exclude_masks =
                    non_external_exclude_masks != nullptr && all_non_external ? non_external_exclude_masks : exclude_masks;
                for (const ExtrusionPath& path : multipath->paths)
                    append_clipped_path(path, include_masks, path_exclude_masks, flow_height_override, *out);
                continue;
            }
            for (const ExtrusionPath& path : multipath->paths) {
                if (!local_z_role_matches(path.role(), role_scope))
                    continue;
                const ExPolygons* path_exclude_masks =
                    non_external_exclude_masks != nullptr && path.role() != erExternalPerimeter ? non_external_exclude_masks : exclude_masks;
                append_clipped_path(path, include_masks, path_exclude_masks, flow_height_override, *out);
            }
        } else if (const auto* loop = dynamic_cast<const ExtrusionLoop*>(entity)) {
            const bool all_matching = std::all_of(loop->paths.begin(), loop->paths.end(), [role_scope](const ExtrusionPath& path) {
                return local_z_role_matches(path.role(), role_scope);
            });
            const bool none_matching = std::none_of(loop->paths.begin(), loop->paths.end(), [role_scope](const ExtrusionPath& path) {
                return local_z_role_matches(path.role(), role_scope);
            });
            if (none_matching)
                continue;
            const bool all_external = std::all_of(loop->paths.begin(), loop->paths.end(), [](const ExtrusionPath& path) {
                return path.role() == erExternalPerimeter;
            });
            const bool all_non_external = std::none_of(loop->paths.begin(), loop->paths.end(), [](const ExtrusionPath& path) {
                return path.role() == erExternalPerimeter;
            });
            if (all_matching && (all_external || all_non_external)) {
                const ExPolygons* path_exclude_masks =
                    non_external_exclude_masks != nullptr && all_non_external ? non_external_exclude_masks : exclude_masks;
                append_clipped_loop(*loop, include_masks, path_exclude_masks, flow_height_override, *out);
                continue;
            }
            for (const ExtrusionPath& path : loop->paths) {
                if (!local_z_role_matches(path.role(), role_scope))
                    continue;
                const ExPolygons* path_exclude_masks =
                    non_external_exclude_masks != nullptr && path.role() != erExternalPerimeter ? non_external_exclude_masks : exclude_masks;
                append_clipped_path(path, include_masks, path_exclude_masks, flow_height_override, *out);
            }
        } else {
            // Fallback for unknown entity subclasses: keep behavior unchanged for now.
            if (include_masks == nullptr && exclude_masks == nullptr && flow_height_override <= EPSILON)
                out->append(*entity);
        }
    }

    if (out->entities.empty())
        return nullptr;

    return out;
}
bool colorin_local_z_infill_enabled(const Print &print)
{
    const ConfigOptionBool *opt = print.full_print_config().option<ConfigOptionBool>("dithering_local_z_infill");
    return opt != nullptr ? opt->value : print.config().dithering_local_z_infill.value;
}

ColorinLocalZContext colorin_local_z_context(const PrintObject &print_object, const Layer &layer)
{
    // Compensate perimeter clipping at mixed-mask boundaries to avoid cracks from exact centerline clipping. The base
    // exclusion stays smaller than the pass inclusion, so both overlap slightly instead of leaving a moat.
    const float perimeter_mask_expand = float(scale_(0.10));
    const float base_mask_expand      = float(scale_(0.04));

    ColorinLocalZContext ctx;
    const auto &intervals = print_object.local_z_intervals();
    const auto &plans     = print_object.local_z_sublayer_plan();
    if (intervals.empty() || plans.empty())
        return ctx;
    const size_t layer_id    = size_t(layer.id());
    const auto   it_interval = std::find_if(intervals.begin(), intervals.end(), [layer_id](const LocalZInterval &interval) { return interval.layer_id == layer_id; });
    if (it_interval == intervals.end())
        return ctx;
    const bool independent = it_interval->independent_layer_height && !it_interval->managed_masks.empty();
    if (!it_interval->has_mixed_paint || (!independent && (it_interval->sublayer_count <= 1 || it_interval->first_sublayer_idx >= plans.size())))
        return ctx;

    ExPolygons   raw_mixed = independent ? it_interval->managed_masks : ExPolygons();
    ExPolygons   non_adaptive;
    const size_t end_idx = std::min(plans.size(), it_interval->first_sublayer_idx + it_interval->sublayer_count);
    for (size_t plan_idx = it_interval->first_sublayer_idx; plan_idx < end_idx; ++plan_idx) {
        const SubLayerPlan &plan = plans[plan_idx];
        if (!plan.split_interval)
            continue;
        ColorinLocalZPassMasks pass;
        pass.plan_idx = plan_idx;
        pass.plan     = &plan;
        pass.layer_height = layer.height;
        const size_t slots = std::max(plan.painted_masks_by_extruder.size(), plan.fixed_painted_masks_by_extruder.size());
        pass.masks_by_filament.assign(slots, ExPolygons());
        ExPolygons fixed_union;
        for (const ExPolygons &fixed_masks : plan.fixed_painted_masks_by_extruder)
            append(fixed_union, fixed_masks);
        if (fixed_union.size() > 1)
            fixed_union = union_ex(fixed_union);
        const ExPolygons fixed_guard = fixed_union.empty() ? ExPolygons() : local_z_compensate_masks(fixed_union, perimeter_mask_expand, true);

        bool any = false;
        for (size_t filament = 0; filament < slots; ++filament) {
            const ExPolygons mixed_raw = filament < plan.painted_masks_by_extruder.size() ? plan.painted_masks_by_extruder[filament] : ExPolygons();
            const ExPolygons fixed_raw = filament < plan.fixed_painted_masks_by_extruder.size() ? plan.fixed_painted_masks_by_extruder[filament] : ExPolygons();
            append(raw_mixed, mixed_raw);
            append(raw_mixed, fixed_raw);
            ExPolygons compensated;
            if (!mixed_raw.empty()) {
                compensated = local_z_compensate_masks(mixed_raw, perimeter_mask_expand, true);
                if (!fixed_guard.empty())
                    compensated = diff_ex(compensated, fixed_guard);
            }
            append(compensated, fixed_raw);
            if (compensated.size() > 1)
                compensated = union_ex(compensated);
            any |= !compensated.empty();
            pass.masks_by_filament[filament] = std::move(compensated);
        }
        if (!any)
            continue;
        for (const ExPolygons &masks : pass.masks_by_filament) {
            append(ctx.mixed_masks, masks);
            if (plan.external_perimeters_only)
                ctx.has_adaptive = true;
            else
                append(non_adaptive, masks);
        }
        ctx.passes.emplace_back(std::move(pass));
    }
    if (raw_mixed.size() > 1)
        raw_mixed = union_ex(raw_mixed);
    if (ctx.mixed_masks.size() > 1)
        ctx.mixed_masks = union_ex(ctx.mixed_masks);
    if (ctx.mixed_masks.empty())
        ctx.mixed_masks = raw_mixed;
    if (non_adaptive.size() > 1)
        non_adaptive = union_ex(non_adaptive);
    ctx.base_exclude = local_z_compensate_masks(raw_mixed.empty() ? ctx.mixed_masks : raw_mixed, base_mask_expand, true);
    if (!non_adaptive.empty())
        ctx.non_adaptive_base_exclude = local_z_compensate_masks(non_adaptive, base_mask_expand, true);
    ctx.enabled = !ctx.mixed_masks.empty() && (independent || !ctx.passes.empty());
    return ctx;
}

std::unique_ptr<ExtrusionEntityCollection> colorin_local_z_clip_pass(const ColorinLocalZPassMasks &pass, size_t filament, const ExtrusionEntityCollection &source, bool perimeters)
{
    if (filament >= pass.masks_by_filament.size() || pass.masks_by_filament[filament].empty())
        return nullptr;
    // A bridge needs its full strand to hold itself up: it stays whole at the nominal height.
    if (!perimeters && is_bridge(source.role()))
        return nullptr;
    return clip_extrusion_collection_for_local_z(source, &pass.masks_by_filament[filament], nullptr, ColorinPassHeight{ pass.plan->flow_height, pass.layer_height },
        perimeters && pass.plan->external_perimeters_only ? LocalZClipRoleScope::ExternalPerimeters : LocalZClipRoleScope::All);
}

std::unique_ptr<ExtrusionEntityCollection> colorin_local_z_clip_base(const ColorinLocalZContext &context, const ExtrusionEntityCollection &source, bool perimeters)
{
    if (!perimeters && is_bridge(source.role()))
        return std::make_unique<ExtrusionEntityCollection>(source);
    return clip_extrusion_collection_for_local_z(source, nullptr, context.has_adaptive || context.base_exclude.empty() ? &context.mixed_masks : &context.base_exclude, ColorinPassHeight(),
        LocalZClipRoleScope::All, perimeters && context.has_adaptive ? &context.non_adaptive_base_exclude : nullptr);
}

void colorin_local_z_collect(std::vector<LayerTools> &layer_tools, const PrintObject &object)
{
    const bool infill = colorin_local_z_infill_enabled(*object.print());
    std::vector<std::vector<LayerTools::ColorinLocalZPass>> passes(object.layer_count());
    std::vector<uint8_t> nominal(object.layer_count(), 0); // something is left for the nominal height
    tbb::parallel_for(tbb::blocked_range<size_t>(0, object.layer_count()), [&](const tbb::blocked_range<size_t> &range) {
        for (size_t layer_idx = range.begin(); layer_idx < range.end(); ++layer_idx) {
            const Layer               &layer = *object.layers()[layer_idx];
            const ColorinLocalZContext ctx   = colorin_local_z_context(object, layer);
            auto remains = [&](const ExtrusionEntityCollection &extrusions, bool perimeters) {
                for (const ExtrusionEntity *ee : extrusions.entities)
                    if (const auto *eec = dynamic_cast<const ExtrusionEntityCollection *>(ee); eec != nullptr && !eec->entities.empty() &&
                        (!ctx.enabled || (!perimeters && !infill) || colorin_local_z_clip_base(ctx, *eec, perimeters)))
                        return true;
                return false;
            };
            for (const LayerRegion *layerm : layer.regions())
                if (layerm != nullptr && (remains(layerm->perimeters, true) || remains(layerm->fills, false))) {
                    nominal[layer_idx] = 1;
                    break;
                }
            if (!ctx.enabled)
                continue;
            for (const ColorinLocalZPassMasks &pass : ctx.passes) {
                LayerTools::ColorinLocalZPass out;
                out.object   = &object;
                out.plan_idx = pass.plan_idx;
                out.print_z  = pass.plan->print_z;
                out.group    = pass.plan->dependency_group;
                out.order    = pass.plan->dependency_order;
                for (size_t filament = 0; filament < pass.masks_by_filament.size(); ++filament) {
                    auto prints = [&](const ExtrusionEntityCollection &extrusions, bool perimeters) {
                        for (const ExtrusionEntity *ee : extrusions.entities)
                            if (const auto *eec = dynamic_cast<const ExtrusionEntityCollection *>(ee); eec != nullptr && !eec->entities.empty() &&
                                colorin_local_z_clip_pass(pass, filament, *eec, perimeters))
                                return true;
                        return false;
                    };
                    for (const LayerRegion *layerm : layer.regions())
                        if (layerm != nullptr && (prints(layerm->perimeters, true) || (infill && prints(layerm->fills, false)))) {
                            out.filaments.emplace_back(unsigned(filament));
                            break;
                        }
                }
                if (!out.filaments.empty())
                    passes[layer_idx].emplace_back(std::move(out));
            }
        }
    });
    size_t split_layers = 0;
    for (size_t layer_idx = 0; layer_idx < passes.size(); ++layer_idx) {
        if (passes[layer_idx].empty() && !nominal[layer_idx])
            continue;
        const coordf_t print_z = object.layers()[layer_idx]->print_z;
        auto it = std::lower_bound(layer_tools.begin(), layer_tools.end(), LayerTools(print_z - EPSILON));
        if (it == layer_tools.end() || std::abs(it->print_z - print_z) > EPSILON)
            continue;
        it->colorin_nominal_needed |= nominal[layer_idx] != 0;
        split_layers += !passes[layer_idx].empty();
        for (LayerTools::ColorinLocalZPass &pass : passes[layer_idx]) {
            for (unsigned int filament : pass.filaments)
                if (std::find(it->extruders.begin(), it->extruders.end(), filament + 1) == it->extruders.end()) {
                    it->extruders.emplace_back(filament + 1);
                    it->colorin_local_z_only.emplace_back(filament);
                }
            it->colorin_local_z_passes.emplace_back(std::move(pass));
        }
    }
    if (split_layers > 0)
        BOOST_LOG_TRIVIAL(info) << "Bambu Colorin: layers printed in thin Local-Z passes: " << split_layers;
}

static std::vector<LayerTools::ColorinLocalZPhase> schedule_layer(const std::vector<LayerTools::ColorinLocalZPass> &passes, int &active)
{
    struct PassState {
        std::vector<unsigned int> remaining;
        size_t chain { 0 };
        size_t chain_pos { 0 };
        bool   ready { false };
    };
    std::vector<PassState>                                   states(passes.size());
    std::vector<std::vector<size_t>>                         chains;
    std::map<std::pair<const PrintObject *, size_t>, size_t> chain_by_key;
    // Without dependency groups the passes of all objects form one group per height: a chain per object keeps them in order.
    for (size_t i = 0; i < passes.size(); ++i) {
        states[i].remaining = passes[i].filaments;
        auto [it, inserted] = chain_by_key.emplace(std::make_pair(passes[i].object, passes[i].group), chains.size());
        if (inserted)
            chains.emplace_back();
        states[i].chain = it->second;
        chains[it->second].emplace_back(i);
    }
    for (std::vector<size_t> &chain : chains) {
        std::sort(chain.begin(), chain.end(), [&passes](size_t l, size_t r) {
            const auto &lhs = passes[l];
            const auto &rhs = passes[r];
            if (lhs.order != rhs.order)
                return lhs.order < rhs.order;
            if (std::abs(lhs.print_z - rhs.print_z) > EPSILON)
                return lhs.print_z < rhs.print_z;
            return lhs.plan_idx < rhs.plan_idx;
        });
        for (size_t pos = 0; pos < chain.size(); ++pos)
            states[chain[pos]].chain_pos = pos;
        states[chain.front()].ready = true;
    }

    std::vector<LayerTools::ColorinLocalZPhase> phases;
    for (size_t completed = 0; completed < passes.size();) {
        // Always the lowest height first, so the nozzle never works below something already printed.
        double ready_z = std::numeric_limits<double>::infinity();
        for (size_t i = 0; i < passes.size(); ++i)
            if (states[i].ready)
                ready_z = std::min(ready_z, passes[i].print_z);
        auto is_ready = [&](size_t i) { return states[i].ready && std::abs(passes[i].print_z - ready_z) <= EPSILON; };
        auto contains = [&](size_t i, unsigned int filament) {
            return std::find(states[i].remaining.begin(), states[i].remaining.end(), filament) != states[i].remaining.end();
        };
        std::vector<unsigned int> candidates;
        for (size_t i = 0; i < passes.size(); ++i)
            if (is_ready(i))
                for (unsigned int filament : states[i].remaining)
                    if (std::find(candidates.begin(), candidates.end(), filament) == candidates.end())
                        candidates.emplace_back(filament);
        assert(!candidates.empty());
        int chosen = -1;
        if (active >= 0 && std::find(candidates.begin(), candidates.end(), unsigned(active)) != candidates.end())
            chosen = active;
        else {
            // Keep a filament that the next height also needs for the end, it saves one change.
            double next_z = std::numeric_limits<double>::infinity();
            for (size_t i = 0; i < passes.size(); ++i)
                if (!states[i].remaining.empty() && passes[i].print_z > ready_z + EPSILON)
                    next_z = std::min(next_z, passes[i].print_z);
            auto rank = [&](unsigned int filament) {
                size_t ready_count = 0;
                bool   needed_next = false;
                for (size_t i = 0; i < passes.size(); ++i)
                    if (contains(i, filament)) {
                        ready_count += is_ready(i);
                        needed_next |= std::abs(passes[i].print_z - next_z) <= EPSILON;
                    }
                return std::make_tuple(needed_next && candidates.size() > 1, -int(ready_count), filament);
            };
            chosen = int(*std::min_element(candidates.begin(), candidates.end(), [&](unsigned int l, unsigned int r) { return rank(l) < rank(r); }));
        }

        std::vector<size_t> ready;
        for (size_t i = 0; i < passes.size(); ++i)
            if (is_ready(i) && contains(i, unsigned(chosen)))
                ready.emplace_back(i);
        std::sort(ready.begin(), ready.end(), [&passes](size_t l, size_t r) {
            return passes[l].object != passes[r].object ? l < r : passes[l].plan_idx < passes[r].plan_idx;
        });
        if (phases.empty() || phases.back().filament != unsigned(chosen)) {
            phases.emplace_back();
            phases.back().filament = unsigned(chosen);
        }
        for (size_t i : ready) {
            phases.back().passes.emplace_back(passes[i].object, passes[i].plan_idx);
            std::vector<unsigned int> &remaining = states[i].remaining;
            remaining.erase(std::find(remaining.begin(), remaining.end(), unsigned(chosen)));
            if (remaining.empty()) {
                states[i].ready = false;
                ++completed;
                const std::vector<size_t> &chain = chains[states[i].chain];
                if (states[i].chain_pos + 1 < chain.size())
                    states[chain[states[i].chain_pos + 1]].ready = true;
            }
        }
        active = chosen;
    }
    return phases;
}

void colorin_local_z_schedule(std::vector<LayerTools> &layer_tools)
{
    int    active  = -1;
    size_t changes = 0;
    for (LayerTools &lt : layer_tools) {
        if (lt.colorin_local_z_passes.empty()) {
            if (!lt.extruders.empty())
                active = int(lt.extruders.back());
            continue;
        }
        if (active < 0 && !lt.extruders.empty())
            active = int(lt.extruders.front());
        lt.colorin_local_z_phases = schedule_layer(lt.colorin_local_z_passes, active);
        // Filaments that only print thin passes have nothing left to do at the nominal height.
        std::vector<unsigned int> &only = lt.colorin_local_z_only;
        lt.extruders.erase(std::remove_if(lt.extruders.begin(), lt.extruders.end(),
            [&only](unsigned int id) { return std::find(only.begin(), only.end(), id) != only.end(); }), lt.extruders.end());
        // Everything already printed in thin passes: do not load a filament for nothing. The first layer may have brim or skirt.
        if (!lt.colorin_nominal_needed && !lt.has_support && !lt.has_skirt && &lt != &layer_tools.front())
            lt.extruders.clear();
        if (lt.extruders.empty())
            lt.extruders.emplace_back(unsigned(active));
        if (auto it = std::find(lt.extruders.begin(), lt.extruders.end(), unsigned(active)); it != lt.extruders.end())
            std::rotate(lt.extruders.begin(), it, lt.extruders.end());
        changes += lt.colorin_local_z_phases.size();
        active = int(lt.extruders.back());
    }
    if (changes > 0)
        BOOST_LOG_TRIVIAL(info) << "Bambu Colorin: Local-Z filament visits: " << changes;
}

} // namespace Slic3r
