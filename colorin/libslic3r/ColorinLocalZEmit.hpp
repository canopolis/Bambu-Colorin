// Bambu Colorin: turns the Local-Z plan (Orca FullSpectrum 0.9.18) into thin passes. The tool ordering, the prime
// tower and the G-code writer all follow the same schedule, stored in LayerTools.
#pragma once
#include "ExPolygon.hpp"
#include "ExtrusionEntityCollection.hpp"
#include "Print.hpp"
#include "GCode/ToolOrdering.hpp"
#include <functional>
#include <memory>
#include <vector>

namespace Slic3r {

struct ColorinLocalZPassMasks
{
    size_t                  plan_idx { 0 };       // index in PrintObject::local_z_sublayer_plan()
    const SubLayerPlan     *plan { nullptr };
    double                  layer_height { 0. };
    std::vector<ExPolygons> masks_by_filament;    // 0-based physical filaments
};

struct ColorinLocalZContext
{
    bool                                enabled { false };
    std::vector<ColorinLocalZPassMasks> passes;
    ExPolygons                          mixed_masks;
    ExPolygons                          base_exclude;
    ExPolygons                          non_adaptive_base_exclude;
    bool                                has_adaptive { false };
};

// Areas of one object layer that print in thin passes.
ColorinLocalZContext colorin_local_z_context(const PrintObject &print_object, const Layer &layer);
// Part of these extrusions that one filament prints in one thin pass. Null when there is none.
std::unique_ptr<ExtrusionEntityCollection> colorin_local_z_clip_pass(const ColorinLocalZPassMasks &pass, size_t filament, const ExtrusionEntityCollection &source, bool perimeters);
// Part of these extrusions that keeps the nominal layer height. Null when there is none.
std::unique_ptr<ExtrusionEntityCollection> colorin_local_z_clip_base(const ColorinLocalZContext &context, const ExtrusionEntityCollection &source, bool perimeters);
bool colorin_local_z_infill_enabled(const Print &print);

// Collects the thin passes of an object into the layers. Called while LayerTools::extruders is 1-based and mixes are resolved.
void colorin_local_z_collect(std::vector<LayerTools> &layer_tools, const PrintObject &object);
// Orders the thin passes with as few filament changes as possible and rotates the nominal filaments to start with the last one.
void colorin_local_z_schedule(std::vector<LayerTools> &layer_tools);

} // namespace Slic3r
