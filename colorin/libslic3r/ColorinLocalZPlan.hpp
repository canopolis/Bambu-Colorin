// Bambu Colorin: Local-Z plan of Snapmaker Orca FullSpectrum 0.9.18.
#pragma once
#include "ExPolygon.hpp"
#include <functional>
#include <vector>

namespace Slic3r {
class PrintObject;
// Some mix of the project prints in thin Local-Z passes (setting, gradient, or image map with adaptive height).
bool colorin_local_z_requested(const PrintObject &print_object);
// segmentation: Bambu's painted areas per layer, one channel per filament id (mixes included).
// An empty segmentation asks for objects printed whole with one mix, when the painted areas gave no plan.
void colorin_build_local_z_plan(PrintObject &print_object, const std::vector<std::vector<ExPolygons>> &segmentation, std::function<void()> throw_on_cancel);
}
