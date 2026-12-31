// Bambu Colorin: Local-Z planner of Snapmaker Orca FullSpectrum 0.9.18 (PrintObjectSlice.cpp, lines 875-900, 1212-2325 and
// 2555-4579, unchanged). It splits the layers with mixed paint into thinner passes, one per component filament, and stores
// the plan in PrintObject. Only the entry point at the end is ours.
#include "ColorinLocalZPlan.hpp"
#include <boost/log/trivial.hpp>
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <iomanip>
#include <limits>
#include <numeric>
#include <optional>
#include <set>
#include <sstream>
#include "ClipperUtils.hpp"
#include "I18N.hpp"
#include "ImageMap/AdaptiveLocalZRenderer.hpp"
#include "ImageMap/VolumeData.hpp"
#include "Layer.hpp"
#include "MixedFilament.hpp"
#include "Print.hpp"

namespace Slic3r {

static bool bool_from_full_config(const DynamicPrintConfig &full_cfg, const char *key, bool fallback)
{
    if (!full_cfg.has(key))
        return fallback;
    if (const ConfigOptionBool *opt = full_cfg.option<ConfigOptionBool>(key))
        return opt->value;
    if (const ConfigOptionInt *opt = full_cfg.option<ConfigOptionInt>(key))
        return opt->value != 0;
    return fallback;
}

static coordf_t float_from_full_config(const DynamicPrintConfig &full_cfg, const char *key, coordf_t fallback)
{
    if (!full_cfg.has(key))
        return fallback;
    if (const ConfigOptionFloat *opt = full_cfg.option<ConfigOptionFloat>(key))
        return coordf_t(opt->value);
    return coordf_t(full_cfg.opt_float(key));
}

static inline unsigned int segmentation_channel_filament_id(size_t channel_idx)
{
    // MM segmentation reserves channel 0 for the parent/default region.
    // All remaining channels already line up with the 1-based filament IDs.
    return unsigned(channel_idx);
}

static bool fit_pass_heights_to_interval(std::vector<double> &passes, double base_height, double lo, double hi)
{
    if (passes.empty() || base_height <= EPSILON)
        return false;

    double sum = std::accumulate(passes.begin(), passes.end(), 0.0);
    double delta = base_height - sum;

    auto within = [lo, hi](double h) { return h >= lo - EPSILON && h <= hi + EPSILON; };
    if (std::abs(delta) > EPSILON) {
        if (within(passes.back() + delta)) {
            passes.back() += delta;
            delta = 0.0;
        } else if (delta > 0.0) {
            for (size_t i = passes.size(); i > 0 && delta > EPSILON; --i) {
                double &h = passes[i - 1];
                const double room = hi - h;
                if (room <= EPSILON)
                    continue;
                const double take = std::min(room, delta);
                h += take;
                delta -= take;
            }
        } else {
            for (size_t i = passes.size(); i > 0 && delta < -EPSILON; --i) {
                double &h = passes[i - 1];
                const double room = h - lo;
                if (room <= EPSILON)
                    continue;
                const double take = std::min(room, -delta);
                h -= take;
                delta += take;
            }
        }
    }

    if (std::abs(delta) > 1e-6)
        return false;
    return std::all_of(passes.begin(), passes.end(), within);
}

static bool sanitize_local_z_pass_heights(std::vector<double> &passes, double base_height, double min_sublayer_height)
{
    if (passes.empty() || base_height <= EPSILON)
        return false;

    const double lo = std::max<double>(0.01, min_sublayer_height);
    const double hi = std::max<double>(lo, base_height);
    for (double &h : passes) {
        if (!std::isfinite(h))
            h = lo;
        h = std::clamp(h, lo, hi);
    }
    return fit_pass_heights_to_interval(passes, base_height, lo, hi);
}

static std::vector<double> build_uniform_local_z_pass_heights(double base_height,
                                                              double min_sublayer_height,
                                                              size_t max_passes_limit = 0)
{
    std::vector<double> out;
    if (base_height <= EPSILON)
        return out;

    const double lo = std::max<double>(0.01, min_sublayer_height);
    const double hi = std::max<double>(lo, base_height);
    size_t min_passes = size_t(std::max<double>(1.0, std::ceil((base_height - EPSILON) / hi)));
    size_t max_passes = size_t(std::max<double>(1.0, std::floor((base_height + EPSILON) / lo)));
    size_t pass_count = min_passes;

    if (max_passes >= min_passes) {
        const double target_step = 0.5 * (lo + hi);
        const size_t target_passes =
            size_t(std::max<double>(1.0, std::llround(base_height / std::max<double>(target_step, EPSILON))));
        pass_count = std::clamp(target_passes, min_passes, max_passes);
    }

    if (max_passes_limit > 0) {
        const size_t capped_limit = std::max<size_t>(1, max_passes_limit);
        if (pass_count > capped_limit)
            pass_count = capped_limit;
    }

    if (pass_count == 1 && base_height >= 2.0 * lo - EPSILON && max_passes >= 2)
        pass_count = 2;

    if (pass_count <= 1) {
        out.emplace_back(base_height);
        return out;
    }

    const double uniform_height = base_height / double(pass_count);
    out.assign(pass_count, uniform_height);

    // Keep the accumulated numeric error at the very top of the interval.
    double accumulated = 0.0;
    for (size_t i = 0; i + 1 < out.size(); ++i)
        accumulated += out[i];
    out.back() = std::max<double>(EPSILON, base_height - accumulated);
    return out;
}

static std::vector<double> build_uniform_local_z_pass_heights_exact(double base_height,
                                                                    double min_sublayer_height,
                                                                    size_t pass_count)
{
    if (base_height <= EPSILON || pass_count == 0)
        return {};

    const double lo = std::max<double>(0.01, min_sublayer_height);
    const double hi = std::max<double>(lo, base_height);
    if (pass_count == 1)
        return { base_height };

    if (double(pass_count) * lo > base_height + EPSILON || double(pass_count) * hi < base_height - EPSILON)
        return {};

    std::vector<double> out(pass_count, base_height / double(pass_count));
    if (!fit_pass_heights_to_interval(out, base_height, lo, hi))
        return {};
    return out;
}

static inline void compute_local_z_component_heights(int mix_b_percent,
                                                     double base_height,
                                                     double min_sublayer_height,
                                                     double &h_a,
                                                     double &h_b)
{
    const auto heights = mixed_filament_local_z_pair_heights(base_height, min_sublayer_height, mix_b_percent);
    h_a               = heights.first;
    h_b               = heights.second;
}

static bool choose_local_z_start_with_component_a(const std::vector<double> &pass_heights,
                                                  double                     expected_h_a,
                                                  double                     expected_h_b,
                                                  size_t                     cadence_index)
{
    double err_ab = 0.0;
    double err_ba = 0.0;
    for (size_t pass_i = 0; pass_i < pass_heights.size(); ++pass_i) {
        const double expected_ab = (pass_i % 2) == 0 ? expected_h_a : expected_h_b;
        const double expected_ba = (pass_i % 2) == 0 ? expected_h_b : expected_h_a;
        err_ab += std::abs(pass_heights[pass_i] - expected_ab);
        err_ba += std::abs(pass_heights[pass_i] - expected_ba);
    }

    if (err_ab + 1e-6 < err_ba)
        return true;
    if (err_ba + 1e-6 < err_ab)
        return false;

    // When the requested component heights are equal (for example 50/50),
    // either A/B or B/A is numerically identical. Preserve the existing
    // row cadence so equal-split layers keep the normal local-Z A/B/A/B
    // sequence instead of flipping AB|BA between nominal layers.
    if (std::abs(expected_h_a - expected_h_b) <= 1e-6) {
        return (cadence_index % 2) == 0;
    }

    return expected_h_a >= expected_h_b;
}

static std::vector<double> build_local_z_alternating_pass_heights(double base_height,
                                                                   double min_sublayer_height,
                                                                   double gradient_h_a,
                                                                   double gradient_h_b,
                                                                   size_t max_passes_limit = 0)
{
    if (base_height <= EPSILON)
        return {};

    const double minimum = std::max<double>(0.01, min_sublayer_height);
    if (gradient_h_a <= EPSILON || gradient_h_b <= EPSILON ||
        base_height < 2.0 * minimum - EPSILON ||
        (max_passes_limit > 0 && max_passes_limit < 2))
        return { base_height };

    const double cycle_h = std::max<double>(EPSILON, gradient_h_a + gradient_h_b);
    const double ratio_a = std::clamp(gradient_h_a / cycle_h, 0.0, 1.0);
    const double height_a = std::clamp(base_height * ratio_a, minimum, base_height - minimum);
    return {height_a, base_height - height_a};
}

static std::vector<double> build_local_z_two_pass_heights(double base_height,
                                                          double min_sublayer_height,
                                                          double gradient_h_a,
                                                          double gradient_h_b)
{
    if (base_height <= EPSILON)
        return {};

    const double lo = std::max<double>(0.01, min_sublayer_height);
    const double hi = std::max<double>(lo, base_height);
    if (gradient_h_a <= EPSILON || gradient_h_b <= EPSILON || base_height < 2.0 * lo - EPSILON)
        return { base_height };

    const double cycle_h = std::max<double>(EPSILON, gradient_h_a + gradient_h_b);
    const double ratio_a = std::clamp(gradient_h_a / cycle_h, 0.0, 1.0);

    const double h_a_min = std::max(lo, base_height - hi);
    const double h_a_max = std::min(hi, base_height - lo);
    if (h_a_min > h_a_max + EPSILON)
        return { base_height };

    const double h_a = std::clamp(base_height * ratio_a, h_a_min, h_a_max);
    const double h_b = base_height - h_a;

    std::vector<double> out { h_a, h_b };
    if (!fit_pass_heights_to_interval(out, base_height, lo, hi))
        return { base_height };
    return out;
}

static std::vector<double> build_local_z_shared_pass_heights(double base_height, double min_sublayer_height)
{
    if (base_height <= EPSILON)
        return {};

    const double lo = std::max<double>(0.01, min_sublayer_height);
    const double hi = std::max<double>(lo, base_height);
    if (base_height < 2.0 * lo - EPSILON)
        return { base_height };

    // In shared (dense multi-zone) mode keep a single pair of pass planes for
    // the whole nominal layer, anchored to the configured minimum height.
    double h_small = lo;
    double h_large = base_height - h_small;
    if (h_large > hi + EPSILON) {
        h_large = hi;
        h_small = base_height - h_large;
    }
    if (h_small < lo - EPSILON || h_small > hi + EPSILON ||
        h_large < lo - EPSILON || h_large > hi + EPSILON)
        return build_uniform_local_z_pass_heights(base_height, lo);

    std::vector<double> out { h_small, h_large };
    if (!fit_pass_heights_to_interval(out, base_height, lo, hi))
        return build_uniform_local_z_pass_heights(base_height, lo);
    if (out.size() == 2 && out[0] > out[1])
        std::swap(out[0], out[1]);
    return out;
}

static std::vector<double> build_local_z_pass_heights(double base_height,
                                                      double min_sublayer_height,
                                                      double preferred_a,
                                                      double preferred_b,
                                                      size_t max_passes_limit = 0)
{
    if (base_height <= EPSILON)
        return {};

    const double lo = std::max<double>(0.01, min_sublayer_height);
    const double hi = std::max<double>(lo, base_height);

    std::vector<double> cadence_unit;
    if (preferred_a > EPSILON)
        cadence_unit.push_back(std::clamp(preferred_a, lo, hi));
    if (preferred_b > EPSILON)
        cadence_unit.push_back(std::clamp(preferred_b, lo, hi));

    if (!cadence_unit.empty()) {
        std::vector<double> out;
        out.reserve(size_t(std::ceil(base_height / lo)) + 2);

        double z_used = 0.0;
        size_t idx = 0;
        size_t guard = 0;
        while (z_used + cadence_unit[idx] < base_height - EPSILON && guard++ < 100000) {
            out.push_back(cadence_unit[idx]);
            z_used += cadence_unit[idx];
            idx = (idx + 1) % cadence_unit.size();
        }

        const double remainder = base_height - z_used;
        if (remainder > EPSILON)
            out.push_back(remainder);

        if (fit_pass_heights_to_interval(out, base_height, lo, hi) &&
            (max_passes_limit == 0 || out.size() <= max_passes_limit))
            return out;

        if (max_passes_limit > 0 && preferred_a > EPSILON && preferred_b > EPSILON)
            return build_local_z_alternating_pass_heights(base_height,
                                                          min_sublayer_height,
                                                          preferred_a,
                                                          preferred_b,
                                                          max_passes_limit);
    }

    return build_uniform_local_z_pass_heights(base_height, lo, max_passes_limit);
}

static std::vector<unsigned int> decode_manual_pattern_sequence(const MixedFilamentDefinition &definition, size_t num_physical)
{
    return mixed_filament_manual_pattern_sequence(definition, num_physical);
}

static std::vector<unsigned int> decode_blend_component_ids(const MixedFilamentDefinition &definition, size_t num_physical)
{
    return definition.recipe.blend.component_ids(num_physical);
}

static std::vector<int> decode_blend_component_weights(const MixedFilamentDefinition &definition,
                                                       size_t                         num_physical,
                                                       size_t                         expected_components)
{
    if (expected_components == 0)
        return {};

    std::vector<int> out = definition.recipe.blend.component_percents(num_physical);
    if (out.size() != expected_components)
        return {};

    int sum = 0;
    for (const int v : out)
        sum += std::max(0, v);
    if (sum <= 0)
        return {};
    return out;
}

static void reduce_weight_counts_to_cycle_limit(std::vector<int> &counts, size_t cycle_limit)
{
    if (counts.empty() || cycle_limit == 0)
        return;

    int total = std::accumulate(counts.begin(), counts.end(), 0);
    if (total <= 0 || size_t(total) <= cycle_limit)
        return;

    std::vector<size_t> positive_indices;
    positive_indices.reserve(counts.size());
    for (size_t i = 0; i < counts.size(); ++i)
        if (counts[i] > 0)
            positive_indices.emplace_back(i);

    if (positive_indices.empty()) {
        counts.assign(counts.size(), 0);
        return;
    }

    std::vector<int> reduced(counts.size(), 0);
    if (cycle_limit < positive_indices.size()) {
        std::sort(positive_indices.begin(), positive_indices.end(), [&counts](size_t lhs, size_t rhs) {
            if (counts[lhs] != counts[rhs])
                return counts[lhs] > counts[rhs];
            return lhs < rhs;
        });
        for (size_t i = 0; i < cycle_limit; ++i)
            reduced[positive_indices[i]] = 1;
        counts = std::move(reduced);
        return;
    }

    size_t remaining_slots = cycle_limit;
    for (const size_t idx : positive_indices) {
        reduced[idx] = 1;
        --remaining_slots;
    }

    int total_extras = 0;
    std::vector<int> extra_counts(counts.size(), 0);
    for (const size_t idx : positive_indices) {
        extra_counts[idx] = std::max(0, counts[idx] - 1);
        total_extras += extra_counts[idx];
    }
    if (remaining_slots == 0 || total_extras <= 0) {
        counts = std::move(reduced);
        return;
    }

    std::vector<double> remainders(counts.size(), -1.0);
    size_t assigned_slots = 0;
    for (const size_t idx : positive_indices) {
        if (extra_counts[idx] == 0)
            continue;
        const double exact = double(remaining_slots) * double(extra_counts[idx]) / double(total_extras);
        const int assigned = int(std::floor(exact));
        reduced[idx] += assigned;
        assigned_slots += size_t(assigned);
        remainders[idx] = exact - double(assigned);
    }

    size_t missing_slots = remaining_slots > assigned_slots ? (remaining_slots - assigned_slots) : size_t(0);
    while (missing_slots > 0) {
        size_t best_idx = size_t(-1);
        double best_remainder = -1.0;
        int    best_extra = -1;
        for (const size_t idx : positive_indices) {
            if (extra_counts[idx] == 0)
                continue;
            if (remainders[idx] > best_remainder ||
                (std::abs(remainders[idx] - best_remainder) <= 1e-9 && extra_counts[idx] > best_extra) ||
                (std::abs(remainders[idx] - best_remainder) <= 1e-9 && extra_counts[idx] == best_extra && idx < best_idx)) {
                best_idx = idx;
                best_remainder = remainders[idx];
                best_extra = extra_counts[idx];
            }
        }
        if (best_idx == size_t(-1))
            break;
        ++reduced[best_idx];
        remainders[best_idx] = -1.0;
        --missing_slots;
    }

    counts = std::move(reduced);
}

static std::vector<unsigned int> build_weighted_gradient_sequence(const std::vector<unsigned int> &ids,
                                                                  const std::vector<int>          &weights,
                                                                  size_t                           max_cycle_limit = 0)
{
    if (ids.empty())
        return {};

    std::vector<unsigned int> filtered_ids;
    std::vector<int>          counts;
    filtered_ids.reserve(ids.size());
    counts.reserve(ids.size());
    for (size_t i = 0; i < ids.size(); ++i) {
        const int w = (i < weights.size()) ? std::max(0, weights[i]) : 0;
        if (w <= 0)
            continue;
        filtered_ids.emplace_back(ids[i]);
        counts.emplace_back(w);
    }
    if (filtered_ids.empty()) {
        filtered_ids = ids;
        counts.assign(ids.size(), 1);
    }

    int g = 0;
    for (const int c : counts)
        g = std::gcd(g, std::max(1, c));
    if (g > 1) {
        for (int &c : counts)
            c = std::max(1, c / g);
    }

    constexpr size_t k_max_cycle = 48;
    const size_t effective_cycle_limit =
        max_cycle_limit > 0 ? std::min(k_max_cycle, std::max<size_t>(1, max_cycle_limit)) : k_max_cycle;
    reduce_weight_counts_to_cycle_limit(counts, effective_cycle_limit);

    std::vector<unsigned int> reduced_ids;
    std::vector<int>          reduced_counts;
    reduced_ids.reserve(filtered_ids.size());
    reduced_counts.reserve(counts.size());
    for (size_t i = 0; i < counts.size(); ++i) {
        if (counts[i] <= 0)
            continue;
        reduced_ids.emplace_back(filtered_ids[i]);
        reduced_counts.emplace_back(counts[i]);
    }
    if (reduced_ids.empty())
        return {};
    filtered_ids = std::move(reduced_ids);
    counts = std::move(reduced_counts);

    const int total = std::accumulate(counts.begin(), counts.end(), 0);
    if (total <= 0)
        return {};

    const size_t cycle = size_t(total);

    std::vector<unsigned int> sequence;
    sequence.reserve(cycle);
    std::vector<int> emitted(counts.size(), 0);
    for (size_t pos = 0; pos < cycle; ++pos) {
        size_t best_idx = 0;
        double best_score = -1e9;
        for (size_t i = 0; i < counts.size(); ++i) {
            const double target = double(pos + 1) * double(counts[i]) / double(total);
            const double score = target - double(emitted[i]);
            if (score > best_score) {
                best_score = score;
                best_idx = i;
            }
        }
        ++emitted[best_idx];
        sequence.emplace_back(filtered_ids[best_idx]);
    }
    return sequence;
}

static bool local_z_eligible_mixed_definition(const MixedFilamentDefinition &definition)
{
    // Local-Z flow-height modulation should apply to all mixed rows that are
    // resolved as A/B blends on model surfaces, not only custom rows.
    return !definition.visibility.tombstoned && !definition.recipe.manual_pattern;
}

static bool local_z_gradient_mixed_definition(const MixedFilamentDefinition &definition)
{
    if (!local_z_eligible_mixed_definition(definition) || !definition.behavior.gradient.enabled)
        return false;

    const std::optional<MixedFilamentPrimaryPairView> pair = definition.recipe.blend.primary_pair();
    return pair && pair->component_a.id != pair->component_b.id;
}

static std::vector<int> fill_continuous_layer_range(std::vector<int> layers)
{
    if (layers.empty())
        return {};

    std::sort(layers.begin(), layers.end());
    layers.erase(std::unique(layers.begin(), layers.end()), layers.end());

    std::vector<int> out;
    out.reserve(size_t(layers.back() - layers.front() + 1));
    for (int layer = layers.front(); layer <= layers.back(); ++layer)
        out.emplace_back(layer);
    return out;
}

static std::vector<double> build_local_z_gradient_stop_positions(const MixedFilamentDefinition &definition,
                                                                 size_t                         num_physical,
                                                                 size_t                         component_count)
{
    const size_t expected_stops = component_count >= 2 ? 2 * component_count - 1 : size_t(0);
    if (expected_stops < 3)
        return {};

    std::vector<double> out;
    const std::vector<float> &explicit_positions = definition.behavior.gradient.stop_positions;
    if (explicit_positions.size() == expected_stops) {
        out.reserve(expected_stops);
        for (const float position : explicit_positions) {
            if (!std::isfinite(position)) {
                out.clear();
                break;
            }
            out.emplace_back(std::clamp(double(position), 0.0, 1.0));
        }
    }

    if (out.empty() && component_count >= 3) {
        const std::vector<int> weights = definition.recipe.blend.component_percents(num_physical);
        if (weights.size() == component_count) {
            double total = 0.0;
            for (const int weight : weights)
                total += double(std::max(0, weight));
            if (total > EPSILON) {
                std::vector<double> boundaries(component_count + 1, 0.0);
                for (size_t i = 0; i < component_count; ++i)
                    boundaries[i + 1] = boundaries[i] + double(std::max(0, weights[i])) / total;
                boundaries.front() = 0.0;
                boundaries.back() = 1.0;

                out.assign(expected_stops, 0.0);
                out.front() = 0.0;
                out.back() = 1.0;
                for (size_t i = 0; i + 1 < component_count; ++i)
                    out[2 * i + 1] = std::clamp(boundaries[i + 1], 0.0, 1.0);
                for (size_t i = 1; i + 1 < component_count; ++i)
                    out[2 * i] = std::clamp((boundaries[i] + boundaries[i + 1]) * 0.5, 0.0, 1.0);
            }
        }
    }

    if (out.size() != expected_stops)
        return {};

    out.front() = 0.0;
    out.back() = 1.0;
    constexpr double min_gap = 1e-6;
    for (size_t i = 1; i < out.size(); ++i)
        out[i] = std::max(out[i], out[i - 1] + min_gap);
    out.back() = 1.0;
    for (size_t i = out.size() - 1; i > 0; --i)
        out[i - 1] = std::min(out[i - 1], out[i] - min_gap);
    out.front() = 0.0;
    for (double &position : out)
        position = std::clamp(position, 0.0, 1.0);
    return out;
}

static bool local_z_direct_multicolor_definition(const MixedFilamentDefinition &definition,
                                                 size_t                         num_physical,
                                                 std::vector<unsigned int>     *component_ids = nullptr,
                                                 std::vector<int>              *component_weights = nullptr)
{
    if (!local_z_eligible_mixed_definition(definition) || definition.behavior.gradient.enabled)
        return false;

    const std::vector<unsigned int> ids = decode_blend_component_ids(definition, num_physical);
    if (ids.size() < 3)
        return false;

    if (component_ids != nullptr)
        *component_ids = ids;
    if (component_weights != nullptr) {
        std::vector<int> weights = decode_blend_component_weights(definition, num_physical, ids.size());
        if (weights.empty())
            weights.assign(ids.size(), 1);
        *component_weights = std::move(weights);
    }
    return true;
}

struct LocalZActivePair
{
    unsigned int component_a = 0;
    unsigned int component_b = 0;
    int          mix_b_percent = 50;
    bool         uses_layer_cycle_sequence = false;
    bool         single_component = false;

    bool valid_pair(size_t num_physical) const
    {
        return component_a > 0 && component_a <= num_physical &&
               component_b > 0 && component_b <= num_physical &&
               (component_a != component_b || single_component);
    }
};

static int local_z_mix_b_percent_from_fraction(double b_fraction)
{
    return std::clamp(int(std::lround(100.0 * std::clamp(b_fraction, 0.0, 1.0))), 1, 99);
}

static void local_z_orient_pair_to_follow_previous(LocalZActivePair &pair, unsigned int previous_extruder)
{
    if (pair.single_component)
        return;

    // Gradient Local-Z rows use B/A pass order. If the previous emitted pass
    // was B, flip the pair so the next nominal layer starts with the other
    // component and does not create a doubled physical layer at the boundary.
    if (previous_extruder != 0 && previous_extruder == pair.component_b && previous_extruder != pair.component_a) {
        std::swap(pair.component_a, pair.component_b);
        pair.mix_b_percent = std::clamp(100 - pair.mix_b_percent, 1, 99);
    }
}

static bool local_z_gradient_active_pair_for_progress(const std::vector<unsigned int>& ids,
                                                      const std::vector<double>&       stop_positions,
                                                      double                           progress,
                                                      double                           middle_window_fraction,
                                                      LocalZActivePair&                pair_out,
                                                      const std::vector<float>&        solid_widths)
{
    if (ids.size() < 2 || (ids.size() == 2 && stop_positions.size() != 3))
        return false;
    MixedFilamentDefinition definition;
    definition.behavior.gradient.enabled = true;
    definition.behavior.gradient.stop_positions.assign(stop_positions.begin(), stop_positions.end());
    definition.behavior.gradient.solid_widths = solid_widths;
    for (unsigned int id : ids)
        definition.recipe.blend.components.push_back({{id}, 1});
    const auto sample         = sample_mixed_gradient(definition, 0, progress, middle_window_fraction);
    pair_out = LocalZActivePair{};
    pair_out.component_a      = sample.component_a;
    pair_out.component_b      = sample.component_b;
    pair_out.mix_b_percent    = sample.mix_b_percent;
    pair_out.single_component = sample.component_a == sample.component_b;
    return sample.component_a != 0 && sample.component_b != 0;
}

static void append_local_z_pair_option(std::vector<LocalZActivePair> &out,
                                       unsigned int                   component_a,
                                       unsigned int                   component_b,
                                       int                            weight_a,
                                       int                            weight_b)
{
    if (component_a == 0 || component_b == 0 || component_a == component_b)
        return;

    LocalZActivePair pair;
    pair.component_a = component_a;
    pair.component_b = component_b;
    pair.uses_layer_cycle_sequence = true;

    const int safe_weight_a = std::max(0, weight_a);
    const int safe_weight_b = std::max(0, weight_b);
    const int pair_total    = std::max(1, safe_weight_a + safe_weight_b);
    pair.mix_b_percent =
        std::clamp(int(std::lround(100.0 * double(safe_weight_b) / double(pair_total))), 1, 99);
    out.emplace_back(pair);
}

static std::vector<LocalZActivePair> build_local_z_pair_cycle_for_definition(const MixedFilamentDefinition &definition, size_t num_physical)
{
    std::vector<LocalZActivePair> pair_options;
    if (definition.visibility.tombstoned || num_physical == 0 || definition.behavior.gradient.enabled)
        return pair_options;

    const std::vector<unsigned int> blend_ids = definition.recipe.blend.component_ids(num_physical);
    if (blend_ids.size() < 3)
        return pair_options;

    std::vector<int> gradient_weights = decode_blend_component_weights(definition, num_physical, blend_ids.size());
    if (gradient_weights.empty())
        gradient_weights.assign(blend_ids.size(), 1);

    std::vector<int> pair_weights;
    if (blend_ids.size() >= 4) {
        append_local_z_pair_option(pair_options, blend_ids[0], blend_ids[1], gradient_weights[0], gradient_weights[1]);
        append_local_z_pair_option(pair_options, blend_ids[2], blend_ids[3], gradient_weights[2], gradient_weights[3]);
        pair_weights.emplace_back(std::max(1, gradient_weights[0] + gradient_weights[1]));
        pair_weights.emplace_back(std::max(1, gradient_weights[2] + gradient_weights[3]));
    } else {
        append_local_z_pair_option(pair_options, blend_ids[0], blend_ids[1], gradient_weights[0], gradient_weights[1]);
        append_local_z_pair_option(pair_options, blend_ids[0], blend_ids[2], gradient_weights[0], gradient_weights[2]);
        append_local_z_pair_option(pair_options, blend_ids[1], blend_ids[2], gradient_weights[1], gradient_weights[2]);
        pair_weights.emplace_back(std::max(1, gradient_weights[0] + gradient_weights[1]));
        pair_weights.emplace_back(std::max(1, gradient_weights[0] + gradient_weights[2]));
        pair_weights.emplace_back(std::max(1, gradient_weights[1] + gradient_weights[2]));
    }

    if (pair_options.size() < 2 || pair_options.size() != pair_weights.size())
        return {};

    std::vector<unsigned int> pair_ids(pair_options.size(), 0);
    for (size_t idx = 0; idx < pair_ids.size(); ++idx)
        pair_ids[idx] = unsigned(idx + 1);

    const size_t max_pair_layers =
        definition.behavior.local_z.max_sublayers >= 2 ?
            std::max<size_t>(1, size_t(definition.behavior.local_z.max_sublayers) / 2) :
            size_t(0);
    const std::vector<unsigned int> pair_sequence = build_weighted_gradient_sequence(pair_ids, pair_weights, max_pair_layers);
    if (pair_sequence.empty())
        return {};

    std::vector<LocalZActivePair> out;
    out.reserve(pair_sequence.size());
    for (const unsigned int pair_token : pair_sequence) {
        if (pair_token < 1 || pair_token > pair_options.size())
            continue;
        out.emplace_back(pair_options[size_t(pair_token - 1)]);
    }
    return out;
}

static std::vector<double> build_local_z_direct_multicolor_pass_heights(const MixedFilamentDefinition &definition,
                                                                        const std::vector<int>       &component_weights,
                                                                        double                        base_height,
                                                                        double                        min_sublayer_height,
                                                                        size_t                        component_count)
{
    if (base_height <= EPSILON || component_count == 0)
        return {};

    const double lo = std::max<double>(0.01, min_sublayer_height);
    const double hi = std::max<double>(lo, base_height);
    const size_t min_passes = size_t(std::max<double>(1.0, std::ceil((base_height - EPSILON) / hi)));
    const size_t max_passes = size_t(std::max<double>(1.0, std::floor((base_height + EPSILON) / lo)));
    if (max_passes == 0)
        return { base_height };

    size_t pass_limit = max_passes;
    if (definition.behavior.local_z.max_sublayers >= 2)
        pass_limit = std::min(pass_limit, size_t(std::max(2, definition.behavior.local_z.max_sublayers)));
    pass_limit = std::max(pass_limit, min_passes);

    std::vector<int> positive_weights;
    positive_weights.reserve(component_weights.size());
    for (const int weight : component_weights)
        if (weight > 0)
            positive_weights.emplace_back(weight);
    if (positive_weights.empty())
        positive_weights.assign(component_count, 1);

    const int total_weight = std::max(1, std::accumulate(positive_weights.begin(), positive_weights.end(), 0));
    std::vector<double> component_targets;
    component_targets.reserve(positive_weights.size());
    size_t ideal_passes = 0;
    for (const int weight : positive_weights) {
        const double target = base_height * double(weight) / double(total_weight);
        component_targets.emplace_back(target);
        ideal_passes += size_t(std::max<double>(1.0, std::ceil((target - EPSILON) / hi)));
    }

    const size_t preferred_passes = std::max(component_targets.size(), ideal_passes);
    const size_t desired_passes   = std::min(std::max(preferred_passes, min_passes), pass_limit);

    std::vector<double> bins = component_targets;
    while (bins.size() > desired_passes) {
        std::sort(bins.begin(), bins.end());
        const double merged = bins[0] + bins[1];
        bins.erase(bins.begin(), bins.begin() + 2);
        bins.emplace_back(merged);
    }

    while (bins.size() < desired_passes) {
        auto it = std::max_element(bins.begin(), bins.end());
        if (it == bins.end())
            break;
        const double value = *it;
        if (value < 2.0 * lo - EPSILON)
            break;
        double first = std::clamp(value * 0.5, lo, value - lo);
        double second = value - first;
        if (first < lo - EPSILON || second < lo - EPSILON)
            break;
        *it = first;
        bins.emplace_back(second);
    }

    if (bins.empty())
        return build_uniform_local_z_pass_heights(base_height, lo, desired_passes);

    std::sort(bins.begin(), bins.end(), std::greater<double>());
    for (double &value : bins)
        value = std::clamp(value, lo, hi);
    if (fit_pass_heights_to_interval(bins, base_height, lo, hi))
        return bins;

    for (size_t pass_count = desired_passes; pass_count >= min_passes; --pass_count) {
        std::vector<double> exact = build_uniform_local_z_pass_heights_exact(base_height, min_sublayer_height, pass_count);
        if (!exact.empty())
            return exact;
        if (pass_count == min_passes)
            break;
    }

    return build_uniform_local_z_pass_heights(base_height, lo, desired_passes);
}

static std::vector<unsigned int> build_local_z_direct_multicolor_sequence(const std::vector<unsigned int> &component_ids,
                                                                          const std::vector<int>          &component_weights,
                                                                          const std::vector<double>       &pass_heights,
                                                                          std::vector<double>            &carry_error_mm)
{
    if (component_ids.empty() || pass_heights.empty())
        return {};

    std::vector<unsigned int> filtered_ids;
    std::vector<int>          filtered_weights;
    filtered_ids.reserve(component_ids.size());
    filtered_weights.reserve(component_ids.size());
    for (size_t idx = 0; idx < component_ids.size(); ++idx) {
        const int weight = idx < component_weights.size() ? std::max(0, component_weights[idx]) : 0;
        if (weight <= 0)
            continue;
        filtered_ids.emplace_back(component_ids[idx]);
        filtered_weights.emplace_back(weight);
    }
    if (filtered_ids.empty()) {
        filtered_ids = component_ids;
        filtered_weights.assign(component_ids.size(), 1);
    }
    if (filtered_ids.empty())
        return {};

    if (carry_error_mm.size() != filtered_ids.size())
        carry_error_mm.assign(filtered_ids.size(), 0.0);

    const double total_height = std::accumulate(pass_heights.begin(), pass_heights.end(), 0.0);
    const int total_weight = std::max(1, std::accumulate(filtered_weights.begin(), filtered_weights.end(), 0));

    std::vector<double> desired_heights(filtered_ids.size(), 0.0);
    for (size_t idx = 0; idx < filtered_ids.size(); ++idx)
        desired_heights[idx] = total_height * double(filtered_weights[idx]) / double(total_weight) + carry_error_mm[idx];

    std::vector<double>       assigned_heights(filtered_ids.size(), 0.0);
    std::vector<unsigned int> sequence;
    sequence.reserve(pass_heights.size());
    int previous_choice = -1;

    for (const double pass_height : pass_heights) {
        size_t best_idx   = 0;
        double best_score = -std::numeric_limits<double>::infinity();
        double best_need  = -std::numeric_limits<double>::infinity();
        for (size_t idx = 0; idx < filtered_ids.size(); ++idx) {
            const double remaining_need = desired_heights[idx] - assigned_heights[idx];
            double       score          = remaining_need;
            if (int(idx) == previous_choice)
                score -= 0.35 * pass_height;

            if (score > best_score + 1e-9 ||
                (std::abs(score - best_score) <= 1e-9 &&
                 (remaining_need > best_need + 1e-9 ||
                  (std::abs(remaining_need - best_need) <= 1e-9 && filtered_ids[idx] < filtered_ids[best_idx])))) {
                best_idx   = idx;
                best_score = score;
                best_need  = remaining_need;
            }
        }

        assigned_heights[best_idx] += pass_height;
        previous_choice = int(best_idx);
        sequence.emplace_back(filtered_ids[best_idx]);
    }

    for (size_t idx = 0; idx < filtered_ids.size(); ++idx)
        carry_error_mm[idx] = desired_heights[idx] - assigned_heights[idx];

    const double error_sum = std::accumulate(carry_error_mm.begin(), carry_error_mm.end(), 0.0);
    if (!carry_error_mm.empty() && std::abs(error_sum) > 1e-9) {
        const double correction = error_sum / double(carry_error_mm.size());
        for (double &value : carry_error_mm)
            value -= correction;
    }

    return sequence;
}

struct LocalZIndependentDirectPass
{
    unsigned int extruder_id { 0 };
    double       height { 0.0 };
};

static double local_z_max_layer_height_for_extruder(const PrintConfig &print_config, unsigned int extruder_id)
{
    const size_t extruder_idx = extruder_id > 0 ? size_t(extruder_id - 1) : 0;
    const double configured_max =
        print_config.max_layer_height.values.empty() ? 0.0 : print_config.max_layer_height.get_at(extruder_idx);
    const double nozzle_diameter =
        print_config.nozzle_diameter.values.empty() ? 0.4 : print_config.nozzle_diameter.get_at(extruder_idx);
    return std::max(0.01, configured_max > EPSILON ? configured_max : 0.75 * nozzle_diameter);
}

static std::vector<LocalZIndependentDirectPass> build_local_z_independent_direct_cadence(
    const std::vector<unsigned int> &component_ids,
    const std::vector<int>          &component_weights,
    double                           min_sublayer_height,
    const PrintConfig               &print_config)
{
    std::vector<LocalZIndependentDirectPass> cadence;
    if (component_ids.empty())
        return cadence;

    int minimum_positive_weight = std::numeric_limits<int>::max();
    for (size_t idx = 0; idx < component_ids.size(); ++idx) {
        const int weight = idx < component_weights.size() ? component_weights[idx] : 0;
        if (component_ids[idx] > 0 && weight > 0)
            minimum_positive_weight = std::min(minimum_positive_weight, weight);
    }
    if (minimum_positive_weight == std::numeric_limits<int>::max())
        return cadence;

    const double minimum = std::max<double>(0.01, min_sublayer_height);
    for (size_t idx = 0; idx < component_ids.size(); ++idx) {
        const int weight = idx < component_weights.size() ? component_weights[idx] : 0;
        if (component_ids[idx] == 0 || weight <= 0)
            continue;

        const double total_component_height =
            minimum * double(weight) / double(minimum_positive_weight);
        const double max_layer_height =
            local_z_max_layer_height_for_extruder(print_config, component_ids[idx]);
        const size_t split_count = std::max<size_t>(
            1,
            size_t(std::ceil(total_component_height / max_layer_height - EPSILON)));
        const double split_height = total_component_height / double(split_count);
        for (size_t split_idx = 0; split_idx < split_count; ++split_idx)
            cadence.push_back(LocalZIndependentDirectPass{component_ids[idx], split_height});
    }
    return cadence;
}

static double adaptive_local_z_full_resolution_height(const std::vector<unsigned int> &component_ids,
                                                      const std::vector<int>          &component_weights,
                                                      double                           nominal_layer_height)
{
    if (component_ids.size() < 2 || component_weights.size() != component_ids.size())
        return 0.0;

    int total_weight    = 0;
    int smallest_weight = std::numeric_limits<int>::max();
    for (size_t component_idx = 0; component_idx < component_ids.size(); ++component_idx) {
        const int weight = component_weights[component_idx];
        if (component_ids[component_idx] == 0 || weight <= 0)
            continue;
        total_weight    += weight;
        smallest_weight = std::min(smallest_weight, weight);
    }
    if (total_weight <= 0 || smallest_weight == std::numeric_limits<int>::max())
        return 0.0;

    return nominal_layer_height * double(smallest_weight) / double(total_weight);
}

static std::vector<double> adaptive_local_z_bounded_heights(const std::vector<unsigned int> &component_ids,
                                                            const std::vector<int>          &component_weights,
                                                            double                           nominal_layer_height,
                                                            double                           min_sublayer_height)
{
    std::vector<double> heights(component_ids.size(), 0.0);
    if (component_ids.empty() || component_weights.size() != component_ids.size() || nominal_layer_height <= EPSILON)
        return heights;

    std::vector<size_t> active;
    active.reserve(component_ids.size());
    for (size_t component_idx = 0; component_idx < component_ids.size(); ++component_idx)
        if (component_ids[component_idx] != 0 && component_weights[component_idx] > 0)
            active.emplace_back(component_idx);
    if (active.empty())
        return heights;

    std::vector<double> active_weights;
    active_weights.reserve(active.size());
    for (size_t component_idx : active)
        active_weights.emplace_back(double(component_weights[component_idx]));
    const std::vector<double> active_heights =
        ImageMap::allocate_adaptive_local_z_heights(active_weights, nominal_layer_height, min_sublayer_height);
    for (size_t active_idx = 0; active_idx < active.size(); ++active_idx)
        heights[active[active_idx]] = active_heights[active_idx];
    return heights;
}

static std::vector<LocalZIndependentDirectPass> build_adaptive_local_z_modulated_cadence(
    const std::vector<unsigned int> &component_ids,
    const std::vector<int>          &component_weights,
    double                           nominal_layer_height,
    double                           min_sublayer_height,
    const PrintConfig               &print_config)
{
    std::vector<LocalZIndependentDirectPass> cadence;
    if (component_ids.size() < 2 || component_weights.size() != component_ids.size())
        return cadence;

    const std::vector<double> component_heights = adaptive_local_z_bounded_heights(component_ids,
                                                                                    component_weights,
                                                                                    nominal_layer_height,
                                                                                    min_sublayer_height);
    for (size_t component_idx = 0; component_idx < component_ids.size(); ++component_idx) {
        const unsigned int component_id = component_ids[component_idx];
        const double       component_height = component_heights[component_idx];
        if (component_id == 0 || component_height <= EPSILON)
            continue;
        cadence.push_back(LocalZIndependentDirectPass{component_id, component_height});
    }
    (void)print_config;
    return cadence;
}

static void append_local_z_independent_component_height(std::vector<LocalZIndependentDirectPass> &cadence,
                                                        unsigned int                               component_id,
                                                        double                                     total_height,
                                                        const PrintConfig                         &print_config)
{
    if (component_id == 0 || total_height <= EPSILON)
        return;

    const double max_layer_height = local_z_max_layer_height_for_extruder(print_config, component_id);
    const size_t split_count = std::max<size_t>(
        1,
        size_t(std::ceil(total_height / max_layer_height - EPSILON)));
    const double split_height = total_height / double(split_count);
    for (size_t split_idx = 0; split_idx < split_count; ++split_idx)
        cadence.push_back(LocalZIndependentDirectPass{component_id, split_height});
}

static std::vector<LocalZIndependentDirectPass> build_local_z_independent_gradient_cadence(const MixedGradientLocalZSample& sample,
                                                                                           double             available_height,
                                                                                           double             min_sublayer_height,
                                                                                           unsigned int       previous_extruder,
                                                                                           const PrintConfig& print_config)
{
    std::vector<LocalZIndependentDirectPass> cadence;
    if (available_height <= EPSILON || sample.mix.component_a == 0 || sample.mix.component_b == 0)
        return cadence;

    LocalZActivePair pair;
    pair.component_a      = sample.mix.component_a;
    pair.component_b      = sample.mix.component_b;
    pair.mix_b_percent    = sample.mix.mix_b_percent;
    pair.single_component = pair.component_a == pair.component_b;
    double height_a       = sample.height_a;
    double height_b       = sample.height_b;
    if (height_a + height_b > available_height) {
        const auto clipped = mixed_filament_local_z_pair_heights(available_height, min_sublayer_height, pair.mix_b_percent);
        height_a           = clipped.first;
        height_b           = clipped.second;
    }
    local_z_orient_pair_to_follow_previous(pair, previous_extruder);
    if (pair.component_a != sample.mix.component_a)
        std::swap(height_a, height_b);
    // Retain the established B/A order and per-extruder maximum-height splitting.
    append_local_z_independent_component_height(cadence, pair.component_b, height_b, print_config);
    append_local_z_independent_component_height(cadence, pair.component_a, height_a, print_config);
    return cadence;
}

static LocalZActivePair derive_local_z_active_pair(const MixedFilamentDefinition     &definition,
                                                   const std::vector<LocalZActivePair> &pair_cycle,
                                                   size_t                              num_physical,
                                                   int                                 cadence_index)
{
    LocalZActivePair out;

    if (!pair_cycle.empty()) {
        const int cycle_i = int(pair_cycle.size());
        const size_t pos  = size_t(((cadence_index % cycle_i) + cycle_i) % cycle_i);
        return pair_cycle[pos];
    }

    const MixedFilamentPrimaryPairView pair = definition.recipe.blend.primary_pair_or(0, 0);
    out.component_a = pair.component_a.id;
    out.component_b = pair.component_b.id;
    out.mix_b_percent = pair.component_b_percent;
    out.uses_layer_cycle_sequence = false;
    return out;
}

static ExPolygons collect_layer_region_slices(const Layer &layer)
{
    ExPolygons out;
    for (const LayerRegion *layerm : layer.regions())
        append(out, to_expolygons(layerm->slices.surfaces));
    if (!out.empty())
        out = union_ex(out);
    return out;
}

static std::vector<uint8_t> local_z_enabled_mixed_rows(const PrintObject &print_object,
                                                       std::vector<uint8_t> &adaptive_independent_rows,
                                                       double &adaptive_full_resolution_height_mm)
{
    const Print              &print     = *print_object.print();
    const PrintConfig        &print_cfg = print.config();
    const DynamicPrintConfig &full_cfg  = print.full_print_config();
    const bool global_local_z =
        bool_from_full_config(full_cfg, "dithering_local_z_mode", print_cfg.dithering_local_z_mode.value);
    const size_t num_physical = print_cfg.filament_colour.size();
    const std::vector<MixedFilamentDefinition> definitions =
        print.mixed_filament_manager().mixed_filament_definitions(num_physical);

    std::vector<uint8_t> enabled_rows(definitions.size(), uint8_t(0));
    adaptive_independent_rows.assign(definitions.size(), uint8_t(0));
    adaptive_full_resolution_height_mm = 0.;
    for (size_t row_idx = 0; row_idx < definitions.size(); ++row_idx) {
        if (mixed_filament_definition_uses_local_z(definitions[row_idx], global_local_z))
            enabled_rows[row_idx] = uint8_t(1);
    }

    const double nominal_layer_height = std::max(0.01, print_object.config().layer_height.value);
    const double minimum_sublayer_height = std::max(
        0.01,
        double(float_from_full_config(full_cfg,
                                      "mixed_filament_height_lower_bound",
                                      coordf_t(print_cfg.mixed_filament_height_lower_bound.value))));
    const MixedFilamentManager &mixed_mgr = print.mixed_filament_manager();
    const ModelObject *model_object = print_object.model_object();
    if (model_object == nullptr)
        return enabled_rows;
    for (const ModelVolume *volume : model_object->volumes) {
        if (volume == nullptr || !volume->is_model_part())
            continue;
        const std::shared_ptr<const ImageMap::VolumeData> data = volume->image_map_data();
        if (!data || data->empty())
            continue;

        std::vector<uint8_t> referenced_zones(data->zones.size(), uint8_t(0));
        for (const ImageMap::TriangleBinding &binding : data->triangle_bindings)
            if (binding.zone_index < referenced_zones.size())
                referenced_zones[binding.zone_index] = uint8_t(1);

        for (size_t zone_idx = 0; zone_idx < data->zones.size(); ++zone_idx) {
            const ImageMap::Zone &zone = data->zones[zone_idx];
            if (referenced_zones[zone_idx] == 0 || !zone.enabled ||
                zone.render_mode != ImageMap::RenderMode::AdaptiveLocalizedCycles ||
                zone.adaptive_modulation_mode != ImageMap::AdaptiveModulationMode::LocalZHeight)
                continue;

            for (const ImageMap::PaletteEntry &entry : zone.palette) {
                unsigned int filament_id = 0;
                if (entry.mixed_filament_stable_id != 0) {
                    const std::optional<unsigned int> resolved =
                        mixed_mgr.filament_id_from_stable_id(entry.mixed_filament_stable_id, num_physical);
                    if (resolved)
                        filament_id = *resolved;
                }
                if (filament_id == 0)
                    filament_id = entry.fallback_filament_id;

                const int mixed_idx = mixed_mgr.mixed_index_from_filament_id(filament_id, num_physical);
                if (mixed_idx < 0 || size_t(mixed_idx) >= definitions.size())
                    continue;
                const size_t row_idx = size_t(mixed_idx);
                enabled_rows[row_idx]              = uint8_t(1);
                adaptive_independent_rows[row_idx] = uint8_t(1);

                const std::vector<unsigned int> component_ids =
                    definitions[row_idx].recipe.blend.component_ids(num_physical);
                const std::vector<int> component_weights =
                    definitions[row_idx].recipe.blend.component_percents(num_physical);
                const double full_resolution_height =
                    adaptive_local_z_full_resolution_height(component_ids,
                                                            component_weights,
                                                            nominal_layer_height * double(component_ids.size()));
                if (full_resolution_height <= EPSILON)
                    continue;
                if (full_resolution_height + EPSILON < minimum_sublayer_height &&
                    (adaptive_full_resolution_height_mm <= EPSILON ||
                     full_resolution_height < adaptive_full_resolution_height_mm)) {
                    adaptive_full_resolution_height_mm = full_resolution_height;
                }
            }
        }
    }

    return enabled_rows;
}

static std::vector<std::vector<ExPolygons>> whole_object_local_z_segmentation_by_mixed_wall(
    const PrintObject &print_object, const std::vector<uint8_t> &local_z_enabled_rows)
{
    std::vector<std::vector<ExPolygons>> segmentation;

    const Print *print = print_object.print();
    if (print == nullptr || print_object.layer_count() == 0)
        return segmentation;

    const size_t num_physical = print->config().filament_colour.size();
    const size_t num_total    = print->mixed_filament_manager().total_filaments(num_physical);
    if (num_total <= num_physical)
        return segmentation;

    segmentation.assign(print_object.layer_count(), std::vector<ExPolygons>(num_total + 1));
    const MixedFilamentManager &mixed_mgr = print->mixed_filament_manager();
    size_t mixed_region_layers = 0;
    size_t mixed_region_count  = 0;

    for (size_t layer_id = 0; layer_id < print_object.layer_count(); ++layer_id) {
        const Layer &layer = *print_object.get_layer(int(layer_id));
        bool layer_has_mixed_region = false;
        for (int region_id = 0; region_id < layer.region_count(); ++region_id) {
            const LayerRegion *layerm = layer.get_region(region_id);
            if (layerm == nullptr || layerm->slices.empty())
                continue;

            const unsigned int filament_id = unsigned(std::max(0, layerm->region().config().wall_filament.value));
            if (!mixed_mgr.is_mixed(filament_id, num_physical))
                continue;
            const int mixed_idx = mixed_mgr.mixed_index_from_filament_id(filament_id, num_physical);
            if (mixed_idx < 0 || size_t(mixed_idx) >= local_z_enabled_rows.size() ||
                local_z_enabled_rows[size_t(mixed_idx)] == 0)
                continue;
            if (filament_id >= segmentation[layer_id].size())
                continue;

            ExPolygons state_masks = to_expolygons(layerm->slices.surfaces);
            if (state_masks.empty())
                continue;

            append(segmentation[layer_id][filament_id], std::move(state_masks));
            layer_has_mixed_region = true;
            ++mixed_region_count;
        }

        if (layer_has_mixed_region) {
            ++mixed_region_layers;
            for (size_t channel_idx = num_physical + 1; channel_idx < segmentation[layer_id].size(); ++channel_idx) {
                ExPolygons &state_masks = segmentation[layer_id][channel_idx];
                if (state_masks.size() > 1)
                    state_masks = union_ex(state_masks);
            }
        }
    }

    if (mixed_region_count == 0)
        return {};

    BOOST_LOG_TRIVIAL(info) << "Local-Z whole-object wall segmentation prepared"
                            << " object=" << (print_object.model_object() ? print_object.model_object()->name : std::string("<unknown>"))
                            << " mixed_region_layers=" << mixed_region_layers
                            << " mixed_region_count=" << mixed_region_count
                            << " physical_filaments=" << num_physical
                            << " total_filaments=" << num_total;
    return segmentation;
}

static std::vector<std::vector<ExPolygons>> local_z_planner_segmentation_with_whole_object_mixed_wall(
    const PrintObject                          &print_object,
    const std::vector<std::vector<ExPolygons>> &paint_segmentation,
    const std::vector<uint8_t>                 &local_z_enabled_rows,
    bool                                       &has_whole_object_scope)
{
    has_whole_object_scope = false;
    const Print *print = print_object.print();
    if (print == nullptr || paint_segmentation.empty())
        return paint_segmentation;

    const size_t num_physical = print->config().filament_colour.size();
    const MixedFilamentManager &mixed_mgr = print->mixed_filament_manager();
    size_t excluded_physical_channels = 0;
    size_t excluded_mixed_channels    = 0;
    std::vector<std::vector<ExPolygons>> planner_paint_segmentation(paint_segmentation.size());
    for (size_t layer_id = 0; layer_id < paint_segmentation.size(); ++layer_id) {
        planner_paint_segmentation[layer_id].resize(paint_segmentation[layer_id].size());
        for (size_t channel_idx = 1; channel_idx < paint_segmentation[layer_id].size(); ++channel_idx) {
            const ExPolygons &state_masks = paint_segmentation[layer_id][channel_idx];
            if (state_masks.empty())
                continue;

            const unsigned int state_id = segmentation_channel_filament_id(channel_idx);
            const bool state_is_mixed = mixed_mgr.is_mixed(state_id, num_physical);
            bool mixed_row_uses_local_z = false;
            if (state_is_mixed) {
                const int mixed_idx = mixed_mgr.mixed_index_from_filament_id(state_id, num_physical);
                mixed_row_uses_local_z = mixed_idx >= 0 && size_t(mixed_idx) < local_z_enabled_rows.size() &&
                                         local_z_enabled_rows[size_t(mixed_idx)] != 0;
            }
            if (!mixed_filament_local_z_painted_override_uses_planner(state_is_mixed, mixed_row_uses_local_z)) {
                if (state_is_mixed)
                    ++excluded_mixed_channels;
                else
                    ++excluded_physical_channels;
                continue;
            }
            planner_paint_segmentation[layer_id][channel_idx] = state_masks;
        }
    }

    std::vector<std::vector<ExPolygons>> augmented =
        whole_object_local_z_segmentation_by_mixed_wall(print_object, local_z_enabled_rows);
    if (augmented.empty())
        return planner_paint_segmentation;
    has_whole_object_scope = true;

    size_t overlay_layers              = 0;
    size_t overlay_mixed_channels      = 0;
    size_t physical_override_layers    = 0;

    for (size_t layer_id = 0; layer_id < augmented.size() && layer_id < paint_segmentation.size(); ++layer_id) {
        if (augmented[layer_id].size() < paint_segmentation[layer_id].size())
            augmented[layer_id].resize(paint_segmentation[layer_id].size());

        ExPolygons painted_overrides;
        for (size_t channel_idx = 1; channel_idx < paint_segmentation[layer_id].size(); ++channel_idx) {
            const ExPolygons &state_masks = paint_segmentation[layer_id][channel_idx];
            if (!state_masks.empty())
                append(painted_overrides, state_masks);
        }
        if (painted_overrides.size() > 1)
            painted_overrides = union_ex(painted_overrides);

        bool layer_has_overlay = false;
        if (!painted_overrides.empty()) {
            bool clipped_for_physical_override = false;
            for (size_t channel_idx = num_physical + 1; channel_idx < augmented[layer_id].size(); ++channel_idx) {
                ExPolygons &state_masks = augmented[layer_id][channel_idx];
                if (state_masks.empty())
                    continue;
                const ExPolygons clipped_masks = diff_ex(state_masks, painted_overrides);
                if (clipped_masks.size() != state_masks.size())
                    clipped_for_physical_override = true;
                state_masks = clipped_masks;
            }
            if (clipped_for_physical_override)
                ++physical_override_layers;
            layer_has_overlay = true;
        }

        for (size_t channel_idx = 1; channel_idx < planner_paint_segmentation[layer_id].size(); ++channel_idx) {
            const ExPolygons &state_masks = planner_paint_segmentation[layer_id][channel_idx];
            if (state_masks.empty())
                continue;

            const unsigned int state_id = segmentation_channel_filament_id(channel_idx);
            if (channel_idx >= augmented[layer_id].size())
                augmented[layer_id].resize(channel_idx + 1);

            append(augmented[layer_id][channel_idx], state_masks);
            layer_has_overlay = true;
            if (mixed_mgr.is_mixed(state_id, num_physical))
                ++overlay_mixed_channels;
        }

        for (size_t channel_idx = num_physical + 1; channel_idx < augmented[layer_id].size(); ++channel_idx) {
            ExPolygons &state_masks = augmented[layer_id][channel_idx];
            if (state_masks.size() > 1)
                state_masks = union_ex(state_masks);
        }
        if (layer_has_overlay)
            ++overlay_layers;
    }

    if (overlay_layers > 0) {
        BOOST_LOG_TRIVIAL(info) << "Local-Z planner merged whole-object mixed wall masks with painted overrides"
                                << " object=" << (print_object.model_object() ? print_object.model_object()->name : std::string("<unknown>"))
                                << " overlay_layers=" << overlay_layers
                                << " overlay_mixed_channels=" << overlay_mixed_channels
                                << " physical_override_layers=" << physical_override_layers
                                << " excluded_physical_channels=" << excluded_physical_channels
                                << " excluded_mixed_channels=" << excluded_mixed_channels;
    }
    return augmented;
}

static std::vector<ExPolygons> collect_local_z_fixed_state_masks_by_extruder(const std::vector<ExPolygons> &layer_segmentation,
                                                                             const size_t                   num_physical)
{
    std::vector<ExPolygons> masks_by_extruder(num_physical);
    for (size_t channel_idx = 1; channel_idx < layer_segmentation.size(); ++channel_idx) {
        const ExPolygons &state_masks = layer_segmentation[channel_idx];
        if (state_masks.empty())
            continue;

        const unsigned int state_id = segmentation_channel_filament_id(channel_idx);
        if (state_id == 0 || state_id > num_physical)
            continue;
        append(masks_by_extruder[state_id - 1], state_masks);
    }
    for (ExPolygons &masks : masks_by_extruder)
        if (masks.size() > 1)
            masks = union_ex(masks);
    return masks_by_extruder;
}

static std::vector<ExPolygons> build_local_z_transition_fixed_masks_for_pass(
    const std::vector<ExPolygons> &current_masks_by_extruder,
    const std::vector<ExPolygons> &prev_masks_by_extruder,
    const std::vector<ExPolygons> &next_masks_by_extruder,
    const size_t                   pass_idx,
    const size_t                   pass_count)
{
    if (pass_count <= 1)
        return current_masks_by_extruder;

    std::vector<ExPolygons> pass_masks_by_extruder(current_masks_by_extruder.size());
    const bool is_lowest_pass = pass_idx == 0;
    const bool is_highest_pass = pass_idx + 1 >= pass_count;

    for (size_t extruder_idx = 0; extruder_idx < current_masks_by_extruder.size(); ++extruder_idx) {
        const ExPolygons &current_masks = current_masks_by_extruder[extruder_idx];
        if (current_masks.empty())
            continue;

        const ExPolygons prev_masks = extruder_idx < prev_masks_by_extruder.size() ? prev_masks_by_extruder[extruder_idx] : ExPolygons();
        const ExPolygons next_masks = extruder_idx < next_masks_by_extruder.size() ? next_masks_by_extruder[extruder_idx] : ExPolygons();

        const ExPolygons current_and_prev = prev_masks.empty() ? ExPolygons() : intersection_ex(current_masks, prev_masks);
        const ExPolygons current_and_next = next_masks.empty() ? ExPolygons() : intersection_ex(current_masks, next_masks);
        const ExPolygons persistent =
            current_and_prev.empty() || current_and_next.empty() ? ExPolygons() : intersection_ex(current_and_prev, current_and_next);

        ExPolygons entering = current_and_next;
        if (!entering.empty() && !current_and_prev.empty())
            entering = diff_ex(entering, current_and_prev);

        ExPolygons exiting = current_and_prev;
        if (!exiting.empty() && !current_and_next.empty())
            exiting = diff_ex(exiting, current_and_next);

        ExPolygons covered;
        if (!persistent.empty())
            append(covered, persistent);
        if (!entering.empty())
            append(covered, entering);
        if (!exiting.empty())
            append(covered, exiting);
        if (covered.size() > 1)
            covered = union_ex(covered);

        const ExPolygons isolated = covered.empty() ? current_masks : diff_ex(current_masks, covered);

        ExPolygons assigned;
        if (!persistent.empty())
            append(assigned, persistent);
        if (is_lowest_pass && !exiting.empty())
            append(assigned, exiting);
        if (is_highest_pass) {
            if (!entering.empty())
                append(assigned, entering);
            if (!isolated.empty())
                append(assigned, isolated);
        }
        if (assigned.size() > 1)
            assigned = union_ex(assigned);
        pass_masks_by_extruder[extruder_idx] = std::move(assigned);
    }

    return pass_masks_by_extruder;
}

template<typename ThrowOnCancel>
static void build_local_z_plan(PrintObject &print_object,
                               const std::vector<std::vector<ExPolygons>> &segmentation,
                               bool whole_object_scope_active,
                               const std::vector<uint8_t> &enabled_rows,
                               const std::vector<uint8_t> &adaptive_independent_rows,
                               ThrowOnCancel throw_on_cancel)
{
    print_object.clear_local_z_plan();

    const Print *print = print_object.print();
    const std::string object_name = print_object.model_object() ? print_object.model_object()->name : std::string("<unknown>");
    if (print == nullptr || print_object.layer_count() == 0 || segmentation.size() != print_object.layer_count()) {
        BOOST_LOG_TRIVIAL(debug) << "Local-Z plan skipped: invalid preconditions"
                                 << " object=" << object_name
                                 << " print_ptr=" << (print != nullptr)
                                 << " layer_count=" << print_object.layer_count()
                                 << " segmentation_layers=" << segmentation.size();
        return;
    }

    const DynamicPrintConfig &full_cfg  = print->full_print_config();
    const PrintConfig        &print_cfg = print->config();
    const bool local_z_mode = bool_from_full_config(full_cfg, "dithering_local_z_mode", print_cfg.dithering_local_z_mode.value);
    const bool global_full_domain =
        bool_from_full_config(full_cfg, "dithering_local_z_whole_objects", print_cfg.dithering_local_z_whole_objects.value);
    const bool local_z_whole_objects =
        mixed_filament_local_z_uses_full_domain(global_full_domain, whole_object_scope_active);
    const bool local_z_preserve_first_layer =
        bool_from_full_config(full_cfg,
                              "dithering_local_z_preserve_first_layer",
                              print_cfg.dithering_local_z_preserve_first_layer.value);
    const bool local_z_direct_multicolor =
        bool_from_full_config(full_cfg, "dithering_local_z_direct_multicolor",
                              print_cfg.dithering_local_z_direct_multicolor.value);
    const bool local_z_independent_layer_height =
        local_z_direct_multicolor &&
        bool_from_full_config(full_cfg, "dithering_local_z_independent_layer_height",
                              print_cfg.dithering_local_z_independent_layer_height.value);
    coordf_t min_sublayer_height = float_from_full_config(full_cfg, "mixed_filament_height_lower_bound",
                                                          coordf_t(print_cfg.mixed_filament_height_lower_bound.value));
    coordf_t preferred_a = float_from_full_config(full_cfg, "mixed_color_layer_height_a",
                                                  coordf_t(print_cfg.mixed_color_layer_height_a.value));
    coordf_t preferred_b = float_from_full_config(full_cfg, "mixed_color_layer_height_b",
                                                  coordf_t(print_cfg.mixed_color_layer_height_b.value));
    coordf_t gradient_nominal_height = float_from_full_config(
        full_cfg,
        "dithering_local_z_gradient_layer_height",
        coordf_t(print_cfg.dithering_local_z_gradient_layer_height.value));
    coordf_t gradient_middle_filament_window = float_from_full_config(
        full_cfg,
        "dithering_local_z_gradient_middle_filament_window",
        coordf_t(print_cfg.dithering_local_z_gradient_middle_filament_window.value));
    min_sublayer_height = std::max<coordf_t>(0.01f, min_sublayer_height);
    preferred_a = std::max<coordf_t>(0.f, preferred_a);
    preferred_b = std::max<coordf_t>(0.f, preferred_b);
    gradient_nominal_height = std::max<coordf_t>(gradient_nominal_height, 2.f * min_sublayer_height);
    gradient_middle_filament_window = std::clamp<coordf_t>(gradient_middle_filament_window, 0.f, 100.f);
    const double gradient_middle_filament_fraction = double(gradient_middle_filament_window) / 100.0;

    const size_t num_physical = print_cfg.filament_colour.size();
    if (num_physical == 0) {
        BOOST_LOG_TRIVIAL(warning) << "Local-Z plan skipped: no physical filaments"
                                   << " object=" << object_name;
        return;
    }

    std::vector<double> gradient_max_layer_heights(num_physical);
    for (size_t i = 0; i < num_physical; ++i)
        gradient_max_layer_heights[i] = local_z_max_layer_height_for_extruder(print_cfg, unsigned(i + 1));

    const MixedFilamentManager &mixed_mgr = print->mixed_filament_manager();
    const double adaptive_nominal_layer_height = std::max(0.01, print_object.config().layer_height.value);
    const std::vector<MixedFilamentDefinition> mixed_definitions = mixed_mgr.mixed_filament_definitions(num_physical);
    std::vector<uint8_t> row_uses_local_z(mixed_definitions.size(), uint8_t(0));
    size_t enabled_row_count = 0;
    for (size_t row_idx = 0; row_idx < mixed_definitions.size(); ++row_idx) {
        const bool enabled_by_caller = row_idx < enabled_rows.size() && enabled_rows[row_idx] != 0;
        if (!enabled_by_caller && !mixed_filament_definition_uses_local_z(mixed_definitions[row_idx], local_z_mode))
            continue;
        row_uses_local_z[row_idx] = uint8_t(1);
        ++enabled_row_count;
    }
    if (enabled_row_count == 0) {
        BOOST_LOG_TRIVIAL(debug) << "Local-Z plan skipped: no enabled mixed rows"
                                 << " object=" << object_name;
        return;
    }

    std::vector<uint8_t> row_is_gradient_definition(mixed_definitions.size(), uint8_t(0));
    for (size_t row_idx = 0; row_idx < mixed_definitions.size(); ++row_idx) {
        if (row_uses_local_z[row_idx] != 0 && local_z_gradient_mixed_definition(mixed_definitions[row_idx]))
            row_is_gradient_definition[row_idx] = uint8_t(1);
    }
    std::vector<std::vector<unsigned int>> row_gradient_component_ids(mixed_definitions.size());
    std::vector<std::vector<double>>       row_gradient_stop_positions(mixed_definitions.size());
    for (size_t row_idx = 0; row_idx < mixed_definitions.size(); ++row_idx) {
        if (row_is_gradient_definition[row_idx] == 0)
            continue;
        row_gradient_component_ids[row_idx] = decode_blend_component_ids(mixed_definitions[row_idx], num_physical);
        row_gradient_stop_positions[row_idx] = build_local_z_gradient_stop_positions(mixed_definitions[row_idx],
                                                                                    num_physical,
                                                                                    row_gradient_component_ids[row_idx].size());
    }
    std::vector<std::vector<unsigned int>> row_direct_component_ids(mixed_definitions.size());
    std::vector<std::vector<int>>          row_direct_component_weights(mixed_definitions.size());
    std::vector<std::vector<double>>       row_direct_component_error_mm(mixed_definitions.size());
    std::vector<std::vector<LocalZIndependentDirectPass>> row_independent_direct_cadences(mixed_definitions.size());
    std::vector<uint8_t>                   row_uses_direct_multicolor_solver(mixed_definitions.size(), uint8_t(0));
    if (preferred_a <= EPSILON && preferred_b <= EPSILON) {
        for (size_t row_idx = 0; row_idx < mixed_definitions.size(); ++row_idx) {
            const bool adaptive_direct = row_idx < adaptive_independent_rows.size() && adaptive_independent_rows[row_idx] != 0;
            if (!local_z_direct_multicolor && !adaptive_direct)
                continue;
            if (adaptive_direct) {
                row_direct_component_ids[row_idx] = decode_blend_component_ids(mixed_definitions[row_idx], num_physical);
                if (row_direct_component_ids[row_idx].size() >= 2) {
                    row_direct_component_weights[row_idx] =
                        decode_blend_component_weights(mixed_definitions[row_idx],
                                                       num_physical,
                                                       row_direct_component_ids[row_idx].size());
                    if (row_direct_component_weights[row_idx].size() != row_direct_component_ids[row_idx].size())
                        row_direct_component_weights[row_idx].assign(row_direct_component_ids[row_idx].size(), 1);
                    row_uses_direct_multicolor_solver[row_idx] = uint8_t(1);
                    row_direct_component_error_mm[row_idx].assign(row_direct_component_ids[row_idx].size(), 0.0);
                    row_independent_direct_cadences[row_idx] = build_adaptive_local_z_modulated_cadence(
                        row_direct_component_ids[row_idx],
                        row_direct_component_weights[row_idx],
                        adaptive_nominal_layer_height * double(row_direct_component_ids[row_idx].size()),
                        min_sublayer_height,
                        print_cfg);
                }
                continue;
            }
            if (local_z_direct_multicolor_definition(mixed_definitions[row_idx],
                                                     num_physical,
                                                     &row_direct_component_ids[row_idx],
                                                     &row_direct_component_weights[row_idx])) {
                row_uses_direct_multicolor_solver[row_idx] = uint8_t(1);
                row_direct_component_error_mm[row_idx].assign(row_direct_component_ids[row_idx].size(), 0.0);
                row_independent_direct_cadences[row_idx] =
                    build_local_z_independent_direct_cadence(row_direct_component_ids[row_idx],
                                                             row_direct_component_weights[row_idx],
                                                             min_sublayer_height,
                                                             print_cfg);
            }
        }
    }
    if (preferred_a <= EPSILON && preferred_b <= EPSILON) {
        for (size_t row_idx = 0; row_idx < mixed_definitions.size(); ++row_idx) {
            const bool adaptive_independent =
                row_idx < adaptive_independent_rows.size() && adaptive_independent_rows[row_idx] != 0;
            if (!local_z_independent_layer_height && !adaptive_independent)
                continue;
            if (!row_independent_direct_cadences[row_idx].empty() ||
                row_uses_local_z[row_idx] == 0 ||
                !local_z_eligible_mixed_definition(mixed_definitions[row_idx]) ||
                mixed_definitions[row_idx].behavior.gradient.enabled) {
                continue;
            }

            const std::vector<unsigned int> component_ids =
                decode_blend_component_ids(mixed_definitions[row_idx], num_physical);
            if (component_ids.size() < 2)
                continue;
            std::vector<int> component_weights =
                decode_blend_component_weights(mixed_definitions[row_idx], num_physical, component_ids.size());
            if (component_weights.empty())
                component_weights.assign(component_ids.size(), 1);
            row_independent_direct_cadences[row_idx] =
                build_local_z_independent_direct_cadence(component_ids,
                                                         component_weights,
                                                         min_sublayer_height,
                                                         print_cfg);
        }
    }
    std::vector<std::vector<LocalZActivePair>> row_pair_cycles(mixed_definitions.size());
    std::vector<uint8_t>                       row_uses_layer_cycle_pair(mixed_definitions.size(), uint8_t(0));
    for (size_t row_idx = 0; row_idx < mixed_definitions.size(); ++row_idx) {
        if (row_uses_direct_multicolor_solver[row_idx] != 0)
            continue;
        row_pair_cycles[row_idx] = build_local_z_pair_cycle_for_definition(mixed_definitions[row_idx], num_physical);
        if (!row_pair_cycles[row_idx].empty())
            row_uses_layer_cycle_pair[row_idx] = uint8_t(1);
    }

    BOOST_LOG_TRIVIAL(debug) << "Local-Z plan start"
                             << " object=" << object_name
                             << " layers=" << print_object.layer_count()
                             << " min_sublayer_height=" << min_sublayer_height
                             << " preferred_a=" << preferred_a
                             << " preferred_b=" << preferred_b
                             << " gradient_nominal_height=" << gradient_nominal_height
                             << " direct_multicolor=" << (local_z_direct_multicolor ? 1 : 0)
                             << " independent_layer_height=" << (local_z_independent_layer_height ? 1 : 0)
                             << " global_mode=" << (local_z_mode ? 1 : 0)
                             << " enabled_rows=" << enabled_row_count
                             << " full_domain=" << (local_z_whole_objects ? 1 : 0)
                             << " preserve_first_layer=" << (local_z_preserve_first_layer ? 1 : 0)
                             << " gradient_middle_filament_window=" << gradient_middle_filament_window
                             << " physical_filaments=" << num_physical;

    std::vector<LocalZInterval> intervals;
    std::vector<SubLayerPlan>   plans;
    intervals.reserve(print_object.layer_count());
    size_t mixed_intervals              = 0;
    size_t split_intervals              = 0;
    size_t non_split_mixed_intervals    = 0;
    size_t total_generated_sublayer_cnt = 0;
    size_t total_mixed_state_layers     = 0;
    size_t forced_height_resolve_calls  = 0;
    size_t forced_height_resolve_invalid_target   = 0;
    size_t split_passes_total                     = 0;
    size_t split_passes_with_painted_masks        = 0;
    size_t split_intervals_without_painted_masks  = 0;
    size_t strict_ab_assignments                  = 0;
    size_t alternating_height_intervals           = 0;
    size_t shared_multi_row_fallback_intervals    = 0;
    constexpr size_t LOCAL_Z_MAX_ISOLATED_ACTIVE_ROWS = 2;
    constexpr size_t LOCAL_Z_MAX_ISOLATED_MASK_COMPONENTS = 24;
    constexpr size_t LOCAL_Z_MAX_ISOLATED_MASK_VERTICES = 1200;
    constexpr bool   LOCAL_Z_SHARED_FALLBACK_ENABLED = false;
    struct IndependentCadenceState {
        bool                                      active { false };
        double                                    z_cursor { 0.0 };
        size_t                                    cadence_index { 0 };
        size_t                                    emitted_passes { 0 };
        std::vector<LocalZIndependentDirectPass> gradient_cadence;
        size_t                                    gradient_pass_index { 0 };
        unsigned int                              last_extruder { 0 };
        double                                    adaptive_cycle_z_lo { 0.0 };
        double                                    adaptive_cycle_z_hi { 0.0 };
        double                                    adaptive_sample_z { 0.0 };
        size_t                                    adaptive_cycle_end_layer { 0 };
    };
    std::vector<IndependentCadenceState> row_independent_states(mixed_definitions.size());
    // Keep local-Z cadence isolated per mixed row so independent painted zones
    // do not influence each other when resolving fallback cadence.
    std::vector<int> row_cadence_index(mixed_definitions.size(), 0);
    // Multi-color layer-cycle rows choose a pair once per nominal layer/zone
    // and rotate that pair independently from per-subpass A/B cadence.
    std::vector<int> row_layer_cycle_index(mixed_definitions.size(), 0);
    // Painted-only Local-Z keeps cadence isolated per zone. Whole-object Local-Z
    // instead syncs newly introduced painted rows to the dominant mixed cadence
    // so painted islands do not restart their phase at the boundary.
    std::vector<uint8_t> row_active_prev_layer(mixed_definitions.size(), uint8_t(0));
    std::vector<unsigned int> row_last_gradient_extruder(mixed_definitions.size(), 0);

    std::vector<std::vector<int>> per_row_gradient_layers(mixed_definitions.size());
    for (size_t scan_layer = 0; scan_layer < segmentation.size(); ++scan_layer) {
        std::vector<uint8_t> row_active_scan(mixed_definitions.size(), uint8_t(0));
        for (size_t channel_idx = 0; channel_idx < segmentation[scan_layer].size(); ++channel_idx) {
            if (segmentation[scan_layer][channel_idx].empty())
                continue;
            const unsigned int state_id = segmentation_channel_filament_id(channel_idx);
            if (!mixed_mgr.is_mixed(state_id, num_physical))
                continue;
            const int mixed_idx = mixed_mgr.mixed_index_from_filament_id(state_id, num_physical);
            if (mixed_idx < 0 || size_t(mixed_idx) >= mixed_definitions.size())
                continue;
            if (row_uses_local_z[size_t(mixed_idx)] == 0)
                continue;
            row_active_scan[size_t(mixed_idx)] = uint8_t(1);
        }
        for (size_t row_idx = 0; row_idx < mixed_definitions.size(); ++row_idx) {
            if (row_is_gradient_definition[row_idx] == 0 || row_active_scan[row_idx] == 0)
                continue;
            per_row_gradient_layers[row_idx].push_back(int(scan_layer));
        }
    }

    for (size_t row_idx = 0; row_idx < mixed_definitions.size(); ++row_idx) {
        if (row_is_gradient_definition[row_idx] == 0)
            continue;
        per_row_gradient_layers[row_idx] = fill_continuous_layer_range(std::move(per_row_gradient_layers[row_idx]));
    }

    std::vector<std::pair<double, double>> per_row_gradient_z_bounds(mixed_definitions.size(), {0.0, 0.0});
    for (size_t row_idx = 0; row_idx < per_row_gradient_layers.size(); ++row_idx) {
        const std::vector<int> &gradient_layers = per_row_gradient_layers[row_idx];
        if (gradient_layers.empty())
            continue;
        const Layer *first_layer = print_object.get_layer(gradient_layers.front());
        const Layer *last_layer  = print_object.get_layer(gradient_layers.back());
        if (first_layer == nullptr || last_layer == nullptr)
            continue;
        per_row_gradient_z_bounds[row_idx] = {
            first_layer->print_z - first_layer->height,
            last_layer->print_z
        };
    }

    auto gradient_progress_for_definition = [&](size_t row_idx, size_t layer_id) -> std::optional<double> {
        if (row_idx >= mixed_definitions.size() || row_is_gradient_definition[row_idx] == 0)
            return std::nullopt;
        const auto &layers = per_row_gradient_layers[row_idx];
        if (layers.empty())
            return std::nullopt;

        const int li = int(layer_id);
        if (li < layers.front() || li > layers.back())
            return std::nullopt;

        const int    idx = li - layers.front();
        const int    count = layers.back() - layers.front() + 1;
        return count > 0 ? std::optional<double>((2.0 * double(idx) + 1.0) / (2.0 * double(count))) : std::optional<double>(0.5);
    };

    auto effective_gradient_active_pair_for_definition = [&](size_t row_idx, size_t layer_id, LocalZActivePair &pair_out) -> bool {
        if (row_idx >= row_gradient_component_ids.size())
            return false;

        const std::vector<unsigned int> &ids = row_gradient_component_ids[row_idx];
        const std::optional<double> progress = gradient_progress_for_definition(row_idx, layer_id);
        static const std::vector<double> empty_stop_positions;
        const std::vector<double> &stop_positions =
            row_idx < row_gradient_stop_positions.size() ? row_gradient_stop_positions[row_idx] : empty_stop_positions;
        if (!progress)
            return false;

        if (!local_z_gradient_active_pair_for_progress(ids, stop_positions, *progress, gradient_middle_filament_fraction, pair_out,
                                                       mixed_definitions[row_idx].behavior.gradient.solid_widths))
            return false;
        if (row_idx < row_last_gradient_extruder.size())
            local_z_orient_pair_to_follow_previous(pair_out, row_last_gradient_extruder[row_idx]);
        return pair_out.valid_pair(num_physical);
    };

    auto effective_gradient_active_pair_for_z = [&](size_t          row_idx,
                                                    double          sample_z,
                                                    unsigned int    previous_extruder,
                                                    LocalZActivePair &pair_out) -> bool {
        if (row_idx >= row_gradient_component_ids.size() || row_is_gradient_definition[row_idx] == 0)
            return false;

        const auto [domain_lo, domain_hi] = per_row_gradient_z_bounds[row_idx];
        const double domain_height = domain_hi - domain_lo;
        if (domain_height <= EPSILON)
            return false;

        const double progress = std::clamp((sample_z - domain_lo) / domain_height, 0.0, 1.0);
        static const std::vector<double> empty_stop_positions;
        const std::vector<double> &stop_positions =
            row_idx < row_gradient_stop_positions.size() ? row_gradient_stop_positions[row_idx] : empty_stop_positions;
        const std::vector<unsigned int> &ids = row_gradient_component_ids[row_idx];

        bool resolved = local_z_gradient_active_pair_for_progress(ids, stop_positions, progress, gradient_middle_filament_fraction,
                                                                  pair_out, mixed_definitions[row_idx].behavior.gradient.solid_widths);
        if (!resolved) {
            const std::optional<MixedFilamentPrimaryPairView> primary_pair =
                mixed_definitions[row_idx].recipe.blend.primary_pair();
            if (!primary_pair || primary_pair->component_a.id == 0 || primary_pair->component_b.id == 0)
                return false;

            const MixedFilamentGradientBehavior &gradient = mixed_definitions[row_idx].behavior.gradient;
            double component_a_fraction = double(gradient.component_a_start) +
                (double(gradient.component_a_end) - double(gradient.component_a_start)) * progress;
            component_a_fraction = std::clamp(component_a_fraction, 0.0, 1.0);
            pair_out = LocalZActivePair{};
            pair_out.component_a = primary_pair->component_a.id;
            pair_out.component_b = primary_pair->component_b.id;
            pair_out.mix_b_percent = local_z_mix_b_percent_from_fraction(1.0 - component_a_fraction);
        }

        local_z_orient_pair_to_follow_previous(pair_out, previous_extruder);
        return pair_out.valid_pair(num_physical);
    };

    auto effective_gradient_heights_for_definition = [&](size_t row_idx, size_t layer_id, double base_height,
                                                         double &h_a_out, double &h_b_out) -> bool {
        if (row_idx >= mixed_definitions.size() || row_is_gradient_definition[row_idx] == 0 || base_height <= EPSILON)
            return false;

        LocalZActivePair active_pair;
        if (effective_gradient_active_pair_for_definition(row_idx, layer_id, active_pair)) {
            const double r_a = std::clamp(1.0 - double(active_pair.mix_b_percent) / 100.0, 0.01, 0.99);
            h_a_out = r_a * base_height;
            h_b_out = (1.0 - r_a) * base_height;
            return true;
        }

        const std::optional<double> progress = gradient_progress_for_definition(row_idx, layer_id);
        if (!progress)
            return false;

        const MixedFilamentGradientBehavior &gradient = mixed_definitions[row_idx].behavior.gradient;
        double r_a = double(gradient.component_a_start) +
                     (double(gradient.component_a_end) - double(gradient.component_a_start)) * *progress;
        r_a = std::clamp(r_a, 0.01, 0.99);
        h_a_out = r_a * base_height;
        h_b_out = (1.0 - r_a) * base_height;
        return true;
    };

    auto build_direct_pass_heights_for_definition = [&](size_t row_idx,
                                                        size_t layer_id,
                                                        double base_height) -> std::vector<double> {
        if (row_idx >= mixed_definitions.size() || row_idx >= row_direct_component_ids.size())
            return {};

        (void)layer_id;
        return build_local_z_direct_multicolor_pass_heights(mixed_definitions[row_idx],
                                                             row_direct_component_weights[row_idx],
                                                             base_height,
                                                             min_sublayer_height,
                                                             row_direct_component_ids[row_idx].size());
    };

    auto build_direct_sequence_for_definition = [&](size_t row_idx,
                                                   size_t layer_id,
                                                   const std::vector<double> &pass_heights) -> std::vector<unsigned int> {
        if (row_idx >= row_direct_component_ids.size() || pass_heights.empty())
            return {};

        (void)layer_id;
        return build_local_z_direct_multicolor_sequence(row_direct_component_ids[row_idx],
                                                        row_direct_component_weights[row_idx],
                                                        pass_heights,
                                                        row_direct_component_error_mm[row_idx]);
    };

    auto row_is_active_on_layer = [&](size_t row_idx, size_t layer_id) {
        if (row_idx >= mixed_definitions.size() || layer_id >= segmentation.size())
            return false;
        for (size_t channel_idx = 0; channel_idx < segmentation[layer_id].size(); ++channel_idx) {
            if (segmentation[layer_id][channel_idx].empty())
                continue;
            const unsigned int state_id = segmentation_channel_filament_id(channel_idx);
            if (!mixed_mgr.is_mixed(state_id, num_physical))
                continue;
            const int mixed_idx = mixed_mgr.mixed_index_from_filament_id(state_id, num_physical);
            if (mixed_idx >= 0 && size_t(mixed_idx) == row_idx)
                return true;
        }
        return false;
    };

    for (size_t layer_id = 0; layer_id < print_object.layer_count(); ++layer_id) {
        throw_on_cancel();

        const Layer &layer = *print_object.get_layer(int(layer_id));
        LocalZInterval interval;
        interval.layer_id           = layer_id;
        interval.z_lo               = layer.print_z - layer.height;
        interval.z_hi               = layer.print_z;
        interval.base_height        = layer.height;
        interval.sublayer_height    = layer.height;
        interval.first_sublayer_idx = plans.size();
        const bool subdivide_this_layer = mixed_filament_local_z_should_subdivide_layer(
            layer_id,
            local_z_whole_objects,
            local_z_preserve_first_layer);

        ExPolygons mixed_masks;
        size_t     mixed_state_count = 0;
        std::vector<uint8_t> row_active_this_layer(mixed_definitions.size(), uint8_t(0));
        size_t     dominant_mixed_idx = size_t(-1);
        double     dominant_mixed_area = -1.0;
        double     dominant_gradient_h_a = 0.0;
        double     dominant_gradient_h_b = 0.0;
        bool       dominant_gradient_valid = false;
        bool       dominant_is_gradient = false;
        for (size_t channel_idx = 0; channel_idx < segmentation[layer_id].size(); ++channel_idx) {
            const ExPolygons &state_masks = segmentation[layer_id][channel_idx];
            if (state_masks.empty())
                continue;
            const unsigned int state_id = segmentation_channel_filament_id(channel_idx);
            if (!mixed_mgr.is_mixed(state_id, num_physical))
                continue;

            const int mixed_idx = mixed_mgr.mixed_index_from_filament_id(state_id, num_physical);
            if (mixed_idx < 0 || size_t(mixed_idx) >= mixed_definitions.size())
                continue;
            if (row_uses_local_z[size_t(mixed_idx)] == 0)
                continue;
            const MixedFilamentDefinition &definition = mixed_definitions[size_t(mixed_idx)];
            if (!local_z_eligible_mixed_definition(definition))
                continue;
            interval.has_mixed_paint = true;
            row_active_this_layer[size_t(mixed_idx)] = uint8_t(1);
            ++mixed_state_count;
            append(mixed_masks, state_masks);

            const double mixed_area = std::abs(area(state_masks));
            if (mixed_area > dominant_mixed_area) {
                dominant_mixed_area = mixed_area;
                dominant_mixed_idx  = size_t(mixed_idx);
            }
        }
        for (size_t row_idx = 0; row_idx < row_active_this_layer.size(); ++row_idx) {
            if (row_active_this_layer[row_idx] == 0) {
                if (row_idx < row_last_gradient_extruder.size())
                    row_last_gradient_extruder[row_idx] = 0;
                continue;
            }
            if (row_active_this_layer[row_idx] != 0 && row_active_prev_layer[row_idx] == 0) {
                if (row_idx < row_last_gradient_extruder.size())
                    row_last_gradient_extruder[row_idx] = 0;
                if (row_uses_direct_multicolor_solver[row_idx] != 0 &&
                    row_direct_component_error_mm[row_idx].size() == row_direct_component_ids[row_idx].size()) {
                    std::fill(row_direct_component_error_mm[row_idx].begin(), row_direct_component_error_mm[row_idx].end(), 0.0);
                }
                const bool can_sync_to_dominant =
                    local_z_whole_objects &&
                    dominant_mixed_idx < mixed_definitions.size() &&
                    dominant_mixed_idx != row_idx &&
                    row_active_this_layer[dominant_mixed_idx] != 0;
                if (can_sync_to_dominant) {
                    row_cadence_index[row_idx]     = row_cadence_index[dominant_mixed_idx];
                    row_layer_cycle_index[row_idx] = row_layer_cycle_index[dominant_mixed_idx];
                } else {
                    row_cadence_index[row_idx]     = 0;
                    row_layer_cycle_index[row_idx] = 0;
                }
            }
        }
        std::vector<LocalZActivePair> row_active_pairs(mixed_definitions.size());
        for (size_t row_idx = 0; row_idx < row_active_this_layer.size(); ++row_idx) {
            if (row_active_this_layer[row_idx] == 0 || !local_z_eligible_mixed_definition(mixed_definitions[row_idx]))
                continue;
            if (row_uses_direct_multicolor_solver[row_idx] != 0)
                continue;

            LocalZActivePair gradient_pair;
            if (effective_gradient_active_pair_for_definition(row_idx, layer_id, gradient_pair)) {
                row_active_pairs[row_idx] = gradient_pair;
                continue;
            }

            const int cadence_index = row_uses_layer_cycle_pair[row_idx] != 0
                ? row_layer_cycle_index[row_idx]
                : row_cadence_index[row_idx];
            row_active_pairs[row_idx] =
                derive_local_z_active_pair(mixed_definitions[row_idx], row_pair_cycles[row_idx], num_physical, cadence_index);
        }
        if (dominant_mixed_idx < mixed_definitions.size()) {
            const LocalZActivePair &dominant_pair = row_active_pairs[dominant_mixed_idx];
            const int dominant_mix_b_percent =
                dominant_pair.valid_pair(num_physical) ? dominant_pair.mix_b_percent :
                                                          mixed_definitions[dominant_mixed_idx]
                                                              .recipe.blend.primary_pair_or().component_b_percent;
            if (row_uses_direct_multicolor_solver[dominant_mixed_idx] == 0) {
                dominant_is_gradient = effective_gradient_heights_for_definition(dominant_mixed_idx,
                                                                                layer_id,
                                                                                interval.base_height,
                                                                                dominant_gradient_h_a,
                                                                                dominant_gradient_h_b);
                if (!dominant_is_gradient)
                    compute_local_z_component_heights(dominant_mix_b_percent,
                                                      interval.base_height,
                                                      min_sublayer_height,
                                                      dominant_gradient_h_a,
                                                      dominant_gradient_h_b);
                dominant_gradient_valid = true;
            }
        }
        total_mixed_state_layers += mixed_state_count;
        if (!mixed_masks.empty())
            mixed_masks = union_ex(mixed_masks);
        if (interval.has_mixed_paint)
            ++mixed_intervals;

        const ExPolygons layer_masks = collect_layer_region_slices(layer);
        ExPolygons       base_masks  = layer_masks;
        if (interval.has_mixed_paint && !base_masks.empty() && !mixed_masks.empty()) {
            base_masks = diff_ex(base_masks, mixed_masks);
            if (!base_masks.empty()) {
                const Polygons filtered = opening(to_polygons(base_masks), scaled<float>(5. * EPSILON), scaled<float>(5. * EPSILON));
                base_masks = union_ex(filtered);
            }
        }

        const size_t active_mixed_definitions = size_t(std::count(row_active_this_layer.begin(), row_active_this_layer.end(), uint8_t(1)));
        std::vector<ExPolygons> row_state_masks(mixed_definitions.size());
        std::vector<unsigned int> row_state_ids(mixed_definitions.size(), 0);
        std::vector<ExPolygons> fixed_state_masks_by_extruder(num_physical);
        for (size_t channel_idx = 0; channel_idx < segmentation[layer_id].size(); ++channel_idx) {
            const ExPolygons &state_masks = segmentation[layer_id][channel_idx];
            if (state_masks.empty())
                continue;
            const unsigned int state_id = segmentation_channel_filament_id(channel_idx);
            if (state_id >= 1 && state_id <= num_physical) {
                append(fixed_state_masks_by_extruder[state_id - 1], state_masks);
                continue;
            }
            if (!mixed_mgr.is_mixed(state_id, num_physical))
                continue;
            const int mixed_idx = mixed_mgr.mixed_index_from_filament_id(state_id, num_physical);
            if (mixed_idx < 0 || size_t(mixed_idx) >= mixed_definitions.size())
                continue;
            const size_t row_idx = size_t(mixed_idx);
            if (row_active_this_layer[row_idx] == 0 || !local_z_eligible_mixed_definition(mixed_definitions[row_idx]))
                continue;
            row_state_ids[row_idx] = state_id;
            append(row_state_masks[row_idx], state_masks);
        }
        for (ExPolygons &state_masks : row_state_masks)
            if (state_masks.size() > 1)
                state_masks = union_ex(state_masks);
        for (ExPolygons &state_masks : fixed_state_masks_by_extruder)
            if (state_masks.size() > 1)
                state_masks = union_ex(state_masks);
        const std::vector<ExPolygons> prev_fixed_state_masks_by_extruder =
            layer_id > 0 ? collect_local_z_fixed_state_masks_by_extruder(segmentation[layer_id - 1], num_physical)
                         : std::vector<ExPolygons>(num_physical);
        const std::vector<ExPolygons> next_fixed_state_masks_by_extruder =
            layer_id + 1 < segmentation.size() ? collect_local_z_fixed_state_masks_by_extruder(segmentation[layer_id + 1], num_physical)
                                               : std::vector<ExPolygons>(num_physical);

        ExPolygons fixed_state_masks_union;
        for (const ExPolygons &state_masks : fixed_state_masks_by_extruder)
            if (!state_masks.empty())
                append(fixed_state_masks_union, state_masks);
        if (fixed_state_masks_union.size() > 1)
            fixed_state_masks_union = union_ex(fixed_state_masks_union);
        if (interval.has_mixed_paint && local_z_whole_objects && !fixed_state_masks_union.empty()) {
            if (!base_masks.empty()) {
                base_masks = diff_ex(base_masks, fixed_state_masks_union);
                if (!base_masks.empty()) {
                    const Polygons filtered = opening(to_polygons(base_masks), scaled<float>(5. * EPSILON), scaled<float>(5. * EPSILON));
                    base_masks = union_ex(filtered);
                }
            }
            append(mixed_masks, fixed_state_masks_union);
            if (mixed_masks.size() > 1)
                mixed_masks = union_ex(mixed_masks);
        }
        if (local_z_whole_objects && !fixed_state_masks_union.empty()) {
            constexpr double LOCAL_Z_WHOLE_OBJECT_FIXED_GUARD_MM = 0.10;
            ExPolygons fixed_state_guard_masks = offset_ex(fixed_state_masks_union, float(scale_(LOCAL_Z_WHOLE_OBJECT_FIXED_GUARD_MM)));
            if (fixed_state_guard_masks.empty())
                fixed_state_guard_masks = fixed_state_masks_union;
            else if (fixed_state_guard_masks.size() > 1)
                fixed_state_guard_masks = union_ex(fixed_state_guard_masks);

            for (ExPolygons &state_masks : row_state_masks) {
                if (state_masks.empty())
                    continue;
                state_masks = diff_ex(state_masks, fixed_state_guard_masks);
                if (state_masks.size() > 1)
                    state_masks = union_ex(state_masks);
            }
        }

        size_t active_row_mask_components = 0;
        size_t active_row_mask_vertices   = 0;
        for (size_t row_idx = 0; row_idx < row_state_masks.size(); ++row_idx)
            if (row_active_this_layer[row_idx] != 0) {
                active_row_mask_components += row_state_masks[row_idx].size();
                for (const ExPolygon &expoly : row_state_masks[row_idx]) {
                    active_row_mask_vertices += expoly.contour.points.size();
                    for (const Polygon &hole : expoly.holes)
                        active_row_mask_vertices += hole.points.size();
                }
            }

        bool independent_rows_eligible = active_mixed_definitions > 0;
        for (size_t row_idx = 0; row_idx < row_active_this_layer.size(); ++row_idx) {
            if (row_active_this_layer[row_idx] == 0)
                continue;
            const bool gradient_row = row_idx < row_is_gradient_definition.size() &&
                                      row_is_gradient_definition[row_idx] != 0;
            const bool adaptive_independent =
                row_idx < adaptive_independent_rows.size() && adaptive_independent_rows[row_idx] != 0;
            const bool direct_row = (local_z_independent_layer_height || adaptive_independent) &&
                                    row_idx < row_independent_direct_cadences.size() &&
                                    !row_independent_direct_cadences[row_idx].empty();
            independent_rows_eligible = independent_rows_eligible && (gradient_row || direct_row);
        }
        const bool independent_interval =
            interval.has_mixed_paint &&
            subdivide_this_layer &&
            independent_rows_eligible;

        if (independent_interval) {
            interval.independent_layer_height = true;
            interval.managed_masks            = mixed_masks;
            ++split_intervals;

            std::vector<SubLayerPlan> independent_plans;
            independent_plans.reserve(std::max<size_t>(2, active_mixed_definitions * 2));
            for (size_t row_idx = 0; row_idx < row_active_this_layer.size(); ++row_idx) {
                if (row_active_this_layer[row_idx] == 0 || row_state_masks[row_idx].empty())
                    continue;

                IndependentCadenceState &state = row_independent_states[row_idx];
                const bool gradient_row = row_idx < row_is_gradient_definition.size() &&
                                          row_is_gradient_definition[row_idx] != 0;
                const bool adaptive_independent =
                    row_idx < adaptive_independent_rows.size() && adaptive_independent_rows[row_idx] != 0;
                const std::vector<LocalZIndependentDirectPass> &direct_cadence = row_independent_direct_cadences[row_idx];

                if (adaptive_independent) {
                    const std::vector<unsigned int> &component_ids = row_direct_component_ids[row_idx];
                    const std::vector<int>          &component_weights = row_direct_component_weights[row_idx];
                    const size_t component_count = component_ids.size();
                    if (component_count < 2 || direct_cadence.size() != component_count)
                        continue;

                    // Strict 1:1 / 1:1:1 / 1:1:1:1 cadence means one
                    // component pass per nominal layer. The complete cadence
                    // owns N nominal layer heights, which leaves a full layer
                    // of average height for every component instead of
                    // squeezing all N components into one 0.20 mm interval.
                    if (!state.active || row_active_prev_layer[row_idx] == 0 ||
                        state.cadence_index >= component_count || layer_id > state.adaptive_cycle_end_layer) {
                        state = IndependentCadenceState{};
                        state.active                   = true;
                        state.adaptive_cycle_z_lo      = interval.z_lo;
                        state.adaptive_cycle_end_layer = layer_id;
                        for (size_t offset = 1; offset < component_count && layer_id + offset < print_object.layer_count(); ++offset) {
                            const size_t candidate_layer = layer_id + offset;
                            if (!mixed_filament_local_z_should_subdivide_layer(candidate_layer,
                                                                              local_z_whole_objects,
                                                                              local_z_preserve_first_layer) ||
                                !row_is_active_on_layer(row_idx, candidate_layer))
                                break;
                            state.adaptive_cycle_end_layer = candidate_layer;
                        }
                        const Layer *cycle_end_layer = print_object.get_layer(int(state.adaptive_cycle_end_layer));
                        state.adaptive_cycle_z_hi = cycle_end_layer != nullptr ? cycle_end_layer->print_z : interval.z_hi;
                        state.adaptive_sample_z   = layer.slice_z;
                    }

                    const double cycle_height = state.adaptive_cycle_z_hi - state.adaptive_cycle_z_lo;
                    const std::vector<double> component_heights = adaptive_local_z_bounded_heights(component_ids,
                                                                                                    component_weights,
                                                                                                    cycle_height,
                                                                                                    min_sublayer_height);
                    if (component_heights.size() != component_count)
                        continue;

                    // A short final/isolated run still completes the strict
                    // order on its last available layer so the perimeter
                    // reaches the model top without leaving a partial stack.
                    const size_t pass_count = layer_id == state.adaptive_cycle_end_layer
                        ? component_count - state.cadence_index
                        : size_t(1);
                    for (size_t pass_offset = 0; pass_offset < pass_count; ++pass_offset) {
                        const size_t component_idx = state.cadence_index;
                        if (component_idx >= component_count)
                            break;
                        const unsigned int component_id = component_ids[component_idx];
                        const double component_height = component_heights[component_idx];
                        if (component_id == 0 || component_id > num_physical || component_height <= EPSILON) {
                            ++state.cadence_index;
                            continue;
                        }

                        const double z_next = component_idx + 1 == component_count
                            ? state.adaptive_cycle_z_hi
                            : state.adaptive_cycle_z_lo +
                                  std::accumulate(component_heights.begin(),
                                                  component_heights.begin() + component_idx + 1,
                                                  0.0);
                        SubLayerPlan plan;
                        plan.layer_id                    = layer_id;
                        plan.pass_index                  = independent_plans.size();
                        plan.split_interval              = true;
                        plan.external_perimeters_only    = true;
                        plan.z_lo                        = interval.z_lo;
                        plan.z_hi                        = interval.z_hi;
                        plan.print_z                     = z_next;
                        plan.flow_height                 = component_height;
                        plan.dependency_group            = row_idx + 1;
                        plan.dependency_order            = state.emitted_passes++;
                        plan.adaptive_nonplanar          = true;
                        plan.adaptive_component_index    = component_idx;
                        plan.adaptive_component_ids      = component_ids;
                        plan.adaptive_component_weights  = component_weights;
                        plan.adaptive_cycle_z_lo         = state.adaptive_cycle_z_lo;
                        plan.adaptive_cycle_z_hi         = state.adaptive_cycle_z_hi;
                        plan.adaptive_sample_z           = state.adaptive_sample_z;
                        plan.painted_masks_by_extruder.assign(num_physical, ExPolygons());
                        plan.fixed_painted_masks_by_extruder.assign(num_physical, ExPolygons());
                        append(plan.painted_masks_by_extruder[component_id - 1], row_state_masks[row_idx]);
                        independent_plans.emplace_back(std::move(plan));
                        ++state.cadence_index;
                        ++split_passes_total;
                        ++split_passes_with_painted_masks;
                        ++forced_height_resolve_calls;
                    }
                    if (state.cadence_index >= component_count)
                        state.active = false;
                    continue;
                }

                if (!state.active || row_active_prev_layer[row_idx] == 0 ||
                    state.z_cursor > interval.z_hi + EPSILON) {
                    state = IndependentCadenceState{};
                    state.active   = true;
                    state.z_cursor = interval.z_lo;
                }

                auto append_independent_pass = [&](double z_hi, double flow_height, unsigned int target_extruder) {
                    if (flow_height <= EPSILON || target_extruder == 0 || target_extruder > num_physical)
                        return;

                    SubLayerPlan plan;
                    plan.layer_id         = layer_id;
                    plan.pass_index       = independent_plans.size();
                    plan.split_interval   = true;
                    plan.external_perimeters_only = adaptive_independent;
                    plan.z_lo             = z_hi - flow_height;
                    plan.z_hi             = z_hi;
                    plan.print_z          = z_hi;
                    plan.flow_height      = flow_height;
                    plan.dependency_group = row_idx + 1;
                    plan.dependency_order = state.emitted_passes++;
                    plan.painted_masks_by_extruder.assign(num_physical, ExPolygons());
                    plan.fixed_painted_masks_by_extruder.assign(num_physical, ExPolygons());
                    append(plan.painted_masks_by_extruder[target_extruder - 1], row_state_masks[row_idx]);
                    independent_plans.emplace_back(std::move(plan));
                    ++split_passes_total;
                    ++split_passes_with_painted_masks;
                    ++forced_height_resolve_calls;
                };

                auto ensure_gradient_cadence = [&]() {
                    if (!gradient_row)
                        return false;
                    if (state.gradient_pass_index < state.gradient_cadence.size())
                        return true;

                    const auto [domain_lo, domain_hi] = per_row_gradient_z_bounds[row_idx];
                    const double remaining_domain_height = domain_hi - state.z_cursor;
                    if (remaining_domain_height <= EPSILON)
                        return false;

                    const double cycle_height = std::min<double>(gradient_nominal_height, remaining_domain_height);
                    // Sample at the nominal midpoint; only the dominant solid-zone pass grows.
                    const double progress = std::clamp((state.z_cursor + .5 * cycle_height - domain_lo) / (domain_hi - domain_lo), 0.0, 1.0);
                    auto sample = sample_mixed_gradient_local_z(mixed_definitions[row_idx], num_physical, progress,
                                                                gradient_middle_filament_fraction, gradient_nominal_height,
                                                                min_sublayer_height, gradient_max_layer_heights);
                    // Preserve legacy two-color recipes that specify an endpoint range instead of explicit stops.
                    if (row_gradient_component_ids[row_idx].size() == 2 && row_gradient_stop_positions[row_idx].empty()) {
                        LocalZActivePair pair;
                        if (!effective_gradient_active_pair_for_z(row_idx, state.z_cursor + .5 * cycle_height, 0, pair))
                            return false;
                        sample.mix         = {pair.component_a, pair.component_b, pair.mix_b_percent};
                        const auto heights = mixed_filament_local_z_pair_heights(gradient_nominal_height, min_sublayer_height,
                                                                                 pair.mix_b_percent);
                        sample.height_a    = heights.first;
                        sample.height_b    = heights.second;
                    }
                    state.gradient_cadence    = build_local_z_independent_gradient_cadence(sample, remaining_domain_height,
                                                                                           min_sublayer_height, state.last_extruder,
                                                                                           print_cfg);
                    state.gradient_pass_index = 0;
                    return !state.gradient_cadence.empty();
                };

                auto current_cadence_pass = [&]() -> const LocalZIndependentDirectPass* {
                    if (gradient_row) {
                        if (!ensure_gradient_cadence())
                            return nullptr;
                        return &state.gradient_cadence[state.gradient_pass_index];
                    }
                    if (direct_cadence.empty())
                        return nullptr;
                    return &direct_cadence[state.cadence_index % direct_cadence.size()];
                };

                while (true) {
                    const LocalZIndependentDirectPass *cadence_pass = current_cadence_pass();
                    if (cadence_pass == nullptr)
                        break;
                    const double next_z = state.z_cursor + cadence_pass->height;
                    if (next_z > interval.z_hi + EPSILON)
                        break;

                    append_independent_pass(std::min(next_z, interval.z_hi),
                                            cadence_pass->height,
                                            cadence_pass->extruder_id);
                    state.z_cursor = next_z;
                    state.last_extruder = cadence_pass->extruder_id;
                    if (gradient_row)
                        ++state.gradient_pass_index;
                    else
                        ++state.cadence_index;
                    if (state.z_cursor >= interval.z_hi - EPSILON)
                        break;
                }

                const bool continues_next_layer =
                    layer_id + 1 < print_object.layer_count() &&
                    mixed_filament_local_z_should_subdivide_layer(layer_id + 1,
                                                                  local_z_whole_objects,
                                                                  local_z_preserve_first_layer) &&
                    row_is_active_on_layer(row_idx, layer_id + 1);
                if (!continues_next_layer) {
                    const double remaining_height = interval.z_hi - state.z_cursor;
                    if (remaining_height > EPSILON) {
                        const LocalZIndependentDirectPass *cadence_pass = current_cadence_pass();
                        if (cadence_pass != nullptr) {
                            bool merged_short_remainder = false;
                            if (adaptive_independent && remaining_height < min_sublayer_height - EPSILON) {
                                const size_t dependency_group = row_idx + 1;
                                const auto previous = std::find_if(
                                    independent_plans.rbegin(),
                                    independent_plans.rend(),
                                    [dependency_group](const SubLayerPlan &plan) {
                                        return plan.dependency_group == dependency_group;
                                    });
                                if (previous != independent_plans.rend()) {
                                    previous->z_hi        = interval.z_hi;
                                    previous->print_z     = interval.z_hi;
                                    previous->flow_height += remaining_height;
                                    merged_short_remainder = true;
                                }
                            }
                            if (!merged_short_remainder) {
                                append_independent_pass(interval.z_hi, remaining_height, cadence_pass->extruder_id);
                                state.last_extruder = cadence_pass->extruder_id;
                            }
                        }
                    }
                    state.active = false;
                }
            }

            if (local_z_whole_objects && !fixed_state_masks_union.empty()) {
                const size_t fixed_dependency_group = mixed_definitions.size() + 1;
                for (size_t extruder_idx = 0; extruder_idx < fixed_state_masks_by_extruder.size(); ++extruder_idx) {
                    if (fixed_state_masks_by_extruder[extruder_idx].empty())
                        continue;
                    SubLayerPlan plan;
                    plan.layer_id         = layer_id;
                    plan.pass_index       = independent_plans.size();
                    plan.split_interval   = true;
                    plan.z_lo             = interval.z_lo;
                    plan.z_hi             = interval.z_hi;
                    plan.print_z          = interval.z_hi;
                    plan.flow_height      = interval.base_height;
                    plan.dependency_group = fixed_dependency_group;
                    plan.dependency_order = extruder_idx;
                    plan.painted_masks_by_extruder.assign(num_physical, ExPolygons());
                    plan.fixed_painted_masks_by_extruder.assign(num_physical, ExPolygons());
                    append(plan.fixed_painted_masks_by_extruder[extruder_idx], fixed_state_masks_by_extruder[extruder_idx]);
                    independent_plans.emplace_back(std::move(plan));
                    ++split_passes_total;
                    ++split_passes_with_painted_masks;
                }
            }

            std::sort(independent_plans.begin(), independent_plans.end(), [](const SubLayerPlan &lhs, const SubLayerPlan &rhs) {
                if (std::abs(lhs.print_z - rhs.print_z) > EPSILON)
                    return lhs.print_z < rhs.print_z;
                if (lhs.dependency_group != rhs.dependency_group)
                    return lhs.dependency_group < rhs.dependency_group;
                return lhs.dependency_order < rhs.dependency_order;
            });

            double min_pass_height = interval.base_height;
            double max_pass_height = 0.0;
            for (size_t pass_idx = 0; pass_idx < independent_plans.size(); ++pass_idx) {
                SubLayerPlan &plan = independent_plans[pass_idx];
                plan.pass_index = pass_idx;
                min_pass_height = std::min(min_pass_height, plan.flow_height);
                max_pass_height = std::max(max_pass_height, plan.flow_height);
                if (pass_idx + 1 == independent_plans.size())
                    plan.base_masks = base_masks;
                plans.emplace_back(std::move(plan));
                ++interval.sublayer_count;
                ++total_generated_sublayer_cnt;
            }
            interval.sublayer_height = independent_plans.empty() ? interval.base_height : min_pass_height;

            BOOST_LOG_TRIVIAL(debug) << "Local-Z independent interval"
                                     << " object=" << object_name
                                     << " layer_id=" << layer_id
                                     << " base_height=" << interval.base_height
                                     << " pass_count=" << interval.sublayer_count
                                     << " pass_min_height=" << (interval.sublayer_count == 0 ? 0.0 : min_pass_height)
                                     << " pass_max_height=" << max_pass_height
                                     << " active_mixed_definitions=" << active_mixed_definitions
                                     << " managed_mask_count=" << interval.managed_masks.size();

            row_active_prev_layer = row_active_this_layer;
            intervals.emplace_back(std::move(interval));
            continue;
        }

        for (IndependentCadenceState &state : row_independent_states)
            state = IndependentCadenceState{};

        std::vector<std::vector<double>> isolated_row_pass_heights(mixed_definitions.size());
        bool isolated_multi_row_mode = false;
        const bool shared_multi_row_fallback =
            LOCAL_Z_SHARED_FALLBACK_ENABLED &&
            interval.has_mixed_paint &&
            preferred_a <= EPSILON &&
            preferred_b <= EPSILON &&
            active_mixed_definitions > 1 &&
            (active_mixed_definitions > LOCAL_Z_MAX_ISOLATED_ACTIVE_ROWS ||
             active_row_mask_components > LOCAL_Z_MAX_ISOLATED_MASK_COMPONENTS ||
             active_row_mask_vertices > LOCAL_Z_MAX_ISOLATED_MASK_VERTICES);
        if (shared_multi_row_fallback)
            ++shared_multi_row_fallback_intervals;
        if (interval.has_mixed_paint &&
            subdivide_this_layer &&
            preferred_a <= EPSILON &&
            preferred_b <= EPSILON &&
            !shared_multi_row_fallback &&
            active_mixed_definitions > 1) {
            size_t isolated_rows_with_split = 0;
            for (size_t row_idx = 0; row_idx < row_active_this_layer.size(); ++row_idx) {
                if (row_active_this_layer[row_idx] == 0)
                    continue;

                std::vector<double> row_passes;
                bool                row_is_gradient = false;
                if (row_uses_direct_multicolor_solver[row_idx] != 0) {
                    row_passes = build_direct_pass_heights_for_definition(row_idx, layer_id, interval.base_height);
                } else {
                    double row_h_a = 0.0;
                    double row_h_b = 0.0;
                    const LocalZActivePair &active_pair = row_active_pairs[row_idx];
                    const int row_mix_b_percent =
                        active_pair.valid_pair(num_physical) ? active_pair.mix_b_percent :
                                                               mixed_definitions[row_idx]
                                                                   .recipe.blend.primary_pair_or().component_b_percent;
                    row_is_gradient = effective_gradient_heights_for_definition(row_idx, layer_id, interval.base_height, row_h_a, row_h_b);
                    if (!row_is_gradient)
                        compute_local_z_component_heights(row_mix_b_percent,
                                                          interval.base_height,
                                                          min_sublayer_height,
                                                          row_h_a,
                                                          row_h_b);
                    if (row_is_gradient)
                        std::swap(row_h_a, row_h_b);
                    row_passes = (row_is_gradient || active_pair.uses_layer_cycle_sequence)
                        ? build_local_z_two_pass_heights(interval.base_height, min_sublayer_height, row_h_a, row_h_b)
                        : build_local_z_alternating_pass_heights(interval.base_height,
                                                                 min_sublayer_height,
                                                                 row_h_a,
                                                                 row_h_b);
                }
                if (row_passes.empty())
                    row_passes.emplace_back(interval.base_height);
                if (!sanitize_local_z_pass_heights(row_passes, interval.base_height, min_sublayer_height))
                    row_passes = build_uniform_local_z_pass_heights(interval.base_height, min_sublayer_height);
                // Match the canonical two-pass order used by the single-row path. Otherwise entering or leaving
                // isolated multi-row mode reverses unequal A/B passes and duplicates a component at the boundary.
                if (!row_is_gradient && row_passes.size() == 2 && row_passes[0] > row_passes[1])
                    std::swap(row_passes[0], row_passes[1]);
                if (row_passes.size() > 1)
                    ++isolated_rows_with_split;
                isolated_row_pass_heights[row_idx] = std::move(row_passes);
            }
            if (isolated_rows_with_split > 0) {
                isolated_multi_row_mode = true;
                ++alternating_height_intervals;
            }
        }

        std::vector<double> pass_heights;
        if (interval.has_mixed_paint && subdivide_this_layer && !isolated_multi_row_mode) {
            // Local-Z mode emits an A/B pair for mixed regions and derives its
            // direct thickness ratio from the nominal layer height.
            if (preferred_a <= EPSILON && preferred_b <= EPSILON) {
                if (shared_multi_row_fallback) {
                    pass_heights = build_local_z_shared_pass_heights(interval.base_height, min_sublayer_height);
                    if (pass_heights.size() > 1)
                        ++alternating_height_intervals;
                } else if (dominant_mixed_idx < mixed_definitions.size() &&
                           row_uses_direct_multicolor_solver[dominant_mixed_idx] != 0) {
                    pass_heights = build_direct_pass_heights_for_definition(dominant_mixed_idx, layer_id, interval.base_height);
                    if (pass_heights.size() > 1)
                        ++alternating_height_intervals;
                } else if (dominant_gradient_valid) {
                    if (dominant_is_gradient) {
                        pass_heights = build_local_z_two_pass_heights(interval.base_height,
                                                                      min_sublayer_height,
                                                                      dominant_gradient_h_b,
                                                                      dominant_gradient_h_a);
                    } else {
                        const bool dominant_uses_pair_cycle =
                            dominant_mixed_idx < mixed_definitions.size() && row_active_pairs[dominant_mixed_idx].uses_layer_cycle_sequence;
                        pass_heights = dominant_uses_pair_cycle
                            ? build_local_z_two_pass_heights(interval.base_height, min_sublayer_height,
                                                             dominant_gradient_h_a, dominant_gradient_h_b)
                            : build_local_z_alternating_pass_heights(interval.base_height,
                                                                     min_sublayer_height,
                                                                     dominant_gradient_h_a,
                                                                     dominant_gradient_h_b);
                    }
                    if (pass_heights.size() > 1)
                        ++alternating_height_intervals;
                } else {
                    pass_heights = build_uniform_local_z_pass_heights(interval.base_height, min_sublayer_height);
                }
            } else {
                pass_heights = build_local_z_pass_heights(interval.base_height,
                                                          min_sublayer_height,
                                                          preferred_a,
                                                          preferred_b);
            }
        }
        else
            pass_heights.emplace_back(interval.base_height);

        if (interval.has_mixed_paint) {
            if (!sanitize_local_z_pass_heights(pass_heights, interval.base_height, min_sublayer_height))
                pass_heights = build_uniform_local_z_pass_heights(interval.base_height, min_sublayer_height);
        }

        // Keep auto local-Z 2-pass cadence order stable across layers even if the
        // dominant mixed row changes. Per-row phase assignment still controls
        // which filament gets pass-0 vs pass-1.
        if (!dominant_is_gradient &&
            interval.has_mixed_paint &&
            preferred_a <= EPSILON &&
            preferred_b <= EPSILON &&
            pass_heights.size() == 2 &&
            pass_heights[0] > pass_heights[1]) {
            std::swap(pass_heights[0], pass_heights[1]);
        }

        size_t pass_count_for_log = pass_heights.size();
        double pass_min_height_for_log = pass_heights.empty() ? 0.0 : *std::min_element(pass_heights.begin(), pass_heights.end());
        double pass_max_height_for_log = pass_heights.empty() ? 0.0 : *std::max_element(pass_heights.begin(), pass_heights.end());

        const bool split_interval = interval.has_mixed_paint && (isolated_multi_row_mode || pass_heights.size() > 1);
        const bool force_height_resolve = true;
        auto build_whole_object_fixed_plans = [&](size_t first_pass_index) {
            std::vector<SubLayerPlan> fixed_plans;
            if (!local_z_whole_objects || !subdivide_this_layer || fixed_state_masks_union.empty() || interval.base_height <= EPSILON)
                return fixed_plans;

            const std::vector<double> fixed_z_cuts {
                interval.z_lo,
                interval.z_lo + 0.5 * interval.base_height,
                interval.z_hi
            };
            const size_t fixed_pass_count      = fixed_z_cuts.size() - 1;
            const size_t fixed_dependency_group = mixed_definitions.size() + 1;
            for (size_t fixed_pass_idx = 0; fixed_pass_idx < fixed_pass_count; ++fixed_pass_idx) {
                const double z_lo = fixed_z_cuts[fixed_pass_idx];
                const double z_hi = fixed_z_cuts[fixed_pass_idx + 1];
                const double pass_height = z_hi - z_lo;
                if (pass_height <= EPSILON)
                    continue;

                const std::vector<ExPolygons> fixed_masks_for_pass =
                    build_local_z_transition_fixed_masks_for_pass(fixed_state_masks_by_extruder,
                                                                  prev_fixed_state_masks_by_extruder,
                                                                  next_fixed_state_masks_by_extruder,
                                                                  fixed_pass_idx,
                                                                  fixed_pass_count);

                SubLayerPlan fixed_plan;
                fixed_plan.layer_id         = layer_id;
                fixed_plan.pass_index       = first_pass_index + fixed_plans.size();
                fixed_plan.split_interval   = true;
                fixed_plan.z_lo             = z_lo;
                fixed_plan.z_hi             = z_hi;
                fixed_plan.print_z          = z_hi;
                fixed_plan.flow_height      = pass_height;
                fixed_plan.dependency_group = fixed_dependency_group;
                fixed_plan.dependency_order = fixed_pass_idx;
                fixed_plan.painted_masks_by_extruder.assign(num_physical, ExPolygons());
                fixed_plan.fixed_painted_masks_by_extruder.assign(num_physical, ExPolygons());

                bool plan_has_fixed_masks = false;
                for (size_t extruder_idx = 0; extruder_idx < fixed_masks_for_pass.size() &&
                                             extruder_idx < fixed_plan.fixed_painted_masks_by_extruder.size();
                     ++extruder_idx) {
                    if (fixed_masks_for_pass[extruder_idx].empty())
                        continue;
                    append(fixed_plan.fixed_painted_masks_by_extruder[extruder_idx], fixed_masks_for_pass[extruder_idx]);
                    plan_has_fixed_masks = true;
                }
                if (!plan_has_fixed_masks)
                    continue;

                for (ExPolygons &masks : fixed_plan.fixed_painted_masks_by_extruder)
                    if (masks.size() > 1)
                        masks = union_ex(masks);
                fixed_plans.emplace_back(std::move(fixed_plan));
            }
            return fixed_plans;
        };
        if (split_interval) {
            ++split_intervals;
            bool   interval_has_split_painted_masks = false;
            if (isolated_multi_row_mode) {
                std::vector<SubLayerPlan> isolated_plans;
                isolated_plans.reserve(std::max<size_t>(2, active_mixed_definitions * 2));

                for (size_t row_idx = 0; row_idx < row_active_this_layer.size(); ++row_idx) {
                    if (row_active_this_layer[row_idx] == 0)
                        continue;
                    const ExPolygons &state_masks = row_state_masks[row_idx];
                    if (state_masks.empty())
                        continue;

                    const std::vector<double> &row_passes_raw = isolated_row_pass_heights[row_idx];
                    const std::vector<double> row_passes = row_passes_raw.empty()
                        ? std::vector<double>{ interval.base_height }
                        : row_passes_raw;
                    const LocalZActivePair &active_pair = row_active_pairs[row_idx];
                    const bool uses_direct_multicolor = row_uses_direct_multicolor_solver[row_idx] != 0;
                    const bool valid_pair = active_pair.valid_pair(num_physical);
                    const int orientation_cadence_index = active_pair.uses_layer_cycle_sequence
                        ? row_layer_cycle_index[row_idx]
                        : row_cadence_index[row_idx];
                    const std::vector<unsigned int> direct_sequence = uses_direct_multicolor
                        ? build_direct_sequence_for_definition(row_idx, layer_id, row_passes)
                        : std::vector<unsigned int>();

                    bool start_with_a = true;
                    if (!uses_direct_multicolor && valid_pair && preferred_a <= EPSILON && preferred_b <= EPSILON) {
                        double row_h_a = 0.0;
                        double row_h_b = 0.0;
                        const bool row_is_gradient =
                            effective_gradient_heights_for_definition(row_idx, layer_id, interval.base_height, row_h_a, row_h_b);
                        if (!row_is_gradient)
                            compute_local_z_component_heights(active_pair.mix_b_percent,
                                                              interval.base_height,
                                                              min_sublayer_height,
                                                              row_h_a,
                                                              row_h_b);
                        start_with_a = row_is_gradient
                            ? false
                            : choose_local_z_start_with_component_a(row_passes, row_h_a, row_h_b, orientation_cadence_index);
                    }

                    double z_cursor = interval.z_lo;
                    bool   row_used = false;
                    size_t row_dependency_order = 0;
                    for (size_t pass_i = 0; pass_i < row_passes.size(); ++pass_i) {
                        if (z_cursor >= interval.z_hi - EPSILON)
                            break;

                        const double pass_height = std::min<double>(row_passes[pass_i], interval.z_hi - z_cursor);
                        if (pass_height <= EPSILON)
                            continue;
                        const double z_next = std::min<double>(interval.z_hi, z_cursor + pass_height);

                        SubLayerPlan plan;
                        plan.layer_id       = layer_id;
                        plan.pass_index     = isolated_plans.size();
                        plan.split_interval = true;
                        plan.z_lo           = z_cursor;
                        plan.z_hi           = z_next;
                        plan.print_z        = z_next;
                        plan.flow_height    = pass_height;
                        plan.dependency_group = row_idx + 1;
                        plan.dependency_order = row_dependency_order++;
                        plan.painted_masks_by_extruder.assign(num_physical, ExPolygons());
                        plan.fixed_painted_masks_by_extruder.assign(num_physical, ExPolygons());
                        ++split_passes_total;
                        ++forced_height_resolve_calls;

                        unsigned int target_extruder = 0;
                        if (uses_direct_multicolor) {
                            if (pass_i < direct_sequence.size())
                                target_extruder = direct_sequence[pass_i];
                        } else if (valid_pair) {
                            const bool even_pass = (pass_i % 2) == 0;
                            target_extruder = even_pass
                                ? (start_with_a ? active_pair.component_a : active_pair.component_b)
                                : (start_with_a ? active_pair.component_b : active_pair.component_a);
                            ++strict_ab_assignments;
                        }
                        if (target_extruder == 0) {
                            const unsigned int state_id = row_state_ids[row_idx];
                            if (state_id != 0) {
                                const int resolve_cadence_index = active_pair.uses_layer_cycle_sequence
                                    ? row_layer_cycle_index[row_idx]
                                    : row_cadence_index[row_idx];
                                target_extruder = mixed_mgr.resolve(state_id,
                                                                    num_physical,
                                                                    resolve_cadence_index,
                                                                    float(plan.print_z),
                                                                    float(plan.flow_height),
                                                                    force_height_resolve);
                            }
                        }
                        if (target_extruder == 0 || target_extruder > num_physical) {
                            ++forced_height_resolve_invalid_target;
                        } else {
                            append(plan.painted_masks_by_extruder[target_extruder - 1], state_masks);
                            if (!uses_direct_multicolor &&
                                row_idx < row_is_gradient_definition.size() &&
                                row_is_gradient_definition[row_idx] != 0 &&
                                row_idx < row_last_gradient_extruder.size())
                                row_last_gradient_extruder[row_idx] = target_extruder;
                            ++split_passes_with_painted_masks;
                            interval_has_split_painted_masks = true;
                        }
                        for (ExPolygons &masks : plan.painted_masks_by_extruder)
                            if (masks.size() > 1)
                                masks = union_ex(masks);

                        isolated_plans.emplace_back(std::move(plan));
                        row_used = true;
                        if (!uses_direct_multicolor && !active_pair.uses_layer_cycle_sequence)
                            ++row_cadence_index[row_idx];
                        z_cursor = z_next;
                    }
                    if (row_used && !uses_direct_multicolor && active_pair.uses_layer_cycle_sequence)
                        ++row_layer_cycle_index[row_idx];
                }

                if (!isolated_plans.empty()) {
                    auto sort_local_z_plans = [](std::vector<SubLayerPlan> &plans) {
                        std::sort(plans.begin(), plans.end(), [](const SubLayerPlan &lhs, const SubLayerPlan &rhs) {
                            if (std::abs(lhs.print_z - rhs.print_z) > EPSILON)
                                return lhs.print_z < rhs.print_z;
                            if (std::abs(lhs.z_lo - rhs.z_lo) > EPSILON)
                                return lhs.z_lo < rhs.z_lo;
                            return lhs.pass_index < rhs.pass_index;
                        });
                    };

                    sort_local_z_plans(isolated_plans);

                    std::vector<SubLayerPlan> fixed_plans = build_whole_object_fixed_plans(isolated_plans.size());
                    if (!fixed_plans.empty()) {
                        isolated_plans.insert(isolated_plans.end(),
                                              std::make_move_iterator(fixed_plans.begin()),
                                              std::make_move_iterator(fixed_plans.end()));
                        sort_local_z_plans(isolated_plans);
                    }

                    double min_flow_height = isolated_plans.front().flow_height;
                    double max_flow_height = isolated_plans.front().flow_height;
                    for (size_t idx = 0; idx < isolated_plans.size(); ++idx) {
                        isolated_plans[idx].pass_index = idx;
                        min_flow_height = std::min(min_flow_height, isolated_plans[idx].flow_height);
                        max_flow_height = std::max(max_flow_height, isolated_plans[idx].flow_height);
                        for (ExPolygons &masks : isolated_plans[idx].painted_masks_by_extruder)
                            if (masks.size() > 1)
                                masks = union_ex(masks);
                        for (ExPolygons &masks : isolated_plans[idx].fixed_painted_masks_by_extruder)
                            if (masks.size() > 1)
                                masks = union_ex(masks);
                        if (std::any_of(isolated_plans[idx].fixed_painted_masks_by_extruder.begin(),
                                        isolated_plans[idx].fixed_painted_masks_by_extruder.end(),
                                        [](const ExPolygons &masks) { return !masks.empty(); })) {
                            ++split_passes_with_painted_masks;
                            interval_has_split_painted_masks = true;
                        }
                    }
                    isolated_plans.back().base_masks = base_masks;
                    interval.sublayer_height = min_flow_height;
                    pass_count_for_log       = isolated_plans.size();
                    pass_min_height_for_log  = min_flow_height;
                    pass_max_height_for_log  = max_flow_height;
                    for (SubLayerPlan &plan : isolated_plans) {
                        plans.emplace_back(std::move(plan));
                        ++interval.sublayer_count;
                        ++total_generated_sublayer_cnt;
                    }
                }
            } else {
                // Derive per-row orientation against pass heights so each mixed row
                // maps thicker/thinner subpasses to the intended component.
                std::vector<uint8_t> start_with_component_a(mixed_definitions.size(), uint8_t(1));
                std::vector<std::vector<unsigned int>> row_direct_pass_sequences(mixed_definitions.size());
                size_t single_dependency_group = 0;
                size_t active_dependency_rows = 0;
                for (size_t row_idx = 0; row_idx < row_state_masks.size(); ++row_idx) {
                    if (row_state_masks[row_idx].empty() || row_state_ids[row_idx] == 0)
                        continue;
                    ++active_dependency_rows;
                    single_dependency_group = row_idx + 1;
                }
                if (active_dependency_rows != 1)
                    single_dependency_group = 0;
                if (preferred_a <= EPSILON && preferred_b <= EPSILON) {
                    for (size_t row_idx = 0; row_idx < row_active_this_layer.size(); ++row_idx) {
                        if (row_active_this_layer[row_idx] == 0 || !local_z_eligible_mixed_definition(mixed_definitions[row_idx]))
                            continue;
                        if (row_uses_direct_multicolor_solver[row_idx] != 0) {
                            row_direct_pass_sequences[row_idx] =
                                build_direct_sequence_for_definition(row_idx, layer_id, pass_heights);
                            continue;
                        }

                        const LocalZActivePair &active_pair = row_active_pairs[row_idx];
                        if (!active_pair.valid_pair(num_physical))
                            continue;

                        double row_h_a = 0.0;
                        double row_h_b = 0.0;
                        const int orientation_cadence_index = active_pair.uses_layer_cycle_sequence
                            ? row_layer_cycle_index[row_idx]
                            : row_cadence_index[row_idx];
                        const bool row_is_gradient =
                            effective_gradient_heights_for_definition(row_idx, layer_id, interval.base_height, row_h_a, row_h_b);
                        if (!row_is_gradient)
                            compute_local_z_component_heights(active_pair.mix_b_percent,
                                                              interval.base_height,
                                                              min_sublayer_height,
                                                              row_h_a,
                                                              row_h_b);
                        start_with_component_a[row_idx] = row_is_gradient
                            ? uint8_t(0)
                            : (choose_local_z_start_with_component_a(pass_heights,
                                                                      row_h_a,
                                                                      row_h_b,
                                                                      orientation_cadence_index) ? uint8_t(1) : uint8_t(0));
                    }
                }

                double z_cursor = interval.z_lo;
                size_t pass_idx = 0;
                interval.sublayer_height = *std::min_element(pass_heights.begin(), pass_heights.end());
                std::vector<uint8_t> row_seen_sequence_in_interval(mixed_definitions.size(), uint8_t(0));
                for (const double pass_height_nominal : pass_heights) {
                    if (z_cursor >= interval.z_hi - EPSILON)
                        break;
                    const double pass_height = std::min<double>(pass_height_nominal, interval.z_hi - z_cursor);
                    const double z_next      = std::min<double>(interval.z_hi, z_cursor + pass_height);

                    SubLayerPlan plan;
                    plan.layer_id       = layer_id;
                    plan.pass_index     = pass_idx;
                    plan.split_interval = true;
                    plan.z_lo           = z_cursor;
                    plan.z_hi           = z_next;
                    plan.print_z        = z_next;
                    plan.flow_height    = pass_height;
                    plan.dependency_group = single_dependency_group;
                    plan.dependency_order = pass_idx;
                    plan.painted_masks_by_extruder.assign(num_physical, ExPolygons());
                    plan.fixed_painted_masks_by_extruder.assign(num_physical, ExPolygons());
                    ++split_passes_total;
                    bool pass_has_painted_masks = false;
                    std::vector<uint8_t> row_seen_in_pass(mixed_definitions.size(), uint8_t(0));

                    for (size_t row_idx = 0; row_idx < row_state_masks.size(); ++row_idx) {
                        const ExPolygons &state_masks = row_state_masks[row_idx];
                        if (state_masks.empty())
                            continue;

                        const unsigned int state_id = row_state_ids[row_idx];
                        if (state_id == 0)
                            continue;
                        const MixedFilamentDefinition &definition = mixed_definitions[row_idx];
                        if (!local_z_eligible_mixed_definition(definition))
                            continue;
                        const LocalZActivePair &active_pair = row_active_pairs[row_idx];
                        const bool uses_direct_multicolor = row_uses_direct_multicolor_solver[row_idx] != 0;
                        row_seen_in_pass[row_idx] = uint8_t(1);
                        if (!uses_direct_multicolor && active_pair.uses_layer_cycle_sequence)
                            row_seen_sequence_in_interval[row_idx] = uint8_t(1);
                        ++forced_height_resolve_calls;
                        unsigned int target_extruder = 0;
                        if (uses_direct_multicolor) {
                            if (pass_idx < row_direct_pass_sequences[row_idx].size())
                                target_extruder = row_direct_pass_sequences[row_idx][pass_idx];
                        } else if (active_pair.valid_pair(num_physical)) {
                            const bool start_a = start_with_component_a[row_idx] != 0;
                            const bool even_pass = (pass_idx % 2) == 0;
                            // Local-Z mode alternates A/B on every subpass.
                            target_extruder = even_pass
                                ? (start_a ? active_pair.component_a : active_pair.component_b)
                                : (start_a ? active_pair.component_b : active_pair.component_a);
                            ++strict_ab_assignments;
                        }
                        if (target_extruder == 0) {
                            const int resolve_cadence_index = active_pair.uses_layer_cycle_sequence
                                ? row_layer_cycle_index[row_idx]
                                : row_cadence_index[row_idx];
                            target_extruder = mixed_mgr.resolve(state_id,
                                                                num_physical,
                                                                resolve_cadence_index,
                                                                float(plan.print_z),
                                                                float(plan.flow_height),
                                                                force_height_resolve);
                        }
                        if (target_extruder == 0 || target_extruder > num_physical) {
                            ++forced_height_resolve_invalid_target;
                            continue;
                        }
                        append(plan.painted_masks_by_extruder[target_extruder - 1], state_masks);
                        if (!uses_direct_multicolor &&
                            row_idx < row_is_gradient_definition.size() &&
                            row_is_gradient_definition[row_idx] != 0 &&
                            row_idx < row_last_gradient_extruder.size())
                            row_last_gradient_extruder[row_idx] = target_extruder;
                        pass_has_painted_masks = true;
                    }
                    for (ExPolygons &masks : plan.painted_masks_by_extruder)
                        if (masks.size() > 1)
                            masks = union_ex(masks);
                    for (ExPolygons &masks : plan.fixed_painted_masks_by_extruder)
                        if (masks.size() > 1)
                            masks = union_ex(masks);
                    if (pass_has_painted_masks) {
                        ++split_passes_with_painted_masks;
                        interval_has_split_painted_masks = true;
                    }

                    if (z_next >= interval.z_hi - EPSILON)
                        plan.base_masks = base_masks;

                    plans.emplace_back(std::move(plan));
                    ++interval.sublayer_count;
                    ++total_generated_sublayer_cnt;
                    ++pass_idx;
                    for (size_t mixed_idx = 0; mixed_idx < row_seen_in_pass.size(); ++mixed_idx)
                        if (row_seen_in_pass[mixed_idx] != 0 &&
                            row_uses_layer_cycle_pair[mixed_idx] == 0 &&
                            row_uses_direct_multicolor_solver[mixed_idx] == 0)
                            ++row_cadence_index[mixed_idx];
                    z_cursor = z_next;
                }
                std::vector<SubLayerPlan> fixed_plans = build_whole_object_fixed_plans(pass_idx);
                for (SubLayerPlan &fixed_plan : fixed_plans) {
                    interval.sublayer_height = std::min(interval.sublayer_height, fixed_plan.flow_height);
                    plans.emplace_back(std::move(fixed_plan));
                    ++interval.sublayer_count;
                    ++total_generated_sublayer_cnt;
                    ++split_passes_with_painted_masks;
                    interval_has_split_painted_masks = true;
                }
                for (size_t row_idx = 0; row_idx < row_seen_sequence_in_interval.size(); ++row_idx)
                    if (row_seen_sequence_in_interval[row_idx] != 0 &&
                        row_uses_direct_multicolor_solver[row_idx] == 0)
                        ++row_layer_cycle_index[row_idx];
            }
            if (!interval_has_split_painted_masks)
                ++split_intervals_without_painted_masks;
        } else {
            if (interval.has_mixed_paint)
                ++non_split_mixed_intervals;
            SubLayerPlan plan;
            plan.layer_id       = layer_id;
            plan.pass_index     = 0;
            plan.split_interval = false;
            plan.z_lo           = interval.z_lo;
            plan.z_hi           = interval.z_hi;
            plan.print_z        = interval.z_hi;
            plan.flow_height    = interval.base_height;
            plan.dependency_order = 0;
            plan.base_masks     = base_masks;
            plan.painted_masks_by_extruder.assign(num_physical, ExPolygons());
            plan.fixed_painted_masks_by_extruder.assign(num_physical, ExPolygons());
            std::vector<uint8_t> row_seen_in_interval(mixed_definitions.size(), uint8_t(0));

            for (size_t row_idx = 0; row_idx < row_state_masks.size(); ++row_idx) {
                const ExPolygons &state_masks = row_state_masks[row_idx];
                if (state_masks.empty())
                    continue;

                const unsigned int state_id = row_state_ids[row_idx];
                if (state_id == 0)
                    continue;
                const MixedFilamentDefinition &definition = mixed_definitions[row_idx];
                if (!local_z_eligible_mixed_definition(definition))
                    continue;
                row_seen_in_interval[row_idx] = uint8_t(1);
                ++forced_height_resolve_calls;
                unsigned int target_extruder = 0;
                if (row_uses_direct_multicolor_solver[row_idx] != 0) {
                    const std::vector<unsigned int> direct_sequence =
                        build_direct_sequence_for_definition(row_idx, layer_id, std::vector<double>{ interval.base_height });
                    if (!direct_sequence.empty())
                        target_extruder = direct_sequence.front();
                } else {
                    const int resolve_cadence_index = row_uses_layer_cycle_pair[row_idx] != 0
                        ? row_layer_cycle_index[row_idx]
                        : row_cadence_index[row_idx];
                    target_extruder =
                        mixed_mgr.resolve(state_id,
                                          num_physical,
                                          resolve_cadence_index,
                                          float(plan.print_z),
                                          float(plan.flow_height),
                                          force_height_resolve);
                }
                if (target_extruder == 0 || target_extruder > num_physical) {
                    ++forced_height_resolve_invalid_target;
                    continue;
                }
                append(plan.painted_masks_by_extruder[target_extruder - 1], state_masks);
                if (row_idx < row_is_gradient_definition.size() &&
                    row_is_gradient_definition[row_idx] != 0 &&
                    row_idx < row_last_gradient_extruder.size())
                    row_last_gradient_extruder[row_idx] = target_extruder;
            }
            for (size_t extruder_idx = 0; extruder_idx < fixed_state_masks_by_extruder.size(); ++extruder_idx)
                if (!fixed_state_masks_by_extruder[extruder_idx].empty())
                    append(plan.fixed_painted_masks_by_extruder[extruder_idx], fixed_state_masks_by_extruder[extruder_idx]);
            for (ExPolygons &masks : plan.painted_masks_by_extruder)
                if (masks.size() > 1)
                    masks = union_ex(masks);
            for (ExPolygons &masks : plan.fixed_painted_masks_by_extruder)
                if (masks.size() > 1)
                    masks = union_ex(masks);

            plans.emplace_back(std::move(plan));
            interval.sublayer_count = 1;
            ++total_generated_sublayer_cnt;
            for (size_t mixed_idx = 0; mixed_idx < row_seen_in_interval.size(); ++mixed_idx)
                if (row_seen_in_interval[mixed_idx] != 0)
                    if (row_uses_direct_multicolor_solver[mixed_idx] == 0)
                        (row_uses_layer_cycle_pair[mixed_idx] != 0 ? row_layer_cycle_index[mixed_idx] : row_cadence_index[mixed_idx])++;
        }

        if (interval.has_mixed_paint) {
            BOOST_LOG_TRIVIAL(debug) << "Local-Z interval"
                                     << " object=" << object_name
                                     << " layer_id=" << layer_id
                                     << " base_height=" << interval.base_height
                                     << " subdivision_allowed=" << (subdivide_this_layer ? 1 : 0)
                                     << " split=" << split_interval
                                     << " isolated_multi_row_mode=" << (isolated_multi_row_mode ? 1 : 0)
                                     << " shared_multi_row_fallback=" << (shared_multi_row_fallback ? 1 : 0)
                                     << " active_mixed_definitions=" << active_mixed_definitions
                                     << " active_row_mask_components=" << active_row_mask_components
                                     << " active_row_mask_vertices=" << active_row_mask_vertices
                                     << " mixed_states=" << mixed_state_count
                                     << " pass_count=" << pass_count_for_log
                                     << " pass_min_height=" << pass_min_height_for_log
                                     << " pass_max_height=" << pass_max_height_for_log
                                     << " mixed_mask_count=" << mixed_masks.size()
                                     << " base_mask_count=" << base_masks.size();
        }

        row_active_prev_layer = row_active_this_layer;
        intervals.emplace_back(std::move(interval));
    }

    if (!intervals.empty() && !plans.empty()) {
        print_object.set_local_z_plan(std::move(intervals), std::move(plans));
    // Orca writes a JSON dump of the plan here (debug only, not ported).
        BOOST_LOG_TRIVIAL(warning) << "Local-Z plan built"
                                   << " object=" << object_name
                                   << " mixed_intervals=" << mixed_intervals
                                   << " split_intervals=" << split_intervals
                                   << " non_split_mixed_intervals=" << non_split_mixed_intervals
                                   << " split_intervals_without_painted_masks=" << split_intervals_without_painted_masks
                                   << " sublayer_passes=" << total_generated_sublayer_cnt
                                   << " split_passes_total=" << split_passes_total
                                   << " split_passes_with_painted_masks=" << split_passes_with_painted_masks
                                   << " alternating_height_intervals=" << alternating_height_intervals
                                   << " shared_multi_row_fallback_intervals=" << shared_multi_row_fallback_intervals
                                   << " max_isolated_active_rows=" << LOCAL_Z_MAX_ISOLATED_ACTIVE_ROWS
                                   << " max_isolated_mask_components=" << LOCAL_Z_MAX_ISOLATED_MASK_COMPONENTS
                                   << " max_isolated_mask_vertices=" << LOCAL_Z_MAX_ISOLATED_MASK_VERTICES
                                   << " strict_ab_assignments=" << strict_ab_assignments
                                   << " mixed_state_layers=" << total_mixed_state_layers
                                   << " forced_height_resolve_calls=" << forced_height_resolve_calls
                                   << " forced_height_resolve_invalid_target=" << forced_height_resolve_invalid_target
                                   << " min_sublayer_height=" << min_sublayer_height
                                   << " preferred_a=" << preferred_a
                                   << " preferred_b=" << preferred_b;
    } else {
        BOOST_LOG_TRIVIAL(warning) << "Local-Z plan empty after build"
                                   << " object=" << object_name
                                   << " intervals=" << intervals.size()
                                   << " plans=" << plans.size()
                                   << " mixed_intervals=" << mixed_intervals;
    }
}

bool colorin_local_z_requested(const PrintObject &print_object)
{
    // As in Orca: gradients and image maps with adaptive height split on their own, the setting extends it to every mix.
    std::vector<uint8_t> independent_rows;
    double               full_resolution_height_mm = 0.;
    const std::vector<uint8_t> rows = local_z_enabled_mixed_rows(print_object, independent_rows, full_resolution_height_mm);
    return std::find(rows.begin(), rows.end(), uint8_t(1)) != rows.end();
}

void colorin_build_local_z_plan(PrintObject &print_object, const std::vector<std::vector<ExPolygons>> &segmentation, std::function<void()> throw_on_cancel)
{
    if (!segmentation.empty())
        print_object.clear_local_z_plan();
    if (!colorin_local_z_requested(print_object) || !print_object.local_z_intervals().empty())
        return;
    std::vector<uint8_t>       independent_rows;
    double                     full_resolution_height_mm = 0.;
    const std::vector<uint8_t> enabled_rows = local_z_enabled_mixed_rows(print_object, independent_rows, full_resolution_height_mm);

    if (!segmentation.empty()) {
        // Bambu numbers the segmentation channels from the first filament; Orca keeps channel 0 for the parent region.
        std::vector<std::vector<ExPolygons>> channels(segmentation.size());
        for (size_t layer_id = 0; layer_id < segmentation.size(); ++layer_id) {
            channels[layer_id].reserve(segmentation[layer_id].size() + 1);
            channels[layer_id].emplace_back();
            channels[layer_id].insert(channels[layer_id].end(), segmentation[layer_id].begin(), segmentation[layer_id].end());
        }
        bool       whole_object = false;
        const auto planner      = local_z_planner_segmentation_with_whole_object_mixed_wall(print_object, channels, enabled_rows, whole_object);
        build_local_z_plan(print_object, planner, whole_object, enabled_rows, independent_rows, throw_on_cancel);
    } else {
        const auto planner = whole_object_local_z_segmentation_by_mixed_wall(print_object, enabled_rows);
        if (!planner.empty())
            build_local_z_plan(print_object, planner, true, enabled_rows, independent_rows, throw_on_cancel);
    }
    const size_t split = std::count_if(print_object.local_z_intervals().begin(), print_object.local_z_intervals().end(),
                                       [](const LocalZInterval &interval) { return interval.has_mixed_paint && interval.sublayer_count > 1; });
    BOOST_LOG_TRIVIAL(info) << "Bambu Colorin: Local-Z plan, layers=" << print_object.local_z_intervals().size() << " split=" << split
                            << " passes=" << print_object.local_z_sublayer_plan().size();
}

} // namespace Slic3r
