// Bambu Colorin: Snapmaker Orca FullSpectrum 0.9.18 mixed-filament table inside Bambu's sidebar.
// Callback bodies copied from Orca Plater.cpp (Sidebar constructor, on_filaments_change, delete_mixed_filament).
#include "ColorinSidebarMixed.hpp"
#include "SidebarFilamentMenu.hpp"
#include "ColorinMixedFilamentDialog.hpp"
#include "MixedColorMatchHelpers.hpp"
#include "MixedFilamentBadge.hpp"
#include "I18N.hpp"
#include "libslic3r/MixedFilament/ColorNames.hpp"
#include "GUI_App.hpp"
#include "MainFrame.hpp"
#include "Plater.hpp"
#include "Tab.hpp"
#include "GUI_ObjectList.hpp"
#include "libslic3r/Model.hpp"
#include "libslic3r/PresetBundle.hpp"
#include "libslic3r/MixedFilament.hpp"
#include <wx/sizer.h>
#include "libslic3r/Color.hpp"
#include "libslic3r/ImageMap/Sampling.hpp"
#include <boost/log/trivial.hpp>
#include <wx/utils.h>
#include <cmath>
#include <map>
#include <set>
#include <algorithm>
#include <limits>
#include <optional>

namespace Slic3r { namespace GUI {

static SidebarFilamentMenu* g_colorin_menu = nullptr;

// What each filament id meant the last time the table was drawn: physical filaments first, then the mixes with the
// identity of the mix (which never changes) and its colour.
struct ColorinKnownId { MixedFilamentStableId stable_id = 0; std::string color; };
struct ColorinKnownIds { size_t num_physical = 0; std::vector<ColorinKnownId> ids; };
static ColorinKnownIds s_known;
static int             s_guard_depth = 0;

static ColorinKnownIds colorin_read_ids(const MixedFilamentManager& manager, const std::vector<std::string>& colors, size_t num_physical)
{
    ColorinKnownIds known;
    known.num_physical = num_physical;
    known.ids.resize(std::max(num_physical, manager.total_filaments(num_physical)));
    for (size_t i = 0; i < num_physical && i < colors.size(); ++i)
        known.ids[i].color = colors[i];
    for (const MixedFilamentDefinition& definition : manager.mixed_filament_definitions(num_physical)) {
        const std::optional<unsigned int> id = manager.filament_id_from_stable_id(definition.identity.stable_id, num_physical);
        if (id && *id > num_physical && *id <= known.ids.size())
            known.ids[*id - 1] = {definition.identity.stable_id, definition.presentation.display_color};
    }
    return known;
}

static unsigned int colorin_closest_filament(const RGBA& color, const std::vector<std::string>& colors)
{
    unsigned int best = 1;
    float        best_distance = std::numeric_limits<float>::max();
    for (size_t i = 0; i < colors.size(); ++i) {
        ColorRGBA candidate;
        if (!decode_color(colors[i], candidate))
            continue;
        const float r = candidate.r() - color[0], g = candidate.g() - color[1], b = candidate.b() - color[2];
        const float distance = 0.3f * r * r + 0.59f * g * g + 0.11f * b * b;
        if (distance < best_distance) {
            best_distance = distance;
            best          = unsigned(i) + 1;
        }
    }
    return best;
}

// The filament or mix which looks most like a colour. The mixes of a modulated image change along the model: not used here.
static unsigned int colorin_closest_id(const RGBA& color, const ColorinKnownIds& ids, const MixedFilamentManager& manager)
{
    std::vector<std::string> colors;
    for (const ColorinKnownId& known : ids.ids)
        colors.emplace_back(known.color);
    for (const MixedFilamentDefinition& definition : manager.mixed_filament_definitions(ids.num_physical))
        if (definition.behavior.surface_bias.perimeter_modulation)
            if (const auto id = manager.filament_id_from_stable_id(definition.identity.stable_id, ids.num_physical); id && *id <= colors.size())
                colors[*id - 1].clear();
    return colorin_closest_filament(color, colors);
}

static int colorin_config_extruder(const ModelConfig& config) { return config.has("extruder") ? config.extruder() : 0; }

struct ColorinMixGuard::State
{
    struct Volume { ObjectID id; int extruder = 0; std::unique_ptr<FacetsAnnotation> paint; };
    struct Object { ObjectID id; int extruder = 0; std::vector<int> ranges; std::vector<Volume> volumes; };
    ColorinKnownIds     known;
    int                 deleted     = -1;
    int                 replacement = -1;
    // Mixes which used a removed filament: the images printed with them get a new choice from the remaining filaments.
    std::set<MixedFilamentStableId> affected;
    std::set<unsigned int>          removed; // old ids of the removed filaments
    std::vector<Object> objects;

    void remember_removed(const MixedFilamentManager& manager, unsigned int filament_id)
    {
        const std::vector<MixedFilamentDefinition> definitions = manager.mixed_filament_definitions();
        for (const size_t index : manager.mixed_filaments_using_physical(filament_id))
            if (index < definitions.size() && definitions[index].identity.stable_id != 0)
                affected.insert(definitions[index].identity.stable_id);
        removed.insert(filament_id);
    }
};

// A filament id which survives a renumbering: the identity of a mix, or a physical filament.
struct ColorinIdRef { MixedFilamentStableId stable_id = 0; unsigned int physical = 0; };
// Old id -> its substitute, for one volume.
using ColorinIdRefs = std::map<unsigned int, ColorinIdRef>;

static ColorinIdRef colorin_id_ref(const MixedFilamentManager& manager, unsigned int id, size_t num_physical)
{
    if (id > num_physical)
        if (const std::optional<MixedFilamentDefinition> definition = manager.mixed_filament_definition_from_id(id, num_physical))
            return {definition->identity.stable_id, 0};
    return {0, id};
}

static unsigned int colorin_resolve_ref(const MixedFilamentManager& manager, const ColorinIdRef& ref, size_t num_physical)
{
    return ref.stable_id != 0 ? manager.filament_id_from_stable_id(ref.stable_id, num_physical).value_or(0u) : ref.physical;
}

static wxColour colorin_wx_color(const RGBA& color)
{
    const auto channel = [&color](int i) { return (unsigned char) std::clamp(int(std::lround(color[i] * 255.f)), 0, 255); };
    return wxColour(channel(0), channel(1), channel(2));
}

// The mixes of one image are chosen again from the remaining filaments, exactly as the import dialog does with the same method
// and the settings saved in the image. Entries which do not depend on a removed filament stay as they are.
static bool colorin_rematch_zone(const ImageMap::VolumeData& data, ImageMap::Zone& zone, const std::set<MixedFilamentStableId>& affected,
                                 const std::set<unsigned int>& removed, const std::vector<std::string>& colors,
                                 std::map<std::pair<MixedFilamentStableId, unsigned int>, ColorinIdRef>& substitutes)
{
    std::vector<size_t> rows;
    for (size_t row = 0; row < zone.palette.size(); ++row) {
        const ImageMap::PaletteEntry& entry = zone.palette[row];
        if (entry.mixed_filament_stable_id != 0 ? affected.count(entry.mixed_filament_stable_id) != 0 : removed.count(entry.fallback_filament_id) != 0)
            rows.emplace_back(row);
    }
    if (rows.empty() || colors.size() < 2)
        return false;

    const MixedFilamentManager& manager = wxGetApp().preset_bundle->mixed_filaments;
    std::vector<ColorinIdRef>   refs;
    if (zone.render_mode == ImageMap::RenderMode::PerimeterModulationV2) {
        const std::vector<unsigned int> components = select_simple_pm_components(
            colors, ImageMap::representative_source_colors(data, zone.render_mode), 0, zone.color_mix_model);
        if (components.size() < 2)
            return false;
        for (const size_t row : rows) {
            const MixedColorMatchCreationResult match = create_mixed_filament_color_match(
                colorin_wx_color(zone.palette[row].target_color), colors, zone.minimum_component_percent, MAXIMUM_FILAMENT_NUMBER,
                MixedColorMatchEncoding::PerimeterModulatedLayerSequence, components, zone.color_mix_model);
            if (!match.valid || match.filament_id == 0)
                return false;
            refs.emplace_back(colorin_id_ref(manager, match.filament_id, colors.size()));
        }
        std::string list;
        for (const unsigned int id : components)
            list += " " + std::to_string(id);
        BOOST_LOG_TRIVIAL(info) << "Bambu Colorin: mix chosen again after removing a filament, Simple PM uses filaments" << list;
    } else if (zone.render_mode == ImageMap::RenderMode::AdaptiveLocalizedCycles) {
        for (const size_t row : rows) {
            const MixedColorMatchCreationResult match = create_mixed_filament_color_match(
                colorin_wx_color(zone.palette[row].target_color), colors, zone.minimum_component_percent, MAXIMUM_FILAMENT_NUMBER,
                MixedColorMatchEncoding::AdaptiveLocalizedCycles, {}, zone.color_mix_model);
            if (!match.valid || match.filament_id == 0)
                return false;
            refs.emplace_back(colorin_id_ref(manager, match.filament_id, colors.size()));
        }
    } else {
        std::vector<wxColour> targets;
        for (const size_t row : rows)
            targets.emplace_back(colorin_wx_color(zone.palette[row].target_color));
        const NormalColorMatchPlan plan = preview_normal_color_matches(targets, colors, zone.minimum_component_percent, MAXIMUM_FILAMENT_NUMBER);
        if (!plan.valid || plan.entries.size() != rows.size() || !commit_normal_color_match_plan(plan).valid)
            return false;
        for (const NormalColorMatchPlanEntry& entry : plan.entries)
            refs.emplace_back(colorin_id_ref(manager, entry.filament_id, colors.size()));
    }
    for (size_t i = 0; i < rows.size(); ++i) {
        ImageMap::PaletteEntry& entry = zone.palette[rows[i]];
        substitutes.emplace(std::make_pair(entry.mixed_filament_stable_id, entry.mixed_filament_stable_id != 0 ? 0u : entry.fallback_filament_id), refs[i]);
        entry.mixed_filament_stable_id = refs[i].stable_id;
        entry.fallback_filament_id     = std::max(1u, colorin_resolve_ref(manager, refs[i], colors.size()));
    }
    BOOST_LOG_TRIVIAL(info) << "Bambu Colorin: " << rows.size() << " of " << zone.palette.size() << " image colours matched again";
    return true;
}

bool colorin_recover_lost_mixes(const std::vector<size_t>& object_indices)
{
    PresetBundle* preset_bundle = wxGetApp().preset_bundle;
    if (preset_bundle == nullptr || wxGetApp().plater() == nullptr || object_indices.empty())
        return false;
    colorin_mixed_sidebar_refresh(); // the mixes of this project
    MixedFilamentManager&    manager      = preset_bundle->mixed_filaments;
    const size_t             num_physical = preset_bundle->filament_presets.size();
    std::vector<std::string> colors;
    if (const ConfigOptionStrings* color_opt = preset_bundle->project_config.option<ConfigOptionStrings>("filament_colour"))
        colors = color_opt->values;
    if (num_physical < 2 || colors.size() < num_physical)
        return false;
    colors.resize(num_physical);

    bool recovered = false;
    for (const size_t object_index : object_indices) {
        if (object_index >= wxGetApp().plater()->model().objects.size())
            continue;
        ModelObject* object = wxGetApp().plater()->model().objects[object_index];
        for (ModelVolume* volume : object->volumes) {
            const std::shared_ptr<const ImageMap::VolumeData> image = volume->image_map_data();
            if (!image || image->empty())
                continue;
            ImageMap::VolumeData data    = *image;
            unsigned int         base_id = 0;
            for (ImageMap::Zone& zone : data.zones) {
                if (zone.palette.empty())
                    continue;
                std::set<MixedFilamentStableId> lost;
                for (const ImageMap::PaletteEntry& entry : zone.palette)
                    if (entry.mixed_filament_stable_id != 0 && !manager.filament_id_from_stable_id(entry.mixed_filament_stable_id, num_physical))
                        lost.insert(entry.mixed_filament_stable_id);
                // The old files left no mix at all: many different colours, every one of them on filament 1.
                std::set<unsigned int> plain;
                const auto on_first = [](const ImageMap::PaletteEntry& entry) { return entry.mixed_filament_stable_id == 0 && entry.fallback_filament_id <= 1; };
                if (std::all_of(zone.palette.begin(), zone.palette.end(), on_first) &&
                    (zone.palette.size() > 2 || zone.render_mode == ImageMap::RenderMode::PerimeterModulationV2))
                    for (const ImageMap::PaletteEntry& entry : zone.palette)
                        plain.insert(entry.fallback_filament_id);
                std::map<std::pair<MixedFilamentStableId, unsigned int>, ColorinIdRef> substitutes;
                if ((lost.empty() && plain.empty()) || !colorin_rematch_zone(*image, zone, lost, plain, colors, substitutes))
                    continue;
                if (base_id == 0) {
                    // Inside the walls goes the colour seen most, like the import dialog does.
                    std::vector<size_t> votes(zone.palette.size(), 0);
                    for (const RGBA& color : ImageMap::representative_source_colors(*image, zone.render_mode, 256)) {
                        size_t best = 0;
                        float  best_distance = std::numeric_limits<float>::max();
                        for (size_t row = 0; row < zone.palette.size(); ++row) {
                            float distance = 0.f;
                            for (size_t channel = 0; channel < 3; ++channel)
                                distance += (zone.palette[row].target_color[channel] - color[channel]) * (zone.palette[row].target_color[channel] - color[channel]);
                            if (distance < best_distance) {
                                best_distance = distance;
                                best          = row;
                            }
                        }
                        ++votes[best];
                    }
                    base_id = zone.palette[size_t(std::max_element(votes.begin(), votes.end()) - votes.begin())].fallback_filament_id;
                }
            }
            if (base_id == 0)
                continue;
            if (!volume->set_image_map_data(std::move(data))) {
                BOOST_LOG_TRIVIAL(warning) << "Bambu Colorin: the recovered mixes were not accepted for " << volume->name;
                continue;
            }
            if (colorin_config_extruder(volume->config) <= 1)
                volume->config.set("extruder", int(base_id));
            if (colorin_config_extruder(object->config) <= 1)
                object->config.set("extruder", int(base_id));
            recovered = true;
        }
    }
    if (!recovered)
        return false;
    BOOST_LOG_TRIVIAL(info) << "Bambu Colorin: the project had no mixes for its images, they were chosen again";
    preset_bundle->project_config.set_key_value("mixed_filament_definitions", new ConfigOptionString(manager.serialize_custom_entries()));
    colorin_mixed_sidebar_refresh();
    if (ObjectList* list = wxGetApp().obj_list())
        list->update_objects_list_filament_column(num_physical);
    return true;
}

ColorinMixGuard::ColorinMixGuard(int deleted_filament, int replacement)
{
    PresetBundle* preset_bundle = wxGetApp().preset_bundle;
    if (s_guard_depth++ > 0 || preset_bundle == nullptr || wxGetApp().plater() == nullptr || s_known.num_physical == 0)
        return;
    m_state              = std::make_unique<State>();
    m_state->known       = s_known;
    m_state->deleted     = deleted_filament;
    m_state->replacement = replacement;
    for (const ModelObject* object : wxGetApp().plater()->model().objects) {
        State::Object saved;
        saved.id       = object->id();
        saved.extruder = colorin_config_extruder(object->config);
        for (const auto& range : object->layer_config_ranges)
            saved.ranges.emplace_back(colorin_config_extruder(range.second));
        for (const ModelVolume* volume : object->volumes) {
            State::Volume part;
            part.id       = volume->id();
            part.extruder = colorin_config_extruder(volume->config);
            if (!volume->mmu_segmentation_facets.empty())
                part.paint = volume->mmu_segmentation_facets.copy_for_slicing();
            saved.volumes.emplace_back(std::move(part));
        }
        m_state->objects.emplace_back(std::move(saved));
    }
    // The count went down at once (synchronized with the printer, for example): the last filaments are the removed ones.
    const size_t num_physical = preset_bundle->filament_presets.size();
    if (deleted_filament < 0 && num_physical > 0 && num_physical < s_known.num_physical && !m_state->objects.empty()) {
        const ConfigOptionString* saved = preset_bundle->project_config.option<ConfigOptionString>("mixed_filament_definitions");
        if (saved != nullptr && saved->value == preset_bundle->mixed_filaments.serialize_custom_entries()) {
            for (size_t id = s_known.num_physical; id > num_physical; --id)
                m_state->remember_removed(preset_bundle->mixed_filaments, unsigned(id));
            for (size_t id = s_known.num_physical; id > num_physical; --id)
                preset_bundle->mixed_filaments.remove_physical_filament(unsigned(id));
            preset_bundle->project_config.set_key_value("mixed_filament_definitions",
                new ConfigOptionString(preset_bundle->mixed_filaments.serialize_custom_entries()));
        }
    }
    if (deleted_filament >= 0 && size_t(deleted_filament) < s_known.num_physical) {
        // "Merge with" says which filament takes its place: only a plain removal asks for a new choice.
        if (replacement < 0)
            m_state->remember_removed(preset_bundle->mixed_filaments, unsigned(deleted_filament) + 1);
        // The recipes are renumbered before the table is rebuilt with one filament less.
        preset_bundle->mixed_filaments.remove_physical_filament(unsigned(deleted_filament) + 1);
        preset_bundle->project_config.set_key_value("mixed_filament_definitions",
            new ConfigOptionString(preset_bundle->mixed_filaments.serialize_custom_entries()));
    }
}

ColorinMixGuard::~ColorinMixGuard()
{
    --s_guard_depth;
    if (!m_state)
        return;
    PresetBundle*               preset_bundle = wxGetApp().preset_bundle;
    const MixedFilamentManager& manager       = preset_bundle->mixed_filaments;
    const size_t                num_physical  = preset_bundle->filament_presets.size();
    std::vector<std::string>    colors;
    if (const ConfigOptionStrings* color_opt = preset_bundle->project_config.option<ConfigOptionStrings>("filament_colour"))
        colors = color_opt->values;
    colors.resize(std::min(colors.size(), num_physical));

    // The images which used a removed filament get their mixes again from the filaments that remain.
    struct Rematched { ImageMap::VolumeData data; std::vector<char> zones; ColorinIdRefs ids; };
    std::map<ObjectID, Rematched> rematched;
    if (!m_state->removed.empty() && colors.size() == num_physical && num_physical >= 2) {
        wxBusyCursor busy;
        for (const ModelObject* object : wxGetApp().plater()->model().objects)
            for (const ModelVolume* volume : object->volumes) {
                const std::shared_ptr<const ImageMap::VolumeData> image = volume->image_map_data();
                if (!image || image->empty())
                    continue;
                const auto depends = [this](const ImageMap::PaletteEntry& entry) {
                    return entry.mixed_filament_stable_id != 0 ? m_state->affected.count(entry.mixed_filament_stable_id) != 0 :
                                                                 m_state->removed.count(entry.fallback_filament_id) != 0;
                };
                if (std::none_of(image->zones.begin(), image->zones.end(), [&depends](const ImageMap::Zone& zone) {
                        return std::any_of(zone.palette.begin(), zone.palette.end(), depends); }))
                    continue;
                Rematched                                                              result{*image, {}, {}};
                std::map<std::pair<MixedFilamentStableId, unsigned int>, ColorinIdRef> substitutes;
                bool                                                                   any = false;
                for (ImageMap::Zone& zone : result.data.zones) {
                    const bool done = colorin_rematch_zone(*image, zone, m_state->affected, m_state->removed, colors, substitutes);
                    result.zones.emplace_back(done);
                    any |= done;
                }
                if (!any)
                    continue;
                for (size_t old_id = 1; old_id <= m_state->known.ids.size(); ++old_id) {
                    const MixedFilamentStableId stable_id = m_state->known.ids[old_id - 1].stable_id;
                    const auto substitute = substitutes.find({stable_id, stable_id != 0 ? 0u : unsigned(old_id)});
                    if (substitute != substitutes.end())
                        result.ids.emplace(unsigned(old_id), substitute->second);
                }
                rematched.emplace(volume->id(), std::move(result));
            }
        // The replaced mixes leave the table when nothing else uses them. Hand-painted models are left alone.
        std::set<MixedFilamentStableId> used;
        bool                            painted = rematched.empty();
        const auto use = [this, &used](int old_id, const ColorinIdRefs* ids) {
            if (old_id > 0 && size_t(old_id) <= m_state->known.ids.size() && (ids == nullptr || ids->count(unsigned(old_id)) == 0))
                used.insert(m_state->known.ids[size_t(old_id) - 1].stable_id);
        };
        for (const ModelObject* object : wxGetApp().plater()->model().objects) {
            const auto saved = std::find_if(m_state->objects.begin(), m_state->objects.end(), [object](const State::Object& o) { return o.id == object->id(); });
            if (saved == m_state->objects.end()) {
                painted = true;
                break;
            }
            const ColorinIdRefs* object_ids = nullptr;
            for (const State::Volume& part : saved->volumes) {
                const auto found = rematched.find(part.id);
                if (found != rematched.end() && object_ids == nullptr)
                    object_ids = &found->second.ids;
                use(part.extruder, found != rematched.end() ? &found->second.ids : nullptr);
                painted |= part.paint != nullptr;
            }
            use(saved->extruder, object_ids);
            for (const int range : saved->ranges)
                use(range, nullptr);
            for (const ModelVolume* volume : object->volumes) {
                const auto                                        found = rematched.find(volume->id());
                const std::shared_ptr<const ImageMap::VolumeData> image = volume->image_map_data();
                const std::vector<ImageMap::Zone>*                zones = found != rematched.end() ? &found->second.data.zones : image ? &image->zones : nullptr;
                if (zones != nullptr)
                    for (const ImageMap::Zone& zone : *zones)
                        for (const ImageMap::PaletteEntry& entry : zone.palette)
                            used.insert(entry.mixed_filament_stable_id);
            }
        }
        if (!painted) {
            std::vector<MixedFilamentDefinition> definitions = manager.mixed_filament_definitions(num_physical);
            const size_t                         before      = definitions.size();
            definitions.erase(std::remove_if(definitions.begin(), definitions.end(), [this, &used](const MixedFilamentDefinition& definition) {
                return definition.source.kind == MixedFilamentSourceKind::Custom && !definition.source.origin_auto &&
                       m_state->affected.count(definition.identity.stable_id) != 0 && used.count(definition.identity.stable_id) == 0;
            }), definitions.end());
            if (definitions.size() != before)
                preset_bundle->mixed_filaments.set_mixed_filament_definitions(std::move(definitions), colors);
        }
        if (!rematched.empty())
            preset_bundle->project_config.set_key_value("mixed_filament_definitions",
                new ConfigOptionString(preset_bundle->mixed_filaments.serialize_custom_entries()));
    }
    const size_t total = std::max(num_physical, manager.total_filaments(num_physical));

    const ColorinKnownIds now = colorin_read_ids(manager, colors, num_physical);

    // New id of every old id (index 0 is not used).
    std::vector<unsigned int> new_ids(m_state->known.ids.size() + 1, 0);
    for (size_t old_id = 1; old_id < new_ids.size(); ++old_id) {
        const ColorinKnownId& known = m_state->known.ids[old_id - 1];
        unsigned int          id    = 0;
        if (old_id <= m_state->known.num_physical) {
            const int index = int(old_id) - 1;
            if (m_state->deleted < 0 || index < m_state->deleted)
                id = unsigned(old_id);
            else if (index > m_state->deleted)
                id = unsigned(old_id) - 1;
            else if (m_state->replacement >= 0)
                id = unsigned(m_state->replacement) + 1;
            if (id > num_physical)
                id = 0;
        } else if (known.stable_id != 0) {
            id = manager.filament_id_from_stable_id(known.stable_id, num_physical).value_or(0u);
        }
        if (id == 0 || id > total) {
            ColorRGBA color;
            id = decode_color(known.color, color) ? colorin_closest_id(RGBA{color.r(), color.g(), color.b(), 1.f}, now, manager) : 1u;
        }
        new_ids[old_id] = id;
    }
    const auto new_id = [&new_ids](int old_id) { return old_id > 0 && size_t(old_id) < new_ids.size() ? int(new_ids[size_t(old_id)]) : old_id; };
    bool renumbered = false;
    for (size_t old_id = 1; old_id < new_ids.size(); ++old_id)
        renumbered |= new_ids[old_id] != old_id;

    const auto volume_ids = [&rematched](const ObjectID& id) {
        const auto found = rematched.find(id);
        return found != rematched.end() ? &found->second.ids : nullptr;
    };
    // The substitute chosen for the image of this volume, otherwise the general one.
    const auto new_id_for = [&new_id, &manager, num_physical](const ColorinIdRefs* ids, int old_id) {
        if (ids != nullptr && old_id > 0)
            if (const auto found = ids->find(unsigned(old_id)); found != ids->end())
                if (const unsigned int id = colorin_resolve_ref(manager, found->second, num_physical); id != 0)
                    return int(id);
        return new_id(old_id);
    };
    const auto restore = [&new_id_for](ModelConfig& config, int old_extruder, const ColorinIdRefs* ids) {
        const int id = new_id_for(ids, old_extruder);
        if (old_extruder > 0 && colorin_config_extruder(config) != id)
            config.set("extruder", id);
    };
    for (ModelObject* object : wxGetApp().plater()->model().objects) {
        const auto saved = std::find_if(m_state->objects.begin(), m_state->objects.end(), [object](const State::Object& o) { return o.id == object->id(); });
        if (saved == m_state->objects.end())
            continue;
        const ColorinIdRefs* object_ids = nullptr;
        for (const ModelVolume* volume : object->volumes)
            if (object_ids == nullptr)
                object_ids = volume_ids(volume->id());
        restore(object->config, saved->extruder, object_ids);
        size_t range_index = 0;
        for (auto& range : object->layer_config_ranges)
            if (range_index < saved->ranges.size())
                restore(range.second, saved->ranges[range_index++], nullptr);
        for (ModelVolume* volume : object->volumes) {
            const auto part = std::find_if(saved->volumes.begin(), saved->volumes.end(), [volume](const State::Volume& v) { return v.id == volume->id(); });
            if (part == saved->volumes.end())
                continue;
            const ColorinIdRefs* ids = volume_ids(volume->id());
            restore(volume->config, part->extruder, ids);
            if (part->paint) {
                if (!volume->mmu_segmentation_facets.equals(*part->paint))
                    volume->mmu_segmentation_facets.assign(*part->paint);
                if (renumbered || ids != nullptr) {
                    EnforcerBlockerStateMap states;
                    for (size_t state = 0; state < states.size(); ++state)
                        states[state] = EnforcerBlockerType(state > 0 && state < new_ids.size() ? size_t(new_id_for(ids, int(state))) : state);
                    volume->mmu_segmentation_facets.remap_enforcer_block_types(*volume, EnforcerBlockerType::ExtruderMax, states);
                }
            }
            const std::shared_ptr<const ImageMap::VolumeData> image = volume->image_map_data();
            if (!image || image->empty())
                continue;
            // The colours of an image look for their mix by its identity; the plain id is only used without one.
            const auto lost = [&manager, num_physical](const ImageMap::PaletteEntry& entry) {
                return entry.mixed_filament_stable_id != 0 && !manager.filament_id_from_stable_id(entry.mixed_filament_stable_id, num_physical);
            };
            const auto again  = rematched.find(volume->id());
            bool       update = renumbered || again != rematched.end();
            for (const ImageMap::Zone& zone : image->zones)
                update |= std::any_of(zone.palette.begin(), zone.palette.end(), lost);
            if (!update)
                continue;
            ImageMap::VolumeData data = again != rematched.end() ? std::move(again->second.data) : *image;
            for (ImageMap::Zone& zone : data.zones)
                for (size_t row = 0; row < zone.palette.size(); ++row) {
                    ImageMap::PaletteEntry& entry = zone.palette[row];
                    const size_t            index = size_t(&zone - data.zones.data());
                    const ImageMap::PaletteEntry& before = image->zones[index].palette[row];
                    if (again != rematched.end() && index < again->second.zones.size() && again->second.zones[index] &&
                        (entry.mixed_filament_stable_id != before.mixed_filament_stable_id || m_state->removed.count(before.fallback_filament_id) != 0 ||
                         m_state->affected.count(before.mixed_filament_stable_id) != 0)) {
                        // Matched again above: a physical filament already has its new number.
                        if (entry.mixed_filament_stable_id != 0)
                            entry.fallback_filament_id = std::max(1u, manager.filament_id_from_stable_id(entry.mixed_filament_stable_id, num_physical).value_or(1u));
                    } else if (lost(entry)) {
                        const unsigned int id          = colorin_closest_id(entry.target_color, now, manager);
                        entry.mixed_filament_stable_id = now.ids[id - 1].stable_id;
                        entry.fallback_filament_id     = id;
                    } else {
                        entry.fallback_filament_id = unsigned(std::max(1, new_id(int(entry.fallback_filament_id))));
                    }
                }
            volume->set_image_map_data(std::move(data));
        }
    }
    s_known = now;
    if (!rematched.empty())
        colorin_mixed_sidebar_refresh();
    if (ObjectList* list = wxGetApp().obj_list())
        list->update_objects_list_filament_column(num_physical);
}

static std::vector<std::pair<std::string, std::string>> colorin_physical_filaments()
{
    std::vector<std::pair<std::string, std::string>> physical_filaments;
    PresetBundle* preset_bundle = wxGetApp().preset_bundle;
    if (preset_bundle == nullptr)
        return physical_filaments;
    const ConfigOptionStrings* colors = preset_bundle->project_config.option<ConfigOptionStrings>("filament_colour");
    const std::vector<std::string> physical_colors = colors ? colors->values : std::vector<std::string>();
    const std::vector<std::string>& physical_names = preset_bundle->filament_presets;
    for (size_t i = 0; i < physical_colors.size(); ++i)
        physical_filaments.emplace_back(physical_colors[i], i < physical_names.size() ? physical_names[i] : std::string());
    return physical_filaments;
}

static wxBitmap* colorin_mix_bitmap(const MixedFilamentLegacyRow& row, const MixedFilamentDisplayContext& context, size_t index, bool wide)
{
    const double em = wxGetApp().em_unit();
    return create_mixed_filament_menu_bitmap(row, context, int(std::lround((wide ? 4.4 : 2.0) * em)), int(std::lround(2.0 * em)),
                                             wxString(mixed_filament_index_to_letter(index)));
}

static MixedFilamentDisplayContext colorin_display_context()
{
    std::vector<std::string> colors;
    for (const auto& filament : colorin_physical_filaments())
        colors.emplace_back(filament.first);
    return build_mixed_filament_display_context(colors);
}

std::vector<ColorinMixOption> colorin_mix_options()
{
    std::vector<ColorinMixOption> options;
    const PresetBundle*           preset_bundle = wxGetApp().preset_bundle;
    if (preset_bundle == nullptr)
        return options;
    const MixedFilamentDisplayContext context = colorin_display_context();
    const size_t                      num_physical = preset_bundle->filament_presets.size();
    size_t                            index        = 0;
    for (const MixedFilamentLegacyRow& row : preset_bundle->mixed_filaments.mixed_filament_legacy_rows()) {
        const MixedFilamentDefinition definition = mixed_filament_definition_from_legacy_row(row, num_physical);
        if (definition.visibility.tombstoned)
            continue;
        const std::string letter = mixed_filament_index_to_letter(index);
        const std::string name   = ColorNames::mixed_filament_name(definition, context.physical_material_types, context.physical_colors);
        wxString          label  = wxString(letter) + "  " + (name.empty() ? _L("Mixed Filament") : wxString::FromUTF8(name));
        label.Replace("&", "&&");
        if (const std::string parts = ColorNames::mf_components(definition); !parts.empty())
            label << "\t" << wxString::FromUTF8(parts);
        options.push_back({int(num_physical + index + 1), label, colorin_mix_bitmap(row, context, index, false)});
        ++index;
    }
    return options;
}

wxBitmap* colorin_mix_icon(int filament_id)
{
    const PresetBundle* preset_bundle = wxGetApp().preset_bundle;
    if (preset_bundle == nullptr || filament_id <= int(preset_bundle->filament_presets.size()))
        return nullptr;
    const size_t num_physical = preset_bundle->filament_presets.size();
    size_t       index        = 0;
    for (const MixedFilamentLegacyRow& row : preset_bundle->mixed_filaments.mixed_filament_legacy_rows()) {
        if (mixed_filament_definition_from_legacy_row(row, num_physical).visibility.tombstoned)
            continue;
        if (int(num_physical + ++index) == filament_id)
            return colorin_mix_bitmap(row, colorin_display_context(), index - 1, true);
    }
    return nullptr;
}

static void colorin_persist_mixed(PresetBundle& pb, size_t num_physical)
{
    const std::string serialized = pb.mixed_filaments.serialize_custom_entries();
    if (ConfigOptionString* opt = pb.project_config.option<ConfigOptionString>("mixed_filament_definitions"))
        opt->value = serialized;
    else
        pb.project_config.set_key_value("mixed_filament_definitions", new ConfigOptionString(serialized));
    if (auto* print_tab = wxGetApp().get_tab(Preset::TYPE_PRINT))
        print_tab->update_dirty();
    if (wxGetApp().mainframe)
        wxGetApp().mainframe->on_config_changed(&pb.project_config);
    colorin_after_mixed_change(num_physical);
}

void colorin_after_mixed_change(size_t num_physical)
{
    if (Plater* plater = wxGetApp().plater()) {
        plater->update_project_dirty_from_presets();
        plater->on_filament_count_change(num_physical);
    }
    colorin_mixed_sidebar_refresh();
}

void colorin_mixed_sidebar_create(wxWindow* parent, wxSizer* sizer, const wxColour& title_bg)
{
    if (g_colorin_menu != nullptr || parent == nullptr || sizer == nullptr)
        return;
    g_colorin_menu = new SidebarFilamentMenu(parent, title_bg);
    sizer->Add(g_colorin_menu, 0, wxEXPAND | wxALL, 0);
    g_colorin_menu->colorin_hide_physical_section();
    g_colorin_menu->update_title(_L("Full Spectrum mixed filaments"), "filament");
    g_colorin_menu->set_get_physical_filaments([]() { return colorin_physical_filaments(); });

    g_colorin_menu->set_on_edit_mixed([](int index, bool edit_by_color) {
        auto filaments = g_colorin_menu->get_physical_filaments();
        ColorinMixedFilamentDialog dlg(g_colorin_menu, ColorinMixedFilamentDialog::Action::Edit, filaments, index, edit_by_color);
        if (dlg.ShowModal() != wxID_OK)
            return;
        MixedFilamentDefinition updated_def = dlg.get_result();
        PresetBundle* preset_bundle = wxGetApp().preset_bundle;
        if (preset_bundle == nullptr)
            return;
        auto& mgr = preset_bundle->mixed_filaments;
        const size_t num_physical = filaments.size();
        std::vector<MixedFilamentDefinition> definitions = mgr.mixed_filament_definitions(num_physical);
        if (index < 0 || index >= int(definitions.size()))
            return;
        updated_def.identity   = definitions[index].identity;
        updated_def.source     = definitions[index].source;
        updated_def.visibility = definitions[index].visibility;
        std::vector<std::string> physical_colors;
        for (const auto& p_fil : filaments)
            physical_colors.push_back(p_fil.first);
        mgr.set_mixed_filament_definition(index, updated_def, physical_colors);
        colorin_persist_mixed(*preset_bundle, num_physical);
    });

    g_colorin_menu->set_on_delete_mixed([](int index) { colorin_delete_mixed_filament(size_t(index)); });
    // First fill once the main window exists (during start-up Bambu has no plater yet).
    g_colorin_menu->Bind(wxEVT_IDLE, [](wxIdleEvent& e) {
        e.Skip();
        if (g_colorin_menu == nullptr || wxGetApp().mainframe == nullptr || wxGetApp().plater() == nullptr)
            return;
        static bool done = false;
        if (done)
            return;
        done = true;
        colorin_mixed_sidebar_refresh();
    });
    colorin_mixed_sidebar_refresh();
}

void colorin_mixed_sidebar_refresh()
{
    if (g_colorin_menu == nullptr || wxGetApp().mainframe == nullptr || wxGetApp().plater() == nullptr)
        return;
    PresetBundle* preset_bundle = wxGetApp().preset_bundle;
    if (preset_bundle == nullptr)
        return;
    const size_t num_physical = preset_bundle->filament_presets.size();
    auto& mixed_mgr = preset_bundle->mixed_filaments;
    std::vector<std::string> colors;
    if (const ConfigOptionStrings* color_opt = preset_bundle->project_config.option<ConfigOptionStrings>("filament_colour"))
        colors = color_opt->values;
    // Orca builds the auto combinations (1+2, 1+3, ...) from the physical colours, then reloads the user's own entries.
    static std::vector<std::string> s_last_colors;
    static std::string              s_last_custom;
    std::string custom;
    if (const ConfigOptionString* opt = preset_bundle->project_config.option<ConfigOptionString>("mixed_filament_definitions"))
        custom = opt->value;
    // Another project was opened: its mixes replace the ones shown, also when the filament colours are the same.
    const bool other_project = custom != s_last_custom && custom != mixed_mgr.serialize_custom_entries();
    s_last_custom            = custom;
    if (colors != s_last_colors || other_project || mixed_mgr.mixed_filament_definitions(num_physical).empty()) {
        s_last_colors = colors;
        mixed_mgr.auto_generate(colors);
        mixed_mgr.clear_custom_entries();
        mixed_mgr.load_custom_entries(custom, colors);
    }
    mixed_mgr.refresh_display_colors(colors);
    if (s_guard_depth == 0)
        s_known = colorin_read_ids(mixed_mgr, colors, num_physical);
    std::vector<MixedFilamentDefinition> mixed_filaments = mixed_mgr.mixed_filament_definitions(num_physical);
    g_colorin_menu->colorin_refresh_mixed_only(mixed_filaments);
    g_colorin_menu->colorin_hide_physical_section();
    if (wxWindow* parent = g_colorin_menu->GetParent())
        parent->Layout();
}

void colorin_delete_mixed_filament(size_t mixed_index)
{
    PresetBundle* preset_bundle = wxGetApp().preset_bundle;
    if (preset_bundle == nullptr)
        return;
    auto& pb = *preset_bundle;
    const size_t num_physical = pb.filament_presets.size();
    auto& mgr = pb.mixed_filaments;
    std::vector<MixedFilamentDefinition> definitions = mgr.mixed_filament_definitions(num_physical);
    if (mixed_index >= definitions.size())
        return;

    auto canonical_pair = [](unsigned int a, unsigned int b) { return std::make_pair(std::min(a, b), std::max(a, b)); };
    auto& target = definitions[mixed_index];
    const MixedFilamentPrimaryPairView target_pair_view = target.recipe.blend.primary_pair_or();
    const std::pair<unsigned int, unsigned int> target_pair = canonical_pair(target_pair_view.component_a.id, target_pair_view.component_b.id);
    const bool valid_auto_pair = target_pair.first >= 1 && target_pair.second >= 1 && target_pair.first <= num_physical &&
                                 target_pair.second <= num_physical && target_pair.first != target_pair.second;

    if (target.source.kind == MixedFilamentSourceKind::Custom && target.source.origin_auto && valid_auto_pair) {
        bool tombstoned_existing_auto = false;
        for (size_t idx = 0; idx < definitions.size(); ++idx) {
            if (idx == mixed_index)
                continue;
            MixedFilamentDefinition& candidate = definitions[idx];
            if (candidate.source.kind == MixedFilamentSourceKind::Custom)
                continue;
            const MixedFilamentPrimaryPairView candidate_pair = candidate.recipe.blend.primary_pair_or();
            if (canonical_pair(candidate_pair.component_a.id, candidate_pair.component_b.id) != target_pair)
                continue;
            candidate.visibility.tombstoned = true;
            tombstoned_existing_auto        = true;
            break;
        }
        if (tombstoned_existing_auto) {
            definitions.erase(definitions.begin() + mixed_index);
        } else {
            target.recipe.kind              = MixedFilamentRecipeKind::WeightedBlend;
            target.recipe.blend.components  = {{MixedFilamentPhysicalRef{target_pair.first}, 50}, {MixedFilamentPhysicalRef{target_pair.second}, 50}};
            target.recipe.manual_pattern.reset();
            target.behavior.layer_cadence.component_a_layers = 1;
            target.behavior.layer_cadence.component_b_layers = 1;
            target.behavior.distribution    = MixedFilamentDistributionMode::Simple;
            target.source.kind              = MixedFilamentSourceKind::AutoGenerated;
            target.source.origin_auto       = true;
            target.visibility.tombstoned    = true;
        }
    } else if (target.source.kind == MixedFilamentSourceKind::Custom) {
        definitions.erase(definitions.begin() + mixed_index);
    } else {
        target.visibility.tombstoned = true;
    }

    std::vector<std::string> physical_colors;
    for (const auto& p_fil : colorin_physical_filaments())
        physical_colors.push_back(p_fil.first);
    mgr.set_mixed_filament_definitions(definitions, physical_colors);
    colorin_persist_mixed(pb, num_physical);
}

}} // namespace Slic3r::GUI
