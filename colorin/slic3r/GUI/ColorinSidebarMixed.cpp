// Bambu Colorin: Snapmaker Orca FullSpectrum 0.9.18 mixed-filament table inside Bambu's sidebar.
// Callback bodies copied from Orca Plater.cpp (Sidebar constructor, on_filaments_change, delete_mixed_filament).
#include "ColorinSidebarMixed.hpp"
#include "SidebarFilamentMenu.hpp"
#include "ColorinMixedFilamentDialog.hpp"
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
    std::vector<Object> objects;
};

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
                preset_bundle->mixed_filaments.remove_physical_filament(unsigned(id));
            preset_bundle->project_config.set_key_value("mixed_filament_definitions",
                new ConfigOptionString(preset_bundle->mixed_filaments.serialize_custom_entries()));
        }
    }
    if (deleted_filament >= 0 && size_t(deleted_filament) < s_known.num_physical) {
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

    const auto restore = [&new_id](ModelConfig& config, int old_extruder) {
        if (old_extruder > 0 && colorin_config_extruder(config) != new_id(old_extruder))
            config.set("extruder", new_id(old_extruder));
    };
    for (ModelObject* object : wxGetApp().plater()->model().objects) {
        const auto saved = std::find_if(m_state->objects.begin(), m_state->objects.end(), [object](const State::Object& o) { return o.id == object->id(); });
        if (saved == m_state->objects.end())
            continue;
        restore(object->config, saved->extruder);
        size_t range_index = 0;
        for (auto& range : object->layer_config_ranges)
            if (range_index < saved->ranges.size())
                restore(range.second, saved->ranges[range_index++]);
        for (ModelVolume* volume : object->volumes) {
            const auto part = std::find_if(saved->volumes.begin(), saved->volumes.end(), [volume](const State::Volume& v) { return v.id == volume->id(); });
            if (part == saved->volumes.end())
                continue;
            restore(volume->config, part->extruder);
            if (part->paint) {
                if (!volume->mmu_segmentation_facets.equals(*part->paint))
                    volume->mmu_segmentation_facets.assign(*part->paint);
                if (renumbered) {
                    EnforcerBlockerStateMap states;
                    for (size_t state = 0; state < states.size(); ++state)
                        states[state] = EnforcerBlockerType(state > 0 && state < new_ids.size() ? new_ids[state] : state);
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
            bool update = renumbered;
            for (const ImageMap::Zone& zone : image->zones)
                update |= std::any_of(zone.palette.begin(), zone.palette.end(), lost);
            if (!update)
                continue;
            ImageMap::VolumeData data = *image;
            for (ImageMap::Zone& zone : data.zones)
                for (ImageMap::PaletteEntry& entry : zone.palette) {
                    if (lost(entry)) {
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
