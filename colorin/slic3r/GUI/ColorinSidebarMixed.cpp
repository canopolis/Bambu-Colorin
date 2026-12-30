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
#include <algorithm>

namespace Slic3r { namespace GUI {

static SidebarFilamentMenu* g_colorin_menu = nullptr;

// The id of a mix is its row after the physical filaments, so it moves when filaments are added or removed. These are
// the objects and parts which use a mix, with the identity of the mix (which never changes).
struct ColorinMixUse { size_t object; int volume; MixedFilamentStableId stable_id; };
static std::vector<ColorinMixUse> s_pending_uses;
static size_t                     s_last_num_physical = 0;

static std::vector<ColorinMixUse> colorin_collect_mix_uses(const MixedFilamentManager& manager, size_t num_physical)
{
    std::vector<ColorinMixUse> uses;
    if (num_physical == 0 || wxGetApp().plater() == nullptr)
        return uses;
    const std::vector<MixedFilamentDefinition> definitions = manager.mixed_filament_definitions(num_physical);
    std::vector<MixedFilamentStableId>         stable_ids; // by id - num_physical - 1
    for (unsigned int id = unsigned(num_physical) + 1; id <= unsigned(manager.total_filaments(num_physical)); ++id) {
        MixedFilamentStableId stable = 0;
        for (const MixedFilamentDefinition& definition : definitions) {
            const auto found = manager.filament_id_from_stable_id(definition.identity.stable_id, num_physical);
            if (found && *found == id) {
                stable = definition.identity.stable_id;
                break;
            }
        }
        stable_ids.emplace_back(stable);
    }
    const auto add = [&](const ModelConfigObject& config, size_t object, int volume) {
        const int id = config.has("extruder") ? config.extruder() : 0;
        if (id > int(num_physical) && size_t(id) - num_physical <= stable_ids.size() && stable_ids[size_t(id) - num_physical - 1] != 0)
            uses.push_back({object, volume, stable_ids[size_t(id) - num_physical - 1]});
    };
    const ModelObjectPtrs& objects = wxGetApp().plater()->model().objects;
    for (size_t object = 0; object < objects.size(); ++object) {
        add(objects[object]->config, object, -1);
        for (size_t volume = 0; volume < objects[object]->volumes.size(); ++volume)
            add(objects[object]->volumes[volume]->config, object, int(volume));
    }
    return uses;
}

static void colorin_restore_mix_uses(const std::vector<ColorinMixUse>& uses, const MixedFilamentManager& manager, size_t num_physical)
{
    if (uses.empty() || wxGetApp().plater() == nullptr)
        return;
    ModelObjectPtrs& objects = wxGetApp().plater()->model().objects;
    for (const ColorinMixUse& use : uses) {
        if (use.object >= objects.size() || use.volume >= int(objects[use.object]->volumes.size()))
            continue;
        const std::optional<unsigned int> id = manager.filament_id_from_stable_id(use.stable_id, num_physical);
        ModelConfigObject& config = use.volume < 0 ? objects[use.object]->config : objects[use.object]->volumes[size_t(use.volume)]->config;
        config.set_key_value("extruder", new ConfigOptionInt(id ? int(*id) : 1));
    }
    if (ObjectList* list = wxGetApp().obj_list())
        list->update_objects_list_filament_column(num_physical);
}

void colorin_mixed_before_filament_delete(size_t filament_id)
{
    PresetBundle* preset_bundle = wxGetApp().preset_bundle;
    if (preset_bundle == nullptr || filament_id >= s_last_num_physical)
        return;
    MixedFilamentManager& manager = preset_bundle->mixed_filaments;
    s_pending_uses = colorin_collect_mix_uses(manager, s_last_num_physical);
    manager.remove_physical_filament(unsigned(filament_id) + 1);
    preset_bundle->project_config.set_key_value("mixed_filament_definitions", new ConfigOptionString(manager.serialize_custom_entries()));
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
    std::vector<ColorinMixUse> uses;
    if (s_last_num_physical != num_physical)
        std::swap(uses, s_pending_uses);
    if (uses.empty() && !other_project && s_last_num_physical != 0 && s_last_num_physical != num_physical)
        uses = colorin_collect_mix_uses(mixed_mgr, s_last_num_physical);
    s_last_num_physical = num_physical;
    if (colors != s_last_colors || other_project || mixed_mgr.mixed_filament_definitions(num_physical).empty()) {
        s_last_colors = colors;
        mixed_mgr.auto_generate(colors);
        mixed_mgr.clear_custom_entries();
        mixed_mgr.load_custom_entries(custom, colors);
    }
    mixed_mgr.refresh_display_colors(colors);
    colorin_restore_mix_uses(uses, mixed_mgr, num_physical);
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
