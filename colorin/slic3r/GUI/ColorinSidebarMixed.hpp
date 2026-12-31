// Bambu Colorin: Snapmaker Orca FullSpectrum 0.9.18 mixed-filament table (SidebarFilamentMenu) inside Bambu's sidebar.
#pragma once
#include <cstddef>
#include <memory>
#include <vector>
#include <wx/string.h>
class wxBitmap;
class wxWindow;
class wxSizer;
class wxColour;
namespace Slic3r { namespace GUI {
// Creates Orca's filament menu below Bambu's filament panel (its physical part stays hidden: Bambu shows those).
void colorin_mixed_sidebar_create(wxWindow* parent, wxSizer* sizer, const wxColour& title_bg);
// Re-reads the mixed filament manager and redraws the table.
void colorin_mixed_sidebar_refresh();
// Alive while the filaments or the mixes change. Bambu cuts every id above its own filaments and the mixes are renumbered,
// so at the end each object, part, height range, painted face and image colour gets back the mix it was using
// (or the closest filament when its mix is gone). deleted_filament and replacement start at 0, -1 = none.
class ColorinMixGuard
{
public:
    explicit ColorinMixGuard(int deleted_filament = -1, int replacement = -1);
    ~ColorinMixGuard();
    ColorinMixGuard(const ColorinMixGuard&) = delete;
    ColorinMixGuard& operator=(const ColorinMixGuard&) = delete;
private:
    struct State;
    std::unique_ptr<State> m_state;
};
// After opening a project: images whose mixes are not in the file (builds before #100 did not save them) get them again from the
// project's filaments, as if the model had been imported with the same method. Without this they were printed with filament 1 only.
// Returns whether any image got new mixes.
bool colorin_recover_lost_mixes(const std::vector<size_t>& object_indices);
// The mixes as choices for an object: id (after the physical filaments), name and icon.
struct ColorinMixOption { int id; wxString name; wxBitmap* bitmap; };
std::vector<ColorinMixOption> colorin_mix_options();
// Icon of a mix for the object list; nullptr when the id is not a mix.
wxBitmap* colorin_mix_icon(int filament_id);
// Orca Sidebar::delete_mixed_filament (without Orca's "transfer to" step, which Bambu lacks).
void colorin_delete_mixed_filament(size_t mixed_index);
// After a mixed filament edit: Bambu refreshes its filament list, then the table is redrawn.
void colorin_after_mixed_change(size_t num_physical);
// Orca PresetBundle::update_mixed_filament_id_remap is not ported yet (no-op).
template<class... Args> inline void colorin_mixed_remap_noop(Args&&...) {}
}}
