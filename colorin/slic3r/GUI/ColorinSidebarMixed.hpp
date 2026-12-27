// Bambu Colorin: Snapmaker Orca FullSpectrum 0.9.18 mixed-filament table (SidebarFilamentMenu) inside Bambu's sidebar.
#pragma once
#include <cstddef>
class wxWindow;
class wxSizer;
class wxColour;
namespace Slic3r { namespace GUI {
// Creates Orca's filament menu below Bambu's filament panel (its physical part stays hidden: Bambu shows those).
void colorin_mixed_sidebar_create(wxWindow* parent, wxSizer* sizer, const wxColour& title_bg);
// Re-reads the mixed filament manager and redraws the table.
void colorin_mixed_sidebar_refresh();
// Orca Sidebar::delete_mixed_filament (without Orca's "transfer to" step, which Bambu lacks).
void colorin_delete_mixed_filament(size_t mixed_index);
// After a mixed filament edit: Bambu refreshes its filament list, then the table is redrawn.
void colorin_after_mixed_change(size_t num_physical);
// Orca PresetBundle::update_mixed_filament_id_remap is not ported yet (no-op).
template<class... Args> inline void colorin_mixed_remap_noop(Args&&...) {}
}}
