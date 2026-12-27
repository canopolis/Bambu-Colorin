// Bambu Colorin: Snapmaker Orca FullSpectrum 0.9.18 sidebar spacing (Plater.cpp), not in Bambu.
#pragma once
namespace Slic3r { namespace GUI {
class SidebarProps
{
public:
    static int TitlebarMargin() { return 8; }
    static int ContentMargin() { return 12; }
    static int IconSpacing() { return 10; }
    static int ElementSpacing() { return 5; }
};
}}
