#!/usr/bin/env python3
"""Bambu Colorin: nombre propio, .exe propio y carpeta de configuracion propia.

Uso: marca.py <carpeta de Bambu Studio>. Se aplica despues de copiar los cambios de colorin/.
Lo que se guarda en los archivos (3MF, G-code, nombre del .conf) sigue diciendo BambuStudio: la impresora y el
programa oficial lo leen y no debe cambiar.
"""
import os
import re
import sys

root = sys.argv[1]


def edit(path, changes):
    path = os.path.join(root, path)
    with open(path, encoding='utf-8', errors='surrogateescape', newline='') as f:
        text = f.read()
    crlf = '\r\n' in text  # en Windows git deja los archivos con CRLF
    text = text.replace('\r\n', '\n')
    for old, new, count in changes:
        if text.count(old) != count:
            sys.exit(f'marca.py: {path}: esperaba {count} y hay {text.count(old)}: {old}')
        text = text.replace(old, new)
    if crlf:
        text = text.replace('\n', '\r\n')
    with open(path, 'w', encoding='utf-8', errors='surrogateescape', newline='') as f:
        f.write(text)


# --- Nombre visible: Bambú Colorín (en UTF-8) ---
NAME = r'"Bamb\xC3\xBA Color\xC3\xADn"'
edit('src/libslic3r/libslic3r.h', [('#define SLIC3R_APP_FULL_NAME "Bambu Studio"', '#define SLIC3R_APP_FULL_NAME ' + NAME, 1)])

WIDE = 'wxString::FromUTF8(SLIC3R_APP_FULL_NAME)'
gui = os.path.join(root, 'src/slic3r/GUI')
for folder, _, files in os.walk(gui):
    for file in files:
        if not file.endswith('.cpp'):
            continue
        path = os.path.join(folder, file)
        with open(path, encoding='utf-8', errors='surrogateescape', newline='') as f:
            text = f.read()
        new = text.replace('wxString(SLIC3R_APP_FULL_NAME', 'wxString::FromUTF8(SLIC3R_APP_FULL_NAME')
        new = new.replace('wxString(SLIC3R_APP_NAME)', WIDE)
        new = re.sub(r'(wxString::Format\(.*?), SLIC3R_APP_(?:FULL_)?NAME\)', lambda m: m.group(1) + ', ' + WIDE + ')', new)
        if file in ('GUI_App.cpp', 'SysInfoDialog.cpp'):
            new = re.sub(r'(title = |wxID_ANY, )wxGetApp\(\)\.is_editor\(\) \? SLIC3R_APP_FULL_NAME : GCODEVIEWER_APP_NAME',
                         lambda m: m.group(1) + 'wxGetApp().is_editor() ? ' + WIDE + ' : wxString(GCODEVIEWER_APP_NAME)', new)
        if new != text:
            with open(path, 'w', encoding='utf-8', errors='surrogateescape', newline='') as f:
                f.write(new)

edit('src/slic3r/GUI/MainFrame.cpp', [('SetTitle(title + " - BambuStudio");', 'SetTitle(title + " - " + ' + WIDE + ');', 1)])
edit('src/slic3r/GUI/InstanceCheck.cpp', [('wndTextString.find(L"BambuStudio")', r'wndTextString.find(L"Bamb\u00FA Color\u00EDn")', 1)])
edit('src/slic3r/GUI/WebGuideDialog.cpp', [('wxID_ANY, "BambuStudio"', 'wxID_ANY, ' + WIDE, 1)])
edit('src/slic3r/GUI/WebUserLoginDialog.cpp', [('wxID_ANY, "BambuStudio"', 'wxID_ANY, ' + WIDE, 1)])
edit('src/slic3r/GUI/WebDownPluginDlg.cpp', [('wxID_ANY, "Bambu Studio"', 'wxID_ANY, ' + WIDE, 1)])
edit('src/slic3r/GUI/AboutDialog.cpp', [(
    '    text_list.push_back(_L("Bambu Studio is based on PrusaSlicer',
    '    text_list.push_back(' + WIDE + ' + wxString(" is a modified version of Bambu Studio by Bambu Lab, with the full-color engine of OrcaSlicer-FullSpectrum."));\n'
    '    text_list.push_back(_L("Bambu Studio is based on PrusaSlicer', 1)])

# --- Nombre del programa: BambuColorin.exe ---
edit('src/CMakeLists.txt', [('set_target_properties(BambuStudio_app_gui PROPERTIES OUTPUT_NAME "bambu-studio")',
                             'set_target_properties(BambuStudio_app_gui PROPERTIES OUTPUT_NAME "BambuColorin")', 1)])
edit('src/slic3r/Utils/Process.cpp', [('"bambu-studio.exe"', '"BambuColorin.exe"', 1)])
edit('src/slic3r/Utils/NetworkAgent.cpp', [('"bambu-studio.exe"', '"BambuColorin.exe"', 1)])  # los dos nombres miden 16 letras
edit('src/platform/msw/BambuStudio.rc.in', [
    ('VALUE "FileDescription", "@SLIC3R_APP_NAME@"', 'VALUE "FileDescription", "Bambu Colorin"', 1),
    ('VALUE "ProductName", "@SLIC3R_APP_NAME@"', 'VALUE "ProductName", "Bambu Colorin"', 1),
    ('"bambu-studio.exe"', '"BambuColorin.exe"', 1)])

# --- Carpeta de configuracion propia ---
edit('src/libslic3r/utils.cpp', [(r'"\\AppData\\Roaming\\BambuStudio\\user"', r'"\\AppData\\Roaming\\BambuColorin\\user"', 1)])
COPY = r'''// Bambu Colorin: its own settings folder, so nothing is mixed with the official Bambu Studio. The first time it starts with
// what the official one already has (printers, profiles, network plug-in); the official folder is only read.
static void colorin_first_settings(const boost::filesystem::path &target)
{
    namespace fs = boost::filesystem;
    const fs::path source = target.parent_path() / SLIC3R_APP_KEY;
    const char    *conf   = SLIC3R_APP_KEY ".conf";
    boost::system::error_code ec;
    if (source == target || fs::exists(target / conf, ec) || !fs::exists(source / conf, ec))
        return;
    const auto copy_file = [](const fs::path &from, const fs::path &to) {
        boost::system::error_code error;
        if (!fs::exists(to, error))
            fs::copy_file(from, to, error);
    };
    std::vector<fs::path> files;
    for (fs::directory_iterator it(source, ec), end; !ec && it != end; it.increment(ec)) {
        boost::system::error_code error;
        if (fs::is_regular_file(it->path(), error)) {
            files.emplace_back(it->path());
            continue;
        }
        if (!fs::is_directory(it->path(), error) || it->path().filename() == "log")
            continue;
        fs::create_directories(target / it->path().filename(), error);
        for (fs::recursive_directory_iterator sub(it->path(), error), last; !error && sub != last; sub.increment(error)) {
            boost::system::error_code item;
            const fs::path            to = target / fs::relative(sub->path(), source, item);
            if (item)
                continue;
            if (fs::is_directory(sub->path(), item))
                fs::create_directories(to, item);
            else if (fs::is_regular_file(sub->path(), item))
                copy_file(sub->path(), to);
        }
    }
    // The main settings file goes last: if the copy is interrupted, the next start does it again.
    for (const fs::path &file : files)
        if (file.filename() != conf)
            copy_file(file, target / file.filename());
    copy_file(source / conf, target / conf);
}

void GUI_App::init_app_config()
{'''
edit('src/slic3r/GUI/GUI_App.cpp', [
    ('void GUI_App::init_app_config()\n{', COPY, 1),
    ('\n    SetAppName(SLIC3R_APP_KEY);', '\n    SetAppName("BambuColorin");', 1),
    ('                boost::filesystem::create_directories(log_dir_path);\n            set_data_dir(data_dir);',
     '                boost::filesystem::create_directories(log_dir_path);\n            colorin_first_settings(data_dir_path);\n            set_data_dir(data_dir);', 1),
    # Abrir archivos con doble clic: registro propio, sin tocar el del programa oficial.
    ('L" Bambu.Studio.1"', 'L" Bambu.Colorin.1"', 3),
    ('std::wstring prog_desc = L"BambuStudio";', 'std::wstring prog_desc = L"BambuColorin";', 2),
    ('                    "BambuStudio", wxICON_QUESTION | wxYES_NO);', '                    ' + WIDE + ', wxICON_QUESTION | wxYES_NO);', 1),
    # El aviso automatico de version nueva ofreceria instalar el Bambu Studio oficial, sin Colorin.
    ('            this->check_new_version();', '            // this->check_new_version();', 1)])
# --- Cuadro de resultados: el gasto separado (piezas, purga y torre) sale abierto siempre, sin pulsar "Details" ---
edit('src/slic3r/GUI/GCodeRenderer/BaseRenderer.hpp', [('bool m_color_print_detail{ false };', 'bool m_color_print_detail{ true };', 1)])

print('marca.py: listo')
