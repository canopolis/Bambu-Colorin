// Bambu Colorin: Snapmaker Orca FullSpectrum 0.9.18 Format/Assimp, renamed to live next to Bambu AssimpImport.
#ifndef slic3r_Format_ColorinAssimp_hpp_
#define slic3r_Format_ColorinAssimp_hpp_

#include "ColorinOBJ.hpp"

#include <string>

namespace Slic3r {

class Model;

// Formats routed through Assimp because they may carry UV textures, vertex
// colours, or material colours into the shared image-map workflow.
bool colorin_is_assimp_color_mesh_file(const std::string& path);

bool colorin_load_assimp_color_mesh(const char*                  path,
                            Model*                       model,
                            ColorinObjInfo&                     color_info,
                            std::string&                 message,
                            const char*                  object_name = nullptr,
                            const ObjImageMapProgressFn& progress_fn = {});

} // namespace Slic3r

#endif // slic3r_Format_ColorinAssimp_hpp_
