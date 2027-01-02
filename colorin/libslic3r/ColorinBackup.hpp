#ifndef slic3r_ColorinBackup_hpp_
#define slic3r_ColorinBackup_hpp_

// Bambu Colorin: the automatic backup of Bambu Studio is written on the UI thread every few seconds, so the colours of the images (hundreds
// of MB) were left out of it and a project recovered after a crash came back without colour. Here every image is written once, by a thread
// of its own, next to the backup, and a small index says which volume has which image.

#include <string>

namespace Slic3r {

class Model;

namespace ColorinBackup {

// After the backup project of this folder was written. Returns at once.
void store(const std::string &folder, const Model &model);
// After the backup project of this folder was read. Returns how many volumes got their colours back.
size_t restore(const std::string &folder, Model &model);
// Before the folder is deleted: stops writing into it.
void forget(const std::string &folder);
// Waits until everything is written (tests).
void wait();

} // namespace ColorinBackup
} // namespace Slic3r

#endif
