#include "ColorinBackup.hpp"

#include "ImageMap/VolumeData.hpp"
#include "Model.hpp"

#include <atomic>
#include <condition_variable>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <streambuf>
#include <thread>
#include <vector>

#include <boost/filesystem.hpp>
#include <boost/log/trivial.hpp>
#include <boost/nowide/fstream.hpp>

#include <cereal/archives/binary.hpp>
#include <cereal/types/array.hpp>
#include <cereal/types/string.hpp>
#include <cereal/types/vector.hpp>

namespace Slic3r::ColorinBackup {
namespace fs = boost::filesystem;
namespace {

constexpr const char *SUBFOLDER = "colorin";
constexpr const char *INDEX     = "index.bin";
constexpr const char *MAGIC     = "bambu-colorin-backup-1";

struct Entry
{
    uint64_t    fingerprint{0}; // of the mesh
    std::string file;           // empty: this volume has no image
    int         volume_filament{0};
    int         object_filament{0};

    template<class Archive> void serialize(Archive &ar) { ar(fingerprint, file, volume_filament, object_filament); }
};

struct Job
{
    std::string                                 folder;
    std::string                                 file;
    std::shared_ptr<const ImageMap::VolumeData> data;
};

// Lets forget() stop a file of hundreds of MB half way.
struct StoppableBuffer : std::streambuf
{
    std::streambuf          *out;
    const std::atomic<bool> &stop;
    StoppableBuffer(std::streambuf *out, const std::atomic<bool> &stop) : out(out), stop(stop) {}
    std::streamsize xsputn(const char *data, std::streamsize size) override
    {
        for (std::streamsize done = 0; done < size;) {
            if (stop)
                return done;
            const std::streamsize part = std::min<std::streamsize>(size - done, 4 * 1024 * 1024);
            if (out->sputn(data + done, part) != part)
                return done;
            done += part;
        }
        return size;
    }
    int overflow(int c) override { return stop ? traits_type::eof() : out->sputc(char(c)); }
};

class Writer
{
public:
    std::mutex              mutex;
    std::condition_variable changed;
    std::deque<Job>         jobs;
    std::string             running; // folder of the file being written
    std::atomic<bool>       stop{false};
    // Files of every folder, written or waiting. The weak pointer tells a new image at the address of an old one.
    std::map<std::string, std::map<const ImageMap::VolumeData *, std::pair<std::weak_ptr<const ImageMap::VolumeData>, std::string>>> known;
    size_t                  counter{0};
    bool                    started{false};

    // Never destroyed: the thread may still be busy when the program ends.
    static Writer &get()
    {
        static Writer *writer = new Writer;
        return *writer;
    }

    void run()
    {
        std::unique_lock<std::mutex> lock(mutex);
        for (;;) {
            changed.wait(lock, [this] { return !jobs.empty(); });
            Job job = std::move(jobs.front());
            jobs.pop_front();
            running = job.folder;
            stop    = false;
            lock.unlock();
            const bool ok = write(job);
            job.data.reset();
            lock.lock();
            running.clear();
            if (!ok) // tried again with the next backup
                for (auto &item : known[job.folder])
                    if (item.second.second == job.file) {
                        known[job.folder].erase(item.first);
                        break;
                    }
            changed.notify_all();
        }
    }

    bool write(const Job &job)
    {
        const fs::path            path = fs::path(job.folder) / SUBFOLDER / job.file;
        const fs::path            part = path.string() + ".part";
        boost::system::error_code ec;
        bool                      ok = false;
        try {
            boost::nowide::ofstream file(part.string(), std::ios::binary | std::ios::trunc);
            if (file) {
                StoppableBuffer buffer(file.rdbuf(), stop);
                std::ostream    stream(&buffer);
                cereal::BinaryOutputArchive archive(stream);
                archive(std::string(MAGIC), *job.data);
                file.flush();
                ok = bool(file) && !stop;
            }
        } catch (const std::exception &e) {
            ok = false;
            if (!stop)
                BOOST_LOG_TRIVIAL(warning) << "Bambu Colorin: the colours of the backup could not be written: " << e.what();
        }
        if (ok) {
            fs::rename(part, path, ec);
            ok = !ec;
        }
        if (!ok)
            fs::remove(part, ec);
        else
            BOOST_LOG_TRIVIAL(info) << "Bambu Colorin: colours of the backup written, " << job.file;
        return ok;
    }
};

// The same folder arrives with / and with \ from different places of the program.
std::string normalized(const std::string &folder) { return fs::path(folder).lexically_normal().make_preferred().string(); }

int filament_of(const ModelConfig &config) { return config.has("extruder") ? config.opt_int("extruder") : 0; }

} // namespace

void store(const std::string &folder_in, const Model &model)
{
    const std::string folder = normalized(folder_in);
    const fs::path            directory = fs::path(folder) / SUBFOLDER;
    boost::system::error_code ec;
    if (model.objects.empty()) {
        fs::remove(directory / INDEX, ec);
        return;
    }
    fs::create_directories(directory, ec);
    if (ec) {
        BOOST_LOG_TRIVIAL(warning) << "Bambu Colorin: no folder for the colours of the backup: " << ec.message();
        return;
    }

    Writer                      &writer = Writer::get();
    std::vector<Entry>           index;
    std::set<std::string>        used;
    std::unique_lock<std::mutex> lock(writer.mutex);
    auto                        &known = writer.known[folder];
    for (const ModelObject *object : model.objects)
        for (const ModelVolume *volume : object->volumes) {
            Entry entry;
            entry.volume_filament = filament_of(volume->config);
            entry.object_filament = filament_of(object->config);
            if (const std::shared_ptr<const ImageMap::VolumeData> data = volume->image_map_data(); data && !data->empty()) {
                entry.fingerprint = data->topology_fingerprint;
                auto it = known.find(data.get());
                if (it == known.end() || it->second.first.lock() != data) {
                    std::string name;
                    do
                        name = "image_" + std::to_string(++writer.counter) + ".bin";
                    while (fs::exists(directory / name, ec));
                    known[data.get()] = {data, name};
                    writer.jobs.push_back({folder, name, data});
                    entry.file = name;
                } else
                    entry.file = it->second.second;
                used.insert(entry.file);
            } else
                entry.fingerprint = ImageMap::topology_fingerprint(volume->mesh());
            index.emplace_back(std::move(entry));
        }
    // Images which are not in the project any more (they are written again if an undo brings them back).
    for (auto it = writer.jobs.begin(); it != writer.jobs.end();)
        it = it->folder == folder && used.count(it->file) == 0 ? writer.jobs.erase(it) : std::next(it);
    std::vector<std::string> old_files;
    for (auto it = known.begin(); it != known.end();)
        if (used.count(it->second.second) == 0) {
            old_files.emplace_back(it->second.second);
            it = known.erase(it);
        } else
            ++it;
    if (!writer.started) {
        writer.started = true;
        std::thread([&writer] { writer.run(); }).detach();
    }
    writer.changed.notify_all();
    lock.unlock();

    const fs::path path = directory / INDEX, part = path.string() + ".part";
    try {
        {
            boost::nowide::ofstream     file(part.string(), std::ios::binary | std::ios::trunc);
            cereal::BinaryOutputArchive archive(file);
            archive(std::string(MAGIC), index);
        }
        fs::rename(part, path, ec);
        if (ec)
            throw std::runtime_error(ec.message());
        for (const std::string &name : old_files)
            fs::remove(directory / name, ec);
    } catch (const std::exception &e) {
        BOOST_LOG_TRIVIAL(warning) << "Bambu Colorin: the index of the backup colours could not be written: " << e.what();
    }
}

size_t restore(const std::string &folder, Model &model)
{
    const fs::path            directory = fs::path(folder) / SUBFOLDER;
    boost::system::error_code ec;
    if (!fs::exists(directory / INDEX, ec))
        return 0;
    size_t restored = 0;
    try {
        std::vector<Entry> index;
        std::string        magic;
        {
            boost::nowide::ifstream    file((directory / INDEX).string(), std::ios::binary);
            cereal::BinaryInputArchive archive(file);
            archive(magic);
            if (magic != MAGIC)
                return 0;
            archive(index);
        }
        std::vector<bool>                                                  taken(index.size(), false);
        std::map<std::string, std::shared_ptr<const ImageMap::VolumeData>> images;
        for (ModelObject *object : model.objects)
            for (ModelVolume *volume : object->volumes) {
                const uint64_t fingerprint = ImageMap::topology_fingerprint(volume->mesh());
                size_t         i           = 0;
                while (i < index.size() && (taken[i] || index[i].fingerprint != fingerprint))
                    ++i;
                if (i == index.size())
                    continue;
                taken[i]           = true;
                const Entry &entry = index[i];
                // The reader turns the numbers of the mixes, which are above the ones of the filaments, into 1.
                if (entry.volume_filament > 0)
                    volume->config.set("extruder", entry.volume_filament);
                if (entry.object_filament > 0)
                    object->config.set("extruder", entry.object_filament);
                if (entry.file.empty())
                    continue;
                auto it = images.find(entry.file);
                if (it == images.end()) {
                    std::shared_ptr<const ImageMap::VolumeData> image;
                    const fs::path                              path = directory / entry.file;
                    if (fs::exists(path, ec))
                        try {
                            boost::nowide::ifstream    file(path.string(), std::ios::binary);
                            cereal::BinaryInputArchive archive(file);
                            ImageMap::VolumeData       data;
                            archive(magic);
                            if (magic == MAGIC) {
                                archive(data);
                                image = std::make_shared<const ImageMap::VolumeData>(std::move(data));
                            }
                        } catch (const std::exception &e) {
                            BOOST_LOG_TRIVIAL(warning) << "Bambu Colorin: " << entry.file << " of the backup is damaged: " << e.what();
                        }
                    it = images.emplace(entry.file, std::move(image)).first;
                }
                if (!it->second || !it->second->validate(volume->mesh()))
                    continue;
                volume->assign_image_map_data(it->second);
                ++restored;
            }
    } catch (const std::exception &e) {
        BOOST_LOG_TRIVIAL(warning) << "Bambu Colorin: the colours of the backup could not be read: " << e.what();
    }
    BOOST_LOG_TRIVIAL(info) << "Bambu Colorin: colours recovered from the backup for " << restored << " volumes";
    return restored;
}

void forget(const std::string &folder_in)
{
    const std::string            folder = normalized(folder_in);
    Writer                      &writer = Writer::get();
    std::unique_lock<std::mutex> lock(writer.mutex);
    for (auto it = writer.jobs.begin(); it != writer.jobs.end();)
        it = it->folder == folder ? writer.jobs.erase(it) : std::next(it);
    writer.known.erase(folder);
    if (writer.running == folder) {
        writer.stop = true;
        writer.changed.wait(lock, [&] { return writer.running != folder; });
        writer.known.erase(folder);
    }
}

void wait()
{
    Writer                      &writer = Writer::get();
    std::unique_lock<std::mutex> lock(writer.mutex);
    writer.changed.wait(lock, [&] { return writer.jobs.empty() && writer.running.empty(); });
}

} // namespace Slic3r::ColorinBackup
