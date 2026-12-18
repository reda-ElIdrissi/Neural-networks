#include "include/ressourcemanager.hpp"
#include <algorithm>
#include <cerrno>
#include <climits>
#include <cstdio>
#include <fstream>
#include <limits>
#include <mutex>
#include <set>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace LOADER {
namespace {
    namespace fs = std::filesystem;
    const fs::path directory = "data/models";
    const fs::path manifest = directory / "manifest.ai";
    constexpr unsigned long signature = 6767;
    // Only this exact tag in the reserved field marks the last encoder layer.
    constexpr std::uintptr_t latentTag = 0x4C41544Eu;
    std::mutex storageMutex;

    // Preserve the original manifest layout, including the former pointer slot.
    struct LayerRecord {
        SerializedLayerType type;
        SerializedActivationFunction function;
        unsigned long layer_size;
        unsigned long input_size;
        unsigned long output_size;
        std::uintptr_t reserved;
    };

    unsigned long checkedSize(std::size_t size) {
        if (size > ULONG_MAX)
            throw std::length_error("Model exceeds binary format size limit");
        return static_cast<unsigned long>(size);
    }

    template<class T>
    void write(std::ostream& file, const T& value) {
        static_assert(std::is_trivially_copyable_v<T> && !std::is_pointer_v<T>);
        file.write(reinterpret_cast<const char*>(&value), sizeof(T));
    }

    template<class T>
    T read(std::istream& file) {
        static_assert(std::is_trivially_copyable_v<T> && !std::is_pointer_v<T>);
        T value{};
        if (!file.read(reinterpret_cast<char*>(&value), sizeof(T)))
            throw std::runtime_error("Incomplete model data");
        return value;
    }

    void writeString(std::ostream& file, const std::string& value) {
        write(file, checkedSize(value.size()));
        file.write(value.data(), value.size());
    }

    std::string readString(std::istream& file, std::uintmax_t fileSize) {
        const auto length = read<unsigned long>(file);
        const auto offset = static_cast<std::streamoff>(file.tellg());
        if (offset < 0 || static_cast<std::uintmax_t>(offset) > fileSize ||
            length > fileSize - offset)
            throw std::runtime_error("Invalid string length in manifest");
        std::string value(length, '\0');
        if (!file.read(value.data(), length))
            throw std::runtime_error("Incomplete string in manifest");
        return value;
    }

    std::vector<NetworkRessource> readManifest(const fs::path& path) {
        if (!fs::exists(path)) return {};
        const auto fileSize = fs::file_size(path);
        if (!fileSize) return {};
        std::ifstream file(path, std::ios::binary);
        if (read<unsigned long>(file) != signature)
            throw std::runtime_error("Invalid manifest signature");

        std::vector<NetworkRessource> entries;
        const auto count = read<unsigned long>(file);
        for (unsigned long i = 0; i < count; ++i) {
            NetworkRessource res{};
            res.name = readString(file, fileSize);
            res.version = read<unsigned long>(file);
            res.weight_path = readString(file, fileSize);
            res.input_size = read<unsigned long>(file);
            res.shape = read<NEURAL::Shape>(file);
            const auto layers = read<unsigned long>(file);
            for (unsigned long j = 0; j < layers; ++j) {
                const auto record = read<LayerRecord>(file);
                if (record.reserved == latentTag) {
                    if (res.latent_layer || j + 1 == layers)
                        throw std::runtime_error("Invalid latent layer in manifest");
                    res.latent_layer = j;
                }
                LayerConfig layer{record.type, record.function, record.layer_size,
                                  record.input_size, record.output_size, std::nullopt};
                if (record.type != SerializedLayerType::DENSE)
                    layer.kernel_config = read<KernelConfig>(file);
                if (record.type == SerializedLayerType::CONV_TRANSPOSE2D)
                    layer.output_padding = read<unsigned long>(file);
                res.layer_config.push_back(layer);
            }
            entries.push_back(std::move(res));
        }
        if (file.peek() != std::char_traits<char>::eof())
            throw std::runtime_error("Unexpected trailing data in manifest");
        return entries;
    }

    void writeManifest(const fs::path& path, const std::vector<NetworkRessource>& entries) {
        std::ofstream file;
        file.exceptions(std::ios::failbit | std::ios::badbit);
        file.open(path, std::ios::binary | std::ios::trunc);
        write(file, signature);
        write(file, checkedSize(entries.size()));
        for (const auto& res : entries) {
            writeString(file, res.name);
            write(file, res.version);
            writeString(file, res.weight_path.string());
            write(file, res.input_size);
            write(file, res.shape);
            write(file, checkedSize(res.layer_config.size()));
            for (std::size_t i = 0; i < res.layer_config.size(); ++i) {
                const auto& layer = res.layer_config[i];
                write(file, LayerRecord{layer.type, layer.function, layer.layer_size,
                                        layer.input_size, layer.output_size,
                                        res.latent_layer == i ? latentTag : 0});
                if (layer.type != SerializedLayerType::DENSE)
                    write(file, layer.kernel_config.value());
                if (layer.type == SerializedLayerType::CONV_TRANSPOSE2D)
                    write(file, layer.output_padding);
            }
        }
        file.close();
    }

    unsigned long parameterCount(const NetworkRessource& res) {
        unsigned long count = 0;
        for (const auto& layer : res.layer_config) {
            if (layer.type != SerializedLayerType::DENSE && !layer.kernel_config)
                throw std::invalid_argument("Missing kernel configuration");
            if (layer.type == SerializedLayerType::AVERAGE_POOLING) continue;
            // One bias per neuron or convolution filter.
            if (layer.input_size == ULONG_MAX ||
                layer.layer_size > (ULONG_MAX - count) / (layer.input_size + 1))
                throw std::length_error("Too many model parameters");
            count += layer.layer_size * (layer.input_size + 1);
        }
        return count;
    }

    fs::path writeWeights(const std::vector<NetworkRessource>& entries,
                          const std::vector<double>& parameters) {
        // A missing file still belongs to its original model id.
        std::set<fs::path> reserved;
        for (const auto& entry : entries)
            reserved.insert(entry.weight_path.filename());

        const auto count = checkedSize(parameters.size());
        for (auto index = entries.size(); ; ++index) {
            const auto path = directory / ("weights-" + std::to_string(index) + ".bin");
            if (reserved.count(path.filename()) || fs::exists(path)) continue;

            // Exclusive creation also covers a file appearing after the existence check.
            std::FILE* file = std::fopen(path.string().c_str(), "wbx");
            if (!file) {
                if (errno == EEXIST) continue;
                throw std::runtime_error("Cannot create weights: " + path.string());
            }
            const bool written = std::fwrite(&count, sizeof(count), 1, file) == 1 &&
                (count == 0 || std::fwrite(parameters.data(), sizeof(double), count, file) == count);
            if (std::fclose(file) != 0 || !written) {
                std::error_code ignored;
                fs::remove(path, ignored);
                throw std::runtime_error("Failed to write weights: " + path.string());
            }
            return path;
        }
    }

    void readWeights(NetworkRessource& res) {
        std::ifstream file(res.weight_path, std::ios::binary);
        if (!file)
            throw std::runtime_error("Cannot open weights: " + res.weight_path.string());
        const auto count = read<unsigned long>(file);
        const auto bytes = fs::file_size(res.weight_path) - sizeof(count);
        if (count != parameterCount(res) || bytes % sizeof(double) ||
            bytes / sizeof(double) != count || bytes > std::numeric_limits<std::streamsize>::max())
            throw std::runtime_error("Weight count or file length does not match the model");
        res.parameters.resize(count);
        if (count && !file.read(reinterpret_cast<char*>(res.parameters.data()), static_cast<std::streamsize>(bytes)))
            throw std::runtime_error("Incomplete model weights");
    }
}

void RessourceManager::save(NetworkRessource res) {
    if (res.latent_layer && (res.layer_config.size() < 2 ||
                             *res.latent_layer >= res.layer_config.size() - 1))
        throw std::invalid_argument("Invalid latent layer");
    if (parameterCount(res) != res.parameters.size())
        throw std::invalid_argument("Parameter count does not match the model");

    std::lock_guard<std::mutex> lock(storageMutex);
    fs::create_directories(directory);
    const auto staging = directory / ".saving";
    const auto temporary = staging / "manifest.ai";
    fs::path published;
    if (!fs::create_directory(staging))
        throw std::runtime_error("Model save already in progress");
    try {
        auto entries = readManifest(manifest);
        published = writeWeights(entries, res.parameters);
        res.weight_path = published;
        entries.push_back(std::move(res));
        writeManifest(temporary, entries);
        // Publish the count and its record together, once the weights are available.
        fs::rename(temporary, manifest);
    } catch (...) {
        std::error_code ignored;
        if (!published.empty()) fs::remove(published, ignored);
        fs::remove(temporary, ignored);
        fs::remove(staging, ignored);
        throw;
    }
    std::error_code ignored;
    fs::remove(staging, ignored);
}

NetworkRessource RessourceManager::load(long id) {
    std::lock_guard<std::mutex> lock(storageMutex);
    auto entries = readManifest(manifest);
    if (id < 0 || static_cast<std::size_t>(id) >= entries.size())
        throw std::out_of_range("Unknown model id");
    auto res = std::move(entries[id]);
    readWeights(res);
    return res;
}

std::vector<std::string> RessourceManager::viewModels() {
    std::lock_guard<std::mutex> lock(storageMutex);
    std::vector<std::string> names;
    for (const auto& res : readManifest(manifest))
        names.push_back(res.name);
    return names;
}

void RessourceManager::importModel(std::filesystem::path model_path) {
    auto entries = readManifest(model_path.parent_path() / "manifest.ai");
    auto entry = std::find_if(entries.begin(), entries.end(), [&](const auto& res) {
        return res.weight_path.filename() == model_path.filename();
    });
    if (entry == entries.end())
        throw std::invalid_argument("No matching model in the adjacent manifest.ai");
    entry->weight_path = std::move(model_path);
    readWeights(*entry);
    save(std::move(*entry));
}
}
