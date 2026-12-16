#include "include/ressourcemanager.hpp"
#include <climits>
#include <type_traits>
#include <utility>

namespace LOADER{
    namespace {
        // Keep the original manifest layout, including the former pointer slot.
        struct LayerRecord {
            SerializedLayerType type;
            SerializedActivationFunction function;
            unsigned long layer_size;
            unsigned long input_size;
            unsigned long output_size;
            std::uintptr_t reserved;
        };
    }


    std::string RessourceManager::readString(std::ifstream& file){
        unsigned long string_size;
        file.read(reinterpret_cast<char*>(&string_size), sizeof(string_size));

        std::string _string(string_size, '\0');
        if (!file.read(_string.data(), string_size)) {
            throw std::runtime_error("Failed to read model name!!!");
        }
        return _string;
    }

    void RessourceManager::writeString(std::fstream& file,const std::string& _string){
        if (_string.size() > ULONG_MAX) {
                throw std::length_error("String too large");
            }
        unsigned long size = static_cast<unsigned long>(_string.size());
        write(file, size);

        if(!file.write(_string.data(), size)) {
             throw std::runtime_error("Failed to save string");
        }


    }

    template <typename T>
    void RessourceManager::write(std::fstream& file, const T& w) {
        static_assert(!std::is_pointer_v<T>);

        if (!file.write(reinterpret_cast<const char*>(&w), sizeof(T))) {
            throw std::runtime_error("Failed to write binary data");
        }
    }

    template <typename T>
    void RessourceManager::writeArray(std::fstream& file, const std::vector<T>& v){
        unsigned long size = static_cast<unsigned long>(v.size());
        write(file, size);

        if(!file.write(reinterpret_cast<const char*>(v.data()), size * sizeof(T))) {
             throw std::runtime_error("Failed to save array");
        }
    }

    RessourceManager::RessourceManager() {
        std::ifstream file(manifest_path, std::ios::binary);

        if (!file) {
            throw std::runtime_error("Failed open manifest");
        }

        unsigned long signature;

        file.read(reinterpret_cast<char*>(&signature), sizeof(signature));

        if (signature != format_signature){
            throw std::runtime_error("wrong file signature!!!!!!!");
        }

        unsigned long size;
        file.read(reinterpret_cast<char*>(&size), sizeof(size));

        for(unsigned long i = 0; i < size; i++ ){
            NetworkRessource res;

            res.name = readString(file);


            file.read(reinterpret_cast<char*>(&res.version), sizeof(res.version));

            res.weight_path = readString(file);

            file.read(reinterpret_cast<char*>(&res.input_size), sizeof(res.input_size));


            file.read(reinterpret_cast<char*>(&res.shape), sizeof(res.shape));

            unsigned long layer_number;
            file.read(reinterpret_cast<char*>(&layer_number), sizeof(layer_number));
            for(unsigned long j = 0; j < layer_number; j++){
                LayerRecord record{};
                if (!file.read(reinterpret_cast<char*>(&record), sizeof(record)))
                    throw std::runtime_error("Failed to read layer configuration");
                LayerConfig layer{record.type, record.function, record.layer_size,
                                  record.input_size, record.output_size, std::nullopt};
                if (layer.type != SerializedLayerType::DENSE) {
                    auto& kernel = layer.kernel_config.emplace();
                    if (!file.read(reinterpret_cast<char*>(&kernel), sizeof(kernel)))
                        throw std::runtime_error("Failed to read kernel configuration");
                }
                res.layer_config.push_back(layer);



            }

            Ressources.push_back(std::move(res));


        }



    }


    void RessourceManager::save(NetworkRessource res){
        for (const auto& layer : res.layer_config) {
            if (layer.type != SerializedLayerType::DENSE && !layer.kernel_config)
                throw std::invalid_argument("Missing kernel configuration");
        }

        std::fstream file(manifest_path, std::ios::binary | std::ios::in | std::ios::out );
        if (!file) {
            throw std::runtime_error("Failed to open manifest");
        }

        unsigned long size;

        file.seekg(sizeof(format_signature), std::ios::beg);
        if(!file.read(reinterpret_cast<char*>(&size), sizeof(size))) {
             throw std::runtime_error("Failed to read size");
        }

        file.seekp(sizeof(format_signature), std::ios::beg);
        size++;

        if (!file.write(reinterpret_cast<const char*>(&size), sizeof(size))) {
             throw std::runtime_error("Failed to update size");
        }

        file.seekp(0, std::ios::end);

        writeString(file, res.name);

        write(file, res.version);
        writeString(file, manifest_path.string() + res.name);
        write(file, res.input_size);
        write(file, res.shape);
        write(file, static_cast<unsigned long>(res.layer_config.size()));
        for(auto& config : res.layer_config){
            write(file, LayerRecord{config.type, config.function, config.layer_size,
                                    config.input_size, config.output_size, 0});
            if(config.type == SerializedLayerType::DENSE)continue;
            write(file, *config.kernel_config);
        }
        file.close();

        file.open(manifest_path.string() + res.name, std::ios::binary | std::ios::in | std::ios::out );
        writeArray(file, res.parameters);
    }


}
