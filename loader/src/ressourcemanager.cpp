#include "include/ressourcemanager.hpp"
#include <climits>
#include <type_traits>
#include <utility>
namespace LOADER{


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

    void RessourceManager::writeArray(std::fstream& file, const std::vector<T>& v){
        unsigned long size = static_cast<unsigned long>(v.size());
        write(file, size);

        if(!file.write(v.data(), size)) {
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

            res.shape;
            file.read(reinterpret_cast<char*>(&res.shape), sizeof(res.shape));

            unsigned long layer_number;
            file.read(reinterpret_cast<char*>(&layer_number), sizeof(layer_number));
            for(unsigned long j = 0; j < layer_number; j++){
                LayerConfig l_config;
                file.read(reinterpret_cast<char*>(&l_config), sizeof(l_config));

                if(l_config.type == SerializedLayerType::DENSE) {l_config.kernel_config = nullptr;res.layer_config.push_back(l_config); continue;}

                KernelConfig* k_config = new KernelConfig();
                file.read(reinterpret_cast<char*>(k_config), sizeof(KernelConfig));

                l_config.kernel_config = k_config;

                res.layer_config.push_back(l_config);



            }

            Ressources.push_back(std::move(res));


        }



    }


    void RessourceManager::save(NetworkRessource res){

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
        write(file, res.shape);
        write(file, static_cast<unsigned long> res.layer_config.size());
        for(auto& config : res.layer_config){
            write(file, config);
            if(config.type == SerializedLayerType::DENSE)continue;
            write(file, *config.kernel_config);
        }
        file.close();

        std::fstream file(manifest_path.string() + res.name, std::ios::binary | std::ios::in | std::ios::out );
        writeArray(file, parameters);
    }


}
