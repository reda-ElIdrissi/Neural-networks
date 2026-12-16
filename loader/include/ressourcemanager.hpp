#pragma once
#include "networkressource.hpp"

namespace LOADER {
    class RessourceManager {
    public:
        void save(NetworkRessource res);
        NetworkRessource load(long id);
        std::vector<std::string> viewModels();
        void importModel(std::filesystem::path model_path);
    };
}
