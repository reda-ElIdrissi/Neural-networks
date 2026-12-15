#pragma once
#include "layerconfig.hpp"
#include "neural/include/networkbuilder.hpp"
#include <filesystem>
#include <string>
#include <vector>
namespace LOADER{



    struct NetworkRessource{
        std::string name;
        unsigned long version;
        std::filesystem::path weight_path;
        NEURAL::Shape shape;

        std::vector<LayerConfig> layer_config;

        std::vector<double> parameters;


    };
}
