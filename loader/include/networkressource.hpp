#pragma once
#include "layerconfig.hpp"
#include "neural/include/networkbuilder.hpp"
#include <filesystem>
#include <optional>
#include <string>
#include <vector>
namespace LOADER{



    struct NetworkRessource{
        std::string name;
        unsigned long version;
        
        std::filesystem::path weight_path;
        
        unsigned long input_size;
        NEURAL::Shape shape;

        std::vector<LayerConfig> layer_config;

        std::vector<double> parameters;
        std::optional<unsigned long> latent_layer;


    };
}
