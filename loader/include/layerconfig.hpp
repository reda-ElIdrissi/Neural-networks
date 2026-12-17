#pragma once
#include "ressourcetype.hpp"
#include <optional>

namespace LOADER{



    struct KernelConfig {

        unsigned long filters;


        unsigned long kernel_width;
        unsigned long kernel_height;
        unsigned long padding_height;
        unsigned long padding_width;
        unsigned long stride_width;
        unsigned long stride_height;
    };

    struct LayerConfig{
        SerializedLayerType type;
        SerializedActivationFunction function;

        unsigned long layer_size;
        unsigned long input_size;
        unsigned long output_size;
        std::optional<KernelConfig> kernel_config;
        unsigned long output_padding = 0;
    };


}
