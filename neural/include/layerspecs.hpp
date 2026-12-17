#pragma once
#include "layerconfig.hpp"
#include <string>
#include <variant>
#include <vector>

namespace NEURAL {
    struct Shape{
        unsigned long channels;
        unsigned long width;
        unsigned long  height;

    };

    struct Conv2DSpec{
        unsigned long kernel_size;
        unsigned long padding = 0;
        unsigned long stride = 1;
        unsigned long filters;
        Activation function;
    };

    struct ConvTransSpec {
        unsigned long kernel_size;
        unsigned long padding = 0;
        unsigned long stride = 1;
        unsigned long filters;
        Activation function;
        unsigned long output_padding = 0;
    };

    struct AvPool2DSpec{
        unsigned long kernel_size;
        unsigned long padding = 0;
        unsigned long stride = 1;
        Activation function;
    };

    struct DenseSpec{
        unsigned long size;
        Activation function;
    };

    using SpecArgs = std::variant<
        std::monostate,
        NEURAL::DenseSpec,
        NEURAL::Conv2DSpec,
        NEURAL::AvPool2DSpec,
        NEURAL::ConvTransSpec
    >;

    struct ModelData{
        NEURAL::Shape shape;
        std::string name;
        unsigned long version;
        unsigned long input_size;
        std::vector<SpecArgs> layers;
    };
}
