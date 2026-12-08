#pragma once
#include <variant>
#include "micrograd/include/value.hpp"
#include "micrograd/include/neurone.hpp"

namespace NEURAL {

    struct Conv2DConfig{

        double WIDTH;
        double HEIGHT;

        unsigned long kernel_width;
        unsigned long kernel_height;
        unsigned long padding_height;
        unsigned long padding_width;
        unsigned long stride_width;
        unsigned long stride_height;
    };


    class ConnectionDense{
        public:
            void operator()(const std::vector<MICROGRAD::Value>& inputs, std::vector<MICROGRAD::Value>& outputs, const std::vector<Neurone>& neurones);
    };

    class ConnectionConv2D{
        double WIDTH;
        double HEIGHT;

        unsigned long kernel_width;
        unsigned long kernel_height;
        unsigned long padding_height;
        unsigned long padding_width;
        unsigned long stride_width;
        unsigned long stride_height;



        public:
            ConnectionConv2D(Conv2DConfig config) : kernel_width(config.kernel_width) ,kernel_height(config.kernel_height) ,padding_height(config.padding_height) ,padding_width(config.padding_width) , stride_width(config.stride_width) , stride_height(config.stride_height) {}
            void operator()(const std::vector<MICROGRAD::Value>& inputs, std::vector<MICROGRAD::Value>& outputs, const std::vector<Neurone>& neurones);
    };

    using ConnectionStrategy = std::variant<ConnectionDense, ConnectionConv2D>;


}
