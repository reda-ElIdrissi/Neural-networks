#pragma once
#include "connectionstrategy.hpp"
#include "layer.hpp"
namespace NEURAL{
    enum LayerType{
        CONVOLUTION,
        DENSE,
        PLACEHOLDER
    };

    class tanhActivFunc{
        public:
            MICROGRAD::Value operator()(const MICROGRAD::Value& rhs) const;
    };

    class GeLUActivFunc{
        public:
            MICROGRAD::Value operator()(const MICROGRAD::Value& rhs) const;
    };

    using Activation = std::variant<tanhActivFunc, GeLUActivFunc>;





    struct LayerConfig{

        unsigned long layer_size;
        unsigned long input_size; //channels*kernel size^2 if convolution
        unsigned long output_size;
        Activation function;
        LayerType type;
        ConnectionConfig connection_config;

    };

    inline  MICROGRAD::Value tanhActivFunc::operator()(const MICROGRAD::Value& rhs) const{
        return rhs.tanh();
    }

    inline  MICROGRAD::Value GeLUActivFunc::operator()(const MICROGRAD::Value& rhs) const{
        return rhs.GeLU();
    }
}
