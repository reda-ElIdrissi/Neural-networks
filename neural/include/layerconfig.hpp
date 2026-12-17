#pragma once
#include "connectionstrategy.hpp"
namespace NEURAL{
    enum LayerType{
        CONVOLUTION,
        DENSE,
        POOLING,
        PLACEHOLDER,
        CONV_TRANSPOSE2D
    };

    class tanhActivFunc{
        public:
            MICROGRAD::Value operator()(const MICROGRAD::Value& rhs) const;
    };

    class GeLUActivFunc{
        public:
            MICROGRAD::Value operator()(const MICROGRAD::Value& rhs) const;
    };

    class SoftMaxActivFunc{
        std::vector<MICROGRAD::Value> outputs;

        public:
            SoftMaxActivFunc() = default;
            void setOutputs(std::vector<MICROGRAD::Value> _outputs) {outputs = _outputs;}
            MICROGRAD::Value operator()(const MICROGRAD::Value& rhs) const;
    };

    using Activation = std::variant<tanhActivFunc, GeLUActivFunc, SoftMaxActivFunc>;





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

    inline  MICROGRAD::Value SoftMaxActivFunc::operator()(const MICROGRAD::Value& rhs) const{
        if(!outputs.size()){throw std::invalid_argument( "softmax's input is empty!!!!!!!!!!!!!!" );}
        MICROGRAD::Value s  = outputs[0].Exp();
        // optimisation : manb9ach n3awd n7sb la somme kola merra alors que maktbdlch
        for(unsigned long i = 1 ; i < outputs.size(); i++){

            s = s + outputs[i].Exp();

        }

        return rhs.Exp() / s;
    }
}
