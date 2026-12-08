#include "layerfactory.hpp"
#include "include/layer.hpp"
namespace NEURAL{
    Layer LayerFactory::makeLayer(LayerConfig config, double ratio){
        switch(config.type){
            case DENSE : return makeDenseLayer(config, ratio);
            case CONVOLUTION : return makeConvolutionLayer(config, ratio);
            default : throw std::invalid_argument("Invalid Layer Type!!!!!!!!!!!!!!!");
        }
    }

    Layer LayerFactory::makeConvolutionLayer(LayerConfig config, double ratio){
        return Layer(config.input_size, 1, config.function, config.connection, ratio);
    }

    Layer LayerFactory::makeDenseLayer(LayerConfig config, double ratio){
        return Layer(config.input_size, config.layer_size, config.function, config.connection, ratio);
    }
}
