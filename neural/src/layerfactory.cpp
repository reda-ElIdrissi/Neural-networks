#include "layerfactory.hpp"
#include "include/layer.hpp"
namespace NEURAL{

    Layer LayerFactory::makeLayer(LayerConfig config){

        switch(config.type){
            case DENSE : return makeDenseLayer(config);
            case CONVOLUTION : return makeConvolutionLayer(config);
            default : throw std::invalid_argument("Invalid Layer Type!!!!!!!!!!!!!!!");
        }

    }

    Layer LayerFactory::makeConvolutionLayer(LayerConfig config){
        Layer l(config.input_size, 1, config.function, ConnectionConv2D(config.connection_config), config.width, config.height);
        l.setConfig(config.connection_config);
        return l;

    }

    Layer LayerFactory::makeDenseLayer(LayerConfig config){
        Layer l(config.input_size, config.layer_size, config.function, ConnectionDense{}, config.shape.width, config.shape.height);
        l.setConfig(config.connection_config);
        return l;
    }
}
