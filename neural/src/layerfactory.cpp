#include "layerfactory.hpp"
#include "layer.hpp"
namespace NEURAL{

    Layer LayerFactory::makeLayer(LayerConfig config){

        switch(config.type){
            case DENSE : return makeDenseLayer(config);
            case CONVOLUTION : return makeConvolutionLayer(config);
            case CONV_TRANSPOSE2D:
                return Layer(config.input_size, config.layer_size, config.function,
                             ConnectionConvTranspose2D(std::get<ConvTranspose2DConfig>(config.connection_config)));
            case POOLING : return makePoolingLayer(config);

            default : throw std::invalid_argument("Invalid Layer Type!!!!!!!!!!!!!!!");
        }

    }

    Layer LayerFactory::makeConvolutionLayer(LayerConfig config){
        const auto& conv = std::get<Conv2DConfig>(config.connection_config);
        return Layer(config.input_size, config.layer_size, config.function, ConnectionConv2D(conv));
    }

    Layer LayerFactory::makeDenseLayer(LayerConfig config){
        Layer l(config.input_size, config.layer_size, config.function, ConnectionDense{});
        l.setConnectionConfig( config.connection_config);
        return l;
    }

    Layer LayerFactory::makePoolingLayer(LayerConfig config){
        const auto& pool = std::get<AveragePooling2DConfig>(config.connection_config);
        return Layer(config.input_size, 0, config.function, ConnexionAveragePooling2D(pool));
    }
}
