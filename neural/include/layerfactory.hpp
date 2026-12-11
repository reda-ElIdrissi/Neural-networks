#pragma once
#include "layer.hpp"
#include "layerconfig.hpp"
namespace NEURAL {

    class LayerFactory{
        private:

            Layer makeConvolutionLayer(LayerConfig config);
            Layer makeDenseLayer(LayerConfig config);
            Layer makePoolingLayer(LayerConfig config);
        public:

            Layer makeLayer(LayerConfig config);
    };
}
