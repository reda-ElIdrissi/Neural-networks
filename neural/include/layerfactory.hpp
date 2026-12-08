#pragma once
#include "layerconfig.hpp"
namespace NEURAL {

    class LayerFactory{
        private:

            Layer makeConvolutionLayer(LayerConfig config, double ratio);
            Layer makeDenseLayer(LayerConfig config, double ratio);
        public:

            Layer makeLayer(LayerConfig config, double ratio);
    };
}
