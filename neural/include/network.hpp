#pragma once
#include <vector>
#include "layer.hpp"
#include "layerfactory.hpp"
#include "layerconfig.hpp"

namespace NEURAL{

    class Network{

        using Iter = std::vector<double>::const_iterator;

        private:

            std::vector<Layer> layers;

            std::vector<MICROGRAD::Value> inputs;

            LayerFactory factory;

        public:

            //need NetworkFactory to manage layer construction en fonction de size de layer precedente(en iterant sur les configs par exemple)

            Network(std::vector<LayerConfig> configs, std::vector<double> _inputs);
            Network(std::vector<LayerConfig> configs, std::vector<MICROGRAD::Value> _inputs);

            void setInputs(Iter debut_input, Iter fin_input);

            const std::vector<MICROGRAD::Value>& getOutputs() const;

            const std::vector<MICROGRAD::Value>& getLayerOutputs(unsigned long layer_id);
            void setLayerOutputs(std::vector<double> values, unsigned long id);

            std::vector<double> predict();

            inline unsigned long getInputSize() const {return inputs.size();}

            inline unsigned long getOutputSize() const {return layers.back().getOutputSize();}

            inline unsigned long getDepth(){return layers.size();}

            std::vector<MICROGRAD::Value> parameters();
    };
}
