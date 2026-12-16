#pragma once
#include <vector>
#include "layer.hpp"
#include "layerfactory.hpp"
#include "layerconfig.hpp"

namespace NEURAL{

    class Network{

        using Iter = std::vector<double>::const_iterator;
        friend class AutoEncoder;

        private:

            std::vector<Layer> layers;

            std::vector<MICROGRAD::Value> inputs;

            LayerFactory factory;

            void setLayerOutputs(std::vector<MICROGRAD::Value> values, unsigned long id);

        public:

            //need NetworkFactory to manage layer construction en fonction de size de layer precedente(en iterant sur les configs par exemple)

            Network(std::vector<LayerConfig> configs, std::vector<double> _inputs);
            Network(Network&& other);

            void setInputs(Iter debut_input, Iter fin_input);

            const std::vector<MICROGRAD::Value>& getOutputs() const;

            const std::vector<MICROGRAD::Value>& getLayerOutputs(unsigned long layer_id);

            std::vector<double> predict();

            inline unsigned long getInputSize() const {return inputs.size();}

            inline unsigned long getOutputSize() const {return layers.back().getOutputSize();}

            inline unsigned long getDepth(){return layers.size();}

            std::vector<MICROGRAD::Value> parameters();
    };
}
