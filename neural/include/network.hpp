#pragma once
#include <vector>
#include "layer.hpp"
namespace NEURAL{

    class Network{
        using Iter = std::vector<double>::const_iterator;

        private:

            std::vector<Layer> layers;

            double ratio;

            std::vector<MICROGRAD::Value> inputs;
        public:

            //nieme element de layer_sizes = taille de la nieme couche

            Network(std::vector<unsigned long> layer_sizes, std::vector<double> _inputs, std::vector<Activation> activations, double _ratio);

            void setInputs(Iter debut_input, Iter fin_input);

            const std::vector<MICROGRAD::Value>& getOutputs() const;

            std::vector<double> predict();

            inline unsigned long getInputSize() const {return inputs.size();}

            inline unsigned long getOutputSize() const {return layers.back().getOutputSize();}

            inline unsigned long getDepth(){return layers.size();}

            std::vector<MICROGRAD::Value> parameters();
    };
}
