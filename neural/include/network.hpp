#pragma once
#include <vector>
#include "layer.hpp"
namespace NEURAL{

    class Network{

        private:

            std::vector<Layer> layers;

            std::vector<MICROGRAD::Value> inputs;
        public:

            //nieme element de layer_sizes = taille de la nieme couche

            Network(std::vector<unsigned long> layer_sizes, std::vector<double> _inputs, std::vector<Activation> activations);

            void setInputs(std::vector<double> _inputs);

            const std::vector<MICROGRAD::Value>& getOutputs() const;

            std::vector<double> predict();

            inline unsigned long getDepth(){return layers.size();}

            std::vector<MICROGRAD::Value> parameters();
    };
}
