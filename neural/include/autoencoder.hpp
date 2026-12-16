#pragma once
#include "network.hpp""
#include <vector>
#include "micrograd/include/value.hpp"
#include "networkbuilder.hpp"
namespace NEURAL{

    class AutoEncoder {
        private:
            Network model;
            unsigned id latent_space_layer_id;
        public:
            template<typename... Args>
            AutoEncoder(unsigned long _latent_space_layer_id, std::vector<double> _inputs, Shape shape, Args... args)
            std::vector<MICROGRAD::Value> encode();
            std::vector<MICROGRAD::Value> decode();
            void setLatentSpace(std::vector<MICROGRAD::Value> values);


    };
}
