#pragma once
#include "network.hpp"
#include <vector>
#include "micrograd/include/value.hpp"
#include "networkbuilder.hpp"
namespace NEURAL{

    class AutoEncoder {
        private:
            Network model;
            unsigned long latent_space_layer_id;
        public:
            template<typename... Args>
            AutoEncoder(unsigned long _latent_space_layer_id, std::vector<double> _inputs, Shape shape, Args... args): model(NetworkBuilder::make(_inputs,  shape, args...)), latent_space_layer_id(_latent_space_layer_id<model.getOutputSize()?_latent_space_layer_id:throw std::invalid_argument("Unexpected latent space id !!!!!!!!")) {}
            std::vector<MICROGRAD::Value> encode();
            std::vector<MICROGRAD::Value> decode();
            void setLatentSpace(std::vector<double> values);


    };
}
