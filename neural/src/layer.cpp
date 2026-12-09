#include "neural/include/layer.hpp"
#include <cmath>

namespace NEURAL {


    //if convolution layer, input size = kernel size et output size = (input + 2padding - kernel_size)/stride
    Layer::Layer(unsigned long input_size, unsigned long layer_size, Activation strategy, ConnectionStrategy strat, unsigned long width, unsigned long height) : activation_strategy(strategy), connection_strat(strat),WIDTH(width), HEIGHT(height) {

        for(unsigned long i = 0; i < layer_size; i++){

            neurones.push_back(Neurone(input_size, layer_size));

        }
    }


    void Layer::connect(const std::vector<MICROGRAD::Value>& inputs) {

        outputs.clear();

        std::visit([&](const auto& strategy){
            strategy(inputs, outputs, neurones);
        },connection_strat);

        std::visit([&](const auto& strategy) {
            for (auto& output : outputs) {
                output = strategy(output);
            }
        }, activation_strategy);
    }

    void Layer::setConnectionConfig(ConnectionConfig _config){


        std::visit([&_config](ConnectionStrategy& strat){
            
            using Config = typename std::remove_reference_t<decltype(strat)>::Config;
            const auto* cfg = std::get_if<Config>(&_config);
                   if (!cfg) {
                       throw std::invalid_argument("Configuration incompatible pour cette connexion");
                   }
                   strat.setConfig(*cfg);
               }, strat);
    }


    const std::vector<MICROGRAD::Value>& Layer::getOutputs() const{
        return outputs;
    }

    std::vector<MICROGRAD::Value> Layer::parameters(){
        std::vector<MICROGRAD::Value> param;

        for(unsigned long i = 0; i < neurones.size(); i++){
            std::vector<MICROGRAD::Value> n = neurones[i].parameters();
            param.insert(param.end(), n.begin(), n.end());
        }

        return param;
    }
}
