#include "neural/include/layer.hpp"
#include <cmath>
#include <type_traits>

namespace NEURAL {


    //if convolution layer, input size = kernel size et output size = (input + 2padding - kernel_size)/stride
    Layer::Layer(unsigned long input_size, unsigned long layer_size, Activation strategy, ConnectionStrategy strat) : activation_strategy(strategy), connection_strat(strat){

        for(unsigned long i = 0; i < layer_size; i++){

            neurones.push_back(Neurone(input_size, layer_size));

        }
    }


    void Layer::connect(const std::vector<MICROGRAD::Value>& inputs) {

        outputs.clear();

        std::visit([&](const auto& strategy){
            strategy(inputs, outputs, neurones);
        },connection_strat);

        auto* softmax = std::get_if<SoftMaxActivFunc>(&activation_strategy);
        if (softmax) {
            softmax->setOutputs(outputs);
        }

        std::visit([&](const auto& strategy) {

            for (auto& output : outputs) {
                output = strategy(output);
            }
        }, activation_strategy);
    }

    void Layer::setConnectionConfig(ConnectionConfig _config){


        std::visit([&_config](auto& strat){
            using Config = typename std::remove_reference_t<decltype(strat)>::Config;
            const auto* cfg = std::get_if<Config>(&_config);
            if (!cfg) {
                throw std::invalid_argument("Configuration incompatible pour cette connexion");
            }
            strat.setConfig(*cfg);
        }, connection_strat);
    }


    const std::vector<MICROGRAD::Value>& Layer::getOutputs() const{
        return outputs;
    }

    void Layer::setOutputs(std::vector<MICROGRAD::Value> values){
        for (unsigned long i = 0; i < values.size(); i++){
            outputs[i](values);
        }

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
