#include "neural/include/layer.hpp"
#include <cmath>

namespace NEURAL {
    //if convolution layer, input size = kernel size et output size = (input + 2padding - kernel_size)/stride
    Layer::Layer(unsigned long input_size, unsigned long output_size, Activation strategy, ConnectionStrategy strat,double ratio) : activation_strategy(strategy), connection_strat(strat),WIDTH(std::sqrt(input_size*ratio)), HEIGHT(std::sqrt(input_size/ratio)) {

        for(unsigned long i = 0; i < output_size; i++){
            neurones.push_back(Neurone(input_size, output_size));
        }
    }

    void Layer::connect(const std::vector<MICROGRAD::Value>& inputs) {

        outputs.clear();

        std::visit([&](const auto& strategy){
            strategy(inputs, outputs, neurones);
        },connection_strat);
        
        std::visit([&](const auto& strategy) {
            for (auto& output : outputs) {
                outputs.push_back(strategy(output));
            }
        }, activation_strategy);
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
