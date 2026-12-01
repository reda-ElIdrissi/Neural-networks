#include "neural/include/layer.hpp"

namespace NEURAL {

    Layer::Layer(unsigned long input_size, unsigned long output_size, Activation strategy) : activation_strategy(strategy){
        for(unsigned long i = 0; i < output_size; i++){
            neurones.push_back(Neurone(input_size));
        }
    }

    void Layer::connect(const std::vector<MICROGRAD::Value>& inputs) {
        outputs.clear();
        std::visit([&](const auto& strategy) {
            for (auto& neurone : neurones) {
                outputs.push_back(strategy(neurone(inputs)));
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
