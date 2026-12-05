#include "neural/include/network.hpp"
#include "micrograd/include/graphmanager.hpp"

namespace NEURAL{
    class LayerConfig{
        //combine layer_size+_inputs+param futur
    };
    Network::Network(std::vector<unsigned long> layer_sizes, std::vector<double> _inputs, std::vector<Activation> activations, double _ratio) : ratio(_ratio)  {

        if(!layer_sizes.size())  throw std::invalid_argument("Unexpected network depth : 0!!!!!!!!!!!!!!!");

        if(!_inputs.size()) throw std::invalid_argument("Unexpected network input size : 0!!!!!!!!!!!!!!!");


        if(activations.size() !=layer_sizes.size())  throw std::invalid_argument("Expected one activation per layer!!!!!!!!!!!");

        for(unsigned long i = 0; i < _inputs.size(); i++){
            inputs.push_back(MICROGRAD::GraphManager::getCurrent().newNode(_inputs[i]));

        }

        if(layer_sizes[0]==0 )throw std::invalid_argument("Unexpected network width at layer[0] : 0!!!!!!!!!!!!!!!");

        layers.push_back(Layer(inputs.size(), layer_sizes[0], activations[0]));

        layers[0].connect(inputs);

        for(unsigned long i = 1; i < layer_sizes.size(); i++){
            if(layer_sizes[i]==0 )throw std::invalid_argument("Unexpected network width : 0!!!!!!!!!!!!!!!");

            layers.push_back( Layer( layer_sizes[i-1], layer_sizes[i], activations[i]));
            layers.back().connect(layers[i-1].getOutputs());
        }
    }

    void Network::setInputs(Iter debut_input, Iter fin_input){
         if(fin_input - debut_input!=inputs.size())  throw std::invalid_argument("wrong number of inputs");

         for (const auto& input : inputs) {
                 input(*debut_input);
                 ++debut_input;
             }

    }

    const std::vector<MICROGRAD::Value>& Network::getOutputs() const {
        return layers.back().getOutputs();
    }

    std::vector<double> Network::predict(){
        MICROGRAD::GraphManager::getCurrent().forward();
        std::vector<double> outputs;
        const std::vector<MICROGRAD::Value>& v_outputs = getOutputs();
        for(unsigned long i = 0; i < v_outputs.size(); i++){
            outputs.push_back(v_outputs[i].getData());
        }
        return outputs;
    }

    std::vector<MICROGRAD::Value> Network::parameters(){

        std::vector<MICROGRAD::Value> param;

        for(unsigned long i = 0; i < layers.size(); i++){
            std::vector<MICROGRAD::Value> layer_param = layers[i].parameters();
            param.insert(param.end(), layer_param.begin(), layer_param.end());
        }

        return param;
    }
}
