#include "neural/include/network.hpp"
#include "micrograd/include/graphmanager.hpp"

namespace NEURAL{

    Network::Network(std::vector<LayerConfig> configs, std::vector<MICROGRAD::Value>& _inputs) {

        if(!configs.size())  throw std::invalid_argument("Unexpected network depth : 0!!!!!!!!!!!!!!!");

        if(!_inputs.size()) throw std::invalid_argument("Unexpected network input size : 0!!!!!!!!!!!!!!!");




        inputs = _inputs;



        layers.push_back( factory.makeLayer(configs[0]));
        layers.back().connect(inputs);

        for(unsigned long i = 1; i < configs.size(); i++){
            if (configs[i].type != POOLING && configs[i].layer_size == 0)
                throw std::invalid_argument("Unexpected network width of zero");

            layers.push_back( factory.makeLayer(configs[i]));
            layers.back().connect(layers[i-1].getOutputs());

        }
    }

    Network::Network(std::vector<LayerConfig> configs, std::vector<double> _inputs) {

        if(!configs.size())  throw std::invalid_argument("Unexpected network depth : 0!!!!!!!!!!!!!!!");

        if(!_inputs.size()) throw std::invalid_argument("Unexpected network input size : 0!!!!!!!!!!!!!!!");



        for(unsigned long i = 0; i < _inputs.size(); i++){
            inputs.push_back(MICROGRAD::GraphManager::getCurrent().newNode(_inputs[i]));

        }

        layers.push_back( factory.makeLayer(configs[0]));
        layers.back().connect(inputs);

        for(unsigned long i = 1; i < configs.size(); i++){
            if (configs[i].type != POOLING && configs[i].layer_size == 0)
                throw std::invalid_argument("Unexpected network width of zero");

            layers.push_back( factory.makeLayer(configs[i]));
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

    const std::vector<MICROGRAD::Value>& Network::getLayerOutputs(unsigned long layer_id){
        if(layer_id>= layers.size()) throw std::invalid_argument("Unexpected Layer id !!!!!!!!");
        return layers[layer_id].getOutputs();
    }

    void Network::setLayerOutputs(std::vector<double> values, unsigned long layer_id){

        if(layer_id>= layers.size()) throw std::invalid_argument("Unexpected Layer id !!!!!!!!");
        if( values.size() != layers[layer_id].getOutputs().size()) throw std::invalid_argument(" Unexpected output size !!!!!");

        layers[layer_id].setOutputs(values);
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
