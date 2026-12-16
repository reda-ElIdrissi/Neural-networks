#include <autoencoder.hpp>

namespace NEURAL{
    template<typename... Args>
    AutoEncoder::AutoEncoder(unsigned long _latent_space_layer_id, std::vector<double> _inputs, Shape shape, Args... args) : model(NetworkBuilder::make(_inputs,  shape, args...)), latent_space_layer_id(_latent_space_layer_id) {}


    std::vector<MICROGRAD::Value> AutoEncoder::encode(){
        MICROGRAD::GraphManager::getCurrent().forwardTo(model.layers[latent_space_layer_id].getOutputs().back());
        return model.layers[latent_space_layer_id].getOutputs();
    }

    std::vector<MICROGRAD::Value> AutoEncoder::encode(){
        MICROGRAD::GraphManager::getCurrent().forward(model.layers[latent_space_layer_id+1].getOutputs().front());
        return model.layers[latent_space_layer_id].getOutputs();
    }

    void AutoEncoder::setLatentSpace(std::vector<MICROGRAD::Value> values){

        model.layers[latent_space_layer_id].setOutputs(values);
    }
}
