#include <autoencoder.hpp>

namespace NEURAL{



    std::vector<MICROGRAD::Value> AutoEncoder::encode(){
        MICROGRAD::GraphManager::getCurrent().forwardTo(model.layers[latent_space_layer_id].getOutputs().back());
        return model.layers[latent_space_layer_id].getOutputs();
    }

    std::vector<MICROGRAD::Value> AutoEncoder::decode(){
        MICROGRAD::GraphManager::getCurrent().forward(model.layers[latent_space_layer_id].getOutputs().back());
        return model.getOutputs();
    }

    void AutoEncoder::setLatentSpace(std::vector<MICROGRAD::Value> values){

        model.setLayerOutputs(values, latent_space_layer_id);
    }
}
