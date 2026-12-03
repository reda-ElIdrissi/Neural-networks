#include "include/NetworkManager.hpp"

namespace ML{

    void NetworkManager::train(std::vector<double>& inputs, std::vector<double> expected, unsigned long batch_size ){
        trainer.train(model, inputs, expected, batch_size);
    }

    std::vector<double> NetworkManager::predict(std::vector<double> inputs){
        model.setInputs(inputs.begin(), inputs.end());
        return model.predict();
    }
}
