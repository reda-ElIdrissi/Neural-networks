#include "include/NetworkManager.hpp"

namespace ML{

    void NetworkManager::train(std::vector<double>& inputs, std::vector<double> expected, unsigned long batch_size, unsigned long epoch ){
        trainer.train(model, inputs, expected, batch_size, epoch);
    }

    void train(std::vector<double>& inputs, std::vector<double> expected,
               unsigned long batch_size = 4, unsigned long epoch = 15, MICROGRAD::Value _target){
                   trainer.train(model, inputs, expected, batch_size, epoch, _target);
               }

    std::vector<double> NetworkManager::predict(std::vector<double> inputs){
        model.setInputs(inputs.begin(), inputs.end());
        return model.predict();
    }
}
