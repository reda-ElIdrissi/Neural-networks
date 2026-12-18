#include "include/NetworkManager.hpp"

namespace ML{

    void NetworkManager::train(std::vector<double>& inputs, std::vector<double> expected, unsigned long batch_size, unsigned long epoch ){
        trainer.train(model, inputs, std::move(expected), batch_size, epoch);
    }

    void NetworkManager::train(const std::vector<double>& inputs, const std::vector<double>& expected,
                               unsigned long batch_size, unsigned long epoch, MICROGRAD::Value target,
                               const std::vector<TRAINING::TrainingSnapshot>& snapshots,
                               const TRAINING::OptimizeCallbacks& callbacks) {
        trainer.train(model, inputs, expected, batch_size, epoch, target, snapshots, callbacks);
    }

    std::vector<double> NetworkManager::predict(std::vector<double> inputs){
        model.setInputs(inputs.begin(), inputs.end());
        return model.predict();
    }
}
