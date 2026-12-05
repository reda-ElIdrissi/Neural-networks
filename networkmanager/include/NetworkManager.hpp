#pragma once
#include "neural/include/network.hpp"
#include "training/include/trainer.hpp"
namespace ML{
    class NetworkManager{
        NEURAL::Network model;
        TRAINING::Trainer trainer;

        public:

        NetworkManager(std::vector<unsigned long> layer_sizes,
                    std::vector<double> _inputs,
                    std::vector<NEURAL::Activation> activations,
                    TRAINING::OptimizerStrategy _strat,
                    TRAINING::LossFunction _loss,
                    TRAINING::OptimizerConfig _config) : model(layer_sizes, _inputs, activations), trainer(model, _strat, _loss, _config) {}

        void train( std::vector<double>& inputs, std::vector<double> expected, unsigned long batch_size = 4, unsigned long epoch = 15 );

        std::vector<double> predict(std::vector<double> inputs);
    };


}
