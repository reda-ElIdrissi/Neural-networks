#pragma once
#include "neural/include/networkbuilder.hpp"
#include "training/include/trainer.hpp"
#include <string>
#include <utility>
#include <vector>

namespace ML {
    class NetworkManager {
        NEURAL::Network model;
        TRAINING::Trainer trainer;
        NEURAL::ModelData data;

    protected:
        NEURAL::Network& network() { return model; }

    public:
        virtual ~NetworkManager() = default;
        NetworkManager(NetworkManager&&) = default;
        NetworkManager& operator=(NetworkManager&&) = default;

        template<typename... Args>
        NetworkManager(std::string name, NEURAL::Shape shape, std::vector<double> inputs,
                       TRAINING::OptimizerStrategy strategy, TRAINING::LossFunction loss,
                       TRAINING::OptimizerConfig config, Args... args)
            : model(NEURAL::NetworkBuilder::make(std::move(inputs), shape, args...)),
              trainer(model, strategy, loss, config),
              data{shape, std::move(name), 1, model.getInputSize(), {args...}} {}

        template<typename... Args>
        NetworkManager(NEURAL::Shape shape, std::vector<double> inputs,
                       TRAINING::OptimizerStrategy strategy, TRAINING::LossFunction loss,
                       TRAINING::OptimizerConfig config, Args... args)
            : NetworkManager("model", shape, std::move(inputs), strategy, loss, config, args...) {}

        void train(std::vector<double>& inputs, std::vector<double> expected,
                   unsigned long batch_size = 4, unsigned long epoch = 15);
        void exportModel();
        void importModel(unsigned long id);
        std::vector<std::string> viewModels();
        void importNewModel(std::string path);
        std::vector<double> predict(std::vector<double> inputs);
    };
}
