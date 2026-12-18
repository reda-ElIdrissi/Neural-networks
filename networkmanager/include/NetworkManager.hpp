#pragma once
#include "neural/include/networkbuilder.hpp"
#include "training/include/trainer.hpp"
#include <initializer_list>
#include <optional>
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
        std::optional<unsigned long> latentLayer;

        struct Snapshot {
            NEURAL::ModelData data;
            std::vector<NEURAL::LayerConfig> configs;
            std::vector<double> parameters;
            std::optional<unsigned long> latentLayer;
        };
        static Snapshot loadSnapshot(unsigned long id);
        NetworkManager(Snapshot snapshot, TRAINING::OptimizerStrategy strategy,
                       TRAINING::LossFunction loss, TRAINING::OptimizerConfig config);
        virtual void prepareImport(Snapshot&) const {}

    public:
        virtual ~NetworkManager() = default;
        NetworkManager(NetworkManager&&) = default;
        NetworkManager& operator=(NetworkManager&&) = default;

        NetworkManager(unsigned long id, TRAINING::OptimizerStrategy strategy,
                       TRAINING::LossFunction loss, TRAINING::OptimizerConfig config);

        template<typename... Args>
        NetworkManager(std::string name, NEURAL::Shape shape, std::vector<double> inputs,
                       TRAINING::OptimizerStrategy strategy, TRAINING::LossFunction loss,
                       TRAINING::OptimizerConfig config, Args... args)
            : model(NEURAL::NetworkBuilder::make(std::move(inputs), shape, args...)),
              trainer(model, strategy, loss, config),
              data{shape, std::move(name), 1, model.getInputSize(), {args...}} {}

        template<typename... Args>
        NetworkManager(std::string name, NEURAL::Shape shape, std::initializer_list<double> inputs,
                       TRAINING::OptimizerStrategy strategy, TRAINING::LossFunction loss,
                       TRAINING::OptimizerConfig config, Args... args)
            : NetworkManager(std::move(name), shape, std::vector<double>(inputs),
                             strategy, loss, config, args...) {}

        template<typename... Args>
        NetworkManager(std::string name, NEURAL::Shape shape, std::vector<MICROGRAD::Value> inputs,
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

        void train(const std::vector<double>& inputs, const std::vector<double>& expected,
                   unsigned long batch_size, unsigned long epoch, MICROGRAD::Value target,
                   const std::vector<TRAINING::TrainingSnapshot>& snapshots,
                   const TRAINING::OptimizeCallbacks& callbacks);

        void exportModel();
        void importModel(unsigned long id);
        static std::vector<std::string> viewModels();
        void importNewModel(std::string path);
        std::vector<double> predict(std::vector<double> inputs);

        MICROGRAD::Value getLossOutput() const{return trainer.getLossOutput();}

        TRAINING::TrainingSnapshot getTrainingSnapshot() const { return trainer.getTrainingSnapshot(); }
        void optimize(double norm_coeff = 1) { trainer.optimize(model, norm_coeff); }
        void setExpected(TRAINING::Iter begin, TRAINING::Iter end) { trainer.setExpected(begin, end); }
    };
}
