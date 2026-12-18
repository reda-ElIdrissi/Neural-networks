#pragma once
#include "neural/include/networkbuilder.hpp"
#include "training/include/trainer.hpp"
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

        //for combined training
        void train(std::vector<double>& inputs, std::vector<double> expected,
                   unsigned long batch_size = 4, unsigned long epoch = 15, MICROGRAD::Value _target, std::vector<TrainingSnapshot> snapshots);

        void exportModel();
        void importModel(unsigned long id);
        static std::vector<std::string> viewModels();
        void importNewModel(std::string path);
        std::vector<double> predict(std::vector<double> inputs);

        MICROGRAD::Value getLossOutput(){return trainer.getLossOutput();}

        TrainingSnapchot getTrainingSnapchot() {return trainer.getTrainingSnapchot();}
        inline void optimize(double norm_coeff = 1) { trainer.optimize(model, norm_coeff);}
        inline void setExpected(Iter debut_expected, Iter fin_expected){trainer.setExpected(debut_expected, fin_expected); }
    };
}
