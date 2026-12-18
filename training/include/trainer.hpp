#pragma once

#include "loss.hpp"
#include "neural/include/network.hpp"
#include "optimizer.hpp"
#include <functional>
#include <vector>

namespace TRAINING {
    using OptimizeCallback = std::function<void(double)>;
    using OptimizeCallbacks = std::vector<OptimizeCallback>;

    struct TrainingSnapshot {
        Iter expected_begin{};
        Iter expected_end{};
        ValIter expected_value_begin{};
        ValIter expected_value_end{};
        unsigned long EXPECTED_SAMPLE_SIZE = 0;
    };

    class Trainer {
        Optimizer optimizer;
        Loss loss;

    public:
        Trainer(NEURAL::Network& network, OptimizerStrategy strategy, LossFunction function,
                OptimizerConfig config)
            : optimizer(strategy, config), loss(function, network.getOutputs(), {}) {}

        void bind(const NEURAL::Network& network) { loss.bind(network.getOutputs()); }
        void setExpected(Iter begin, Iter end);
        void optimize(NEURAL::Network& network, double norm_coeff = 1);

        void train(NEURAL::Network& network, std::vector<double> inputs, std::vector<double> expected,
                   unsigned long batch_size = 4, unsigned long epoch = 10);
        void train(NEURAL::Network& network, const std::vector<double>& inputs,
                   const std::vector<double>& expected, unsigned long batch_size, unsigned long epoch,
                   MICROGRAD::Value target, const std::vector<TrainingSnapshot>& snapshots,
                   const OptimizeCallbacks& callbacks);

        TrainingSnapshot getTrainingSnapshot() const;
        MICROGRAD::Value getLossOutput() const { return loss.getOutput(); }
    };
}
