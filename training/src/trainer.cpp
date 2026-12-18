#include "include/trainer.hpp"
#include "micrograd/include/graphmanager.hpp"
#include <algorithm>
#include <cstddef>
#include <iostream>
#include <stdexcept>

namespace TRAINING {
    namespace {
        std::size_t sampleCount(std::size_t length, std::size_t width) {
            if (!width || length % width != 0)
                throw std::invalid_argument("Expected complete samples of nonzero width");
            return length / width;
        }

        void validateSnapshot(const TrainingSnapshot& snapshot, std::size_t samples) {
            const auto width = snapshot.EXPECTED_SAMPLE_SIZE;
            if (!width || snapshot.expected_value_end - snapshot.expected_value_begin != width)
                throw std::invalid_argument("Snapshot width does not match network output");

            const auto length = snapshot.expected_end - snapshot.expected_begin;
            if (length < 0 || sampleCount(static_cast<std::size_t>(length), width) != samples)
                throw std::invalid_argument("Snapshot sample count does not match inputs");
        }

        void loadExpected(const TrainingSnapshot& snapshot, std::size_t sample) {
            auto source = snapshot.expected_begin + sample * snapshot.EXPECTED_SAMPLE_SIZE;
            for (auto value = snapshot.expected_value_begin; value != snapshot.expected_value_end; ++value)
                (*value)(*source++);
        }
    }

    void Trainer::setExpected(Iter begin, Iter end) {
        loss.setExpected(begin, end);
    }

    void Trainer::optimize(NEURAL::Network& network, double norm_coeff) {
        optimizer.step(network.parameters(), norm_coeff);
    }

    TrainingSnapshot Trainer::getTrainingSnapshot() const {
        const auto ref = loss.getExpectedRef();
        const auto width = ref.expected_value_end - ref.expected_value_begin;
        return {{}, {}, ref.expected_value_begin, ref.expected_value_end, static_cast<unsigned long>(width)};
    }

    void Trainer::train(NEURAL::Network& network, std::vector<double> inputs, std::vector<double> expected,
                        unsigned long batch_size, unsigned long epoch) {
        train(network, inputs, expected, batch_size, epoch, loss.getOutput(), {},
              {[this, &network](double coeff) { optimize(network, coeff); }});
    }

    void Trainer::train(NEURAL::Network& network, const std::vector<double>& inputs,
                        const std::vector<double>& expected, unsigned long batch_size, unsigned long epoch,
                        MICROGRAD::Value target, const std::vector<TrainingSnapshot>& snapshots,
                        const OptimizeCallbacks& callbacks) {
        if (!batch_size)
            throw std::invalid_argument("Batch size must be positive");
        if (callbacks.size() != snapshots.size() + 1)
            throw std::invalid_argument("Expected one optimizer callback per network");
        for (const auto& callback : callbacks) {
            if (!callback)
                throw std::invalid_argument("Empty optimizer callback");
        }

        const auto inputWidth = network.getInputSize();
        const auto outputWidth = network.getOutputSize();
        const auto samples = sampleCount(inputs.size(), inputWidth);
        if (sampleCount(expected.size(), outputWidth) != samples)
            throw std::invalid_argument("Expected sample count does not match inputs");
        for (const auto& snapshot : snapshots)
            validateSnapshot(snapshot, samples);

        auto& graph = MICROGRAD::GraphManager::getCurrent();
        graph.setTarget(target);
        for (unsigned long i = 0; i < epoch; ++i) {
            // Index all datasets from their original beginnings on every epoch.
            for (std::size_t first = 0; first < samples; ) {
                const auto count = std::min<std::size_t>(batch_size, samples - first);
                graph.clearAllGrad();
                for (std::size_t sample = first; sample < first + count; ++sample) {
                    const auto input = inputs.cbegin() + sample * inputWidth;
                    const auto label = expected.cbegin() + sample * outputWidth;
                    network.setInputs(input, input + inputWidth);
                    loss.setExpected(label, label + outputWidth);
                    for (const auto& snapshot : snapshots)
                        loadExpected(snapshot, sample);

                    graph.forward();
                    graph.backPropagate();
                    graph.clearNonPersistentGad();
                }

                // All managers consume the same accumulated gradients before the next reset.
                const double coeff = 1.0 / count;
                for (const auto& callback : callbacks)
                    callback(coeff);
                first += count;
            }
            std::cerr << "Epoch " << i + 1 << "/" << epoch << " completed" << std::endl;
        }
    }
}
