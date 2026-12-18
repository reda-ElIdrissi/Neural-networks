#include "combinedtraining.hpp"
#include <algorithm>
#include <cstddef>
#include <stdexcept>

namespace ML {
    CombinedTraining::CombinedTraining(std::initializer_list<NetworkManager*> managers)
        : network_managers(managers) {
        if (network_managers.empty())
            throw std::invalid_argument("Combined training requires at least one manager");
        for (auto it = network_managers.begin(); it != network_managers.end(); ++it) {
            if (!*it || std::find(network_managers.begin(), it, *it) != it)
                throw std::invalid_argument("Expected distinct, non-null network managers");
        }

        combined_loss_output = network_managers.front()->getLossOutput();
        for (std::size_t i = 1; i < network_managers.size(); ++i)
            combined_loss_output = combined_loss_output + network_managers[i]->getLossOutput();
    }

    void CombinedTraining::train(const std::vector<double>& inputs, const std::vector<double>& expected,
                                 const std::vector<TRAINING::Iter>& expected_raw,
                                 const std::vector<unsigned long>& expected_sample_sizes,
                                 unsigned long batch_size, unsigned long epoch,
                                 const TRAINING::OptimizeCallbacks& callbacks) {
        const auto count = network_managers.size() - 1;
        if (expected_raw.size() != 2 * count || expected_sample_sizes.size() != count)
            throw std::invalid_argument("Expected a target range and width for each additional manager");

        std::vector<TRAINING::TrainingSnapshot> snapshots;
        snapshots.reserve(count);
        for (std::size_t i = 0; i < count; ++i) {
            auto snapshot = network_managers[i + 1]->getTrainingSnapshot();
            snapshot.expected_begin = expected_raw[2 * i];
            snapshot.expected_end = expected_raw[2 * i + 1];
            snapshot.EXPECTED_SAMPLE_SIZE = expected_sample_sizes[i];
            snapshots.push_back(snapshot);
        }

        network_managers.front()->train(inputs, expected, batch_size, epoch,
                                        combined_loss_output, snapshots, callbacks);
    }
}
