#pragma once

#include "NetworkManager.hpp"
#include <initializer_list>
#include <vector>

namespace ML {
    class CombinedTraining {
        std::vector<NetworkManager*> network_managers;
        MICROGRAD::Value combined_loss_output;

    public:
        // Managers are borrowed. Keep their addresses and graph connections stable.
        explicit CombinedTraining(std::initializer_list<NetworkManager*> managers);

        template<typename... Rest>
        explicit CombinedTraining(NetworkManager* first, Rest... rest)
            : CombinedTraining({first, rest...}) {}

        // expected belongs to manager 0. Supply a [begin, end) pair and width
        // per remaining manager, and one optimizer callback per manager, in order.
        void train(const std::vector<double>& inputs, const std::vector<double>& expected,
                   const std::vector<TRAINING::Iter>& expected_raw,
                   const std::vector<unsigned long>& expected_sample_sizes,
                   unsigned long batch_size, unsigned long epoch,
                   const TRAINING::OptimizeCallbacks& callbacks);
    };
}
