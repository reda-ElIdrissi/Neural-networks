#pragma once
#include "AutoEncoder.hpp"
#include "NetworkManager.hpp"
#include "AutoEncoder.hpp"

namespace ML {
    using ValIter = std::vector<MICROGRAD::Value>::const_iterator;

    using Manager = std::variant<NetworkManager, AutoEncoder>;
    class CombinedTraining{
        private:
            std::vector<Manager> network_managers;
            MICROGRAD::Value combined_loss_output;
        public:
            template<typename... Args>
            CombinedTraining(Args... args) : network_managers({args...}) {
                for(auto& manager : network_managers){
                    combined_loss_output += combined_loss_output+manager;
                }
            }
            void train( std::vector<double> inputs, std::vector<double> expected, std::vector<Iter> expected_raw, unsigned long batch_size, unsigned long epoch, std::vector<TrainingSnapshot> snapshots);
    };

}
