#include "combinedtraining.hpp"

namespace ML {

    void train( std::vector<double> inputs, std::vector<double> expected, std::vector<Iter> expected_raw, unsigned long batch_size, unsigned long epoch){

        std::vector<TrainingSnapchot> training_snapshots;
        for(unsigned long q = 0; q < network_managers.size(); q++){
            TrainingSnapchot temp = network_managers[q].getTrainingSnapchot();
            training_snapshots.push_back(TrainingSnapchot{expected_raw[2*q], expected_raw[2*q+1], temp.expected_value_begin, temp.expected_value_end});
        }

        network_managers[0].train(inputs, expected, batch_size, epoch, combined_loss_output, training_snapshots);


    }

}
