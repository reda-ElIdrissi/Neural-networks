#include "include/trainer.hpp"
#include <algorithm>
#include <iostream>
namespace TRAINING{


    void Trainer::processSample(NEURAL::Network& network, Iter debut_input, Iter fin_input, Iter debut_expected, Iter fin_expected){
        network.setInputs(debut_input, fin_input);
        loss.setExpected(debut_expected, fin_expected);
        MICROGRAD::GraphManager& graph = MICROGRAD::GraphManager::getCurrent();
        graph.forward();
        graph.backPropagate();
        graph.clearNonPersistentGad();

    }

    void Trainer::setExpected(Iter debut_expected, Iter fin_expected){
        loss.setExpected(debut_expected, fin_expected);
    }

    void Trainer::processBatch(NEURAL::Network& network, Iter debut_input, Iter fin_input, Iter debut_expected, Iter fin_expected){
        unsigned long input_size = fin_input-debut_input;
        unsigned long expected_size = fin_expected-debut_expected;

        if( !((input_size)%INPUT_SAMPLE_SIZE==0 && (expected_size)%EXPECTED_SAMPLE_SIZE==0 &&(input_size/INPUT_SAMPLE_SIZE)==(expected_size/EXPECTED_SAMPLE_SIZE)) ){
            throw std::invalid_argument("sample size doesnt match input size");
        }

        MICROGRAD::GraphManager::getCurrent().clearAllGrad();

        unsigned long batch_size = 0;
        for(; debut_input<fin_input; debut_input+=INPUT_SAMPLE_SIZE,debut_expected+=EXPECTED_SAMPLE_SIZE){
            processSample(network, debut_input, debut_input+INPUT_SAMPLE_SIZE, debut_expected, debut_expected+EXPECTED_SAMPLE_SIZE);
            batch_size++;
        }

        optimizer.step(network.parameters(), 1.0/batch_size);
    }

    void Trainer::optimize(NEURAL::Network& network, double norm_coeff = 1){
        optimizer.step(network.parameters(), 1.0/batch_size);
    }


    void Trainer::train(NEURAL::Network& network, std::vector<double> inputs, std::vector<double> expected, unsigned long batch_size, unsigned long epoch){
        MICROGRAD::GraphManager& graph = MICROGRAD::GraphManager::getCurrent();
        graph.setTarget(loss.getOutput());

        for (unsigned long i = 0; i < epoch; i++){

            if(!batch_size){
                throw std::invalid_argument("expected value size doesnt match input size");
            }

            INPUT_SAMPLE_SIZE = network.getInputSize();
            EXPECTED_SAMPLE_SIZE = network.getOutputSize();

            Iter debut_input = inputs.begin();
            Iter fin_input = inputs.end();
            Iter debut_expected = expected.begin();
            Iter fin_expected = expected.end();

            unsigned long input_size = fin_input-debut_input;
            unsigned long expected_size = fin_expected-debut_expected;

            if( !((input_size*1.0/(INPUT_SAMPLE_SIZE*batch_size))==(expected_size*1.0/(EXPECTED_SAMPLE_SIZE*batch_size))) ){
                throw std::invalid_argument("expected value size doesnt match input size");
            }

            for(; fin_input-debut_input>input_size%(batch_size*INPUT_SAMPLE_SIZE); debut_input+=batch_size*INPUT_SAMPLE_SIZE,debut_expected+=batch_size*EXPECTED_SAMPLE_SIZE){
                processBatch(network, debut_input, debut_input+batch_size*INPUT_SAMPLE_SIZE, debut_expected, debut_expected + batch_size*EXPECTED_SAMPLE_SIZE);
            }
            if(debut_input!=fin_input){
                processBatch(network, debut_input, fin_input, debut_expected, fin_expected );
            }
            std::cerr << "Epoch " << i + 1
                  << "/" << epoch << " completed" << std::endl;
        }


    }

    TrainingSnapchot Trainer::getTrainingSnapchot() {
        ExpectedRef er;

        return TrainingSnapchot{nullptr, nullptr, er.expected_value_begin, er.expected_value_end};
    }


    void Trainer::train(NEURAL::Network& network, std::vector<double> inputs, std::vector<double> expected, unsigned long batch_size, unsigned long epoch, MICROGRAD::Value _target , std::vector<TrainingSnapshot> snapshots  ){

        MICROGRAD::GraphManager& graph = MICROGRAD::GraphManager::getCurrent();
        graph.setTarget(_target);

        for (unsigned long i = 0; i < epoch; i++){

            if(!batch_size){
                throw std::invalid_argument("expected value size doesnt match input size");
            }

            INPUT_SAMPLE_SIZE = network.getInputSize();
            EXPECTED_SAMPLE_SIZE = network.getOutputSize();

            Iter debut_input = inputs.begin();
            Iter fin_input = inputs.end();
            Iter debut_expected = expected.begin();
            Iter fin_expected = expected.end();

            unsigned long input_size = fin_input-debut_input;
            unsigned long expected_size = fin_expected-debut_expected;

            if( !((input_size*1.0/(INPUT_SAMPLE_SIZE*batch_size))==(expected_size*1.0/(EXPECTED_SAMPLE_SIZE*batch_size))) ){
                throw std::invalid_argument("expected value size doesnt match input size");
            }

            for(; fin_input-debut_input>input_size%(batch_size*INPUT_SAMPLE_SIZE); debut_input+=batch_size*INPUT_SAMPLE_SIZE,debut_expected+=batch_size*EXPECTED_SAMPLE_SIZE){
                for(auto& snapshot : snapshots){
                    if(snapshot.expected_begin + snapshot.EXPECTED_SAMPLE_SIZE <= snapshot.expected_end)throw std::invalid_argument("expected value size doesnt match combined input size");
                    for(unsigned long k = 0; k < snapshot.EXPECTED_SAMPLE_SIZE; ++k){

                        *snapshot.expected_value_begin(*snapshot.expected_begin);
                        snapshot.expected_value_begin++;
                        snapshot.expected_begin++;
                    }
                }
                processBatch(network, debut_input, debut_input+batch_size*INPUT_SAMPLE_SIZE, debut_expected, debut_expected + batch_size*EXPECTED_SAMPLE_SIZE);
            }
            if(debut_input!=fin_input){
                processBatch(network, debut_input, fin_input, debut_expected, fin_expected );
            }
            std::cerr << "Epoch " << i + 1
                  << "/" << epoch << " completed" << std::endl;
        }



    }


}
