#include "neural/include/neurone.hpp"
#include <random>
#include "micrograd/include/graphmanager.hpp"
namespace NEURAL {

    Neurone::Neurone(unsigned long input_size) : biais(MICROGRAD::GraphManager::getCurrent().newNode(0.0)){

        std::random_device rd;
        std::mt19937 gen(rd());
        std::uniform_real_distribution<> dis(-1.0, 1.0);
        for(unsigned long i = 0; i<input_size ; i++){

            MICROGRAD::Value val = MICROGRAD::GraphManager::getCurrent().newNode(dis(gen));
            val .keepGrad(true);
            poids.push_back(val) ;
        }

        biais(dis(gen));
        biais.keepGrad(true);

    }

    std::vector<MICROGRAD::Value> Neurone::parameters(){
        std::vector<MICROGRAD::Value> param = poids;
        param.push_back(biais);
        return param;
    }

    MICROGRAD::Value Neurone::operator()(const std::vector<MICROGRAD::Value>& inputs){
        if(inputs.size()!=poids.size()) throw std::invalid_argument("Unexpected neurone input size  : 0");

        MICROGRAD::Value v = inputs[0]*poids[0];

        for(unsigned long i = 1; i < poids.size(); i++){
            v = v+inputs[i]*poids[i];

        }

        v = v+biais;
        return v;
    }
}
