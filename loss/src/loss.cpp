#include "include/loss.hpp"

namespace LOSS_FUNCTION{

    MICROGRAD::Value MSE::operator()(
                                    const std::vector<MICROGRAD::Value>& outputs,
                                    const std::vector<MICROGRAD::Value>& expected
                                    ){

        if(!expected.size()) throw std::invalid_argument("Unexpected result size : 0!!!!!!!!!!!!!!!");
        if(!outputs.size()) throw std::invalid_argument("Unexpected output size : 0!!!!!!!!!!!!!!!");
        if(expected.size() != outputs.size()) throw std::invalid_argument("result size does not match result size!!!!!!!!!!!!!!!");

        MICROGRAD::Value temp = outputs[0]-expected[0];
        MICROGRAD::Value val = temp*temp;

        for(unsigned long i = 1; i < outputs.size();i++){

            temp = outputs[i]-expected[i];
            val = val + temp*temp;
        }

        return MICROGRAD::GraphManager::getCurrent().newNode(1.0/outputs.size())*val ;

        }

    MICROGRAD::Value Loss::getOutput(){
        return output;
    }

}
