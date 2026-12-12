#include "include/loss.hpp"

namespace TRAINING{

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

    MICROGRAD::Value CrossEntropy::operator()(
                                    const std::vector<MICROGRAD::Value>& outputs,
                                    const std::vector<MICROGRAD::Value>& expected
                                    ){

        if(!expected.size()) throw std::invalid_argument("Unexpected result size : 0!!!!!!!!!!!!!!!");
        if(!outputs.size()) throw std::invalid_argument("Unexpected output size : 0!!!!!!!!!!!!!!!");
        if(expected.size() != outputs.size()) throw std::invalid_argument("result size does not match result size!!!!!!!!!!!!!!!");


        MICROGRAD::Value temp = -expected[0]*outputs[0].ln();
        MICROGRAD::Value val = temp;

        for(unsigned long i = 1; i < outputs.size();i++){

            temp = -expected[i]*outputs[i].ln();
            val = val + temp;
        }

        return MICROGRAD::GraphManager::getCurrent().newNode(1.0/outputs.size())*val ;

    }

    MICROGRAD::Value Loss::getOutput(){
        return output;
    }

    std::vector<MICROGRAD::Value> Loss::buildExpected(const std::vector<double>& _expected, unsigned long size){

        std::vector<MICROGRAD::Value> temp;

        if(_expected.size()){
            if(!(_expected.size()==size))throw std::invalid_argument("expected value size does not match network output!!!!!!!!!!!!!!!");

            for(unsigned long i = 0; i < _expected.size();i++){
                temp.push_back(MICROGRAD::GraphManager::getCurrent().newNode(_expected[i]));
            }
        }else{
            for(unsigned long i = 0; i < size;i++){
                temp.push_back(MICROGRAD::GraphManager::getCurrent().newNode(0.0));
                }
        }

        return temp;

    }


    void Loss::setExpected(Iter debut_expected, Iter fin_expected){
        if(expected.size() != fin_expected - debut_expected) throw std::invalid_argument("expected value size does not match!!!!!!!!!!!!!!!");
        for(auto& x : expected){
            x(*debut_expected);
            debut_expected++;
        }
    }


}
