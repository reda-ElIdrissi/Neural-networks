#include "connectionstrategy.hpp"

namespace NEURAL{



    void ConnectionConv2D::operator()(const std::vector<MICROGRAD::Value>& inputs, std::vector<MICROGRAD::Value>& outputs, const std::vector<Neurone>& neurones){
        const Neurone& neurone = neurones[0];

        for(unsigned long j = 0; j <= HEIGHT-kernel_height+2*padding_height; j+=stride){

            for(unsigned long i = 0; i <= WIDTH-kernel_width+2*padding_width; i+=stride){

                std::vectorMICROGRAD::Value _input;
                for(unsigned long u = 0; u < kernel_width; u++){
                    for(unsigned long v =0; v < kernel_height; v++){
                        _input.push_back(inputs[((j+v)*WIDTH + (i+u))==0?0:((j+v)*WIDTH + (i+u))])



                    }
                }
                output.push_back(neurone(_input));
            }
        }
    }

    void ConnectionDense::operator()(const std::vector<MICROGRAD::Value>& inputs, std::vector<MICROGRAD::Value>& outputs, const std::vector<Neurone>& neurones){
        for(auto& neurone : neurones){
            outputs.push_back(neurone(inputs));
        }
    }
}
