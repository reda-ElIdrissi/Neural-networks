#include "connectionstrategy.hpp"

namespace NEURAL{



    void ConnectionConv2D::operator()(const std::vector<MICROGRAD::Value>& inputs, std::vector<MICROGRAD::Value>& outputs, const std::vector<Neurone>& neurones) const{
        for(unsigned long filter = 0; filter < filters; filter++){
            const Neurone& neurone = neurones[filter];

            for(unsigned long j = 0; j <= HEIGHT-kernel_height+2*padding_height; j+=stride_height){

                for(unsigned long i = 0; i <= WIDTH-kernel_width+2*padding_width; i+=stride_width){

                    std::vector<MICROGRAD::Value> _input;

                    for(unsigned long channel = 0; channel < channels; channel++){

                        for(unsigned long u = 0; u < kernel_width; u++){
                            for(unsigned long v =0; v < kernel_height; v++){
                                if(j+v<padding_height || i+u<padding_width ||j+v>=padding_height + HEIGHT ||i+u>=padding_width+WIDTH){
                                    _input.push_back(padding_value);

                                }else{
                                    _input.push_back(inputs[(j+v+channel*HEIGHT - padding_height)*WIDTH + (i+u - padding_width)]);
                                }





                            }
                        }}
                    outputs.push_back(neurone(_input));
                }
            }
        }
    }

    void ConnectionDense::operator()(const std::vector<MICROGRAD::Value>& inputs, std::vector<MICROGRAD::Value>& outputs, const std::vector<Neurone>& neurones) const{
        for(auto& neurone : neurones){
            outputs.push_back(neurone(inputs));
        }
    }

    void ConnectionDense::setConfig(Config) {}

    void ConnectionConv2D::setConfig(Config _config){
        WIDTH=_config.WIDTH;
        HEIGHT=_config.HEIGHT;
        channels = _config.channels;
        kernel_width=_config.kernel_width;
        kernel_height=_config.kernel_height;
        padding_height=_config.padding_height;
        padding_width=_config.padding_width;
        stride_width=_config.stride_width;
        stride_height=_config.stride_height;
    }

    void ConnexionAveragePooling2D::operator()(const std::vector<MICROGRAD::Value>& inputs, std::vector<MICROGRAD::Value>& outputs, const std::vector<Neurone>& neurones) const{



            for(unsigned long j = 0; j <= HEIGHT-kernel_height+2*padding_height; j+=stride_height){

                for(unsigned long i = 0; i <= WIDTH-kernel_width+2*padding_width; i+=stride_width){

                    MICROGRAD::Value _input = inputs[(j - padding_height)*WIDTH + (i - padding_width)];

                    for(unsigned long channel = 0; channel < channels; channel++){

                        for(unsigned long u = 0; u < kernel_width; u++){
                            for(unsigned long v =0; v < kernel_height; v++){
                                if(u==0 && v==0 && channel ==0){continue;}
                                if(j+v<padding_height || i+u<padding_width ||j+v>=padding_height + HEIGHT ||i+u>=padding_width+WIDTH){
                                    _input = _input+padding_value;

                                }else{
                                    _input = _input + inputs[(j+v+channel*HEIGHT - padding_height)*WIDTH + (i+u - padding_width)];
                                }
                            }
                        }
                    }
                    MICROGRAD::Value coefficient = MICROGRAD::GraphManager::getCurrent().newNode(kernel_width*kernel_height*channels);
                    _input = _input/coefficient;
                    outputs.push_back(_input);
                }
            }


    }

    void ConnexionAveragePooling2D::setConfig(Config _config){
        channels = _config.channels;
        WIDTH = _config.WIDTH ;
        HEIGHT = _config.HEIGHT ;
        kernel_width = _config.kernel_width ;
        kernel_height = _config.kernel_height ;
        padding_height = _config.padding_height;
        padding_width = _config.padding_width;
        stride_width = _config.stride_width;
        stride_height = _config.stride_height;
    }
}
