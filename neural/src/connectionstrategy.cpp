#include "connectionstrategy.hpp"
#include <climits>
#include <stdexcept>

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

    namespace {
        unsigned long transposedExtent(unsigned long size, unsigned long kernel,
                                       unsigned long padding, unsigned long stride,
                                       unsigned long outputPadding) {
            if (!size || !kernel || !stride || outputPadding >= stride ||
                outputPadding > ULONG_MAX - kernel ||
                size - 1 > (ULONG_MAX - kernel - outputPadding) / stride)
                throw std::invalid_argument("Invalid transposed convolution dimensions");

            const auto extent = (size - 1) * stride + kernel + outputPadding;
            if (padding > (extent - 1) / 2)
                throw std::invalid_argument("Transposed convolution padding removes the entire output");
            return extent - 2 * padding;
        }
    }

    unsigned long ConvTranspose2DConfig::outputWidth() const {
        return transposedExtent(WIDTH, kernel_width, padding_width, stride_width, output_padding);
    }

    unsigned long ConvTranspose2DConfig::outputHeight() const {
        return transposedExtent(HEIGHT, kernel_height, padding_height, stride_height, output_padding);
    }

    void ConnectionConvTranspose2D::operator()(const std::vector<MICROGRAD::Value>& inputs,
                                               std::vector<MICROGRAD::Value>& outputs,
                                               const std::vector<Neurone>& neurones) const {
        const auto& c = config;
        const auto width = c.outputWidth();
        const auto height = c.outputHeight();
        if (!c.channels || !c.filters || neurones.size() != c.filters ||
            c.WIDTH > ULONG_MAX / c.HEIGHT / c.channels ||
            inputs.size() != c.channels * c.HEIGHT * c.WIDTH ||
            c.kernel_width > ULONG_MAX / c.kernel_height / c.channels ||
            width > ULONG_MAX / height / c.filters)
            throw std::invalid_argument("Invalid transposed convolution input or filter dimensions");

        for (const auto& filter : neurones) {
            const auto& weights = filter.weights();
            if (weights.size() != c.channels * c.kernel_width * c.kernel_height)
                throw std::invalid_argument("Incorrect transposed convolution weight count");

           
            const auto base = outputs.size();
            outputs.insert(outputs.end(), width * height, filter.bias());
            for (unsigned long channel = 0; channel < c.channels; ++channel) {
                for (unsigned long y = 0; y < c.HEIGHT; ++y) {
                    for (unsigned long x = 0; x < c.WIDTH; ++x) {
                        const auto input = inputs[(channel * c.HEIGHT + y) * c.WIDTH + x];
                        
                        for (unsigned long u = 0; u < c.kernel_width; ++u) {
                            const auto col = x * c.stride_width + u;
                            if (col < c.padding_width || col - c.padding_width >= width) continue;
                            for (unsigned long v = 0; v < c.kernel_height; ++v) {
                                const auto row = y * c.stride_height + v;
                                if (row < c.padding_height || row - c.padding_height >= height) continue;
                                const auto k = (channel * c.kernel_width + u) * c.kernel_height + v;
                                auto& pixel = outputs[base + (row - c.padding_height) * width
                                                    + (col - c.padding_width)];
                                pixel = pixel + input * weights[k];
                            }
                        }
                    }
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

    void ConnexionAveragePooling2D::operator()(const std::vector<MICROGRAD::Value>& inputs,
                                              std::vector<MICROGRAD::Value>& outputs,
                                              const std::vector<Neurone>&) const {
        const auto area = MICROGRAD::GraphManager::getCurrent().newNode(kernel_width * kernel_height);
        for (unsigned long channel = 0; channel < channels; ++channel) {
            for (unsigned long y = 0; y <= HEIGHT + 2 * padding_height - kernel_height; y += stride_height) {
                for (unsigned long x = 0; x <= WIDTH + 2 * padding_width - kernel_width; x += stride_width) {
                    auto sum = padding_value;
                    for (unsigned long v = 0; v < kernel_height; ++v) {
                        if (y + v < padding_height || y + v >= padding_height + HEIGHT) continue;
                        const auto row = channel * HEIGHT + y + v - padding_height;
                        for (unsigned long u = 0; u < kernel_width; ++u) {
                            if (x + u < padding_width || x + u >= padding_width + WIDTH) continue;
                            sum = sum + inputs[row * WIDTH + x + u - padding_width];
                        }
                    }
                    outputs.push_back(sum / area);
                }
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
