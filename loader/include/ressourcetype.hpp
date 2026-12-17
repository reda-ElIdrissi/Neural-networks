#pragma once
#include <cstdint>

namespace LOADER{

    enum class DataType : std::uint8_t {
        INT32,
        FLOAT32,
        FLOAT64,
        STRING,
        VECTOR
    };

    enum class SerializedLayerType : std::uint8_t {
        DENSE = 1,
        CONV2D = 2,
        AVERAGE_POOLING = 3,
        CONV_TRANSPOSE2D = 4
    };

    enum class SerializedActivationFunction : std::uint8_t {
        TANH,
        GELU,
        SOFTMAX
    };

}
