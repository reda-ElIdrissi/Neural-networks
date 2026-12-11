#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace MNIST {

constexpr std::size_t IMAGE_SIZE = 28 * 28;
constexpr std::size_t CLASS_COUNT = 10;

struct Dataset {
    // Flattened arrays: inputs[i * 784 + pixel], expected[i * 10 + digit].
    std::vector<double> inputs;
    std::vector<double> expected;
    std::vector<std::uint8_t> labels;

    std::size_t size() const { return labels.size(); }
};

inline std::uint32_t readBigEndian32(std::ifstream& stream) {
    std::array<unsigned char, 4> bytes{};
    if (!stream.read(reinterpret_cast<char*>(bytes.data()), bytes.size())) {
        throw std::runtime_error("Invalid or truncated MNIST IDX header");
    }
    return (std::uint32_t(bytes[0]) << 24)
         | (std::uint32_t(bytes[1]) << 16)
         | (std::uint32_t(bytes[2]) << 8)
         | std::uint32_t(bytes[3]);
}

// Input files must be decompressed IDX (-ubyte), not .gz files.
// maxSamples == 0 means load the entire file.
inline Dataset load(const std::string& imagePath,
                    const std::string& labelPath,
                    std::size_t maxSamples = 0) {
    std::ifstream images(imagePath, std::ios::binary);
    std::ifstream labels(labelPath, std::ios::binary);
    if (!images) throw std::runtime_error("Cannot open MNIST images: " + imagePath);
    if (!labels) throw std::runtime_error("Cannot open MNIST labels: " + labelPath);

    const auto imageMagic = readBigEndian32(images);
    const auto imageCount = readBigEndian32(images);
    const auto rows = readBigEndian32(images);
    const auto cols = readBigEndian32(images);

    const auto labelMagic = readBigEndian32(labels);
    const auto labelCount = readBigEndian32(labels);

    if (imageMagic != 2051 || labelMagic != 2049) {
        throw std::runtime_error("Invalid MNIST IDX magic number");
    }
    if (rows != 28 || cols != 28) {
        throw std::runtime_error("Expected 28x28 MNIST images");
    }
    if (imageCount != labelCount) {
        throw std::runtime_error("Different numbers of MNIST images and labels");
    }

    const std::size_t n = maxSamples == 0
        ? std::size_t(imageCount)
        : std::min(std::size_t(imageCount), maxSamples);

    Dataset data;
    data.inputs.resize(n * IMAGE_SIZE);
    data.expected.resize(n * CLASS_COUNT, 0.0);
    data.labels.reserve(n);

    std::array<unsigned char, IMAGE_SIZE> pixels{};
    for (std::size_t i = 0; i < n; ++i) {
        if (!images.read(reinterpret_cast<char*>(pixels.data()), pixels.size())) {
            throw std::runtime_error("Truncated MNIST image data");
        }
        unsigned char digit = 0;
        if (!labels.read(reinterpret_cast<char*>(&digit), 1)) {
            throw std::runtime_error("Truncated MNIST label data");
        }
        if (digit >= CLASS_COUNT) {
            throw std::runtime_error("Invalid MNIST digit label");
        }
        for (std::size_t j = 0; j < IMAGE_SIZE; ++j) {
            data.inputs[i * IMAGE_SIZE + j] = double(pixels[j]) / 255.0;
        }
        data.expected[i * CLASS_COUNT + digit] = 1.0; // one-hot
        data.labels.push_back(digit);
    }
    return data;
}

} // namespace MNIST
