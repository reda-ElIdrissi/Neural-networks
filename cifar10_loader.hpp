#pragma once

#include <array>
#include <fstream>
#include <vector>
#include <string>
#include <stdexcept>

namespace CIFAR10 {

    struct Dataset {
        std::vector<double> inputs;
        std::vector<double> expected;
        std::vector<int> labels;

        size_t size() const {
            return labels.size();
        }
    };

    inline Dataset load(
        const std::string& path,
        size_t maxSamples = 1000
    ) {
        std::ifstream file(path, std::ios::binary);

        if (!file)
            throw std::runtime_error("Cannot open " + path);

        Dataset dataset;

        std::array<unsigned char, 3073> buffer;

        while (dataset.size() < maxSamples) {

            file.read(
                reinterpret_cast<char*>(buffer.data()),
                buffer.size()
            );

            if (!file) {
                if (file.eof() && file.gcount() == 0)
                    break;

                throw std::runtime_error("Invalid CIFAR file");
            }

            int label = buffer[0];

            if (label >= 10)
                throw std::runtime_error("Invalid label");

            dataset.labels.push_back(label);

            // Normalize RGB pixels
            for (size_t i = 1; i < buffer.size(); i++) {
                dataset.inputs.push_back(buffer[i] / 255.0);
            }

            // One-hot encoding
            for (int i = 0; i < 10; i++) {
                dataset.expected.push_back(
                    i == label ? 1.0 : 0.0
                );
            }
        }

        return dataset;
    }
}
