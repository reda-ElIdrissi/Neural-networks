#include "AutoEncoder.hpp"
#include <iostream>
#include <stdexcept>

namespace {
    void check(bool condition, const char* message) {
        if (!condition) throw std::runtime_error(message);
    }

    void testLatentSpace() {
        ML::AutoEncoder model(0, std::vector<double>(28 * 28), NEURAL::Shape{1, 28, 28},
            NEURAL::Conv2DSpec{3, 1, 2, 2, NEURAL::tanhActivFunc{}},
            NEURAL::ConvTransSpec{3, 1, 2, 1, NEURAL::tanhActivFunc{}, 1});
        check(model.encode().size() == 2 * 14 * 14, "Unexpected latent shape");
        model.setLatentSpace(std::vector<double>(2 * 14 * 14, 0.0));
        const auto decoded = model.decode();
        check(decoded.size() == 28 * 28, "Unexpected reconstruction shape");
        for (const auto& pixel : decoded)
            check(pixel.getData() == 0.0, "Expected zero output for zero latent vector and biases");
    }

    void testTraining() {
        const NEURAL::DenseSpec layer{1, NEURAL::tanhActivFunc{}};
        ML::AutoEncoder model(1, "test", {1, 1, 1}, {0.0}, TRAINING::SGD{0.01},
                              TRAINING::MSE{}, TRAINING::SgdConfig{0.01}, layer, layer, layer);
        ML::NetworkManager& manager = model;
        std::vector<double> sample{0.5};
        const auto before = manager.predict(sample);
        model.train(sample, 1, 1);
        const auto after = manager.predict(sample);
        check(before != after, "Training did not update the managed network");
        manager.predict({0.0});
        model.encode(sample);
        check(model.decode().at(0).getData() == after[0], "Decoder did not use the trained weights");

        try {
            ML::AutoEncoder invalid(1, {0.0}, {1, 1, 1}, layer, NEURAL::DenseSpec{4, NEURAL::tanhActivFunc{}});
            throw std::runtime_error("Accepted the output layer as the latent layer");
        } catch (const std::invalid_argument&) {}
    }
}

int main() {
    try {
        testLatentSpace();
        testTraining();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
