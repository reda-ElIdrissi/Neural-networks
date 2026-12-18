#include <iostream>
#include <vector>
#include <algorithm>
#include <iterator>
#include <stdexcept>
#include <cstddef>
#include <charconv>
#include <cmath>
#include <string>

#include "networkmanager/include/NetworkManager.hpp"
#include "networkmanager/include/AutoEncoder.hpp"
#include "networkmanager/include/combinedtraining.hpp"
#include "cifar10_loader.hpp"
#include "neural/include/layerconfig.hpp"
#include "neural/include/layerspecs.hpp"
#include "mnist_loader.hpp"
#include "training/include/loss.hpp"

int cifar10CNN() {
    std::cerr << "Program started" << std::endl;

    constexpr std::size_t imageSize = 3 * 32 * 32;
    constexpr std::size_t classCount = 10;
    constexpr unsigned long epochs = 20;
    constexpr unsigned long batchSize = 16;
    constexpr double lr = 0.01;

    const char* classNames[] = {
        "Airplane", "Automobile", "Bird", "Cat", "Deer",
        "Dog", "Frog", "Horse", "Ship", "Truck"
    };

    auto train = CIFAR10::load(
        "data/cifar10/data_batch_1.bin", 15000
    );

    std::cerr << "Training dataset loaded: "
              << train.size() << " images" << std::endl;

    auto test = CIFAR10::load(
        "data/cifar10/test_batch.bin", 500
    );

    std::cerr << "Test dataset loaded: "
              << test.size() << " images" << std::endl;

    if (train.size() == 0 || test.size() == 0) {
        throw std::runtime_error("Empty dataset");
    }

    ML::NetworkManager manager(
        "cifar10_convolution",
        NEURAL::Shape{3, 32, 32},
        std::vector<double>(imageSize, 0.0),

        TRAINING::SGD{lr},
        TRAINING::CrossEntropy{},
        TRAINING::SgdConfig{lr},

        NEURAL::Conv2DSpec{3, 1, 2, 8, NEURAL::GeLUActivFunc{}},
        NEURAL::Conv2DSpec{3, 1, 2, 16, NEURAL::GeLUActivFunc{}},
        NEURAL::DenseSpec{32, NEURAL::GeLUActivFunc{}},
        NEURAL::DenseSpec{10, NEURAL::SoftMaxActivFunc{}}
    );

    std::cerr << "Network constructed" << std::endl;


    manager.train(train.inputs, train.expected, batchSize, epochs);




    // Testing
    std::size_t correct = 0;
    std::vector<int> predictions;
    predictions.reserve(test.size());

    for (std::size_t i = 0; i < test.size(); ++i) {
        std::vector<double> image(
            test.inputs.begin() + i * imageSize,
            test.inputs.begin() + (i + 1) * imageSize
        );

        auto outputs = manager.predict(image);

        if (outputs.size() != classCount) {
            throw std::runtime_error("Unexpected number of outputs");
        }

        int predicted = static_cast<int>(std::distance(
            outputs.begin(),
            std::max_element(outputs.begin(), outputs.end())
        ));

        predictions.push_back(predicted);

        if (predicted == test.labels[i]) {
            ++correct;
        }
    }

    // Accuracy
    double accuracy = 100.0 * correct / test.size();

    // Predicted vs Expected
    for (std::size_t i = 0; i < test.size(); ++i) {
        std::cout << "Sample " << i
                  << " | Predicted: " << classNames[predictions[i]]
                  << " | Expected: " << classNames[test.labels[i]]
                  << (predictions[i] == test.labels[i]
                      ? " [OK]" : " [FAIL]")
                  << '\n';
    }

    std::cout << "\nCorrect: " << correct << "/" << test.size()
              << "\nAccuracy: " << accuracy << "%\n\n";

    manager.exportModel();

    std::vector<std::string> saved_models =  manager.viewModels();
    for(auto& model_name : saved_models){
        std::cout << model_name << "%\n\n";
    }


    return 0;
}

namespace {
    double reconstructionMSE(ML::NetworkManager& model, const std::vector<double>& pixels,
                             std::size_t imageSize) {
        if (pixels.empty() || pixels.size() % imageSize != 0)
            throw std::runtime_error("Invalid test images");
        double error = 0.0;
        for (std::size_t start = 0; start < pixels.size(); start += imageSize) {
            const auto first = pixels.begin() + start;
            const auto output = model.predict(std::vector<double>(first, first + imageSize));
            if (output.size() != imageSize)
                throw std::runtime_error("Unexpected reconstruction size");
            for (std::size_t i = 0; i < imageSize; ++i) {
                const double difference = output[i] - pixels[start + i];
                error += difference * difference;
            }
        }
        if (!std::isfinite(error))
            throw std::runtime_error("Non-finite reconstruction error");
        return error / pixels.size();
    }
}

int supervised_mnist_autoencoder(unsigned long samples = 60000, unsigned long epochs = 5) {
    constexpr auto imageSize = MNIST::IMAGE_SIZE;
    constexpr unsigned long classCount = MNIST::CLASS_COUNT;
    constexpr unsigned long batchSize = 16;
    constexpr double lr = 0.04;
    auto train = MNIST::load("data/mnist/train-images.idx3-ubyte",
                             "data/mnist/train-labels.idx1-ubyte", samples);
    if (train.size() == 0) throw std::runtime_error("Empty MNIST dataset");
    const auto test = MNIST::load("data/mnist/t10k-images.idx3-ubyte",
                                  "data/mnist/t10k-labels.idx1-ubyte", 100);

    // 1x28x28 -> 8x14x14 -> 12x7x7 -> 2x1x1 -> 12x7x7 -> 8x14x14 -> 1x28x28
    constexpr unsigned long latentLayer = 2;  // Zero-based index of the third convolution.
    ML::AutoEncoder model(latentLayer,
        "supervised_mnist_autoencoderV1", NEURAL::Shape{1, 28, 28}, std::vector<double>(imageSize),
        TRAINING::SGD{lr}, TRAINING::MSE{}, TRAINING::SgdConfig{lr},
        NEURAL::Conv2DSpec{4, 1, 2, 8, NEURAL::GeLUActivFunc{}},
        NEURAL::Conv2DSpec{4, 1, 2, 12, NEURAL::GeLUActivFunc{}},

        NEURAL::Conv2DSpec{7, 0, 1, 2, NEURAL::tanhActivFunc{}},

        NEURAL::ConvTransSpec{7, 0, 1, 12, NEURAL::GeLUActivFunc{}},
        NEURAL::ConvTransSpec{4, 1, 2, 8, NEURAL::GeLUActivFunc{}},
        NEURAL::ConvTransSpec{4, 1, 2, 1, NEURAL::tanhActivFunc{}}
    );

    // Share the latent graph nodes so classification gradients reach the encoder.
    ML::NetworkManager classifier(
        "supervised_mnist_classifierV1", NEURAL::Shape{2, 1, 1}, model.getLatentLayerOutput(),
        TRAINING::SGD{lr}, TRAINING::CrossEntropy{}, TRAINING::SgdConfig{lr},
        NEURAL::DenseSpec{classCount, NEURAL::SoftMaxActivFunc{}}
    );
    ML::CombinedTraining combined(&model, &classifier);

    std::cerr << "MNIST images: " << train.size() << "\nInitial test MSE: "
              << reconstructionMSE(model, test.inputs, imageSize) << '\n';
    combined.train(train.inputs, train.inputs,
                   {train.expected.cbegin(), train.expected.cend()}, {classCount},
                   batchSize, epochs, {
                       [&model](double coeff) { model.optimize(coeff); },
                       [&classifier](double coeff) { classifier.optimize(coeff); }
                   });
    std::cerr << "Final test MSE: " << reconstructionMSE(model, test.inputs, imageSize) << '\n';
    model.exportModel();
    classifier.exportModel();
    std::cout << "Saved supervised_mnist_autoencoderV1 and supervised_mnist_classifierV1 in data/models/\n";
    return 0;
}

int mnist_autoencoder(unsigned long samples = 60000, unsigned long epochs = 5) {
    constexpr auto imageSize = MNIST::IMAGE_SIZE;
    constexpr unsigned long batchSize = 16;
    constexpr double lr = 0.04;
    auto train = MNIST::load("data/mnist/train-images.idx3-ubyte",
                             "data/mnist/train-labels.idx1-ubyte", samples);
    if (train.size() == 0) throw std::runtime_error("Empty MNIST dataset");
    const auto test = MNIST::load("data/mnist/t10k-images.idx3-ubyte",
                                  "data/mnist/t10k-labels.idx1-ubyte", 100);

    // 1x28x28 -> 8x6x6 -> 12x3x3 -> 2x1x1 -> 12x3x3 -> 8x6x6 -> 1x28x28
    constexpr unsigned long latentLayer = 2;  // Zero-based index of the third convolution.
    ML::AutoEncoder model(latentLayer,
        "mnist_autoencoder", NEURAL::Shape{1, 28, 28}, std::vector<double>(imageSize),
        TRAINING::SGD{lr}, TRAINING::MSE{}, TRAINING::SgdConfig{lr},
        NEURAL::Conv2DSpec{4, 1, 2, 8, NEURAL::GeLUActivFunc{}},
        NEURAL::Conv2DSpec{4, 1, 2, 12, NEURAL::GeLUActivFunc{}},

        NEURAL::Conv2DSpec{7, 0, 1, 2, NEURAL::tanhActivFunc{}},

        NEURAL::ConvTransSpec{7, 0, 1, 12, NEURAL::GeLUActivFunc{}},
        NEURAL::ConvTransSpec{4, 1, 2, 8, NEURAL::GeLUActivFunc{}},
        NEURAL::ConvTransSpec{4, 1, 2, 1, NEURAL::tanhActivFunc{}}
    );

    std::cerr << "MNIST images: " << train.size() << "\nInitial test MSE: "
              << reconstructionMSE(model, test.inputs, imageSize) << '\n';
    // Trainer copies both arguments. Limit those copies to 10,000 images at a time.
    constexpr std::size_t blockSize = 10000 * imageSize;
    for (unsigned long epoch = 0; epoch < epochs; ++epoch) {
        std::cerr << "MNIST epoch " << epoch + 1 << '/' << epochs << '\n';
        for (std::size_t start = 0; start < train.inputs.size(); start += blockSize) {
            const auto end = std::min(start + blockSize, train.inputs.size());
            std::vector<double> images(train.inputs.begin() + start, train.inputs.begin() + end);
            model.train(images, batchSize, 1);
        }
    }
    std::cerr << "Final test MSE: " << reconstructionMSE(model, test.inputs, imageSize) << '\n';
    model.exportModel();
    std::cout << "Saved mnist_autoencoder in data/models/\n";
    return 0;
}

int cifar10_autoencoder(unsigned long samples = 50000, unsigned long epochs = 5) {
    constexpr std::size_t imageSize = 3 * 32 * 32;
    constexpr unsigned long batchSize = 16;
    constexpr double lr = 0.04;
    const auto test = CIFAR10::load("data/cifar10/test_batch.bin", 100);

    // 3x32x32 -> 8x16x16 -> 12x8x8 (768 latent values) -> 8x16x16 -> 3x32x32
    ML::AutoEncoder model(2,
        "cifar10_autoencoder_2", NEURAL::Shape{3, 32, 32}, std::vector<double>(imageSize),
        TRAINING::SGD{lr}, TRAINING::MSE{}, TRAINING::SgdConfig{lr},
        NEURAL::Conv2DSpec{4, 1, 2, 8, NEURAL::GeLUActivFunc{}},
        NEURAL::Conv2DSpec{4, 1, 2, 12, NEURAL::SoftMaxActivFunc{}},
        NEURAL::Conv2DSpec{7, 0, 1, 2, NEURAL::tanhActivFunc{}},
        NEURAL::ConvTransSpec{7, 0, 1, 12, NEURAL::GeLUActivFunc{}},
        NEURAL::ConvTransSpec{4, 1, 2, 8, NEURAL::tanhActivFunc{}},
        NEURAL::ConvTransSpec{4, 1, 2, 1, NEURAL::tanhActivFunc{}}
    );

    std::cerr << "Initial test MSE: " << reconstructionMSE(model, test.inputs, imageSize) << '\n';
    for (unsigned long epoch = 0; epoch < epochs; ++epoch) {
        std::size_t remaining = samples;
        for (int file = 1; file <= 5 && remaining > 0; ++file) {
            auto train = CIFAR10::load("data/cifar10/data_batch_" + std::to_string(file) + ".bin",
                                       remaining);
            if (train.size() == 0) throw std::runtime_error("Empty CIFAR-10 batch");
            std::cerr << "CIFAR-10 epoch " << epoch + 1 << '/' << epochs
                      << ", file " << file << ", images: " << train.size() << '\n';
            model.train(train.inputs, batchSize, 1);
            remaining -= train.size();
        }
    }
    std::cerr << "Final test MSE: " << reconstructionMSE(model, test.inputs, imageSize) << '\n';
    model.exportModel();
    std::cout << "Saved cifar10_autoencoder in data/models/\n";
    return 0;
}

int main(int argc, char** argv) {
    try {
        const std::string dataset = argc > 1 ? argv[1] : "";
        if (argc > 4 || (dataset != "mnist" && dataset != "mnist-supervised" && dataset != "cifar10")) {
            std::cerr << "Usage: networkmanager_app <mnist|mnist-supervised|cifar10> [images] [epochs]\n";
            return 1;
        }
        const auto positiveNumber = [](const std::string& arg) {
            unsigned long value = 0;
            const auto end = arg.data() + arg.size();
            const auto result = std::from_chars(arg.data(), end, value);
            if (result.ec != std::errc{} || result.ptr != end || value == 0)
                throw std::invalid_argument("Expected a positive integer: " + arg);
            return value;
        };
        const auto limit = dataset == "cifar10" ? 50000UL : 60000UL;
        const auto samples = argc > 2 ? positiveNumber(argv[2]) : limit;
        const auto epochs = argc > 3 ? positiveNumber(argv[3]) : 5UL;
        if (samples > limit) throw std::invalid_argument("Too many images for this dataset");
        if (dataset == "mnist-supervised") return supervised_mnist_autoencoder(samples, epochs);
        return dataset == "mnist" ? mnist_autoencoder(samples, epochs)
                                  : cifar10_autoencoder(samples, epochs);
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
