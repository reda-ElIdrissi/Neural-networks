#include <iostream>
#include <vector>
#include <algorithm>
#include <iterator>
#include <stdexcept>
#include <cstddef>

#include "networkmanager/include/NetworkManager.hpp"
#include "cifar10_loader.hpp"
#include "neural/include/layerspecs.hpp"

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

int main(){
    Dataset training_data = MNIST::load("data/mnist/train-images.idx3-ubyte",
                                        "data/mnist/train-labels.idx1-ubyte",
                                        10000
                                        )

    Dataset test_data = MNIST::load("data/mnist/t10k-images.idx3-ubyte",
                                    "data\mnist\t10k-labels.idx1-ubyte",
                                    10000
                                    )
}
