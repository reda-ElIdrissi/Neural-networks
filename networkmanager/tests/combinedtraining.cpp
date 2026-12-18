#include "combinedtraining.hpp"
#include "AutoEncoder.hpp"
#include <cmath>
#include <cstddef>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {
    const NEURAL::DenseSpec scalar{1, NEURAL::tanhActivFunc{}};
    const NEURAL::Shape shape{1, 1, 1};

    template<class Base>
    struct TestModel : Base {
        using Base::Base;
        auto parameters() { return this->network().parameters(); }
    };

    void check(bool condition, const char* message) {
        if (!condition) throw std::runtime_error(message);
    }

    void near(double actual, double expected, const char* message) {
        check(std::abs(actual - expected) < 1e-10, message);
    }

    template<class F>
    void invalid(F action) {
        try {
            action();
        } catch (const std::invalid_argument&) {
            return;
        }
        throw std::runtime_error("Invalid combined training request was accepted");
    }

    void sharedGradient() {
        TestModel<ML::AutoEncoder> model(0, "ae", shape, {0.0}, TRAINING::SGD{0.1},
            TRAINING::MSE{}, TRAINING::SgdConfig{0.1}, scalar, scalar);
        TestModel<ML::NetworkManager> head("head", shape, model.getLatentLayerOutput(),
            TRAINING::SGD{0.05}, TRAINING::MSE{}, TRAINING::SgdConfig{0.05}, scalar);
        const auto ae = model.parameters();
        const auto branch = head.parameters();
        // Zero latent and output values give tanh derivative 1 on both branches.
        ae[0](0.0);
        ae[2](1.0);
        branch[0](2.0);
        const std::vector<double> targets{2.0, 2.0};
        ML::CombinedTraining combined(&model, &head);
        combined.train({0.5, 0.5}, {1.0, 1.0}, {targets.begin(), targets.end()}, {1}, 2, 1, {
            [&](double coeff) {
                // For each sample, dL/dlatent = -2 * 1 + -4 * 2.
                near(ae[1].getGradient(), -20, "Wrong accumulated shared gradient");
                near(ae[1].getData(), 0, "Manager 0 updated before its callback");
                model.optimize(coeff);
            },
            [&](double coeff) { head.optimize(coeff); }
        });
        near(ae[0].getData(), 0.5, "Encoder weight update");
        near(ae[1].getData(), 1.0, "Encoder bias updated more than once");
        near(ae[3].getData(), 0.2, "Decoder bias update");
        near(branch[1].getData(), 0.2, "Head bias update");
    }

    void supervisedClassification() {
        TestModel<ML::AutoEncoder> model(0, "ae", shape, {0.0}, TRAINING::SGD{0.1},
            TRAINING::MSE{}, TRAINING::SgdConfig{0.1}, NEURAL::DenseSpec{2, NEURAL::tanhActivFunc{}}, scalar);
        TestModel<ML::NetworkManager> head("digits", {2, 1, 1}, model.getLatentLayerOutput(),
            TRAINING::SGD{0.1}, TRAINING::CrossEntropy{}, TRAINING::SgdConfig{0.1},
            NEURAL::DenseSpec{10, NEURAL::SoftMaxActivFunc{}});
        const auto params = head.parameters();
        const auto encoder = model.parameters();
        for (const auto& param : params) param(0.0);
        // Only digit 7 depends on the two latent coordinates. Zero input gives
        // zero reconstruction error and uniform initial class probabilities.
        params[7 * 3](1.0);
        params[7 * 3 + 1](-1.0);
        std::vector<double> label(10, 0.0);
        label[7] = 1.0;
        ML::CombinedTraining combined(&model, &head);
        combined.train({0.0}, {0.0}, {label.cbegin(), label.cend()}, {10}, 16, 1, {
            [&](double coeff) { model.optimize(coeff); },
            [&](double coeff) { head.optimize(coeff); }
        });
        near(head.getLossOutput().getData(), std::log(10.0), "Wrong digit cross entropy");
        for (std::size_t digit = 0; digit < 10; ++digit)
            near(params[3 * digit + 2].getData(), digit == 7 ? 0.09 : -0.01, "Wrong digit bias");
        near(encoder[1].getData(), 0.09, "Missing classification gradient on first latent coordinate");
        near(encoder[3].getData(), -0.09, "Missing classification gradient on second latent coordinate");
    }

    void batchSequence() {
        TestModel<ML::AutoEncoder> model(0, "ae", shape, {0.0}, TRAINING::SGD{0},
            TRAINING::MSE{}, TRAINING::SgdConfig{0}, scalar, scalar);
        TestModel<ML::NetworkManager> head("head", shape, model.getLatentLayerOutput(),
            TRAINING::SGD{0}, TRAINING::MSE{}, TRAINING::SgdConfig{0},
            NEURAL::DenseSpec{2, NEURAL::tanhActivFunc{}});
        ML::NetworkManager other("other", shape, model.getLatentLayerOutput(),
            TRAINING::SGD{0}, TRAINING::MSE{}, TRAINING::SgdConfig{0}, scalar);
        const std::vector<double> inputs(5, 0.0);
        const std::vector<double> expected{1, 2, 3, 4, 5};
        const std::vector<double> labels{1, 10, 2, 20, 3, 30, 4, 40, 5, 50};
        const std::vector<double> extra{6, 7, 8, 9, 10};
        const auto outputs = head.getTrainingSnapshot();
        const auto otherOutputs = other.getTrainingSnapshot();
        const auto biases = head.parameters();
        const auto decoder = model.parameters();
        std::vector<double> coefficients;
        std::vector<int> order;

        ML::CombinedTraining combined(&model, &head, &other);
        combined.train(inputs, expected, {labels.begin(), labels.end(), extra.begin(), extra.end()},
                       {2, 1}, 2, 2, {
            [&](double coeff) {
                order.push_back(0);
                coefficients.push_back(coeff);
                model.optimize(coeff);
            },
            [&](double coeff) {
                order.push_back(1);
                const auto batch = (coefficients.size() - 1) % 3;
                const double last[] = {2, 4, 5};
                const double sums[] = {3, 7, 5};
                near(outputs.expected_value_begin->getData(), last[batch], "Wrong snapshot row");
                near((outputs.expected_value_begin + 1)->getData(), 10 * last[batch], "Wrong column");
                near(otherOutputs.expected_value_begin->getData(), last[batch] + 5, "Wrong second dataset");
                // With zero inputs, zero biases and frozen weights, both MSE outputs stay zero.
                near(decoder[3].getGradient(), -2 * sums[batch], "Wrong primary targets");
                near(biases[1].getGradient(), -sums[batch], "Skipped or repeated labels");
                near(biases[3].getGradient(), -10 * sums[batch], "Wrong second label gradient");
                head.optimize(coeff);
            },
            [&](double coeff) {
                order.push_back(2);
                other.optimize(coeff);
            }
        });
        check(coefficients == std::vector<double>{0.5, 0.5, 1, 0.5, 0.5, 1}, "Wrong batch scaling");
        check(order == std::vector<int>{0,1,2, 0,1,2, 0,1,2, 0,1,2, 0,1,2, 0,1,2}, "Wrong callback order");
    }

    void validation() {
        ML::AutoEncoder model(0, {0.0}, shape, scalar, scalar);
        ML::NetworkManager head("head", shape, model.getLatentLayerOutput(),
            TRAINING::SGD{0.1}, TRAINING::MSE{}, TRAINING::SgdConfig{0.1}, scalar);
        invalid([] { ML::CombinedTraining empty({}); });
        invalid([&] { ML::CombinedTraining repeated(&model, &model); });
        invalid([&] { ML::CombinedTraining missing(&model, nullptr); });

        ML::CombinedTraining combined(&model, &head);
        const std::vector<double> data{1, 2};
        const std::vector<TRAINING::Iter> range{data.begin(), data.end()};
        int calls = 0;
        const auto count = [&](double) { ++calls; };
        const TRAINING::OptimizeCallbacks callbacks{count, count};
        invalid([&] { combined.train(data, data, range, {1}, 0, 1, callbacks); });
        invalid([&] { combined.train(data, {1}, range, {1}, 1, 1, callbacks); });
        invalid([&] { combined.train(data, data, {}, {1}, 1, 1, callbacks); });
        invalid([&] { combined.train(data, data, range, {}, 1, 1, callbacks); });
        invalid([&] { combined.train(data, data, range, {2}, 1, 1, callbacks); });
        invalid([&] { combined.train(data, data, {data.begin(), data.begin()+1}, {1}, 1, 1, callbacks); });
        invalid([&] { combined.train(data, data, {data.end(), data.begin()}, {1}, 1, 1, callbacks); });
        invalid([&] { combined.train(data, data, range, {1}, 1, 1, {count}); });
        invalid([&] { combined.train(data, data, range, {1}, 1, 1, {count, {}}); });
        check(calls == 0, "Optimizer called before validation completed");

        ML::CombinedTraining single(&model);
        single.train(data, data, {}, {}, 10, 1, {count});
        check(calls == 1, "Expected one partial batch for a single manager");
    }
}

int main() {
    try {
        sharedGradient();
        supervisedClassification();
        batchSequence();
        validation();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
