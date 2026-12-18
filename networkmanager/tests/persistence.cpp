#include "NetworkManager.hpp"
#include "AutoEncoder.hpp"
#include "ressourcemanager.hpp"
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <stdexcept>

namespace fs = std::filesystem;

namespace {
    void check(bool passed, const char* message) {
        if (!passed) throw std::runtime_error(message);
    }

    void roundTrip() {
        LOADER::RessourceManager storage;
        check(storage.viewModels().empty(), "Expected an empty model directory");
        check(!fs::exists("data/models"), "Expected a fresh working directory");
        std::vector<double> input{0.2, -0.3};
        ML::NetworkManager source("dense", {1, 2, 1}, input, TRAINING::SGD{0.1},
            TRAINING::MSE{}, TRAINING::SgdConfig{0.1},
            NEURAL::DenseSpec{3, NEURAL::tanhActivFunc{}},
            NEURAL::DenseSpec{1, NEURAL::tanhActivFunc{}});
        const auto original = source.predict(input);
        source.exportModel();
        check(fs::file_size("data/models/manifest.ai") > 0, "First export did not create the manifest");
        const auto first = storage.load(0);
        check(first.parameters.size() == 13, "Expected nine weights and four biases");
        source.train(input, {original[0] + 1.0}, 1, 1);
        const auto trained = source.predict(input);
        source.exportModel();
        const auto second = storage.load(1);
        check(first.weight_path != second.weight_path, "Reused a weights file");
        check(first.parameters == storage.load(0).parameters, "Overwrote the first snapshot");
        check(first.parameters != second.parameters && original != trained, "Updates missing");
        check(source.viewModels() == std::vector<std::string>{"dense", "dense"}, "Wrong model list");
        ML::NetworkManager frozen(1, TRAINING::SGD{0.1}, TRAINING::MSE{}, TRAINING::SgdConfig{0.0});
        check(frozen.predict(input) == trained, "Constructor did not load the saved network");
        frozen.train(input, {trained[0] + 1.0}, 1, 1);
        check(frozen.predict(input) == trained, "Constructor ignored the optimizer configuration");
        try {
            ML::NetworkManager missing(99, TRAINING::SGD{0.1}, TRAINING::MSE{}, TRAINING::SgdConfig{0.1});
            throw std::logic_error("Missing model accepted");
        } catch (const std::out_of_range&) {}

        std::vector<double> image(16, 0.5);
        ML::NetworkManager target("conv", {1, 4, 4}, image, TRAINING::SGD{0.1},
            TRAINING::MSE{}, TRAINING::SgdConfig{0.1},
            NEURAL::Conv2DSpec{3, 1, 1, 2, NEURAL::GeLUActivFunc{}},
            NEURAL::AvPool2DSpec{2, 0, 2, NEURAL::tanhActivFunc{}},
            NEURAL::DenseSpec{2, NEURAL::SoftMaxActivFunc{}});
        const auto convolution = target.predict(image);
        target.exportModel();
        check(storage.load(2).parameters.size() == 38, "Incorrect convolution parameter count");
        target.importModel(1);
        check(target.predict(input) == trained, "Dense predictions changed on reload");
        target.exportModel();
        check(storage.load(3).parameters == second.parameters, "Weights or biases changed on reload");
        target.train(input, {trained[0] - 1.0}, 1, 1);
        check(target.predict(input) != trained, "Training did not resume on restored outputs");
        const auto graphSize = MICROGRAD::GraphManager::getCurrent().size();
        target.importModel(0);
        check(target.predict(input) == original, "First snapshot not restored");
        check(MICROGRAD::GraphManager::getCurrent().size() == graphSize, "Rebuilt an identical graph");
        target.importModel(2);
        check(target.predict(image) == convolution, "Convolution predictions changed on reload");

        fs::create_directory("external");
        fs::copy_file("data/models/manifest.ai", "external/manifest.ai");
        const auto external = fs::path("external") / first.weight_path.filename();
        fs::copy_file(first.weight_path, external);
        target.importNewModel(external.string());
        fs::remove(external);
        check(storage.load(4).parameters == first.parameters, "External weights were not copied");

        auto invalid = first;
        invalid.parameters.pop_back();
        try {
            storage.save(invalid);
            throw std::logic_error("Incomplete model accepted");
        } catch (const std::invalid_argument&) {
            check(storage.viewModels().size() == 5, "Incomplete model registered");
        }

        fs::resize_file(second.weight_path, sizeof(unsigned long) + 1);
        try {
            target.importModel(1);
            throw std::logic_error("Truncated weights accepted");
        } catch (const std::runtime_error&) {
            check(target.predict(image) == convolution, "Failed import changed the active model");
        }
    }

    void decoderRoundTrip() {
        std::vector<double> input{0.5, -0.2, 0.1, 0.4};
        ML::NetworkManager decoder("decoder", {1, 2, 2}, input, TRAINING::SGD{0.1},
            TRAINING::MSE{}, TRAINING::SgdConfig{0.1},
            NEURAL::ConvTransSpec{3, 1, 2, 2, NEURAL::tanhActivFunc{}, 1},
            NEURAL::Conv2DSpec{1, 0, 1, 1, NEURAL::tanhActivFunc{}});
        const auto result = decoder.predict(input);
        check(result.size() == 16, "Expected a 4x4 decoder output");
        decoder.exportModel();
        const auto id = static_cast<unsigned long>(decoder.viewModels().size() - 1);
        decoder.importModel(0);
        decoder.importModel(id);
        check(decoder.predict(input) == result, "Decoder changed after import");
        const auto size = MICROGRAD::GraphManager::getCurrent().size();
        decoder.importModel(id);
        check(MICROGRAD::GraphManager::getCurrent().size() == size, "Decoder was rebuilt");
    }

    void autoEncoderRoundTrip() {
        std::vector<double> input{0.5, -0.25};
        ML::AutoEncoder model(0, input, {1, 2, 1},
            NEURAL::DenseSpec{1, NEURAL::tanhActivFunc{}},
            NEURAL::DenseSpec{2, NEURAL::tanhActivFunc{}});
        model.train(input, 1, 1);
        const auto prediction = model.predict(input);
        const auto latent = model.encode().front().getData();
        model.exportModel();
        const auto id = static_cast<unsigned long>(model.viewModels().size() - 1);
        model.train(input, 1, 1);
        model.importModel(id);
        check(model.encode(input).front().getData() == latent, "Latent vector changed on reload");
        const auto decoded = model.decode();
        for (std::size_t i = 0; i < prediction.size(); ++i)
            check(decoded.at(i).getData() == prediction[i], "Reconstruction changed on reload");
        ML::AutoEncoder restored(id, TRAINING::SGD{0.1}, TRAINING::MSE{}, TRAINING::SgdConfig{0.1});
        check(restored.encode(input).front().getData() == latent, "Latent vector lost on construction");
        check(restored.predict(input) == prediction, "Constructor did not restore decoder weights");
        restored.train(input, 1, 1);
        check(restored.predict(input) != prediction, "Imported autoencoder did not resume training");
    }

    void latentLayerRoundTrip() {
        const auto activation = NEURAL::tanhActivFunc{};
        std::vector<double> input{0.5, -0.25};
        ML::AutoEncoder original(0, input, {1, 2, 1},
            NEURAL::DenseSpec{3, activation}, NEURAL::DenseSpec{1, activation},
            NEURAL::DenseSpec{2, activation});
        original.exportModel();
        const auto id = static_cast<unsigned long>(original.viewModels().size() - 1);
        ML::AutoEncoder loaded(id, TRAINING::SGD{0.1}, TRAINING::MSE{}, TRAINING::SgdConfig{0.1});
        check(loaded.encode(input).size() == 3, "Saved latent layer ignored");
        LOADER::RessourceManager storage;
        auto legacy = storage.load(id);
        legacy.latent_layer.reset();
        storage.save(legacy);
        loaded.importModel(id + 1);
        check(loaded.encode(input).size() == 1, "Missing legacy bottleneck");
        ML::AutoEncoder manual(id + 1, TRAINING::SGD{0.1}, TRAINING::MSE{}, TRAINING::SgdConfig{0.1}, 0);
        check(manual.encode(input).size() == 3, "Explicit latent layer ignored");
        try {
            loaded.importModel(0);
            throw std::logic_error("Imported a non-reconstruction model");
        } catch (const std::invalid_argument&) {
            check(loaded.encode(input).size() == 1, "Failed import changed the latent layer");
        }
    }

    void weightNameCollisions() {
        LOADER::RessourceManager storage;
        fs::create_directories("data/models");
        std::ofstream("data/models/manifest.ai").close();
        const fs::path occupied = "data/models/weights-0.bin";
        std::ofstream(occupied, std::ios::binary) << "existing";
        ML::NetworkManager model("same", {1, 1, 1}, {0.5}, TRAINING::SGD{0.1},
            TRAINING::MSE{}, TRAINING::SgdConfig{0.1}, NEURAL::DenseSpec{1, NEURAL::tanhActivFunc{}});
        model.exportModel();
        const auto first = storage.load(0);
        std::string contents;
        std::ifstream(occupied, std::ios::binary) >> contents;
        check(contents == "existing" && first.weight_path != occupied, "Overwrote an unlisted file");

        // Deleting the file must not release a name still owned by a manifest entry.
        fs::remove(first.weight_path);
        model.exportModel();
        const auto second = storage.load(1);
        check(second.weight_path != first.weight_path, "Reused a path still in the manifest");
        check(second.parameters == first.parameters, "New snapshot is unreadable");
        try {
            storage.load(0);
            throw std::logic_error("Missing snapshot resolved to another model");
        } catch (const std::runtime_error&) {
            check(!fs::exists(first.weight_path), "Recreated the deleted snapshot");
        }
    }
}

int main() {
    const auto original = fs::current_path();
    const auto work = fs::temp_directory_path() / ("micrograd-test-" + std::to_string(std::random_device{}()));
    if (!fs::create_directory(work)) return 1;
    int result = 0;
    try {
        fs::current_path(work);
        roundTrip();
        decoderRoundTrip();
        autoEncoderRoundTrip();
        latentLayerRoundTrip();
        fs::create_directory("collisions");
        fs::current_path("collisions");
        weightNameCollisions();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        result = 1;
    }
    fs::current_path(original);
    fs::remove_all(work);
    return result;
}
