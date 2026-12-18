#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include "AutoEncoder.hpp"

namespace py = pybind11;

namespace {
    // Return a snapshot so later graph evaluations cannot change Python results.
    std::vector<double> values(const std::vector<MICROGRAD::Value>& nodes) {
        std::vector<double> result;
        result.reserve(nodes.size());
        for (const auto& node : nodes) result.push_back(node.getData());
        return result;
    }
}

PYBIND11_MODULE(AutoEncoder, m) {
    m.doc() = "Load and train autoencoders from data/models in the working directory.";

    py::class_<TRAINING::SGD>(m, "SGD")
        .def(py::init<double>(), py::arg("learning_rate") = 0.01);
    py::class_<TRAINING::SgdConfig>(m, "SgdConfig")
        .def(py::init<double>(), py::arg("learning_rate") = 0.01)
        .def_readwrite("learning_rate", &TRAINING::SgdConfig::learning_rate);
    py::class_<TRAINING::MSE>(m, "MSE").def(py::init<>());
    py::class_<TRAINING::CrossEntropy>(m, "CrossEntropy").def(py::init<>());

    py::class_<ML::AutoEncoder>(m, "AutoEncoder")
        .def(py::init<unsigned long, TRAINING::SGD, TRAINING::LossFunction,
                      TRAINING::SgdConfig, std::optional<unsigned long>>(),
             py::arg("id"), py::arg("optimizer") = TRAINING::SGD{0.01},
             py::arg("loss") = TRAINING::MSE{}, py::arg("config") = TRAINING::SgdConfig{0.01},
             py::arg("latent_layer") = py::none(),
             "Load a zero-based model ID. SgdConfig sets the effective learning rate.")
        .def_property_readonly("latent_layer", &ML::AutoEncoder::getLatentLayer)
        .def("encode", [](ML::AutoEncoder& model) { return values(model.encode()); })
        .def("encode", [](ML::AutoEncoder& model, const std::vector<double>& inputs) {
            return values(model.encode(inputs));
        }, py::arg("inputs"))
        .def("setLatentSpace", &ML::AutoEncoder::setLatentSpace, py::arg("values"))
        .def("decode", [](ML::AutoEncoder& model) { return values(model.decode()); })
        .def("decode", [](ML::AutoEncoder& model, std::vector<double> latent) {
            model.setLatentSpace(std::move(latent));
            return values(model.decode());
        }, py::arg("latent"))
        .def("predict", &ML::AutoEncoder::predict, py::arg("inputs"))
        .def("train", [](ML::AutoEncoder& model, std::vector<double> inputs,
                         unsigned long batchSize, unsigned long epochs) {
            model.train(inputs, batchSize, epochs);
        }, py::arg("inputs"), py::arg("batch_size") = 4, py::arg("epochs") = 15,
           "Train on a flat sequence of samples, using each sample as its own target.")
        .def("exportModel", &ML::AutoEncoder::exportModel)
        .def("importModel", &ML::AutoEncoder::importModel, py::arg("id"))
        .def("importNewModel", &ML::AutoEncoder::importNewModel, py::arg("path"))
        .def_static("viewModels", &ML::AutoEncoder::viewModels);
}
