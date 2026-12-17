#pragma once
#include "networkmanager/include/autoencoder"

namespace VISUALISATION {


    namespace py = pybind11;

    PYBIND11_MODULE(AutoEncoder, m) {
        m.doc() = "Class AutoEncoder";


        // Expose a class, constructor, and methods
        py::class_<ML::AutoEncoder>(m, "AutoEncoder")
            .def(py::init<int>(), py::arg("start") = 0)
            .def("increment", &Counter::increment, py::arg("step") = 1)
            .def("value", &Counter::value);
    }
}
