cmake_minimum_required(VERSION 3.20)
project(AI_MicroGrad LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# On a fresh build directory, each higher-level module follows its dependency.
# Cached options keep their previous values: set dependent options explicitly when needed.
option(NEURAL_BUILD "Build the neural network library" ON)
option(LOADER_BUILD "Build the model resource loader" ${NEURAL_BUILD})
option(TRAINING_BUILD "Build the training library" ${NEURAL_BUILD})
option(NETWORKMANAGER_BUILD "Build the NetworkManager library" ${TRAINING_BUILD})
option(NETWORKMANAGER_BUILD_APP "Build the application from the root main.cpp" OFF)
option(BUILD_PYTHON_BINDINGS "Build the AutoEncoder Python module with pybind11" OFF)
option(PYBIND11_AUTO_INSTALL "Install missing pybind11 into the build directory with pip" ON)
option(MICROGRAD_BUILD_EXAMPLE "Build the standalone MicroGrad demonstration" OFF)
option(BUILD_TESTING "Build and register the existing tests" OFF)

if(LOADER_BUILD AND NOT NEURAL_BUILD)
    message(FATAL_ERROR
        "LOADER_BUILD=ON requires NEURAL_BUILD=ON. "
        "Enable NEURAL_BUILD or configure with -DLOADER_BUILD=OFF."
    )
endif()

if(TRAINING_BUILD AND NOT NEURAL_BUILD)
    message(FATAL_ERROR
        "TRAINING_BUILD=ON requires NEURAL_BUILD=ON. "
        "Enable NEURAL_BUILD or configure with -DTRAINING_BUILD=OFF."
    )
endif()

if(NETWORKMANAGER_BUILD AND NOT TRAINING_BUILD)
    message(FATAL_ERROR
        "NETWORKMANAGER_BUILD=ON requires TRAINING_BUILD=ON. "
        "Enable TRAINING_BUILD or configure with -DNETWORKMANAGER_BUILD=OFF."
    )
endif()

if(NETWORKMANAGER_BUILD_APP AND (NOT NETWORKMANAGER_BUILD OR NOT LOADER_BUILD))
    message(FATAL_ERROR
        "NETWORKMANAGER_BUILD_APP=ON requires NETWORKMANAGER_BUILD=ON and LOADER_BUILD=ON."
    )
endif()

if(BUILD_PYTHON_BINDINGS)
    if(NOT NETWORKMANAGER_BUILD OR NOT LOADER_BUILD)
        message(FATAL_ERROR "Python bindings require NETWORKMANAGER_BUILD and LOADER_BUILD")
    endif()
    set(CMAKE_POSITION_INDEPENDENT_CODE ON)
    find_package(Python 3 COMPONENTS Interpreter Development.Module REQUIRED)
    # Reuse an explicit pybind11_DIR, a local wheel, or the selected Python environment.
    set(pybind11_deps "${CMAKE_CURRENT_BINARY_DIR}/_deps/python")
    set(pybind11_config_dir "${pybind11_deps}/pybind11/share/cmake/pybind11")
    find_package(pybind11 CONFIG QUIET HINTS
        "${pybind11_config_dir}"
        "${CMAKE_CURRENT_SOURCE_DIR}/build/python-deps/pybind11/share/cmake/pybind11"
    )
    if(NOT pybind11_FOUND)
        execute_process(
            COMMAND "${Python_EXECUTABLE}" -m pybind11 --cmakedir
            OUTPUT_VARIABLE pybind11_cmake_dir
            OUTPUT_STRIP_TRAILING_WHITESPACE
            ERROR_QUIET
        )
        if(pybind11_cmake_dir)
            find_package(pybind11 CONFIG QUIET HINTS "${pybind11_cmake_dir}")
        endif()
    endif()
    if(NOT pybind11_FOUND AND PYBIND11_AUTO_INSTALL)
        message(STATUS "Installing pybind11 3.1.0 in ${pybind11_deps} with ${Python_EXECUTABLE}")
        execute_process(
            COMMAND "${Python_EXECUTABLE}" -m pip install --disable-pip-version-check
                    --no-input --only-binary=:all: --no-deps
                    --target "${pybind11_deps}" "pybind11==3.1.0"
            RESULT_VARIABLE pybind11_install_result
        )
        if(pybind11_install_result EQUAL 0)
            find_package(pybind11 CONFIG QUIET PATHS "${pybind11_config_dir}" NO_DEFAULT_PATH)
        endif()
    endif()
    if(NOT pybind11_FOUND)
        message(FATAL_ERROR
            "pybind11 was not found for ${Python_EXECUTABLE}. Check pip's output above, "
            "or set -Dpybind11_DIR to the directory containing pybind11Config.cmake. "
            "See bindings/README.md for offline installation."
        )
    endif()
endif()

include(CTest)

# Scalar automatic differentiation engine. The demonstration is a separate target.
add_library(micrograd STATIC
    micrograd/src/value.cpp
    micrograd/src/graphmanager.cpp
    micrograd/src/normal.cpp
)
target_compile_features(micrograd PUBLIC cxx_std_17)
target_include_directories(micrograd PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/micrograd/include"
)

if(MICROGRAD_BUILD_EXAMPLE)
    add_executable(micrograd_demo micrograd/src/main.cpp)
    target_link_libraries(micrograd_demo PRIVATE micrograd)
endif()

# Each scenario runs in its own process because GraphManager is global.
if(BUILD_TESTING)
    add_executable(micrograd_tests micrograd/tests/test.cpp)
    target_link_libraries(micrograd_tests PRIVATE micrograd)

    foreach(test_name IN ITEMS
        empty_graph
        operations
        shared_dependencies
        unused_branch
        forward
        batch_accumulation
        multiple_losses
        persistent_leaf_target
        gradient_check
        default_target
    )
        add_test(NAME ${test_name} COMMAND micrograd_tests ${test_name})
    endforeach()
endif()

# This subdirectory defines neural and, when BUILD_TESTING is ON, neural_tests.
if(NEURAL_BUILD)
    add_subdirectory(neural)
endif()

if(LOADER_BUILD)
    add_library(loader STATIC
        loader/src/networkressourcebridge.cpp
        loader/include/networkressourcebridge.hpp
        loader/src/ressourcemanager.cpp
        loader/include/ressourcemanager.hpp
        loader/include/networkressource.hpp
        loader/include/layerconfig.hpp
        loader/include/ressourcetype.hpp
    )
    target_compile_features(loader PUBLIC cxx_std_17)
    target_link_libraries(loader PUBLIC neural)
    target_include_directories(loader
        PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/loader/include"
        PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/loader"
    )
endif()

# The training module now contains the loss, optimizer and training loop.
# Public dependencies propagate neural and micrograd to consuming applications.
if(TRAINING_BUILD)
    add_library(training STATIC
        training/src/loss.cpp
        training/src/optimizer.cpp
        training/src/trainer.cpp
    )
    target_compile_features(training PUBLIC cxx_std_17)
    target_link_libraries(training PUBLIC neural)
    target_include_directories(training
        PUBLIC
            "${CMAKE_CURRENT_SOURCE_DIR}"
            "${CMAKE_CURRENT_SOURCE_DIR}/training/include"
        PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}/training"
    )
endif()

# High-level interface: a model and its trainer in a single object.
if(NETWORKMANAGER_BUILD)
    add_library(networkmanager STATIC
        networkmanager/include/AutoEncoder.hpp
        networkmanager/include/combinedtraining.hpp
        networkmanager/src/AutoEncoder.cpp
        networkmanager/src/combinedtraining.cpp
        networkmanager/src/NetworkManager.cpp
    )
    target_compile_features(networkmanager PUBLIC cxx_std_17)
    target_link_libraries(networkmanager PUBLIC training)
    if(BUILD_TESTING)
        add_executable(autoencoder_tests networkmanager/tests/autoencoder.cpp)
        target_link_libraries(autoencoder_tests PRIVATE networkmanager)
        add_test(NAME autoencoder_training COMMAND autoencoder_tests)
        add_executable(combinedtraining_tests networkmanager/tests/combinedtraining.cpp)
        target_link_libraries(combinedtraining_tests PRIVATE networkmanager)
        add_test(NAME combined_training COMMAND combinedtraining_tests)
    endif()
    if(LOADER_BUILD)
        target_link_libraries(networkmanager PRIVATE loader)
        target_sources(networkmanager PRIVATE networkmanager/src/persistence.cpp)
        if(BUILD_TESTING)
            add_executable(persistence_tests networkmanager/tests/persistence.cpp)
            target_link_libraries(persistence_tests PRIVATE networkmanager loader)
            add_test(NAME model_persistence COMMAND persistence_tests)
        endif()
    endif()
    target_include_directories(networkmanager
        PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/networkmanager/include"
        PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/networkmanager"
    )
endif()


if(BUILD_PYTHON_BINDINGS)
    pybind11_add_module(AutoEncoder bindings/python_bindings.cpp)
    target_link_libraries(AutoEncoder PRIVATE networkmanager)
    if(BUILD_TESTING)
        add_test(NAME python_import COMMAND Python::Interpreter -c
            "import sys; sys.path.insert(0, sys.argv[1]); from AutoEncoder import AutoEncoder"
            "$<TARGET_FILE_DIR:AutoEncoder>")
    endif()
endif()

# Optional user application (for example, the MNIST experiment).
# main.cpp belongs to the application, not to any of the static libraries.
if(NETWORKMANAGER_BUILD_APP)
    if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/main.cpp")
        message(FATAL_ERROR
            "NETWORKMANAGER_BUILD_APP=ON requires a main.cpp at the project root."
        )
    endif()
    add_executable(networkmanager_app main.cpp)
    target_link_libraries(networkmanager_app PRIVATE networkmanager)
    set_target_properties(networkmanager_app PROPERTIES
        VS_DEBUGGER_WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
    )
    if(BUILD_TESTING AND BUILD_PYTHON_BINDINGS)
        add_test(NAME python_autoencoder COMMAND Python::Interpreter
            "${CMAKE_CURRENT_SOURCE_DIR}/bindings/test_autoencoder.py"
            "$<TARGET_FILE_DIR:AutoEncoder>" "$<TARGET_FILE:networkmanager_app>")
    endif()
endif()
