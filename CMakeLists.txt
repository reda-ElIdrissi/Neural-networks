cmake_minimum_required(VERSION 3.20)
project(AI_MicroGrad LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# On a fresh build directory, disabling neural also disables training by default.
# Cached options keep their previous values: set both explicitly when needed.
option(NEURAL_BUILD "Build the neural network library" ON)
option(TRAINING_BUILD "Build Loss, Optimizer and Trainer" ${NEURAL_BUILD})
option(MICROGRAD_BUILD_EXAMPLE "Build the standalone MicroGrad demonstration" OFF)
option(BUILD_TESTING "Build and register the existing tests" OFF)

if(TRAINING_BUILD AND NOT NEURAL_BUILD)
    message(FATAL_ERROR
        "TRAINING_BUILD=ON requires NEURAL_BUILD=ON. "
        "Enable NEURAL_BUILD or configure with -DTRAINING_BUILD=OFF."
    )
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
