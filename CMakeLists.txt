cmake_minimum_required(VERSION 3.20)
project(AI_MicroGrad LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Core engine (no main function).
add_library(micrograd STATIC
    micrograd/src/value.cpp
    micrograd/src/graphmanager.cpp
    micrograd/src/normal.cpp
)
target_include_directories(micrograd PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/micrograd/include")
target_compile_features(micrograd PUBLIC cxx_std_17)

# Optional standalone demonstration.
option(MICROGRAD_BUILD_EXAMPLE "Build the example executable" OFF)
if(MICROGRAD_BUILD_EXAMPLE)
    add_executable(micrograd_demo micrograd/src/main.cpp)
    target_link_libraries(micrograd_demo PRIVATE micrograd)
endif()

# Optional tests (one fresh process per scenario, because the graph is global).
option(BUILD_TESTING "Build tests for the enabled modules" OFF)
include(CTest)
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

# Optional higher-level modules. On a fresh configure, the new options
# inherit NEURAL_BUILD to preserve the existing core-only build command.
option(NEURAL_BUILD "Build the neural network library" ON)
option(LOSS_BUILD "Build the loss function library" ${NEURAL_BUILD})
option(OPTIMIZER_BUILD "Build the optimizer library" ${NEURAL_BUILD})

if(NEURAL_BUILD)
    add_subdirectory(neural)
endif()

# Loss and optimizer depend only on micrograd, not on neural.
# The private module roots also resolve the current #include "include/..." paths.
if(LOSS_BUILD)
    add_library(loss STATIC loss/src/loss.cpp)
    target_link_libraries(loss PUBLIC micrograd)
    target_include_directories(loss PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}"
        "${CMAKE_CURRENT_SOURCE_DIR}/loss/include"
        PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/loss"
    )
endif()

if(OPTIMIZER_BUILD)
    add_library(optimizer STATIC optimizer/src/optimizer.cpp)
    target_link_libraries(optimizer PUBLIC micrograd)
    target_include_directories(optimizer PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}"
        "${CMAKE_CURRENT_SOURCE_DIR}/optimizer/include"
        PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/optimizer"
    )
endif()
