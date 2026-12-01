cmake_minimum_required(VERSION 3.20)
project(AI_MicroGrad LANGUAGES CXX)

# Core engine (no main function).
add_library(micrograd STATIC
    micrograd/src/value.cpp
    micrograd/src/graphmanager.cpp
    micrograd/src/normal.cpp
)
target_include_directories(micrograd PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/micrograd/include")
target_compile_features(micrograd PUBLIC cxx_std_17)
set_target_properties(micrograd PROPERTIES CXX_EXTENSIONS OFF)

# Optional standalone demonstration.
option(MICROGRAD_BUILD_EXAMPLE "Build the example executable" OFF)
if(MICROGRAD_BUILD_EXAMPLE)
    add_executable(micrograd_demo micrograd/src/main.cpp)
    target_link_libraries(micrograd_demo PRIVATE micrograd)
    set_target_properties(micrograd_demo PROPERTIES CXX_EXTENSIONS OFF)
endif()

# Optional tests (one fresh process per scenario, because the graph is global).
option(BUILD_TESTING "Build tests for the enabled modules" OFF)
include(CTest)
if(BUILD_TESTING)
    add_executable(micrograd_tests micrograd/tests/test.cpp)
    target_link_libraries(micrograd_tests PRIVATE micrograd)
    set_target_properties(micrograd_tests PROPERTIES CXX_EXTENSIONS OFF)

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

option(NEURAL_BUILD "Build the neural network library" ON)
if(NEURAL_BUILD)
    add_subdirectory(neural)
endif()
