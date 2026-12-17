add_library(neural STATIC
    include/autoencoder.hpp
    include/layerspecs.hpp
    src/autoencoder.cpp
    src/neurone.cpp
    src/connectionstrategy.cpp
    src/layer.cpp
    src/layerfactory.cpp
    src/network.cpp
)
target_link_libraries(neural PUBLIC micrograd)
target_include_directories(neural PUBLIC
    "${PROJECT_SOURCE_DIR}"
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
)
set_target_properties(neural PROPERTIES CXX_EXTENSIONS OFF)

if(BUILD_TESTING)
    add_executable(neural_tests test/test.cpp)
    target_link_libraries(neural_tests PRIVATE neural)
    set_target_properties(neural_tests PROPERTIES CXX_EXTENSIONS OFF)

    foreach(test_name IN ITEMS neural_prediction neural_validation)
        add_test(NAME ${test_name} COMMAND neural_tests ${test_name})
    endforeach()
endif()
