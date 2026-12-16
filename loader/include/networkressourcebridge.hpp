#pragma once
#include "networkressource.hpp"
#include "neural/include/layerspecs.hpp"
namespace LOADER{

    class NetworkRessourceBridge{
    public:
        static NEURAL::ModelData translate(const NetworkRessource& config);
        static NetworkRessource translate(const NEURAL::ModelData& data);
    };
}
