#pragma once
#include "networkressource.hpp"
#include <vector>
#include <string>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include "neural/include/networkbuilder.hpp"
#include "ressourcetype.hpp"
namespace LOADER{



    class RessourceManager{

      std::filesystem::path manifest_path = "data/models/manifest.ai";
      std::filesystem::path ressource_directory = "data/models";
      std::vector<NetworkRessource> Ressources;
      unsigned long format_signature;

      long loaded_model = 0;

      std::string readString(std::ifstream& file);
      void writeString(std::fstream& file,const std::string& _string);

      template <typename T>
      void write(std::fstream& file, const T& w);

      template <typename T>
      void writeArray(std::fstream& file, const std::vector<T>& v);

      public:
          RessourceManager();
          void save( NetworkRessource res);
          NetworkRessource load(long id);
          void importModel(std::filesystem::path model_path);





    };
}
