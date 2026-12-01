#include "normal.hpp"
#include <cmath>

namespace MICROGRAD{

    double normal_cdf(double x, double mu, double sigma) {
        // Centrage et réduction : z = (x - mu) / sigma
        const double z = (x - mu) / sigma;
        // Avec std::numbers::sqrt2 (ou 1.41421356237309504880 en C++11/17)
        constexpr double inv_sqrt2 = 0.70710678118654752440; // 1 / sqrt(2)
        return 0.5 * std::erfc(-z * inv_sqrt2);
    }
}
