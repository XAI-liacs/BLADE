// Seeded random search, written as the C++ prompt describes.
#include <random>
#include <vector>

#include "blade.hpp"

class SeededSearch {
public:
    SeededSearch(int budget, int dim) : budget_(budget), dim_(dim) {}

    void operator()(blade::BlackBox& f) {
        std::mt19937_64 rng(f.seed());
        std::vector<double> x(dim_);
        for (int i = 0; i < budget_; ++i) {
            for (int j = 0; j < dim_; ++j) {
                std::uniform_real_distribution<double> u(f.lower()[j], f.upper()[j]);
                x[j] = u(rng);
            }
            f(x);
        }
    }

private:
    int budget_, dim_;
};

BLADE_REGISTER(SeededSearch)
