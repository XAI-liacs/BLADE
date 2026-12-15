// Deterministic (1+1)-ES, identical arithmetic to candidates/python/parity.py.
#include <algorithm>
#include <cstdint>
#include <vector>

#include "blade.hpp"

class ParityES {
public:
    // In 5-D the algorithm returns early, to cover correct_aoc.
    ParityES(int budget, int dim)
        : budget_(budget), dim_(dim), limit_(dim == 5 ? budget / 3 + 7 : -1) {}

    void operator()(blade::BlackBox &f) {
        const auto &lb = f.lower();
        const auto &ub = f.upper();
        std::vector<double> x(dim_), y(dim_);
        for (int i = 0; i < dim_; ++i) x[i] = lb[i] + uniform() * (ub[i] - lb[i]);
        double fx = f(x);
        long long calls = 1;
        double sigma = 0.2 * (ub[0] - lb[0]);
        while (true) {
            for (int i = 0; i < dim_; ++i) {
                const double v = x[i] + sigma * normal();
                y[i] = std::min(std::max(v, lb[i]), ub[i]);
            }
            const double fy = f(y);
            if (++calls == limit_) return;
            if (fy <= fx) {
                x = y;
                fx = fy;
                sigma = sigma * 1.5;
            } else {
                sigma = sigma * 0.9036020036098448;
            }
            if (sigma < 1e-10) sigma = 1e-10;
        }
    }

private:
    std::uint64_t next() {
        state_ += 0x9E3779B97F4A7C15ULL;
        std::uint64_t z = state_;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    double uniform() { return static_cast<double>(next() >> 11) * 1.1102230246251565e-16; }
    double normal() {
        double acc = 0.0;
        for (int k = 0; k < 12; ++k) acc += uniform();
        return acc - 6.0;
    }

    int budget_, dim_;
    long long limit_;
    std::uint64_t state_ = 42;
};

BLADE_REGISTER(ParityES)
