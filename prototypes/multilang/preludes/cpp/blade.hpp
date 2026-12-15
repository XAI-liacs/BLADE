// BLADE C++ prelude (prototype): the black box given to a generated
// algorithm, and BLADE_REGISTER, which exports the algorithm to the driver.
//
//   #include "blade.hpp"
//   class MyAlgorithm {
//   public:
//       MyAlgorithm(int budget, int dim);
//       void operator()(blade::BlackBox& f);
//   };
//   BLADE_REGISTER(MyAlgorithm)
#pragma once

#include <cstdio>
#include <cstring>
#include <exception>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "blade_native.h"

namespace blade {

// Thrown by BlackBox when the budget is used up. Deliberately not derived
// from std::exception, so `catch (const std::exception&)` in the algorithm
// does not swallow it.
struct OverBudget {};

class BlackBox {
public:
    explicit BlackBox(blade_task *task)
        : task_(task),
          lower_(task->lower, task->lower + task->dim),
          upper_(task->upper, task->upper + task->dim) {}

    // Evaluates x (dim values); throws OverBudget when the budget is used up.
    double operator()(const std::vector<double> &x) {
        if (static_cast<int>(x.size()) != task_->dim) {
            throw std::invalid_argument("BlackBox: x has " + std::to_string(x.size()) +
                                        " values, expected " + std::to_string(task_->dim));
        }
        return (*this)(x.data());
    }

    double operator()(const double *x) {
        double y = std::numeric_limits<double>::quiet_NaN();
        if (task_->eval(task_->ctx, x, &y) != BLADE_EVAL_OK) throw OverBudget{};
        ++evaluations_;
        if (y < best_y_) {
            best_y_ = y;
            best_x_.assign(x, x + task_->dim);
        }
        return y;
    }

    int dim() const { return task_->dim; }
    long long budget() const { return task_->budget; }
    const std::vector<double> &lower() const { return lower_; }
    const std::vector<double> &upper() const { return upper_; }
    long long evaluations() const { return evaluations_; }
    double best_y() const { return best_y_; }
    const std::vector<double> &best_x() const { return best_x_; }
    unsigned long long seed() const { return task_->seed; }

private:
    blade_task *task_;
    std::vector<double> lower_, upper_;
    long long evaluations_ = 0;
    double best_y_ = std::numeric_limits<double>::infinity();
    std::vector<double> best_x_;
};

namespace detail {
inline void set_error(blade_task *task, const char *message) {
    if (task->error && task->error_size > 0) {
        std::snprintf(task->error, static_cast<size_t>(task->error_size), "%s", message);
    }
}

template <class Algorithm>
int run(blade_task *task) {
    try {
        BlackBox f(task);
        Algorithm algorithm(static_cast<int>(task->budget), task->dim);
        algorithm(f);
        return BLADE_DONE;
    } catch (const OverBudget &) {
        return BLADE_STOPPED;
    } catch (const std::exception &e) {
        set_error(task, e.what());
    } catch (...) {
        set_error(task, "unknown C++ exception");
    }
    return BLADE_FAILED;
}
}  // namespace detail

}  // namespace blade

#define BLADE_REGISTER(Algorithm)                                       \
    extern "C" int blade_optimize(blade_task *task) {                   \
        return blade::detail::run<Algorithm>(task);                     \
    }
