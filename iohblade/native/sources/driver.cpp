// BLADE native evaluation driver for BBOB / SBOX-COST (prototype).
//
// Loads a compiled candidate (shared library exporting blade_optimize, see
// blade_native.h), runs it on each (function, instance, dimension) and writes
// one JSON line per run to the --out file. The AOCC is computed exactly as
// iohblade.utils.aoc_logger (upper=1e2, lower=1e-8, log10 scale, trigger
// ALWAYS) followed by iohblade.utils.correct_aoc, using IOH's own state.
//
// Usage:
//   blade_bbob_driver CANDIDATE.so --out FILE [--class BBOB|SBOX]
//       [--budget-factor N] [--runs fid:iid:dim,...] [--seed N]
//       (each run gets its own seed derived from N, see run_seed)
//       [--profile-evals]
//
// Exit status: 0 when all runs finished (a candidate error is reported in the
// output, not by the exit status), 2 on a usage or loading error, 3 when the
// algorithm kept evaluating after the budget was used up.

#ifndef FMT_HEADER_ONLY
#define FMT_HEADER_ONLY
#endif
#include <dlfcn.h>
#include <time.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "blade_native.h"
#include "ioh.hpp"

namespace {

using Clock = std::chrono::steady_clock;

double cpu_seconds() {
    timespec ts{};
    clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &ts);
    return static_cast<double>(ts.tv_sec) + 1e-9 * static_cast<double>(ts.tv_nsec);
}

struct RunSpec {
    int fid, iid, dim;
};

// Seed of one run: SplitMix64 over (seed, fid, iid, dim), so every run has
// its own reproducible seed (iohblade.native.run.run_seed computes the same).
static unsigned long long splitmix64(unsigned long long z) {
    z += 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static unsigned long long run_seed(unsigned long long seed, const RunSpec &spec) {
    unsigned long long z = splitmix64(seed);
    z = splitmix64(z ^ static_cast<unsigned long long>(spec.fid));
    z = splitmix64(z ^ static_cast<unsigned long long>(spec.iid));
    return splitmix64(z ^ static_cast<unsigned long long>(spec.dim));
}

// State of one run, passed to the candidate as the opaque ctx.
struct Run {
    std::shared_ptr<ioh::problem::RealSingleObjective> problem;
    long long budget = 0;
    std::vector<double> x;  // reused buffer
    // aoc_logger state
    double aoc = 0.0;
    bool over_budget = false;
    long long calls_after_budget = 0;
    FILE *out = nullptr;
    RunSpec spec{};
    // optional profiling of the time spent in the benchmark function
    bool profile = false;
    double eval_cpu = 0.0;
};

constexpr double kLower = 1e-8;
// Calls after the budget is used up before the driver gives up: an
// algorithm that catches the stop signal would otherwise run until the
// evaluation timeout.
constexpr long long kMaxCallsAfterBudget = 1000;
constexpr double kUpper = 1e2;

double normalised_log(double y) {
    const double v = std::clamp(y, kLower, kUpper);
    return (std::log10(v) - std::log10(kLower)) /
           (std::log10(kUpper) - std::log10(kLower));
}

extern "C" int blade_driver_eval(void *ctx, const double *x, double *y) {
    auto *run = static_cast<Run *>(ctx);
    if (run->over_budget) {
        if (++run->calls_after_budget > kMaxCallsAfterBudget) {
            std::fprintf(run->out,
                         "{\"event\":\"run\",\"fid\":%d,\"iid\":%d,\"dim\":%d,"
                         "\"status\":\"ignored_budget\",\"message\":\"the algorithm kept "
                         "evaluating after the budget was used up (it caught the stop "
                         "signal)\"}\n",
                         run->spec.fid, run->spec.iid, run->spec.dim);
            std::fflush(run->out);
            std::_Exit(3);
        }
        return BLADE_EVAL_OVER_BUDGET;
    }
    auto &p = *run->problem;
    std::copy(x, x + run->x.size(), run->x.begin());
    const auto before = p.state().evaluations;
    const double t0 = run->profile ? cpu_seconds() : 0.0;
    const double value = p(run->x);
    if (run->profile) run->eval_cpu += cpu_seconds() - t0;
    const auto evaluations = p.state().evaluations;
    if (evaluations == before) {
        // IOH rejected the point (e.g. NaN): not counted, as in Python.
        *y = value;
        return BLADE_EVAL_OK;
    }
    // aoc_logger.__call__ (trigger ALWAYS)
    if (evaluations > run->budget) {
        run->over_budget = true;  // OverBudgetException
        return BLADE_EVAL_OVER_BUDGET;
    }
    if (evaluations < run->budget) {
        run->aoc += normalised_log(p.log_info().raw_y_best);
    }
    *y = value;
    return BLADE_EVAL_OK;
}

// correct_aoc: 1 - (aoc + unused budget * final level) / budget
double corrected_aocc(const Run &run) {
    const auto &p = *run.problem;
    const double fraction = normalised_log(p.state().current_best_internal.y);
    const double unused = std::clamp<double>(
        static_cast<double>(run.budget) - static_cast<double>(p.state().evaluations), 0.0,
        static_cast<double>(run.budget));
    return 1.0 - (run.aoc + unused * fraction) / static_cast<double>(run.budget);
}

std::string json_escape(const std::string &s) {
    std::string out;
    for (const char c : s) {
        switch (c) {
        case '"': out += "\\\""; break;
        case '\\': out += "\\\\"; break;
        case '\n': out += "\\n"; break;
        case '\r': out += "\\r"; break;
        case '\t': out += "\\t"; break;
        default:
            if (static_cast<unsigned char>(c) < 0x20) {
                char buf[8];
                std::snprintf(buf, sizeof buf, "\\u%04x", c);
                out += buf;
            } else {
                out += c;
            }
        }
    }
    return out;
}

// A JSON number, or null for inf/NaN (not valid JSON numbers).
std::string json_number(double v) {
    if (!std::isfinite(v)) return "null";
    char buf[32];
    std::snprintf(buf, sizeof buf, "%.17g", v);
    return buf;
}

std::vector<RunSpec> parse_runs(const std::string &spec) {
    std::vector<RunSpec> runs;
    size_t start = 0;
    while (start < spec.size()) {
        size_t end = spec.find(',', start);
        if (end == std::string::npos) end = spec.size();
        RunSpec r{};
        if (std::sscanf(spec.substr(start, end - start).c_str(), "%d:%d:%d", &r.fid, &r.iid,
                        &r.dim) != 3) {
            throw std::runtime_error("bad --runs entry: " + spec.substr(start, end - start));
        }
        runs.push_back(r);
        start = end + 1;
    }
    return runs;
}

std::shared_ptr<ioh::problem::RealSingleObjective> make_problem(const std::string &cls,
                                                                 const RunSpec &r) {
    if (cls == "BBOB") {
        return ioh::problem::ProblemRegistry<ioh::problem::BBOB>::instance().create(r.fid, r.iid,
                                                                                   r.dim);
    }
    if (cls == "SBOX") {
        return ioh::problem::ProblemRegistry<ioh::problem::SBOX>::instance().create(r.fid, r.iid,
                                                                                   r.dim);
    }
    throw std::runtime_error("unknown --class " + cls);
}

int usage(const char *msg) {
    std::fprintf(stderr, "blade_bbob_driver: %s\n", msg);
    return 2;
}

}  // namespace

int main(int argc, char **argv) {
    if (argc < 2) return usage("missing candidate library");
    const std::string library = argv[1];
    std::string out_path, cls = "BBOB", runs_spec = "1:1:2";
    long long budget_factor = 2000;
    unsigned long long seed = 0;
    bool profile = false;
    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) throw std::runtime_error("missing value for " + a);
            return argv[++i];
        };
        try {
            if (a == "--out") out_path = next();
            else if (a == "--class") cls = next();
            else if (a == "--budget-factor") budget_factor = std::stoll(next());
            else if (a == "--runs") runs_spec = next();
            else if (a == "--seed") seed = std::stoull(next());
            else if (a == "--profile-evals") profile = true;
            else return usage(("unknown argument " + a).c_str());
        } catch (const std::exception &e) {
            return usage(e.what());
        }
    }
    if (out_path.empty()) return usage("--out is required");

    std::vector<RunSpec> runs;
    try {
        runs = parse_runs(runs_spec);
    } catch (const std::exception &e) {
        return usage(e.what());
    }

    FILE *out = std::fopen(out_path.c_str(), "w");
    if (!out) return usage(("cannot open " + out_path).c_str());

    const double load_t0 = cpu_seconds();
    const auto load_w0 = Clock::now();
    void *handle = dlopen(library.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!handle) {
        std::fprintf(out, "{\"event\":\"load_error\",\"message\":\"%s\"}\n",
                     json_escape(dlerror()).c_str());
        std::fclose(out);
        return 2;
    }
    using OptimizeFn = int (*)(blade_task *);
    auto optimize = reinterpret_cast<OptimizeFn>(dlsym(handle, "blade_optimize"));
    if (!optimize) {
        std::fprintf(out, "{\"event\":\"load_error\",\"message\":\"blade_optimize not found\"}\n");
        std::fclose(out);
        return 2;
    }
    std::fprintf(out, "{\"event\":\"loaded\",\"cpu_s\":%.9f,\"wall_s\":%.9f}\n",
                 cpu_seconds() - load_t0,
                 std::chrono::duration<double>(Clock::now() - load_w0).count());
    std::fflush(out);

    std::vector<char> error(4096);
    for (const auto &spec : runs) {
        Run run;
        try {
            run.problem = make_problem(cls, spec);
        } catch (const std::exception &e) {
            std::fprintf(out, "{\"event\":\"setup_error\",\"message\":\"%s\"}\n",
                         json_escape(e.what()).c_str());
            std::fclose(out);
            return 2;
        }
        run.budget = budget_factor * spec.dim;
        run.x.assign(spec.dim, 0.0);
        run.profile = profile;
        run.out = out;
        run.spec = spec;
        const auto &bounds = run.problem->bounds();
        const std::vector<double> lower = bounds.lb, upper = bounds.ub;

        error.assign(error.size(), '\0');
        blade_task task{};
        task.abi_version = BLADE_ABI_VERSION;
        task.dim = spec.dim;
        task.budget = run.budget;
        task.lower = lower.data();
        task.upper = upper.data();
        task.seed = run_seed(seed, spec);
        task.ctx = &run;
        task.eval = blade_driver_eval;
        task.error = error.data();
        task.error_size = static_cast<int>(error.size());

        // Written before the run: if the candidate crashes, the last
        // "start" line without a "run" line tells which run it was.
        std::fprintf(out, "{\"event\":\"start\",\"fid\":%d,\"iid\":%d,\"dim\":%d}\n", spec.fid,
                     spec.iid, spec.dim);
        std::fflush(out);

        const double c0 = cpu_seconds();
        const auto w0 = Clock::now();
        const int status = optimize(&task);
        const double cpu = cpu_seconds() - c0;
        const double wall = std::chrono::duration<double>(Clock::now() - w0).count();

        const char *status_name = status == BLADE_DONE      ? "done"
                                  : status == BLADE_STOPPED ? "stopped"
                                  : status == BLADE_FAILED  ? "failed"
                                                            : "invalid_status";
        std::fprintf(out,
                     "{\"event\":\"run\",\"fid\":%d,\"iid\":%d,\"dim\":%d,\"status\":\"%s\","
                     "\"aocc\":%s,\"evaluations\":%lld,\"budget\":%lld,\"best_y\":%s,"
                     "\"cpu_s\":%.9f,\"wall_s\":%.9f,\"seed\":%llu",
                     spec.fid, spec.iid, spec.dim, status_name, json_number(corrected_aocc(run)).c_str(),
                     static_cast<long long>(run.problem->state().evaluations), run.budget,
                     json_number(run.problem->state().current_best_internal.y).c_str(), cpu, wall,
                     task.seed);
        if (profile) std::fprintf(out, ",\"eval_cpu_s\":%.9f", run.eval_cpu);
        if (status != BLADE_DONE && status != BLADE_STOPPED) {
            error.back() = '\0';
            std::fprintf(out, ",\"message\":\"%s\"", json_escape(error.data()).c_str());
        }
        std::fprintf(out, "}\n");
        std::fflush(out);
        if (status != BLADE_DONE && status != BLADE_STOPPED) break;  // as an exception in Python
    }
    std::fclose(out);
    return 0;
}
