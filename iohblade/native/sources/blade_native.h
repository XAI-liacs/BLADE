/*
 * C ABI between the BLADE native evaluation driver and a compiled candidate
 * algorithm (C++, Rust or Go), prototype version 1.
 *
 * The driver owns the benchmark function (IOH), the evaluation budget, the
 * AOCC and the timing. The candidate is a shared library that exports
 * blade_optimize(); it sees the function only through task->eval.
 */
#ifndef BLADE_NATIVE_H
#define BLADE_NATIVE_H

#ifdef __cplusplus
extern "C" {
#endif

#define BLADE_ABI_VERSION 1

/* Return values of blade_eval_fn. */
#define BLADE_EVAL_OK 0
#define BLADE_EVAL_OVER_BUDGET 1

/* Return values of blade_optimize. */
#define BLADE_DONE 0        /* the algorithm returned */
#define BLADE_STOPPED 1     /* stopped because the budget was used up */
#define BLADE_FAILED 2      /* error; message in task->error */

/*
 * Evaluates x (task->dim values). Writes f(x) to *y and returns
 * BLADE_EVAL_OK, or returns BLADE_EVAL_OVER_BUDGET when the budget is used
 * up (*y is then not written). Not thread-safe: call it from one thread at a
 * time.
 */
typedef int (*blade_eval_fn)(void *ctx, const double *x, double *y);

typedef struct blade_task {
    int abi_version;
    int dim;
    long long budget;
    const double *lower; /* dim values */
    const double *upper; /* dim values */
    unsigned long long seed;
    void *ctx;
    blade_eval_fn eval;
    char *error; /* buffer for an error message (BLADE_FAILED) */
    int error_size;
} blade_task;

/* Exported by the candidate. */
int blade_optimize(blade_task *task);

#ifdef __cplusplus
}
#endif

#endif /* BLADE_NATIVE_H */
