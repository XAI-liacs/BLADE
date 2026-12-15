// BLADE Go prelude (prototype): the black box given to a generated
// algorithm, and the exported entry point of the shared library.
//
// The candidate is a file in this package (main) that defines
//
//	func NewAlgorithm(budget, dim int) Optimizer
//
// returning its algorithm, e.g. &MyAlgorithm{...} with an
// Optimize(f *BlackBox) method.
package main

/*
#include <stdio.h>
#include <stdlib.h>
#include "blade_native.h"

static int blade_call(blade_task *t, const double *x, double *y) {
    return t->eval(t->ctx, x, y);
}

static void blade_set_error(blade_task *t, const char *message) {
    if (t->error != NULL && t->error_size > 0) {
        snprintf(t->error, (size_t)t->error_size, "%s", message);
    }
}
*/
import "C"

import (
	"fmt"
	"math"
	"unsafe"
)

// Optimizer is implemented by the generated algorithm.
type Optimizer interface {
	Optimize(f *BlackBox)
}

type overBudget struct{}

// BlackBox is the function to minimise.
type BlackBox struct {
	task        *C.blade_task
	dim         int
	lower       []float64
	upper       []float64
	evaluations int
	bestY       float64
	bestX       []float64
}

func newBlackBox(task *C.blade_task) *BlackBox {
	dim := int(task.dim)
	lower := make([]float64, dim)
	upper := make([]float64, dim)
	copy(lower, unsafe.Slice((*float64)(unsafe.Pointer(task.lower)), dim))
	copy(upper, unsafe.Slice((*float64)(unsafe.Pointer(task.upper)), dim))
	return &BlackBox{task: task, dim: dim, lower: lower, upper: upper, bestY: math.Inf(1)}
}

// Call evaluates x (Dim() values). It ends the run (by panicking) when the
// budget is used up.
func (f *BlackBox) Call(x []float64) float64 {
	if len(x) != f.dim {
		panic(fmt.Sprintf("BlackBox.Call: x has %d values, expected %d", len(x), f.dim))
	}
	var y C.double
	if C.blade_call(f.task, (*C.double)(unsafe.Pointer(&x[0])), &y) != C.BLADE_EVAL_OK {
		panic(overBudget{})
	}
	f.evaluations++
	v := float64(y)
	if v < f.bestY {
		f.bestY = v
		f.bestX = append(f.bestX[:0], x...)
	}
	return v
}

func (f *BlackBox) Dim() int           { return f.dim }
func (f *BlackBox) Budget() int        { return int(f.task.budget) }
func (f *BlackBox) Lower() []float64   { return f.lower }
func (f *BlackBox) Upper() []float64   { return f.upper }
func (f *BlackBox) Evaluations() int   { return f.evaluations }
func (f *BlackBox) BestY() float64     { return f.bestY }
func (f *BlackBox) BestX() []float64   { return f.bestX }
func (f *BlackBox) Seed() uint64       { return uint64(f.task.seed) }

//export blade_optimize
func blade_optimize(task *C.blade_task) (status C.int) {
	defer func() {
		if r := recover(); r != nil {
			if _, ok := r.(overBudget); ok {
				status = C.BLADE_STOPPED
				return
			}
			message := C.CString(fmt.Sprint(r))
			C.blade_set_error(task, message)
			C.free(unsafe.Pointer(message))
			status = C.BLADE_FAILED
		}
	}()
	f := newBlackBox(task)
	NewAlgorithm(int(task.budget), int(task.dim)).Optimize(f)
	return C.BLADE_DONE
}

func main() {}
