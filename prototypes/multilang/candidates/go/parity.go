// Deterministic (1+1)-ES, identical arithmetic to candidates/python/parity.py.
package main

import "math"

type ParityES struct {
	dim   int
	state uint64
	limit int
}

func NewAlgorithm(budget, dim int) Optimizer {
	// In 5-D the algorithm returns early, to cover correct_aoc.
	limit := -1
	if dim == 5 {
		limit = budget/3 + 7
	}
	return &ParityES{dim: dim, state: 42, limit: limit}
}

func (a *ParityES) next() uint64 {
	a.state += 0x9E3779B97F4A7C15
	z := a.state
	z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9
	z = (z ^ (z >> 27)) * 0x94D049BB133111EB
	return z ^ (z >> 31)
}

func (a *ParityES) uniform() float64 {
	return float64(a.next()>>11) * 1.1102230246251565e-16
}

func (a *ParityES) normal() float64 {
	acc := 0.0
	for k := 0; k < 12; k++ {
		acc += a.uniform()
	}
	return acc - 6.0
}

func (a *ParityES) Optimize(f *BlackBox) {
	lb, ub := f.Lower(), f.Upper()
	x := make([]float64, a.dim)
	y := make([]float64, a.dim)
	for i := range x {
		x[i] = lb[i] + a.uniform()*(ub[i]-lb[i])
	}
	fx := f.Call(x)
	calls := 1
	sigma := 0.2 * (ub[0] - lb[0])
	for {
		for i := range y {
			v := x[i] + sigma*a.normal()
			y[i] = math.Min(math.Max(v, lb[i]), ub[i])
		}
		fy := f.Call(y)
		calls++
		if calls == a.limit {
			return
		}
		if fy <= fx {
			copy(x, y)
			fx = fy
			sigma = sigma * 1.5
		} else {
			sigma = sigma * 0.9036020036098448
		}
		if sigma < 1e-10 {
			sigma = 1e-10
		}
	}
}
