// Seeded random search, written as the Go prompt describes.
package main

import "math/rand/v2"

type SeededSearch struct {
	budget, dim int
}

func (a *SeededSearch) Optimize(f *BlackBox) {
	rng := rand.New(rand.NewPCG(f.Seed(), 0))
	x := make([]float64, a.dim)
	for i := 0; i < a.budget; i++ {
		for j := range x {
			x[j] = f.Lower()[j] + rng.Float64()*(f.Upper()[j]-f.Lower()[j])
		}
		f.Call(x)
	}
}

func NewAlgorithm(budget, dim int) Optimizer {
	return &SeededSearch{budget: budget, dim: dim}
}
