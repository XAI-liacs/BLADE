// Compact CMA-ES with restarts (gonum); see candidates/python/cmaes.py.
package main

import (
	"math"
	"math/rand/v2"
	"sort"

	"gonum.org/v1/gonum/floats"
	"gonum.org/v1/gonum/mat"
)

type CMAES struct {
	n   int
	rng *rand.Rand
}

func NewAlgorithm(budget, dim int) Optimizer {
	return &CMAES{n: dim, rng: rand.New(rand.NewPCG(rand.Uint64(), rand.Uint64()))}
}

func (a *CMAES) Optimize(f *BlackBox) {
	for {
		a.run(f, f.Lower(), f.Upper())
	}
}

func (a *CMAES) run(f *BlackBox, lb, ub []float64) {
	n := a.n
	nf := float64(n)
	lam := 4 + int(3*math.Log(nf))
	mu := lam / 2
	w := make([]float64, mu)
	for i := range w {
		w[i] = math.Log(float64(mu)+0.5) - math.Log(float64(i+1))
	}
	floats.Scale(1/floats.Sum(w), w)
	mueff := 1 / floats.Dot(w, w)
	cc := (4 + mueff/nf) / (nf + 4 + 2*mueff/nf)
	cs := (mueff + 2) / (nf + mueff + 5)
	c1 := 2 / ((nf+1.3)*(nf+1.3) + mueff)
	cmu := math.Min(1-c1, 2*(mueff-2+1/mueff)/((nf+2)*(nf+2)+mueff))
	damps := 1 + 2*math.Max(0, math.Sqrt((mueff-1)/(nf+1))-1) + cs
	chin := math.Sqrt(nf) * (1 - 1/(4*nf) + 1/(21*nf*nf))

	mean := mat.NewVecDense(n, nil)
	span := 0.0
	for i := 0; i < n; i++ {
		mean.SetVec(i, lb[i]+a.rng.Float64()*(ub[i]-lb[i]))
		span = math.Max(span, ub[i]-lb[i])
	}
	sigma := 0.3 * span
	pc := mat.NewVecDense(n, nil)
	ps := mat.NewVecDense(n, nil)
	B := identity(n)
	C := mat.NewSymDense(n, nil)
	for i := 0; i < n; i++ {
		C.SetSym(i, i, 1)
	}
	invsqrt := identity(n)
	D := make([]float64, n)
	for i := range D {
		D[i] = 1
	}
	evals, eigenAt := 0, 0
	xs := make([][]float64, lam)
	fit := make([]float64, lam)
	z := mat.NewVecDense(n, nil)
	y := mat.NewVecDense(n, nil)
	for {
		for k := 0; k < lam; k++ {
			for i := 0; i < n; i++ {
				z.SetVec(i, D[i]*a.rng.NormFloat64())
			}
			y.MulVec(B, z)
			cand := make([]float64, n)
			for i := 0; i < n; i++ {
				cand[i] = math.Min(math.Max(mean.AtVec(i)+sigma*y.AtVec(i), lb[i]), ub[i])
			}
			xs[k] = cand
			fit[k] = f.Call(cand)
		}
		evals += lam
		idx := make([]int, lam)
		for i := range idx {
			idx[i] = i
		}
		sort.Slice(idx, func(p, q int) bool { return fit[idx[p]] < fit[idx[q]] })
		old := mat.VecDenseCopyOf(mean)
		mean.Zero()
		for i := 0; i < mu; i++ {
			mean.AddScaledVec(mean, w[i], mat.NewVecDense(n, xs[idx[i]]))
		}
		yw := mat.NewVecDense(n, nil)
		yw.SubVec(mean, old)
		yw.ScaleVec(1/sigma, yw)
		tmp := mat.NewVecDense(n, nil)
		tmp.MulVec(invsqrt, yw)
		ps.ScaleVec(1-cs, ps)
		ps.AddScaledVec(ps, math.Sqrt(cs*(2-cs)*mueff), tmp)
		hsig := mat.Norm(ps, 2)/math.Sqrt(1-math.Pow(1-cs, 2*float64(evals)/float64(lam)))/chin < 1.4+2/(nf+1)
		h := 0.0
		if hsig {
			h = 1
		}
		pc.ScaleVec(1-cc, pc)
		pc.AddScaledVec(pc, h*math.Sqrt(cc*(2-cc)*mueff), yw)
		// C = (1-c1-cmu) C + c1 (pc pc' + (1-h) cc (2-cc) C) + cmu sum w_i art_i art_i'
		next := mat.NewSymDense(n, nil)
		next.ScaleSym(1-c1-cmu+c1*(1-h)*cc*(2-cc), C)
		next.SymRankOne(next, c1, pc)
		art := mat.NewVecDense(n, nil)
		for i := 0; i < mu; i++ {
			art.SubVec(mat.NewVecDense(n, xs[idx[i]]), old)
			art.ScaleVec(1/sigma, art)
			next.SymRankOne(next, cmu*w[i], art)
		}
		C = next
		sigma *= math.Exp((cs / damps) * (mat.Norm(ps, 2)/chin - 1))
		if float64(evals-eigenAt) > float64(lam)/(c1+cmu)/nf/10 {
			eigenAt = evals
			var eig mat.EigenSym
			if eig.Factorize(C, true) {
				vals := eig.Values(nil)
				eig.VectorsTo(B)
				for i := range D {
					D[i] = math.Sqrt(math.Max(vals[i], 1e-20))
				}
				dinv := mat.NewDiagDense(n, nil)
				for i := range D {
					dinv.SetDiag(i, 1/D[i])
				}
				var t mat.Dense
				t.Mul(B, dinv)
				invsqrt.Mul(&t, B.T())
			}
		}
		dmax := floats.Max(D)
		if sigma*dmax < 1e-12 || sigma*dmax > 1e6 {
			return
		}
	}
}

func identity(n int) *mat.Dense {
	m := mat.NewDense(n, n, nil)
	for i := 0; i < n; i++ {
		m.Set(i, i, 1)
	}
	return m
}
