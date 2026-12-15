// Compact CMA-ES with restarts (nalgebra, rand); see candidates/python/cmaes.py.
use crate::blade::{BlackBox, Optimizer};
use nalgebra::{DMatrix, DVector, SymmetricEigen};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use rand_distr::StandardNormal;

pub struct CMAES {
    n: usize,
    rng: StdRng,
}

impl CMAES {
    fn run(&mut self, f: &mut BlackBox, lb: &DVector<f64>, ub: &DVector<f64>) {
        let n = self.n;
        let nf = n as f64;
        let lam = 4 + (3.0 * nf.ln()) as usize;
        let mu = lam / 2;
        let mut w = DVector::from_fn(mu, |i, _| (mu as f64 + 0.5).ln() - ((i + 1) as f64).ln());
        w /= w.sum();
        let mueff = 1.0 / w.norm_squared();
        let cc = (4.0 + mueff / nf) / (nf + 4.0 + 2.0 * mueff / nf);
        let cs = (mueff + 2.0) / (nf + mueff + 5.0);
        let c1 = 2.0 / ((nf + 1.3).powi(2) + mueff);
        let cmu = (1.0 - c1).min(2.0 * (mueff - 2.0 + 1.0 / mueff) / ((nf + 2.0).powi(2) + mueff));
        let damps = 1.0 + 2.0 * (((mueff - 1.0) / (nf + 1.0)).sqrt() - 1.0).max(0.0) + cs;
        let chin = nf.sqrt() * (1.0 - 1.0 / (4.0 * nf) + 1.0 / (21.0 * nf * nf));

        let mut mean = DVector::from_fn(n, |i, _| lb[i] + self.rng.gen::<f64>() * (ub[i] - lb[i]));
        let mut sigma = 0.3 * (ub - lb).max();
        let mut pc = DVector::<f64>::zeros(n);
        let mut ps = DVector::<f64>::zeros(n);
        let mut b = DMatrix::<f64>::identity(n, n);
        let mut c = b.clone();
        let mut invsqrt = b.clone();
        let mut d = DVector::<f64>::from_element(n, 1.0);
        let (mut evals, mut eigen_at) = (0usize, 0usize);
        let mut x = DMatrix::<f64>::zeros(lam, n);
        let mut fit = vec![0.0; lam];
        loop {
            for k in 0..lam {
                let z = DVector::<f64>::from_fn(n, |_, _| self.rng.sample(StandardNormal));
                let mut cand = &mean + sigma * (&b * d.component_mul(&z));
                for i in 0..n {
                    cand[i] = cand[i].max(lb[i]).min(ub[i]);
                }
                x.set_row(k, &cand.transpose());
                fit[k] = f.call(cand.as_slice());
            }
            evals += lam;
            let mut idx: Vec<usize> = (0..lam).collect();
            idx.sort_by(|&a, &bb| fit[a].partial_cmp(&fit[bb]).unwrap_or(std::cmp::Ordering::Equal));
            let sel = DMatrix::from_fn(mu, n, |i, j| x[(idx[i], j)]);
            let old = mean.clone();
            mean = sel.transpose() * &w;
            let yw = (&mean - &old) / sigma;
            ps = (1.0 - cs) * &ps + (cs * (2.0 - cs) * mueff).sqrt() * (&invsqrt * &yw);
            let hsig = ps.norm() / (1.0 - (1.0 - cs).powf(2.0 * evals as f64 / lam as f64)).sqrt() / chin
                < 1.4 + 2.0 / (nf + 1.0);
            let h = if hsig { 1.0 } else { 0.0 };
            pc = (1.0 - cc) * &pc + h * (cc * (2.0 - cc) * mueff).sqrt() * &yw;
            let art = DMatrix::from_fn(mu, n, |i, j| (sel[(i, j)] - old[j]) / sigma);
            let weighted = DMatrix::from_fn(mu, n, |i, j| w[i] * art[(i, j)]);
            c = (1.0 - c1 - cmu) * &c
                + c1 * (&pc * pc.transpose() + (1.0 - h) * cc * (2.0 - cc) * &c)
                + cmu * art.transpose() * weighted;
            sigma *= ((cs / damps) * (ps.norm() / chin - 1.0)).exp();
            if (evals - eigen_at) as f64 > lam as f64 / (c1 + cmu) / nf / 10.0 {
                eigen_at = evals;
                c = (&c + c.transpose()) / 2.0;
                let eig = SymmetricEigen::new(c.clone());
                b = eig.eigenvectors;
                d = eig.eigenvalues.map(|v| v.max(1e-20).sqrt());
                let dinv = DMatrix::from_diagonal(&d.map(|v| 1.0 / v));
                invsqrt = &b * dinv * b.transpose();
            }
            let dmax = d.max();
            if sigma * dmax < 1e-12 || sigma * dmax > 1e6 {
                return;
            }
        }
    }
}

impl Optimizer for CMAES {
    fn new(_budget: usize, dim: usize) -> Self {
        CMAES { n: dim, rng: StdRng::from_entropy() }
    }

    fn optimize(&mut self, f: &mut BlackBox) {
        let lb = DVector::from_column_slice(f.lower());
        let ub = DVector::from_column_slice(f.upper());
        loop {
            self.run(f, &lb, &ub);
        }
    }
}

crate::blade_register!(CMAES);
