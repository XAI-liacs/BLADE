// Deterministic (1+1)-ES, identical arithmetic to candidates/python/parity.py.
use crate::blade::{BlackBox, Optimizer};

pub struct ParityES {
    dim: usize,
    state: u64,
    limit: i64,
}

impl ParityES {
    fn next(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^ (z >> 31)
    }
    fn uniform(&mut self) -> f64 {
        (self.next() >> 11) as f64 * 1.1102230246251565e-16
    }
    fn normal(&mut self) -> f64 {
        let mut acc = 0.0;
        for _ in 0..12 {
            acc += self.uniform();
        }
        acc - 6.0
    }
}

impl Optimizer for ParityES {
    fn new(budget: usize, dim: usize) -> Self {
        // In 5-D the algorithm returns early, to cover correct_aoc.
        let limit = if dim == 5 { (budget / 3 + 7) as i64 } else { -1 };
        ParityES { dim, state: 42, limit }
    }

    fn optimize(&mut self, f: &mut BlackBox) {
        let lb = f.lower().to_vec();
        let ub = f.upper().to_vec();
        let mut x: Vec<f64> = (0..self.dim).map(|i| lb[i] + self.uniform() * (ub[i] - lb[i])).collect();
        let mut fx = f.call(&x);
        let mut calls: i64 = 1;
        let mut sigma = 0.2 * (ub[0] - lb[0]);
        let mut y = vec![0.0; self.dim];
        loop {
            for i in 0..self.dim {
                let v = x[i] + sigma * self.normal();
                y[i] = v.max(lb[i]).min(ub[i]);
            }
            let fy = f.call(&y);
            calls += 1;
            if calls == self.limit {
                return;
            }
            if fy <= fx {
                x.copy_from_slice(&y);
                fx = fy;
                sigma = sigma * 1.5;
            } else {
                sigma = sigma * 0.9036020036098448;
            }
            if sigma < 1e-10 {
                sigma = 1e-10;
            }
        }
    }
}

crate::blade_register!(ParityES);
