// Seeded random search, written as the Rust prompt describes.
use crate::blade::{BlackBox, Optimizer};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

pub struct SeededSearch {
    budget: usize,
    dim: usize,
}

impl Optimizer for SeededSearch {
    fn new(budget: usize, dim: usize) -> Self {
        SeededSearch { budget, dim }
    }

    fn optimize(&mut self, f: &mut BlackBox) {
        let mut rng = StdRng::seed_from_u64(f.seed());
        let (lower, upper) = (f.lower().to_vec(), f.upper().to_vec());
        for _ in 0..self.budget {
            let x: Vec<f64> = (0..self.dim).map(|j| rng.gen_range(lower[j]..upper[j])).collect();
            f.call(&x);
        }
    }
}

crate::blade_register!(SeededSearch);
