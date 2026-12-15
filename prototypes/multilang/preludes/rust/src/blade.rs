//! BLADE Rust prelude (prototype): the black box given to a generated
//! algorithm, and `blade_register!`, which exports it to the driver.
//!
//! ```ignore
//! use crate::blade::{BlackBox, Optimizer};
//! pub struct MyAlgorithm { budget: usize, dim: usize }
//! impl Optimizer for MyAlgorithm {
//!     fn new(budget: usize, dim: usize) -> Self { MyAlgorithm { budget, dim } }
//!     fn optimize(&mut self, f: &mut BlackBox) { /* ... */ }
//! }
//! crate::blade_register!(MyAlgorithm);
//! ```
use std::ffi::c_void;
use std::os::raw::{c_char, c_int, c_longlong, c_ulonglong};
use std::panic::{self, AssertUnwindSafe};
use std::sync::Once;

pub const ABI_VERSION: c_int = 1;
const EVAL_OK: c_int = 0;
const DONE: c_int = 0;
const STOPPED: c_int = 1;
const FAILED: c_int = 2;

/// `blade_task` of blade_native.h.
#[repr(C)]
pub struct Task {
    pub abi_version: c_int,
    pub dim: c_int,
    pub budget: c_longlong,
    pub lower: *const f64,
    pub upper: *const f64,
    pub seed: c_ulonglong,
    pub ctx: *mut c_void,
    pub eval: extern "C" fn(*mut c_void, *const f64, *mut f64) -> c_int,
    pub error: *mut c_char,
    pub error_size: c_int,
}

/// Panic payload when the budget is used up.
pub struct OverBudget;

pub struct BlackBox<'a> {
    task: &'a Task,
    lower: Vec<f64>,
    upper: Vec<f64>,
    evaluations: usize,
    best_y: f64,
    best_x: Vec<f64>,
}

impl<'a> BlackBox<'a> {
    fn new(task: &'a Task) -> Self {
        let dim = task.dim as usize;
        // SAFETY: the driver passes `dim` bounds that outlive the run.
        let (lower, upper) = unsafe {
            (
                std::slice::from_raw_parts(task.lower, dim).to_vec(),
                std::slice::from_raw_parts(task.upper, dim).to_vec(),
            )
        };
        BlackBox { task, lower, upper, evaluations: 0, best_y: f64::INFINITY, best_x: Vec::new() }
    }

    /// Evaluates `x` (dim values). Ends the run (by unwinding) when the
    /// budget is used up.
    pub fn call(&mut self, x: &[f64]) -> f64 {
        assert_eq!(x.len(), self.dim(), "BlackBox::call: x has {} values, expected {}", x.len(), self.dim());
        let mut y = f64::NAN;
        if (self.task.eval)(self.task.ctx, x.as_ptr(), &mut y) != EVAL_OK {
            panic::panic_any(OverBudget);
        }
        self.evaluations += 1;
        if y < self.best_y {
            self.best_y = y;
            self.best_x = x.to_vec();
        }
        y
    }

    pub fn dim(&self) -> usize { self.task.dim as usize }
    pub fn budget(&self) -> usize { self.task.budget as usize }
    pub fn lower(&self) -> &[f64] { &self.lower }
    pub fn upper(&self) -> &[f64] { &self.upper }
    pub fn evaluations(&self) -> usize { self.evaluations }
    pub fn best_y(&self) -> f64 { self.best_y }
    pub fn best_x(&self) -> &[f64] { &self.best_x }
    pub fn seed(&self) -> u64 { self.task.seed }
}

pub trait Optimizer {
    fn new(budget: usize, dim: usize) -> Self;
    fn optimize(&mut self, f: &mut BlackBox);
}

static HOOK: Once = Once::new();

fn set_error(task: &Task, message: &str) {
    if task.error.is_null() || task.error_size <= 0 {
        return;
    }
    let n = message.len().min(task.error_size as usize - 1);
    // SAFETY: the buffer has error_size bytes.
    unsafe {
        std::ptr::copy_nonoverlapping(message.as_ptr(), task.error as *mut u8, n);
        *task.error.add(n) = 0;
    }
}

pub fn run<A: Optimizer>(task: *mut Task) -> c_int {
    HOOK.call_once(|| {
        let default = panic::take_hook();
        panic::set_hook(Box::new(move |info| {
            if info.payload().downcast_ref::<OverBudget>().is_none() {
                default(info);
            }
        }));
    });
    // SAFETY: the driver passes a valid task for the duration of the call.
    let task = unsafe { &*task };
    let result = panic::catch_unwind(AssertUnwindSafe(|| {
        let mut f = BlackBox::new(task);
        let mut algorithm = A::new(task.budget as usize, task.dim as usize);
        algorithm.optimize(&mut f);
    }));
    match result {
        Ok(()) => DONE,
        Err(payload) if payload.is::<OverBudget>() => STOPPED,
        Err(payload) => {
            let message = if let Some(s) = payload.downcast_ref::<&str>() {
                s.to_string()
            } else if let Some(s) = payload.downcast_ref::<String>() {
                s.clone()
            } else {
                "panic".to_string()
            };
            set_error(task, &message);
            FAILED
        }
    }
}

#[macro_export]
macro_rules! blade_register {
    ($algorithm:ty) => {
        #[no_mangle]
        pub extern "C" fn blade_optimize(task: *mut $crate::blade::Task) -> ::std::os::raw::c_int {
            $crate::blade::run::<$algorithm>(task)
        }
    };
}
