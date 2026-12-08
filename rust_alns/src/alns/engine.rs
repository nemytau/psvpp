use crate::alns::acceptance;
use crate::alns::context::ALNSContext;
use crate::operators::improvement::deep_relocation::DeepRelocation;
use crate::operators::improvement::deep_swap::DeepSwap;
use crate::operators::improvement::fleet_and_cost_reduction::FleetAndCostReduction;
use crate::operators::improvement::voyage_number_reduction::VoyageNumberReduction;
use crate::operators::registry::OperatorRegistry;
use crate::structs::context::Context;
use crate::structs::solution::Solution;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::f64::{INFINITY, NEG_INFINITY};
use std::path::{Path, PathBuf};

/// High-level algorithm variants for the ALNS engine
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ALNSAlgorithmMode {
    Baseline,
    Kisialiou,
    ReinforcementLearning,
}

/// ALNS operator selection modes
#[derive(Clone)]
pub enum ALNSRunMode {
    Random,
    Weighted,
    Explicit(usize, usize),
}

/// Comprehensive metrics returned by each ALNS iteration
#[derive(Clone)]
pub struct ALNSMetrics {
    pub total_cost: f64,
    pub candidate_cost: f64,
    pub fixed_cost: f64,
    pub variable_cost: f64,
    pub best_cost: f64,
    pub accepted: bool,
    pub is_new_best: bool,
    pub is_better_than_current: bool,
    pub destroy_idx: Option<usize>,
    pub repair_idx: Option<usize>,
    pub destroy_operator_name: Option<String>,
    pub repair_operator_name: Option<String>,
    pub destroy_operator_type: Option<String>,
    pub repair_operator_type: Option<String>,
    pub destroy_removed_requests: Option<usize>,
    pub repair_inserted_requests: Option<usize>,
    pub destroy_operator_type_id: Option<i32>,
    pub repair_operator_type_id: Option<i32>,
    pub improvement_idx: Option<usize>,
    pub improvement_operator_name: Option<String>,
    pub improvement_operator_type: Option<String>,
    pub improvement_operator_type_id: Option<i32>,
    pub improvement_sequence: Vec<usize>,
    pub improvement_costs: Vec<f64>,  // Cost after each improvement operator
    pub improvement_step_metrics: Vec<ALNSImprovementStepMetric>,
    pub cost_before_destroy: Option<f64>,
    pub cost_after_destroy: Option<f64>,
    pub cost_after_repair: Option<f64>,
    pub temperature: f64,
    pub stagnation_count: usize,
    pub iteration: usize,
    pub initial_cost: f64,
    pub is_complete: bool,
    pub is_feasible: bool,
    pub num_voyages: usize,
    pub num_empty_voyages: usize,
    pub num_vessels_used: usize,
    /// Per deck-capacity class, smallest first: vessels used and vessels available.
    pub vessels_used_by_class: Vec<usize>,
    pub vessels_by_class: Vec<usize>,
    pub avg_voyage_utilization: f64,
    pub avg_vessel_load_utilization: f64,
    pub min_vessel_load_utilization: f64,
    pub max_vessel_load_utilization: f64,
    pub avg_vessel_time_utilization: f64,
    pub min_vessel_time_utilization: f64,
    pub max_vessel_time_utilization: f64,
    pub destroy_success_rates: Vec<f64>,
    pub repair_success_rates: Vec<f64>,
    pub recent_rewards: Vec<f64>,
    pub destroy_weights: Vec<f64>,
    pub repair_weights: Vec<f64>,
    pub elapsed_ms: u128,
    pub elapsed_ns: u128,
    pub destroy_elapsed_ns: u128,
    pub repair_elapsed_ns: u128,
    /// CPU time of the iteration's search work (same span as `elapsed_ns`).
    pub search_cpu_ns: u128,
}

#[derive(Clone)]
pub struct ALNSImprovementStepMetric {
    pub operator_idx: usize,
    pub operator_name: String,
    pub sequence_position: usize,
    pub cost_before: f64,
    pub cost_after: f64,
    pub cost_delta: f64,
    pub elapsed_ns: u128,
}

#[derive(Clone)]
pub struct ALNSRestartSummary {
    pub restart_index: usize,
    pub seed: u64,
    pub initial_cost: f64,
    pub best_cost: f64,
    pub final_cost: f64,
    pub iterations_completed: usize,
    pub elapsed_ms: u128,
    pub best_improvement_pct: f64,
}

#[derive(Clone)]
pub struct ALNSRunWithRestartsResult {
    pub global_metrics: ALNSMetrics,
    pub restart_summaries: Vec<ALNSRestartSummary>,
}

#[derive(Clone)]
pub struct ALNSEngineSnapshot {
    pub current_solution: Solution,
    pub best_solution: Solution,
    pub initial_solution: Solution,
    pub alns_context: ALNSContext,
    pub rng: StdRng,
    pub iteration: usize,
    pub max_iterations: usize,
    pub temperature: f64,
    pub theta: f64,
    pub weight_update_interval: usize,
    pub aggressive_search_factor: f64,
    pub stagnation_count: usize,
    pub initial_cost: f64,
    pub base_seed: u64,
    pub initial_temperature: f64,
    pub algorithm_mode: ALNSAlgorithmMode,
    pub kisialiou_improvement_sequence_override: Option<Vec<usize>>,
    pub accepted_signatures: HashSet<u64>,
}

/// Safety bound on the repeated improvement sequence (each repetition must lower the cost).
const MAX_IMPROVEMENT_PASSES: usize = 100;

/// Unified ALNS Engine - canonical implementation for all interfaces
pub struct ALNSEngine {
    pub context: Context,
    pub alns_context: ALNSContext,
    pub operator_registry: OperatorRegistry,
    pub destroy_operator_labels: Vec<String>,
    pub repair_operator_labels: Vec<String>,
    pub improvement_operator_labels: Vec<String>,
    pub current_solution: Solution,
    pub best_solution: Solution,
    pub initial_solution: Solution,
    pub rng: StdRng,
    pub iteration: usize,
    pub max_iterations: usize,
    pub temperature: f64,
    pub theta: f64,
    pub weight_update_interval: usize,
    pub aggressive_search_factor: f64,
    pub stagnation_count: usize,
    pub initial_cost: f64,
    pub base_seed: u64,
    pub initial_temperature: f64,
    pub algorithm_mode: ALNSAlgorithmMode,
    pub kisialiou_improvement_sequence_override: Option<Vec<usize>>,
    /// CPU time spent constructing the initial solution (part of each restart's search).
    pub init_search_cpu_ns: u128,
    /// Signatures of the schedules accepted in this restart (see `Solution::signature`).
    pub accepted_signatures: HashSet<u64>,
}

/// Process CPU time in nanoseconds (CLOCK_PROCESS_CPUTIME_ID).
///
/// "Search time" is measured with this clock over exactly the spans the engine already
/// times with `Instant` (one iteration: destroy, repair, improvement, acceptance and weight
/// update; plus the constructive initial solution). It therefore excludes everything on the
/// Python side -- policy inference, state encoding, logging, object creation, garbage
/// collection -- and, unlike wall time, any time the process spends descheduled while other
/// programs run. The engine is single-threaded and the calling Python thread is blocked for
/// the duration of the call, so process CPU time over the span is the search thread's CPU
/// time. (Not CLOCK_THREAD_CPUTIME_ID: under Rosetta 2 it returns 24 MHz Mach ticks instead
/// of nanoseconds, ~41.7x too small.)
pub fn process_cpu_time_ns() -> u128 {
    #[repr(C)]
    struct Timespec {
        tv_sec: i64,
        tv_nsec: i64,
    }
    extern "C" {
        fn clock_gettime(clock_id: i32, tp: *mut Timespec) -> i32;
    }
    #[cfg(target_os = "macos")]
    const CLOCK_PROCESS_CPUTIME_ID: i32 = 12;
    #[cfg(not(target_os = "macos"))]
    const CLOCK_PROCESS_CPUTIME_ID: i32 = 2;

    let mut ts = Timespec { tv_sec: 0, tv_nsec: 0 };
    if unsafe { clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &mut ts) } != 0 {
        return 0;
    }
    (ts.tv_sec as u128) * 1_000_000_000 + (ts.tv_nsec as u128)
}

impl ALNSEngine {
    /// Create new engine from problem instance with configurable parameters
    pub fn new_from_instance(
        problem_instance: &str,
        seed: u64,
        temperature: f64,
        theta: f64,
        weight_update_interval: usize,
        aggressive_search_factor: f64,
        max_iterations: usize,
        algorithm_mode: ALNSAlgorithmMode,
        fuel_price: Option<f64>,
    ) -> Result<Self, String> {
        let manifest_dir = env!("CARGO_MANIFEST_DIR");
        // The sample directory is in the parent project directory, not in rust_alns
        let project_dir = std::path::Path::new(manifest_dir).parent().unwrap();
        let (installations_path, vessels_path, base_path) = {
            let candidate_path = Path::new(problem_instance);
            if candidate_path.exists() {
                let directory: PathBuf = if candidate_path.is_dir() {
                    candidate_path.to_path_buf()
                } else {
                    candidate_path
                        .parent()
                        .ok_or_else(|| {
                            format!(
                                "Provided dataset path has no parent directory: {}",
                                problem_instance
                            )
                        })?
                        .to_path_buf()
                };

                let installations = directory.join("installations.csv");
                let vessels = directory.join("vessels.csv");
                let base = directory.join("base.csv");

                if !installations.exists() {
                    return Err(format!(
                        "installations.csv not found for dataset: {}",
                        directory.display()
                    ));
                }
                if !vessels.exists() {
                    return Err(format!(
                        "vessels.csv not found for dataset: {}",
                        directory.display()
                    ));
                }
                if !base.exists() {
                    return Err(format!(
                        "base.csv not found for dataset: {}",
                        directory.display()
                    ));
                }

                (
                    installations.to_string_lossy().into_owned(),
                    vessels.to_string_lossy().into_owned(),
                    base.to_string_lossy().into_owned(),
                )
            } else {
                match problem_instance {
                    "SMALL_1" => (
                        format!(
                            "{}/sample/installations/SMALL_1/i_test1.csv",
                            project_dir.display()
                        ),
                        format!(
                            "{}/sample/vessels/SMALL_1/v_test1.csv",
                            project_dir.display()
                        ),
                        format!("{}/sample/base/SMALL_1/b_test1.csv", project_dir.display()),
                    ),
                    _ => {
                        let candidate_relative = project_dir.join(problem_instance);
                        if candidate_relative.exists() {
                            let directory = if candidate_relative.is_dir() {
                                candidate_relative
                            } else {
                                candidate_relative
                                    .parent()
                                    .ok_or_else(|| {
                                        format!(
                                            "Provided dataset path has no parent directory: {}",
                                            problem_instance
                                        )
                                    })?
                                    .to_path_buf()
                            };
                            let installations = directory.join("installations.csv");
                            let vessels = directory.join("vessels.csv");
                            let base = directory.join("base.csv");
                            if !installations.exists() || !vessels.exists() || !base.exists() {
                                return Err(format!(
                                    "Dataset folder is missing required CSV files: {}",
                                    directory.display()
                                ));
                            }
                            (
                                installations.to_string_lossy().into_owned(),
                                vessels.to_string_lossy().into_owned(),
                                base.to_string_lossy().into_owned(),
                            )
                        } else {
                            return Err(format!(
                                "Unknown problem instance or dataset path: {}",
                                problem_instance
                            ));
                        }
                    }
                }
            }
        };

        let data =
            crate::structs::data_loader::read_data(&installations_path, &vessels_path, &base_path)
                .map_err(|e| format!("Failed to load data: {}", e))?;

        let mut problem_data = crate::structs::problem_data::ProblemData::new(
            data.vessels.clone(),
            data.installations.clone(),
            data.base.clone(),
        );
        if let Some(price) = fuel_price {
            problem_data = problem_data.with_fuel_price(price);
        }
        let tsp_solver = crate::utils::tsp_solver::TSPSolver::new_from_problem_data(&problem_data);
        let context = Context {
            problem: problem_data,
            tsp_solver,
        };

        let mut rng = StdRng::seed_from_u64(seed);
        let init_cpu_start = process_cpu_time_ns();
        let mut initial_solution =
            crate::operators::initial_solution::construct_initial_solution(&context, &mut rng);
        initial_solution.update_total_cost(&context);
        let init_search_cpu_ns = process_cpu_time_ns().saturating_sub(init_cpu_start);

        let mut operator_registry = OperatorRegistry::new();
        Self::setup_operators(&mut operator_registry);

        let (destroy_operator_labels, repair_operator_labels, improvement_operator_labels) =
            Self::get_operator_info();

        let n_destroy = operator_registry.destroy_operators.len();
        let n_repair = operator_registry.repair_operators.len();
        let alns_context = ALNSContext {
            iteration: 0,
            temperature,
            best_cost: initial_solution.total_cost,
            rng: StdRng::seed_from_u64(seed),
            destroy_operator_weights: vec![1.0; n_destroy],
            repair_operator_weights: vec![1.0; n_repair],
            destroy_operator_scores: vec![0.0; n_destroy],
            repair_operator_scores: vec![0.0; n_repair],
            destroy_operator_counts: vec![0; n_destroy],
            repair_operator_counts: vec![0; n_repair],
            cost_history: Vec::new(),
            reaction_factor: 0.6,
            reward_values: vec![25.0, 15.0, 20.0],
        };

        let initial_cost = initial_solution.total_cost;
        let aggressive_search_factor = aggressive_search_factor.clamp(0.0, 1.0);
        let accepted_signatures = HashSet::from([initial_solution.signature(&context)]);

        Ok(Self {
            context,
            alns_context,
            operator_registry,
            destroy_operator_labels,
            repair_operator_labels,
            improvement_operator_labels,
            current_solution: initial_solution.clone(),
            best_solution: initial_solution.clone(),
            initial_solution,
            rng: StdRng::seed_from_u64(seed),
            iteration: 0,
            max_iterations,
            temperature,
            theta,
            weight_update_interval,
            aggressive_search_factor,
            stagnation_count: 0,
            initial_cost,
            base_seed: seed,
            initial_temperature: temperature,
            algorithm_mode,
            kisialiou_improvement_sequence_override: None,
            init_search_cpu_ns,
            accepted_signatures,
        })
    }

    /// Capture a clone of the current engine state for later reuse.
    pub fn create_snapshot(&self) -> ALNSEngineSnapshot {
        ALNSEngineSnapshot {
            current_solution: self.current_solution.clone(),
            best_solution: self.best_solution.clone(),
            initial_solution: self.initial_solution.clone(),
            alns_context: self.alns_context.clone(),
            rng: self.rng.clone(),
            iteration: self.iteration,
            max_iterations: self.max_iterations,
            temperature: self.temperature,
            theta: self.theta,
            weight_update_interval: self.weight_update_interval,
            aggressive_search_factor: self.aggressive_search_factor,
            stagnation_count: self.stagnation_count,
            initial_cost: self.initial_cost,
            base_seed: self.base_seed,
            initial_temperature: self.initial_temperature,
            algorithm_mode: self.algorithm_mode,
            kisialiou_improvement_sequence_override: self
                .kisialiou_improvement_sequence_override
                .clone(),
            accepted_signatures: self.accepted_signatures.clone(),
        }
    }

    /// Restore the engine state from a previously captured snapshot.
    pub fn apply_snapshot(&mut self, snapshot: &ALNSEngineSnapshot) {
        self.current_solution = snapshot.current_solution.clone();
        self.best_solution = snapshot.best_solution.clone();
        self.initial_solution = snapshot.initial_solution.clone();
        self.alns_context = snapshot.alns_context.clone();
        self.rng = snapshot.rng.clone();
        self.iteration = snapshot.iteration;
        self.max_iterations = snapshot.max_iterations;
        self.temperature = snapshot.temperature;
        self.theta = snapshot.theta;
        self.weight_update_interval = snapshot.weight_update_interval;
        self.aggressive_search_factor = snapshot.aggressive_search_factor;
        self.stagnation_count = snapshot.stagnation_count;
        self.initial_cost = snapshot.initial_cost;
        self.base_seed = snapshot.base_seed;
        self.initial_temperature = snapshot.initial_temperature;
        self.algorithm_mode = snapshot.algorithm_mode;
        self.kisialiou_improvement_sequence_override = snapshot
            .kisialiou_improvement_sequence_override
            .clone();
        self.accepted_signatures = snapshot.accepted_signatures.clone();
    }

    pub fn clear_kisialiou_improvement_sequence_override(&mut self) {
        self.kisialiou_improvement_sequence_override = None;
    }

    pub fn set_kisialiou_improvement_sequence_override_by_indices(
        &mut self,
        sequence: &[usize],
    ) -> Result<(), String> {
        if sequence.is_empty() {
            self.kisialiou_improvement_sequence_override = Some(Vec::new());
            return Ok(());
        }

        for &idx in sequence {
            if idx >= self.operator_registry.improvement_operators.len() {
                return Err(format!(
                    "Invalid improvement operator index in kisialiou override sequence: {}",
                    idx
                ));
            }
        }

        self.kisialiou_improvement_sequence_override = Some(sequence.to_vec());
        Ok(())
    }

    pub fn set_kisialiou_improvement_sequence_override_by_names(
        &mut self,
        sequence: &[String],
    ) -> Result<(), String> {
        let mut indices = Vec::with_capacity(sequence.len());
        for name in sequence {
            let idx = self
                .find_improvement_operator_index(name)
                .ok_or_else(|| {
                    format!(
                        "Unknown improvement operator '{}' in kisialiou override sequence",
                        name
                    )
                })?;
            indices.push(idx);
        }

        self.set_kisialiou_improvement_sequence_override_by_indices(&indices)
    }

    fn create_default_metrics(&self) -> ALNSMetrics {
        ALNSMetrics {
            total_cost: self.current_solution.total_cost,
            candidate_cost: self.current_solution.total_cost,
            fixed_cost: 0.0,
            variable_cost: 0.0,
            best_cost: self.best_solution.total_cost,
            accepted: false,
            is_new_best: false,
            is_better_than_current: false,
            destroy_idx: None,
            repair_idx: None,
            destroy_operator_name: None,
            repair_operator_name: None,
            destroy_operator_type: None,
            repair_operator_type: None,
            destroy_operator_type_id: None,
            repair_operator_type_id: None,
            improvement_idx: None,
            improvement_operator_name: None,
            improvement_operator_type: None,
            improvement_operator_type_id: None,
            improvement_sequence: Vec::new(),
            improvement_costs: Vec::new(),
            improvement_step_metrics: Vec::new(),
            cost_before_destroy: None,
            cost_after_destroy: None,
            cost_after_repair: None,
            destroy_removed_requests: None,
            repair_inserted_requests: None,
            temperature: self.temperature,
            stagnation_count: self.stagnation_count,
            iteration: 0,
            initial_cost: self.initial_cost,
            is_complete: self.current_solution.is_complete_solution(),
            is_feasible: self
                .current_solution
                .clone()
                .is_fully_feasible(&self.context),
            num_voyages: 0,
            num_empty_voyages: 0,
            num_vessels_used: 0,
            vessels_used_by_class: Vec::new(),
            vessels_by_class: Vec::new(),
            avg_voyage_utilization: 0.0,
            avg_vessel_load_utilization: 0.0,
            min_vessel_load_utilization: 0.0,
            max_vessel_load_utilization: 0.0,
            avg_vessel_time_utilization: 0.0,
            min_vessel_time_utilization: 0.0,
            max_vessel_time_utilization: 0.0,
            destroy_success_rates: vec![],
            repair_success_rates: vec![],
            recent_rewards: vec![],
            destroy_weights: vec![],
            repair_weights: vec![],
            elapsed_ms: 0,
            elapsed_ns: 0,
            destroy_elapsed_ns: 0,
            repair_elapsed_ns: 0,
            search_cpu_ns: 0,
        }
    }

    fn reset_for_restart(&mut self, seed: u64) {
        self.rng = StdRng::seed_from_u64(seed);

        let mut initial_solution =
            crate::operators::initial_solution::construct_initial_solution(&self.context, &mut self.rng);
        initial_solution.update_total_cost(&self.context);

        let n_destroy = self.operator_registry.destroy_operators.len();
        let n_repair = self.operator_registry.repair_operators.len();
        self.alns_context = ALNSContext {
            iteration: 0,
            temperature: self.initial_temperature,
            best_cost: initial_solution.total_cost,
            rng: StdRng::seed_from_u64(seed),
            destroy_operator_weights: vec![1.0; n_destroy],
            repair_operator_weights: vec![1.0; n_repair],
            destroy_operator_scores: vec![0.0; n_destroy],
            repair_operator_scores: vec![0.0; n_repair],
            destroy_operator_counts: vec![0; n_destroy],
            repair_operator_counts: vec![0; n_repair],
            cost_history: Vec::new(),
            reaction_factor: 0.6,
            reward_values: vec![25.0, 15.0, 20.0],
        };

        self.initial_cost = initial_solution.total_cost;
        self.accepted_signatures = HashSet::from([initial_solution.signature(&self.context)]);
        self.initial_solution = initial_solution.clone();
        self.current_solution = initial_solution.clone();
        self.best_solution = initial_solution;
        self.iteration = 0;
        self.temperature = self.initial_temperature;
        self.stagnation_count = 0;
    }

    fn is_in_aggressive_phase(&self, iteration: usize) -> bool {
        let threshold = (self.aggressive_search_factor * self.max_iterations as f64).floor() as usize;
        iteration >= threshold
    }

    /// Setup standard ALNS operators
    pub fn setup_operators(registry: &mut OperatorRegistry) {
        for idx in 0..10 {
            let step = idx as f64;
            registry.add_destroy_operator(Box::new(
                crate::operators::destroy::shaw_removal::ShawRemoval {
                    xi_min: 0.10 + step * 0.02,
                    xi_max: 0.25 + step * 0.02,
                    p: 2.0 + step * 0.4,
                    alpha: 1.0 + step * 0.05,
                    beta: 4.0 + step * 0.3,
                    phi: 1.0 + step * 0.15,
                },
            ));
        }
        // Kisialiou et al. (2018) Table 1 calibration: alpha=0.6, beta=0.4,
        // phi=0.3, p=100. xi range depends on instance size (Section 3.3):
        // <15 installations uses [0.18,0.23], >=15 uses [0.13,0.18].
        registry.add_destroy_operator(Box::new(
            crate::operators::destroy::shaw_removal::ShawRemoval {
                xi_min: 0.18,
                xi_max: 0.23,
                p: 100.0,
                alpha: 0.6,
                beta: 0.4,
                phi: 0.3,
            },
        ));
        registry.add_destroy_operator(Box::new(
            crate::operators::destroy::shaw_removal::ShawRemoval {
                xi_min: 0.13,
                xi_max: 0.18,
                p: 100.0,
                alpha: 0.6,
                beta: 0.4,
                phi: 0.3,
            },
        ));
        for idx in 0..10 {
            let step = idx as f64;
            registry.add_destroy_operator(Box::new(
                crate::operators::destroy::random_visit_removal_in_voyages::RandomVisitRemovalInVoyages {
                    xi_min: 0.10 + step * 0.015,
                    xi_max: 0.22 + step * 0.015,
                },
            ));
        }
        // Kisialiou calibration (no determinism parameter for random removal).
        registry.add_destroy_operator(Box::new(
            crate::operators::destroy::random_visit_removal_in_voyages::RandomVisitRemovalInVoyages {
                xi_min: 0.18,
                xi_max: 0.23,
            },
        ));
        registry.add_destroy_operator(Box::new(
            crate::operators::destroy::random_visit_removal_in_voyages::RandomVisitRemovalInVoyages {
                xi_min: 0.13,
                xi_max: 0.18,
            },
        ));
        for idx in 0..10 {
            let step = idx as f64;
            registry.add_destroy_operator(Box::new(
                crate::operators::destroy::worst_visit_removal_in_voyages::WorstVisitRemovalInVoyages {
                    xi_min: 0.12 + step * 0.015,
                    xi_max: 0.30 + step * 0.015,
                    p: 2.5 + step * 0.25,
                },
            ));
        }
        // Kisialiou calibration: p=100, same xi ranges as Shaw removal above.
        registry.add_destroy_operator(Box::new(
            crate::operators::destroy::worst_visit_removal_in_voyages::WorstVisitRemovalInVoyages {
                xi_min: 0.18,
                xi_max: 0.23,
                p: 100.0,
            },
        ));
        registry.add_destroy_operator(Box::new(
            crate::operators::destroy::worst_visit_removal_in_voyages::WorstVisitRemovalInVoyages {
                xi_min: 0.13,
                xi_max: 0.18,
                p: 100.0,
            },
        ));
        // High removal ratio (xi in [0.30,0.40], ~2x the calibrated ranges above) with every
        // other parameter at the Kisialiou calibration, so only the removal ratio differs from
        // the *_kisialiou_* variants. Used by the "many operators" RL action space
        // (op_triple_many_v1). Appended after all existing destroy operators so existing
        // engine indices -- and therefore trained models and cached results -- are unchanged.
        registry.add_destroy_operator(Box::new(
            crate::operators::destroy::shaw_removal::ShawRemoval {
                xi_min: 0.30,
                xi_max: 0.40,
                p: 100.0,
                alpha: 0.6,
                beta: 0.4,
                phi: 0.3,
            },
        ));
        registry.add_destroy_operator(Box::new(
            crate::operators::destroy::random_visit_removal_in_voyages::RandomVisitRemovalInVoyages {
                xi_min: 0.30,
                xi_max: 0.40,
            },
        ));
        registry.add_destroy_operator(Box::new(
            crate::operators::destroy::worst_visit_removal_in_voyages::WorstVisitRemovalInVoyages {
                xi_min: 0.30,
                xi_max: 0.40,
                p: 100.0,
            },
        ));
        // v1..v5: candidate_rank 1..5 (rank of insertion position selected per visit)
        for candidate_rank in 1..=5 {
            registry.add_repair_operator(Box::new(
                crate::operators::repair::deep_greedy_insertion::DeepGreedyInsertion {
                    search_k: 10,
                    candidate_rank,
                },
            ));
        }
        // single version each — search_k variation is a no-op for regret calculation
        registry.add_repair_operator(Box::new(
            crate::operators::repair::k_regret_insertion::KRegretInsertion { k: 2, search_k: 2 },
        ));
        registry.add_repair_operator(Box::new(
            crate::operators::repair::k_regret_insertion::KRegretInsertion { k: 3, search_k: 3 },
        ));
        // Single version: no per-candidate cost ranking, so no parameter to vary the way
        // search_k/candidate_rank do for the other repair operators above.
        registry.add_repair_operator(Box::new(
            crate::operators::repair::first_fit_insertion::FirstFitInsertion,
        ));

        // v1..v5: search_k = 1..5 (candidate voyages considered per visit relocation)
        for search_k in 1..=5 {
            registry.add_improvement_operator(Box::new(VoyageNumberReduction { search_k }));
        }
        // v1..v9: lambda_max = 8..72 (step 8); v10: lambda_max = 80
        for idx in 0..10usize {
            registry.add_improvement_operator(Box::new(FleetAndCostReduction {
                lambda_max: ((idx + 1) * 8) as u32,
            }));
        }
        // Kisialiou et al. (2018) Table 1 calibration: lambda_max=35.
        registry.add_improvement_operator(Box::new(FleetAndCostReduction { lambda_max: 35 }));
        // v1..v9: max_moves = 1..9; v10: unlimited
        for idx in 0..10usize {
            let max_moves = if idx < 9 { Some(idx + 1) } else { None };
            registry.add_improvement_operator(Box::new(DeepRelocation { max_moves }));
        }
        // v1..v9: max_moves = 1..9; v10: unlimited
        for idx in 0..10usize {
            let max_moves = if idx < 9 { Some(idx + 1) } else { None };
            registry.add_improvement_operator(Box::new(DeepSwap { max_moves }));
        }
        // max_moves = 10 for relocation/swap (between v9 = 9 moves and v10 = unlimited), for the
        // 1 / 10 / unlimited intensity levels of op_triple_many_v1. Appended last so existing
        // improvement indices are unchanged.
        registry.add_improvement_operator(Box::new(DeepRelocation { max_moves: Some(10) }));
        registry.add_improvement_operator(Box::new(DeepSwap { max_moves: Some(10) }));
    }

    /// Get operator information for external interfaces
    pub fn get_operator_info() -> (Vec<String>, Vec<String>, Vec<String>) {
        let mut destroy_operators = Vec::new();
        for idx in 1..=10 {
            destroy_operators.push(format!("shaw_removal_v{}", idx));
        }
        destroy_operators.push("shaw_removal_kisialiou_small_v1".to_string());
        destroy_operators.push("shaw_removal_kisialiou_large_v1".to_string());
        for idx in 1..=10 {
            destroy_operators.push(format!("random_visit_removal_v{}", idx));
        }
        destroy_operators.push("random_visit_removal_kisialiou_small_v1".to_string());
        destroy_operators.push("random_visit_removal_kisialiou_large_v1".to_string());
        for idx in 1..=10 {
            destroy_operators.push(format!("worst_visit_removal_v{}", idx));
        }
        destroy_operators.push("worst_visit_removal_kisialiou_small_v1".to_string());
        destroy_operators.push("worst_visit_removal_kisialiou_large_v1".to_string());
        destroy_operators.push("shaw_removal_high_v1".to_string());
        destroy_operators.push("random_visit_removal_high_v1".to_string());
        destroy_operators.push("worst_visit_removal_high_v1".to_string());

        let mut repair_operators = Vec::new();
        for idx in 1..=5 {
            repair_operators.push(format!("deep_greedy_rank_{}", idx));
        }
        repair_operators.push("k_regret_2".to_string());
        repair_operators.push("k_regret_3".to_string());
        repair_operators.push("first_fit_insertion_v1".to_string());

        let mut improvement_operators = Vec::new();
        for idx in 1..=5 {
            improvement_operators.push(format!("voyage_number_reduction_v{}", idx));
        }
        for idx in 1..=10 {
            improvement_operators.push(format!("fleet_and_cost_reduction_v{}", idx));
        }
        improvement_operators.push("fleet_and_cost_reduction_kisialiou_v1".to_string());
        for idx in 1..=10 {
            improvement_operators.push(format!("deep_relocation_v{}", idx));
        }
        for idx in 1..=10 {
            improvement_operators.push(format!("deep_swap_v{}", idx));
        }
        improvement_operators.push("deep_relocation_m10_v1".to_string());
        improvement_operators.push("deep_swap_m10_v1".to_string());

        (destroy_operators, repair_operators, improvement_operators)
    }

    /// Run a single ALNS iteration with specified mode
    pub fn run_iteration(
        &mut self,
        mode: ALNSRunMode,
        iteration: usize,
        improvement_operator_idx: Option<usize>,
    ) -> Result<ALNSMetrics, String> {
        self.run_iteration_with_sequence(mode, iteration, improvement_operator_idx, None)
    }

    /// Like `run_iteration`, but a caller-chosen improvement sequence (any order and length, an empty one meaning
    /// "no improvement") replaces the single improvement operator. Used by the improvement-library action space
    /// (Experiment 12). Baseline and reinforcement-learning modes only: Kisialiou mode has its own fixed sequence.
    /// `None` is exactly `run_iteration`.
    pub fn run_iteration_with_sequence(
        &mut self,
        mode: ALNSRunMode,
        iteration: usize,
        improvement_operator_idx: Option<usize>,
        improvement_sequence_override: Option<&[usize]>,
    ) -> Result<ALNSMetrics, String> {
        let (destroy_operator_idx, repair_operator_idx) = self.resolve_operator_pair(mode);

        let improvement_sequence: Vec<usize> = match (improvement_sequence_override, self.algorithm_mode) {
            (Some(_), ALNSAlgorithmMode::Kisialiou) => {
                return Err(
                    "improvement_sequence cannot be given in kisialiou mode (it runs its own fixed sequence)"
                        .to_string(),
                )
            }
            (Some(sequence), _) => sequence.to_vec(),
            (None, ALNSAlgorithmMode::Baseline) | (None, ALNSAlgorithmMode::ReinforcementLearning) => {
                improvement_operator_idx.iter().copied().collect()
            }
            (None, ALNSAlgorithmMode::Kisialiou) => {
                let mut sequence = self.compute_kisialiou_improvement_sequence();
                if let Some(extra_idx) = improvement_operator_idx {
                    sequence.push(extra_idx);
                }
                sequence
            }
        };

        self.run_iteration_internal(
            destroy_operator_idx,
            repair_operator_idx,
            &improvement_sequence,
            iteration,
        )
    }

    /// Backward compatibility method for explicit operator selection
    pub fn run_iteration_explicit(
        &mut self,
        destroy_operator_idx: usize,
        repair_operator_idx: usize,
        improvement_operator_idx: Option<usize>,
        iteration: usize,
    ) -> Result<ALNSMetrics, String> {
        self.run_iteration(
            ALNSRunMode::Explicit(destroy_operator_idx, repair_operator_idx),
            iteration,
            improvement_operator_idx,
        )
    }

    /// Internal implementation of ALNS iteration logic
    fn run_iteration_internal(
        &mut self,
        destroy_operator_idx: usize,
        repair_operator_idx: usize,
        improvement_sequence: &[usize],
        iteration: usize,
    ) -> Result<ALNSMetrics, String> {
        let start_time = std::time::Instant::now();
        let start_cpu_ns = process_cpu_time_ns();

        if destroy_operator_idx >= self.operator_registry.destroy_operators.len() {
            return Err(format!(
                "Invalid destroy operator index: {}",
                destroy_operator_idx
            ));
        }
        if repair_operator_idx >= self.operator_registry.repair_operators.len() {
            return Err(format!(
                "Invalid repair operator index: {}",
                repair_operator_idx
            ));
        }
        for &idx in improvement_sequence {
            if idx >= self.operator_registry.improvement_operators.len() {
                return Err(format!("Invalid improvement operator index: {}", idx));
            }
        }

        let destroy_op = self
            .operator_registry
            .get_destroy_operator(destroy_operator_idx);
        let repair_op = self
            .operator_registry
            .get_repair_operator(repair_operator_idx);

        let improvement_operator_name = improvement_sequence.last().map(|idx| {
            let index = *idx;
            self.improvement_operator_labels
                .get(index)
                .cloned()
                .unwrap_or_else(|| format!("improvement_{}", index))
        });
        let improvement_operator_type = improvement_operator_name.as_ref().map(|_| "improvement".to_string());
        let improvement_operator_type_id = improvement_operator_name
            .as_ref()
            .map(|_| 2);

        let destroy_operator_name = self
            .destroy_operator_labels
            .get(destroy_operator_idx)
            .cloned()
            .unwrap_or_else(|| format!("destroy_{}", destroy_operator_idx));
        let repair_operator_name = self
            .repair_operator_labels
            .get(repair_operator_idx)
            .cloned()
            .unwrap_or_else(|| format!("repair_{}", repair_operator_idx));
        let destroy_operator_type_id = 0;
        let repair_operator_type_id = 1;

        let mut candidate_solution = self.current_solution.clone();

        // Track per-step cost baselines for logging/analysis.
        let cost_before_destroy = candidate_solution.total_cost;

        // Apply destroy and repair operators
        // TODO: expose destroy_removed_requests + fraction_removed to Python result
        let destroy_start = std::time::Instant::now();
        destroy_op.apply(&mut candidate_solution, &self.context, &mut self.rng);
        candidate_solution.ensure_consistency_updated(&self.context);
        candidate_solution.add_idle_vessel_and_add_empty_voyages(&self.context);
        candidate_solution.update_total_cost(&self.context);
        let cost_after_destroy = candidate_solution.total_cost;
        let destroy_elapsed_ns = destroy_start.elapsed().as_nanos();

        let repair_start = std::time::Instant::now();
        repair_op.apply(&mut candidate_solution, &self.context, &mut self.rng);
        candidate_solution.ensure_consistency_updated(&self.context);
        candidate_solution.update_total_cost(&self.context);
        let cost_after_repair = candidate_solution.total_cost;
        let repair_elapsed_ns = repair_start.elapsed().as_nanos();

        // A repair operator may fail to reinsert every removed visit (it logs a
        // warning and returns what it managed to insert). An incomplete schedule is
        // cheaper than a complete one, because unserved visits cost nothing, so it
        // must never reach the improvement phase or the acceptance test. Kisialiou
        // et al. (2018) handle this the same way: "If an insertion fails, the
        // algorithm proceeds to the next iteration."
        let repair_complete = candidate_solution.is_complete_solution();
        if !repair_complete {
            log::warn!(
                "Iteration {}: repair left visits unassigned; candidate discarded",
                iteration + 1
            );
        }

        // Capture cost after destroy+repair and track each improvement operator separately
        let mut previous_improvement_cost = candidate_solution.total_cost;

        // Kisialiou et al. (2018), Algorithm 2: the improvement sequence is repeated while it improves the solution.
        let repeat = self.algorithm_mode == ALNSAlgorithmMode::Kisialiou;
        let mut passes = 0;
        let mut pass_start_cost = previous_improvement_cost;
        let mut improvement_costs = Vec::with_capacity(improvement_sequence.len());
        let mut improvement_step_metrics = Vec::with_capacity(improvement_sequence.len());
        let mut queue: std::collections::VecDeque<usize> =
            improvement_sequence.iter().copied().filter(|_| repair_complete).collect();
        while let Some(idx) = queue.pop_front() {
            let improvement_op = self.operator_registry.get_improvement_operator(idx);
            let cost_before = previous_improvement_cost;
            let improvement_start = std::time::Instant::now();
            improvement_op.apply(&mut candidate_solution, &self.context, &mut self.rng);
            candidate_solution.ensure_consistency_updated(&self.context);
            candidate_solution.update_total_cost(&self.context);
            let cost_after = candidate_solution.total_cost;
            let step_elapsed_ns = improvement_start.elapsed().as_nanos();
            improvement_costs.push(cost_after);

            let operator_name = self
                .improvement_operator_labels
                .get(idx)
                .cloned()
                .unwrap_or_else(|| format!("improvement_{}", idx));
            let sequence_position = improvement_step_metrics.len();
            improvement_step_metrics.push(ALNSImprovementStepMetric {
                operator_idx: idx,
                operator_name,
                sequence_position,
                cost_before,
                cost_after,
                cost_delta: cost_after - cost_before,
                elapsed_ns: step_elapsed_ns,
            });
            previous_improvement_cost = cost_after;
            if queue.is_empty() {
                passes += 1;
                if repeat && cost_after < pass_start_cost - 1e-6 && passes < MAX_IMPROVEMENT_PASSES {
                    pass_start_cost = cost_after;
                    queue.extend(improvement_sequence.iter().copied());
                }
            }
        }

        // Final cost update (redundant if improvements were applied, but safe)
        candidate_solution.update_total_cost(&self.context);

        let candidate_cost = candidate_solution.total_cost;
        let current_cost = self.current_solution.total_cost;
        let best_cost = self.best_solution.total_cost;
        let candidate_signature = repair_complete.then(|| candidate_solution.signature(&self.context));

        // A candidate may only be accepted if it serves every visit and satisfies
        // all constraints; otherwise the current solution is kept for the next
        // iteration.
        let candidate_valid = repair_complete && candidate_solution.is_fully_feasible(&self.context);
        if repair_complete && !candidate_valid {
            log::warn!(
                "Iteration {}: candidate violates constraints; candidate discarded",
                iteration + 1
            );
        }

        // Acceptance decision
        let accept = candidate_valid
            && acceptance::accept(
                current_cost,
                candidate_cost,
                self.temperature,
                &mut self.rng,
            );
        let in_aggressive_phase = self.is_in_aggressive_phase(iteration);
        let mut accepted = false;
        let mut is_new_best = false;
        let mut is_better_than_current = false;

        if !candidate_valid {
            self.stagnation_count += 1;
        } else if candidate_cost < best_cost {
            self.best_solution = candidate_solution.clone();
            self.current_solution = candidate_solution;
            accepted = true;
            is_new_best = true;
            is_better_than_current = true;
            self.stagnation_count = 0;
        } else if in_aggressive_phase {
            self.current_solution = self.best_solution.clone();
            self.stagnation_count += 1;
        } else if candidate_cost < current_cost {
            self.current_solution = candidate_solution;
            accepted = true;
            is_better_than_current = true;
            self.stagnation_count = 0;
        } else if accept {
            self.current_solution = candidate_solution;
            accepted = true;
            self.stagnation_count += 1;
        } else {
            self.stagnation_count += 1;
        }

        // Update temperature
        self.temperature = acceptance::cool_down(self.temperature, self.theta, self.max_iterations);
        self.iteration = iteration;
        self.alns_context.iteration = iteration;

        // Reward operators based on performance (Kisialiou et al. 2018, section 3.7): σ1 for a new best,
        // σ2 for an improvement of the current solution not accepted before, σ3 for an accepted worse one.
        self.alns_context.record_selection(destroy_operator_idx, repair_operator_idx);
        let unseen = match candidate_signature {
            Some(signature) if accepted => self.accepted_signatures.insert(signature),
            _ => false,
        };
        if is_new_best {
            self.alns_context
                .reward_operator("destroy", destroy_operator_idx, 0);
            self.alns_context
                .reward_operator("repair", repair_operator_idx, 0);
        } else if is_better_than_current {
            if unseen {
                self.alns_context
                    .reward_operator("destroy", destroy_operator_idx, 1);
                self.alns_context
                    .reward_operator("repair", repair_operator_idx, 1);
            }
        } else if accepted && candidate_cost > current_cost + 1e-6 {
            self.alns_context
                .reward_operator("destroy", destroy_operator_idx, 2);
            self.alns_context
                .reward_operator("repair", repair_operator_idx, 2);
        }

        // Update operator weights at configurable intervals
        if (iteration + 1) % self.weight_update_interval == 0 {
            self.alns_context.update_operator_weights("destroy");
            self.alns_context.update_operator_weights("repair");
            self.alns_context.reset_segment_scores();
        }

        // Calculate elapsed time
        let elapsed_ns = start_time.elapsed().as_nanos();
        let search_cpu_ns = process_cpu_time_ns().saturating_sub(start_cpu_ns);
        let elapsed_ms = elapsed_ns / 1_000_000;

        // Log iteration progress
        let improvement_marker = if improvement_sequence.is_empty() {
            "-".to_string()
        } else {
            improvement_sequence
                .iter()
                .map(|idx| idx.to_string())
                .collect::<Vec<_>>()
                .join("/")
        };

        log::info!(
            "Iter {:3}: cost={:.4}, best={:.4}, temp={:6.1}, destroy={}, repair={}, impr={}, accepted={}, elapsed={}ms",
            iteration + 1,
            candidate_cost,
            self.best_solution.total_cost,
            self.temperature,
            destroy_operator_idx,
            repair_operator_idx,
            improvement_marker,
            accepted,
            elapsed_ms
        );

        log::debug!("Iteration {} completed in {}ms", iteration + 1, elapsed_ms);

        // Calculate solution metrics
        let current_solution = &self.current_solution;
        let best_solution = &self.best_solution;

        let mut temp_solution = current_solution.clone();
        let is_feasible = temp_solution.is_fully_feasible(&self.context);
        let is_complete = current_solution.is_complete_solution();

        let structure_metrics = compute_solution_structure_metrics(current_solution, &self.context);
        let (fixed_cost, variable_cost) = current_solution.cost_breakdown_with_context(&self.context);

        let destroy_success_rates: Vec<f64> = self
            .alns_context
            .destroy_operator_scores
            .iter()
            .zip(self.alns_context.destroy_operator_counts.iter())
            .map(|(score, count)| {
                if *count > 0 {
                    score / (*count as f64)
                } else {
                    0.5
                }
            })
            .collect();
        let repair_success_rates: Vec<f64> = self
            .alns_context
            .repair_operator_scores
            .iter()
            .zip(self.alns_context.repair_operator_counts.iter())
            .map(|(score, count)| {
                if *count > 0 {
                    score / (*count as f64)
                } else {
                    0.5
                }
            })
            .collect();
        let recent_rewards: Vec<f64> = self
            .alns_context
            .cost_history
            .iter()
            .rev()
            .take(5)
            .cloned()
            .collect();

        Ok(ALNSMetrics {
            total_cost: current_solution.total_cost,
            candidate_cost,
            fixed_cost,
            variable_cost,
            best_cost: best_solution.total_cost,
            accepted,
            is_new_best,
            is_better_than_current,
            destroy_idx: Some(destroy_operator_idx),
            repair_idx: Some(repair_operator_idx),
            destroy_operator_name: Some(destroy_operator_name),
            repair_operator_name: Some(repair_operator_name),
            destroy_operator_type: Some("destroy".to_string()),
            repair_operator_type: Some("repair".to_string()),
            destroy_operator_type_id: Some(destroy_operator_type_id),
            repair_operator_type_id: Some(repair_operator_type_id),
            improvement_idx: improvement_sequence.last().copied(),
            improvement_operator_name,
            improvement_operator_type,
            improvement_operator_type_id,
            improvement_sequence: improvement_sequence.to_vec(),
            improvement_costs: improvement_costs.clone(),
            improvement_step_metrics,
            cost_before_destroy: Some(cost_before_destroy),
            cost_after_destroy: Some(cost_after_destroy),
            cost_after_repair: Some(cost_after_repair),
            destroy_removed_requests: None,
            repair_inserted_requests: None,
            temperature: self.temperature,
            stagnation_count: self.stagnation_count,
            iteration: self.iteration,
            initial_cost: self.initial_cost,
            is_complete,
            is_feasible,
            num_voyages: structure_metrics.num_voyages,
            num_empty_voyages: structure_metrics.num_empty_voyages,
            num_vessels_used: structure_metrics.num_vessels_used,
            vessels_used_by_class: structure_metrics.vessels_used_by_class.clone(),
            vessels_by_class: structure_metrics.vessels_by_class.clone(),
            avg_voyage_utilization: structure_metrics.avg_voyage_utilization,
            avg_vessel_load_utilization: structure_metrics.avg_vessel_load_utilization,
            min_vessel_load_utilization: structure_metrics.min_vessel_load_utilization,
            max_vessel_load_utilization: structure_metrics.max_vessel_load_utilization,
            avg_vessel_time_utilization: structure_metrics.avg_vessel_time_utilization,
            min_vessel_time_utilization: structure_metrics.min_vessel_time_utilization,
            max_vessel_time_utilization: structure_metrics.max_vessel_time_utilization,
            destroy_success_rates,
            repair_success_rates,
            recent_rewards,
            destroy_weights: self.alns_context.destroy_operator_weights.clone(),
            repair_weights: self.alns_context.repair_operator_weights.clone(),
            elapsed_ms,
            elapsed_ns,
            destroy_elapsed_ns,
            repair_elapsed_ns,
            search_cpu_ns,
        })
    }

    fn resolve_operator_pair(&mut self, mode: ALNSRunMode) -> (usize, usize) {
        match mode {
            ALNSRunMode::Random => {
                let destroy_idx = self
                    .rng
                    .gen_range(0..self.operator_registry.destroy_operators.len());
                let repair_idx = self
                    .rng
                    .gen_range(0..self.operator_registry.repair_operators.len());
                (destroy_idx, repair_idx)
            }
            ALNSRunMode::Weighted => {
                let destroy_idx = self.alns_context.pick_destroy_operator_idx();
                let repair_idx = self.alns_context.pick_repair_operator_idx();
                (destroy_idx, repair_idx)
            }
            ALNSRunMode::Explicit(destroy_idx, repair_idx) => (destroy_idx, repair_idx),
        }
    }

    fn compute_kisialiou_improvement_sequence(&self) -> Vec<usize> {
        if let Some(sequence) = &self.kisialiou_improvement_sequence_override {
            return sequence.clone();
        }

        // Each entry is a base name; we pick the first registered operator whose
        // label starts with that prefix (e.g. "voyage_number_reduction_v1").
        // fleet_and_cost_reduction targets the Kisialiou-calibrated variant
        // (lambda_max=35, paper Table 1) rather than the first-registered
        // "_v1" (lambda_max=8). deep_relocation/deep_swap target "_v10"
        // (unlimited moves), matching the paper's Algorithm 2 pseudocode
        // ("while s' improves") rather than the first-registered "_v1"
        // (capped at 1 move).
        const ORDERED_BASES: [&str; 6] = [
            "voyage_number_reduction",
            "fleet_and_cost_reduction_kisialiou",
            "deep_relocation_v10",
            "fleet_and_cost_reduction_kisialiou",
            "deep_swap_v10",
            "fleet_and_cost_reduction_kisialiou",
        ];

        ORDERED_BASES
            .iter()
            .filter_map(|base| self.find_improvement_operator_index_by_prefix(base))
            .collect()
    }

    fn find_improvement_operator_index(&self, label: &str) -> Option<usize> {
        self.improvement_operator_labels
            .iter()
            .position(|candidate| candidate == label)
    }

    fn find_improvement_operator_index_by_prefix(&self, prefix: &str) -> Option<usize> {
        // Exact match first, then prefix match (e.g. "voyage_number_reduction_v1")
        self.improvement_operator_labels
            .iter()
            .position(|candidate| {
                candidate == prefix
                    || candidate.starts_with(&format!("{}_v", prefix))
                    || candidate.starts_with(&format!("{}_", prefix))
            })
    }

    pub fn run_improvement_only(
        &mut self,
        iteration: usize,
        improvement_operator_idx: usize,
    ) -> Result<ALNSMetrics, String> {
        let start_time = std::time::Instant::now();
        let start_cpu_ns = process_cpu_time_ns();

        if improvement_operator_idx >= self.operator_registry.improvement_operators.len() {
            return Err(format!(
                "Invalid improvement operator index: {}",
                improvement_operator_idx
            ));
        }

        let improvement_operator_name = self
            .improvement_operator_labels
            .get(improvement_operator_idx)
            .cloned()
            .unwrap_or_else(|| format!("improvement_{}", improvement_operator_idx));

        let improvement_operator_type = Some("improvement".to_string());
        let improvement_operator_type_id = Some(2);

        let mut candidate_solution = self.current_solution.clone();
        let improvement_op = self
            .operator_registry
            .get_improvement_operator(improvement_operator_idx);
        let improvement_start = std::time::Instant::now();
        improvement_op.apply(&mut candidate_solution, &self.context, &mut self.rng);
        candidate_solution.ensure_consistency_updated(&self.context);
        candidate_solution.update_total_cost(&self.context);
        let improvement_step_elapsed_ns = improvement_start.elapsed().as_nanos();

        let candidate_cost = candidate_solution.total_cost;
        let current_cost = self.current_solution.total_cost;
        let best_cost = self.best_solution.total_cost;
        let candidate_signature = candidate_solution.signature(&self.context);

        let accept = acceptance::accept(
            current_cost,
            candidate_cost,
            self.temperature,
            &mut self.rng,
        );
        let in_aggressive_phase = self.is_in_aggressive_phase(iteration);

        let mut accepted = false;
        let mut is_new_best = false;
        let mut is_better_than_current = false;

        if candidate_cost < best_cost {
            self.best_solution = candidate_solution.clone();
            self.current_solution = candidate_solution;
            accepted = true;
            is_new_best = true;
            is_better_than_current = true;
            self.stagnation_count = 0;
        } else if in_aggressive_phase {
            self.current_solution = self.best_solution.clone();
            self.stagnation_count += 1;
        } else if candidate_cost < current_cost {
            self.current_solution = candidate_solution;
            accepted = true;
            is_better_than_current = true;
            self.stagnation_count = 0;
        } else if accept {
            self.current_solution = candidate_solution;
            accepted = true;
            self.stagnation_count += 1;
        } else {
            self.stagnation_count += 1;
        }
        if accepted {
            self.accepted_signatures.insert(candidate_signature);
        }

        self.temperature = acceptance::cool_down(self.temperature, self.theta, self.max_iterations);
        self.iteration = iteration;
        self.alns_context.iteration = iteration;

        if (iteration + 1) % self.weight_update_interval == 0 {
            self.alns_context.update_operator_weights("destroy");
            self.alns_context.update_operator_weights("repair");
            self.alns_context.reset_segment_scores();
        }

        let elapsed_ns = start_time.elapsed().as_nanos();
        let elapsed_ms = elapsed_ns / 1_000_000;
        let search_cpu_ns = process_cpu_time_ns().saturating_sub(start_cpu_ns);

        log::info!(
            "Iter {:3} (improvement): cost={:.4}, best={:.4}, temp={:6.1}, improvement={}, accepted={}, elapsed={}ms",
            iteration + 1,
            candidate_cost,
            self.best_solution.total_cost,
            self.temperature,
            improvement_operator_idx,
            accepted,
            elapsed_ms
        );

        let current_solution = &self.current_solution;
        let best_solution = &self.best_solution;

        let mut temp_solution = current_solution.clone();
        let is_feasible = temp_solution.is_fully_feasible(&self.context);
        let is_complete = current_solution.is_complete_solution();

        let structure_metrics = compute_solution_structure_metrics(current_solution, &self.context);
        let (fixed_cost, variable_cost) = current_solution.cost_breakdown_with_context(&self.context);

        let destroy_success_rates: Vec<f64> = self
            .alns_context
            .destroy_operator_scores
            .iter()
            .zip(self.alns_context.destroy_operator_counts.iter())
            .map(|(score, count)| {
                if *count > 0 {
                    score / (*count as f64)
                } else {
                    0.5
                }
            })
            .collect();
        let repair_success_rates: Vec<f64> = self
            .alns_context
            .repair_operator_scores
            .iter()
            .zip(self.alns_context.repair_operator_counts.iter())
            .map(|(score, count)| {
                if *count > 0 {
                    score / (*count as f64)
                } else {
                    0.5
                }
            })
            .collect();
        let recent_rewards: Vec<f64> = self
            .alns_context
            .cost_history
            .iter()
            .rev()
            .take(5)
            .cloned()
            .collect();

        Ok(ALNSMetrics {
            total_cost: current_solution.total_cost,
            candidate_cost,
            fixed_cost,
            variable_cost,
            best_cost: best_solution.total_cost,
            accepted,
            is_new_best,
            is_better_than_current,
            destroy_idx: None,
            repair_idx: None,
            destroy_operator_name: None,
            repair_operator_name: None,
            destroy_operator_type: None,
            repair_operator_type: None,
            destroy_operator_type_id: None,
            repair_operator_type_id: None,
            improvement_idx: Some(improvement_operator_idx),
            improvement_operator_name: Some(improvement_operator_name.clone()),
            improvement_operator_type,
            improvement_operator_type_id,
            improvement_sequence: vec![improvement_operator_idx],
            improvement_costs: vec![candidate_cost],
            improvement_step_metrics: vec![ALNSImprovementStepMetric {
                operator_idx: improvement_operator_idx,
                operator_name: improvement_operator_name.clone(),
                sequence_position: 0,
                cost_before: current_cost,
                cost_after: candidate_cost,
                cost_delta: candidate_cost - current_cost,
                elapsed_ns: improvement_step_elapsed_ns,
            }],
            cost_before_destroy: None,
            cost_after_destroy: None,
            cost_after_repair: None,
            destroy_removed_requests: None,
            repair_inserted_requests: None,
            temperature: self.temperature,
            stagnation_count: self.stagnation_count,
            iteration: self.iteration,
            initial_cost: self.initial_cost,
            is_complete,
            is_feasible,
            num_voyages: structure_metrics.num_voyages,
            num_empty_voyages: structure_metrics.num_empty_voyages,
            num_vessels_used: structure_metrics.num_vessels_used,
            vessels_used_by_class: structure_metrics.vessels_used_by_class.clone(),
            vessels_by_class: structure_metrics.vessels_by_class.clone(),
            avg_voyage_utilization: structure_metrics.avg_voyage_utilization,
            avg_vessel_load_utilization: structure_metrics.avg_vessel_load_utilization,
            min_vessel_load_utilization: structure_metrics.min_vessel_load_utilization,
            max_vessel_load_utilization: structure_metrics.max_vessel_load_utilization,
            avg_vessel_time_utilization: structure_metrics.avg_vessel_time_utilization,
            min_vessel_time_utilization: structure_metrics.min_vessel_time_utilization,
            max_vessel_time_utilization: structure_metrics.max_vessel_time_utilization,
            destroy_success_rates,
            repair_success_rates,
            recent_rewards,
            destroy_weights: self.alns_context.destroy_operator_weights.clone(),
            repair_weights: self.alns_context.repair_operator_weights.clone(),
            elapsed_ms,
            elapsed_ns,
            destroy_elapsed_ns: 0,
            repair_elapsed_ns: 0,
            search_cpu_ns,
        })
    }

    /// Run the full ALNS algorithm for max_iterations
    pub fn run(&mut self) -> ALNSMetrics {
        let mut last_metrics = self.create_default_metrics();

        for iter in 0..self.max_iterations {
            let destroy_idx = self.alns_context.pick_destroy_operator_idx();
            let repair_idx = self.alns_context.pick_repair_operator_idx();

            match self.run_iteration(ALNSRunMode::Explicit(destroy_idx, repair_idx), iter, None) {
                Ok(metrics) => last_metrics = metrics,
                Err(e) => {
                    log::error!("Error in iteration {}: {}", iter, e);
                    break;
                }
            }
        }

        last_metrics
    }

    /// Run the full ALNS algorithm for multiple restarts.
    ///
    /// Each restart runs a full `max_iterations` pass from a fresh initial solution,
    /// using deterministic seed schedule `base_seed + restart_index`.
    /// Only the best-found solution across all restarts is retained as global best.
    pub fn run_with_restarts(&mut self, restarts: usize) -> ALNSRunWithRestartsResult {
        let restart_count = restarts.max(1);
        let mut restart_summaries = Vec::with_capacity(restart_count);

        let mut global_best_solution: Option<Solution> = None;
        let mut global_best_cost = INFINITY;
        let mut global_metrics = self.create_default_metrics();

        for restart_idx in 0..restart_count {
            let restart_seed = self.base_seed.wrapping_add(restart_idx as u64);
            self.reset_for_restart(restart_seed);

            let restart_start = std::time::Instant::now();
            let restart_initial_cost = self.initial_cost;
            let mut last_metrics = self.create_default_metrics();
            let mut iterations_completed = 0usize;

            for iter in 0..self.max_iterations {
                let destroy_idx = self.alns_context.pick_destroy_operator_idx();
                let repair_idx = self.alns_context.pick_repair_operator_idx();

                match self.run_iteration(ALNSRunMode::Explicit(destroy_idx, repair_idx), iter, None) {
                    Ok(metrics) => {
                        last_metrics = metrics;
                        iterations_completed = iter + 1;
                    }
                    Err(e) => {
                        log::error!(
                            "Error in restart {} iteration {}: {}",
                            restart_idx,
                            iter,
                            e
                        );
                        break;
                    }
                }
            }

            let restart_best_cost = self.best_solution.total_cost;
            let restart_final_cost = self.current_solution.total_cost;
            let restart_elapsed_ms = restart_start.elapsed().as_millis();
            let best_improvement_pct = if restart_initial_cost.abs() > f64::EPSILON {
                (restart_initial_cost - restart_best_cost) / restart_initial_cost * 100.0
            } else {
                0.0
            };

            restart_summaries.push(ALNSRestartSummary {
                restart_index: restart_idx,
                seed: restart_seed,
                initial_cost: restart_initial_cost,
                best_cost: restart_best_cost,
                final_cost: restart_final_cost,
                iterations_completed,
                elapsed_ms: restart_elapsed_ms,
                best_improvement_pct,
            });

            if restart_best_cost < global_best_cost {
                global_best_cost = restart_best_cost;
                global_best_solution = Some(self.best_solution.clone());
                global_metrics = last_metrics;
            }
        }

        if let Some(best_solution) = global_best_solution {
            self.best_solution = best_solution.clone();
            self.current_solution = best_solution;
            self.alns_context.best_cost = self.best_solution.total_cost;
            global_metrics.best_cost = self.best_solution.total_cost;
            global_metrics.total_cost = self.best_solution.total_cost;
        }

        ALNSRunWithRestartsResult {
            global_metrics,
            restart_summaries,
        }
    }

    /// Export current solution to JSON file
    pub fn export_solution(&self, filepath: &str) {
        crate::utils::serialization::dump_schedule_to_json(
            &self.current_solution,
            &self.context.problem.vessels,
            filepath,
            &self.context,
        );
    }
}

#[derive(Clone)]
pub(crate) struct SolutionStructureMetrics {
    pub num_voyages: usize,
    pub num_empty_voyages: usize,
    pub num_vessels_used: usize,
    pub vessels_used_by_class: Vec<usize>,
    pub vessels_by_class: Vec<usize>,
    pub avg_voyage_utilization: f64,
    pub avg_vessel_load_utilization: f64,
    pub min_vessel_load_utilization: f64,
    pub max_vessel_load_utilization: f64,
    pub avg_vessel_time_utilization: f64,
    pub min_vessel_time_utilization: f64,
    pub max_vessel_time_utilization: f64,
}

pub(crate) fn compute_solution_structure_metrics(
    solution: &Solution,
    context: &Context,
) -> SolutionStructureMetrics {
    use crate::structs::constants::HOURS_IN_PERIOD;

    let mut non_empty_voyages = 0usize;
    let mut total_visits = 0usize;
    let mut vessels_used: HashSet<usize> = HashSet::new();
    let mut vessel_load_totals: BTreeMap<usize, (f64, usize)> = BTreeMap::new();
    let mut vessel_time_totals: HashMap<usize, f64> = HashMap::new();

    for voyage_cell in &solution.voyages {
        let voyage = voyage_cell.borrow();
        if voyage.visit_ids.is_empty() {
            continue;
        }
        non_empty_voyages += 1;
        total_visits += voyage.visit_ids.len();

        if let Some(vessel_id) = voyage.vessel_id {
            vessels_used.insert(vessel_id);

            let load = voyage.load.unwrap_or(0) as f64;
            let entry = vessel_load_totals.entry(vessel_id).or_insert((0.0, 0));
            entry.0 += load;
            entry.1 += 1;

            if let (Some(start_time), Some(end_time)) = (voyage.start_time(), voyage.end_time()) {
                let mut duration = end_time - start_time;
                if duration < 0.0 {
                    duration += HOURS_IN_PERIOD as f64;
                }
                vessel_time_totals
                    .entry(vessel_id)
                    .and_modify(|total| *total += duration)
                    .or_insert(duration);
            }
        }
    }

    let empty_voyages = solution.voyages.len().saturating_sub(non_empty_voyages);
    let avg_voyage_utilization = if non_empty_voyages > 0 {
        total_visits as f64 / non_empty_voyages as f64
    } else {
        0.0
    };

    let period_hours = HOURS_IN_PERIOD as f64;
    let mut vessel_load_metrics = Vec::new();
    let mut vessel_time_metrics = Vec::new();

    for (vessel_id, (total_load, voyage_count)) in &vessel_load_totals {
        if let Some(vessel) = context.problem.vessels.get(*vessel_id) {
            let total_capacity = vessel.deck_capacity * (*voyage_count as f64);
            if total_capacity > 0.0 {
                vessel_load_metrics.push(total_load / total_capacity);
            }
        }
        if let Some(total_time) = vessel_time_totals.get(vessel_id) {
            if period_hours > 0.0 {
                vessel_time_metrics.push(*total_time / period_hours);
            }
        }
    }

    let (avg_load, min_load, max_load) = summarize_utilization(&vessel_load_metrics);
    let (avg_time, min_time, max_time) = summarize_utilization(&vessel_time_metrics);

    let mut classes: Vec<f64> = context.problem.vessels.iter().map(|v| v.deck_capacity).collect();
    classes.sort_by(|a, b| a.partial_cmp(b).unwrap());
    classes.dedup();
    let mut vessels_by_class = vec![0; classes.len()];
    let mut vessels_used_by_class = vec![0; classes.len()];
    for (id, vessel) in context.problem.vessels.iter().enumerate() {
        let class = classes.iter().position(|&c| c == vessel.deck_capacity).unwrap();
        vessels_by_class[class] += 1;
        if vessels_used.contains(&id) {
            vessels_used_by_class[class] += 1;
        }
    }

    SolutionStructureMetrics {
        num_voyages: non_empty_voyages,
        num_empty_voyages: empty_voyages,
        num_vessels_used: vessels_used.len(),
        vessels_used_by_class,
        vessels_by_class,
        avg_voyage_utilization,
        avg_vessel_load_utilization: avg_load,
        min_vessel_load_utilization: min_load,
        max_vessel_load_utilization: max_load,
        avg_vessel_time_utilization: avg_time,
        min_vessel_time_utilization: min_time,
        max_vessel_time_utilization: max_time,
    }
}

fn summarize_utilization(values: &[f64]) -> (f64, f64, f64) {
    if values.is_empty() {
        return (0.0, 0.0, 0.0);
    }

    let sum: f64 = values.iter().sum();
    let avg = sum / values.len() as f64;
    let min = values.iter().copied().fold(INFINITY, f64::min);
    let max = values.iter().copied().fold(NEG_INFINITY, f64::max);

    (avg, min, max)
}

/// Enable file logging for ALNS operations
pub fn enable_file_logging(log_path: &str) -> Result<(), String> {
    use log::LevelFilter;
    use std::fs::OpenOptions;
    use std::io::Write;

    let log_pipe = Box::new(
        OpenOptions::new()
            .create(true)
            .write(true)
            .append(true)
            .open(log_path)
            .map_err(|e| format!("Failed to open log file {}: {}", log_path, e))?,
    );

    let mut builder = env_logger::Builder::from_default_env();
    builder.filter_level(LevelFilter::Info);
    builder.target(env_logger::Target::Pipe(log_pipe));
    builder
        .try_init()
        .map_err(|e| format!("Logger already initialized or configuration error: {}", e))?;

    Ok(())
}

/// Enable console logging for ALNS operations
pub fn enable_console_logging() -> Result<(), String> {
    use log::LevelFilter;

    let mut builder = env_logger::Builder::from_default_env();
    builder.filter_level(LevelFilter::Info);
    builder.target(env_logger::Target::Stdout);
    builder
        .try_init()
        .map_err(|e| format!("Logger already initialized or configuration error: {}", e))
}
