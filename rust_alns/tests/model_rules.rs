//! The model's rules and the operator fixes, checked on heterogeneous instances.

use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use rust_alns_py::alns::context::ALNSContext;
use rust_alns_py::alns::engine::{ALNSAlgorithmMode, ALNSEngine, ALNSRunMode};
use rust_alns_py::operators::destroy::random_visit_removal_in_voyages::RandomVisitRemovalInVoyages;
use rust_alns_py::operators::improvement::fleet_and_cost_reduction::FleetAndCostReduction;
use rust_alns_py::operators::improvement::moves::Moves;
use rust_alns_py::operators::improvement::voyage_number_reduction::VoyageNumberReduction;
use rust_alns_py::operators::initial_solution::construct_initial_solution;
use rust_alns_py::operators::repair::first_fit_insertion::FirstFitInsertion;
use rust_alns_py::operators::repair::k_regret_insertion::KRegretInsertion;
use rust_alns_py::operators::traits::{DestroyOperator, ImprovementOperator, RepairOperator};
use rust_alns_py::structs::context::Context;
use rust_alns_py::structs::data_loader::read_data;
use rust_alns_py::structs::problem_data::ProblemData;
use rust_alns_py::structs::solution::Solution;
use rust_alns_py::structs::voyage::Voyage;
use rust_alns_py::utils::tsp_solver::TSPSolver;
use std::collections::HashMap;
use std::fmt::Write as _;
use std::path::PathBuf;

/// capacity, charter, sailing and standby fuel rate
const CLASSES: [(f64, f64, f64, f64); 3] =
    [(75.0, 1_515_000.0, 0.475, 0.182), (100.0, 1_750_000.0, 0.575, 0.22), (125.0, 1_955_000.0, 0.667, 0.255)];

struct Spec {
    installations: Vec<(f64, f64, u32, u32, u32, (f64, f64), f64)>, // lat, lon, demand, visits, spread, window, service
    vessels_per_class: usize,
}

fn random_spec(seed: u64, n: usize) -> Spec {
    let mut rng = StdRng::seed_from_u64(seed);
    let installations = (0..n)
        .map(|_| {
            let demand = rng.gen_range(8..40);
            let visits = rng.gen_range(1..4);
            let spread = rng.gen_range(0..2);
            let window = if rng.gen_bool(0.5) { (7.0, 19.0) } else { (0.0, 24.0) };
            (60.3 + rng.gen_range(0.0..1.2), 2.0 + rng.gen_range(0.0..1.5), demand, visits, spread, window, demand as f64 / 10.0)
        })
        .collect();
    Spec { installations, vessels_per_class: 4 }
}

fn write(spec: &Spec, name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("psvpp_model_rules_{}_{}", std::process::id(), name));
    std::fs::create_dir_all(&dir).unwrap();
    let mut inst = String::from("idx,name,inst_type,deck_demand,visit_frequency,location,departure_spread,deck_service_speed,time_window,service_time\n");
    for (i, (lat, lon, demand, visits, spread, window, service)) in spec.installations.iter().enumerate() {
        writeln!(inst, "{},i{},prod,{},{},\"[{}, {}]\",{},10,\"({}, {})\",{}", i + 1, i, demand, visits, lat, lon, spread, window.0, window.1, service).unwrap();
    }
    let mut vessels = String::from("idx,name,deck_capacity,bulk_capacity,speed,vessel_type,fcs,fcw,cost\n");
    let mut id = 0;
    for (class, (capacity, cost, fcs, fcw)) in CLASSES.iter().enumerate() {
        for _ in 0..spec.vessels_per_class {
            writeln!(vessels, "{},{},{},1000,12,vtype{},{},{},{}", id, id, capacity, class + 1, fcs, fcw, cost).unwrap();
            id += 1;
        }
    }
    std::fs::write(dir.join("installations.csv"), inst).unwrap();
    std::fs::write(dir.join("vessels.csv"), vessels).unwrap();
    std::fs::write(dir.join("base.csv"), "name,idx,service_time,time_window,longitude,latitude,location\nFMO,0,8,\"(8, 16)\",60.7945,5.063,\"[60.7945, 5.063]\"\n").unwrap();
    dir
}

fn context(spec: &Spec, name: &str) -> Context {
    let dir = write(spec, name);
    let path = |f: &str| dir.join(f).to_string_lossy().into_owned();
    let data = read_data(&path("installations.csv"), &path("vessels.csv"), &path("base.csv")).unwrap();
    let problem = ProblemData::new(data.vessels, data.installations, data.base);
    let tsp_solver = TSPSolver::new_from_problem_data(&problem);
    Context { problem, tsp_solver }
}

/// Initial solution perturbed by cost-blind moves, so that improving moves exist.
fn perturbed(context: &Context, seed: u64) -> Solution {
    let mut rng = StdRng::seed_from_u64(seed);
    let mut solution = construct_initial_solution(context, &mut rng);
    for _ in 0..4 {
        let mut candidate = solution.clone();
        RandomVisitRemovalInVoyages { xi_min: 0.2, xi_max: 0.4 }.apply(&mut candidate, context, &mut rng);
        candidate.ensure_consistency_updated(context);
        candidate.add_idle_vessel_and_add_empty_voyages(context);
        FirstFitInsertion.apply(&mut candidate, context, &mut rng);
        candidate.ensure_consistency_updated(context);
        if candidate.is_complete_solution() && candidate.clone().is_fully_feasible(context) {
            solution = candidate;
        }
    }
    solution
}

/// Independent check of capacity, spread, vessel overlap and installation time windows.
fn assert_valid(solution: &Solution, context: &Context, label: &str) {
    let mut days: HashMap<usize, Vec<i32>> = HashMap::new();
    let mut weeks: HashMap<usize, Vec<(f64, f64)>> = HashMap::new();
    let mut seen = vec![false; solution.visit_count()];
    for cell in &solution.voyages {
        let voyage = cell.borrow();
        if voyage.visit_ids.is_empty() {
            continue;
        }
        let vessel = &context.problem.vessels[voyage.vessel_id.unwrap()];
        let load: u32 = voyage.visit_ids.iter().map(|&v| solution.visit(v).unwrap().demand()).sum();
        assert!(load as f64 <= vessel.deck_capacity, "{label}: load {load} on a {} vessel", vessel.deck_capacity);
        let day = voyage.departure_day.unwrap();
        let mut time = day as f64 * 24.0 + 16.0;
        let mut node = 0;
        for &v in &voyage.visit_ids {
            assert!(!seen[v], "{label}: visit {v} twice");
            seen[v] = true;
            let installation = solution.visit(v).unwrap().installation_id();
            days.entry(installation).or_default().push(day as i32);
            let inst = context.problem.get_installation_by_id(installation).unwrap();
            time += context.problem.distance_manager.distance(node, installation) / vessel.speed;
            let (open, close) = context.problem.get_time_window(installation);
            time += context.tsp_solver.compute_wait_time(installation, time).unwrap();
            if close - open < 24.0 {
                let start = time.rem_euclid(24.0);
                assert!(start >= open - 1e-6 && start + inst.get_service_time() <= close + 1e-6,
                    "{label}: service at {installation} from {start} for {} h outside {open}-{close}", inst.get_service_time());
            }
            time += inst.get_service_time();
            node = installation;
        }
        time += context.problem.distance_manager.distance(node, 0) / vessel.speed;
        assert!((time - voyage.arrival_time.unwrap()).abs() < 1e-6, "{label}: stale arrival time");
        weeks.entry(voyage.vessel_id.unwrap()).or_default().push((day as f64 * 24.0 + 16.0, voyage.end_time().unwrap()));
    }
    assert!(seen.iter().all(|&s| s), "{label}: unserved visit");
    for (installation, days) in days {
        let spread = context.problem.get_installation_by_id(installation).unwrap().departure_spread as i32;
        for (i, a) in days.iter().enumerate() {
            for b in &days[i + 1..] {
                let diff = (a - b).abs();
                assert!(diff.min(7 - diff) >= spread, "{label}: installation {installation} days {a},{b} spread {spread}");
            }
        }
    }
    for (vessel, voyages) in weeks {
        for (i, a) in voyages.iter().enumerate() {
            for b in &voyages[i + 1..] {
                for shift in [-168.0, 0.0, 168.0] {
                    assert!(!(a.0 < b.1 + shift - 1e-9 && b.0 + shift < a.1 - 1e-9), "{label}: vessel {vessel} overlap {a:?} {b:?}");
                }
            }
        }
    }
}

#[test]
fn insertion_into_a_day_already_used_is_rejected() {
    let context = context(&random_spec(3, 8), "spread");
    let mut checked = 0;
    for seed in 0..20 {
        let solution = perturbed(&context, seed);
        for visit in solution.all_visits() {
            let installation = context.problem.get_installation_by_id(visit.installation_id()).unwrap();
            if installation.departure_spread == 0 {
                continue;
            }
            let other_days: Vec<usize> = solution
                .all_visits()
                .iter()
                .filter(|v| v.installation_id() == visit.installation_id() && v.id() != visit.id())
                .filter_map(|v| v.departure_day)
                .collect();
            let mut without = solution.clone();
            without.unassign_visits(&[visit.id()]);
            without.ensure_consistency_updated(&context);
            for cell in &without.voyages {
                let (id, day) = (cell.borrow().id, cell.borrow().departure_day.unwrap());
                if other_days.contains(&day) {
                    assert!(!without.visit_insertion_is_possible(&context, visit.id(), id));
                    checked += 1;
                }
            }
        }
    }
    assert!(checked > 20, "only {checked} cases");
}

#[test]
fn ranked_insertion_cost_is_the_change_of_the_total_cost() {
    let context = context(&random_spec(5, 9), "ranking");
    let mut checked = 0;
    for seed in 0..15 {
        let mut rng = StdRng::seed_from_u64(seed);
        let mut solution = perturbed(&context, seed);
        RandomVisitRemovalInVoyages { xi_min: 0.2, xi_max: 0.3 }.apply(&mut solution, &context, &mut rng);
        solution.ensure_consistency_updated(&context);
        solution.add_idle_vessel_and_add_empty_voyages(&context);
        solution.ensure_schedule_is_updated();
        let before = solution.cost_with_context(&context);
        let unassigned: Vec<usize> = solution.get_unassigned_visits().iter().map(|v| v.id()).collect();
        for visit in unassigned {
            for (voyage, cost) in solution.top_k_visit_insertion_costs(&context, visit, 100) {
                let mut after = solution.clone();
                after.greedy_insert_visit(visit, voyage, &context).unwrap();
                after.ensure_consistency_updated(&context);
                let change = after.cost_with_context(&context) - before;
                assert!((change - cost).abs() < 1e-4, "ranked {cost}, actual {change}");
                checked += 1;
            }
        }
    }
    assert!(checked > 200, "only {checked} insertions");
}

#[test]
fn fuel_cost_uses_the_visited_installations_service_time() {
    let spec = Spec {
        installations: vec![(61.0, 3.0, 20, 1, 0, (0.0, 24.0), 2.0), (60.5, 3.5, 20, 1, 0, (0.0, 24.0), 7.0)],
        vessels_per_class: 1,
    };
    let context = context(&spec, "service");
    let mut solution = Solution::new(context.problem.generate_visits());
    let mut voyage = Voyage::new_with_visit_ids(vec![0], Some(0));
    voyage.vessel_id = Some(1);
    voyage.voyage_speed = Some(12.0);
    let route = context.tsp_solver.solve_for_voyage(&voyage);
    voyage.apply_tsp_result(route);
    solution.update_voyage_load(&mut voyage);
    let sailing = voyage.sailing_time.unwrap();
    solution.add_voyage(voyage);
    let (_, fuel) = solution.cost_breakdown_with_context(&context);
    let expected = (sailing * 0.575 + 2.0 * 0.22) * context.problem.fuel_price();
    assert!((fuel - expected).abs() < 1e-6, "fuel {fuel}, expected {expected}");
}

#[test]
fn regret_places_a_visit_with_one_option_first() {
    // X (demand 30) fits only voyage 1; Y (demand 10) fits both and prefers voyage 1, which holds one of them.
    let spec = Spec {
        installations: vec![
            (61.2, 2.2, 45, 1, 0, (0.0, 24.0), 1.0), // in voyage 1
            (60.4, 3.4, 60, 1, 0, (0.0, 24.0), 1.0), // in voyage 2
            (60.5, 2.8, 30, 1, 0, (0.0, 24.0), 1.0), // X
            (61.21, 2.21, 10, 1, 0, (0.0, 24.0), 1.0), // Y, next to voyage 1
        ],
        vessels_per_class: 1,
    };
    let context = context(&spec, "regret");
    let mut solution = Solution::new(context.problem.generate_visits());
    for (vessel, day, visit) in [(0usize, 0usize, 0usize), (0, 3, 1)] {
        let mut voyage = Voyage::new_with_visit_ids(vec![visit], Some(day));
        voyage.vessel_id = Some(vessel);
        voyage.voyage_speed = Some(12.0);
        let route = context.tsp_solver.solve_for_voyage(&voyage);
        voyage.apply_tsp_result(route);
        solution.update_voyage_load(&mut voyage);
        solution.add_voyage(voyage);
    }
    solution.ensure_consistency_updated(&context);
    let mut rng = StdRng::seed_from_u64(0);
    KRegretInsertion { k: 2, search_k: 2 }.apply(&mut solution, &context, &mut rng);
    solution.ensure_consistency_updated(&context);
    assert!(solution.is_complete_solution(), "a visit with one option was left out");
}

#[test]
fn weights_follow_score_per_selection() {
    let mut context = ALNSContext {
        iteration: 0,
        temperature: 1.0,
        best_cost: 0.0,
        rng: StdRng::seed_from_u64(0),
        destroy_operator_weights: vec![1.0; 3],
        repair_operator_weights: vec![1.0; 3],
        destroy_operator_scores: vec![0.0; 3],
        repair_operator_scores: vec![0.0; 3],
        destroy_operator_counts: vec![0; 3],
        repair_operator_counts: vec![0; 3],
        cost_history: Vec::new(),
        reaction_factor: 0.6,
        reward_values: vec![25.0, 15.0, 20.0],
    };
    for _ in 0..4 {
        context.record_selection(0, 0);
    }
    context.reward_operator("destroy", 0, 0);
    context.record_selection(1, 1);
    context.update_operator_weights("destroy");
    let w = &context.destroy_operator_weights;
    assert!((w[0] - (0.4 + 0.6 * 25.0 / 4.0)).abs() < 1e-12);
    assert!((w[1] - 0.4).abs() < 1e-12, "used without reward");
    assert!((w[2] - 1.0).abs() < 1e-12, "unused operators keep their weight");
}

#[test]
fn the_idle_vessel_added_is_the_largest_unused() {
    let context = context(&random_spec(11, 6), "idle");
    for seed in 0..10 {
        let mut solution = perturbed(&context, seed);
        let used = solution.vessels_in_use(&context);
        let largest = (0..used.len())
            .filter(|&v| !used[v])
            .map(|v| context.problem.vessels[v].deck_capacity)
            .fold(0.0, f64::max);
        solution.add_idle_vessel_and_add_empty_voyages(&context);
        let added: std::collections::HashSet<usize> = solution
            .voyages
            .iter()
            .filter_map(|c| c.borrow().vessel_id)
            .filter(|&v| !used[v])
            .collect();
        assert_eq!(added.len(), 1);
        assert_eq!(context.problem.vessels[*added.iter().next().unwrap()].deck_capacity, largest);
    }
}

#[test]
fn fleet_reduction_moves_small_loads_to_cheaper_vessels() {
    let spec = Spec { installations: vec![(61.0, 3.0, 20, 2, 0, (0.0, 24.0), 2.0)], vessels_per_class: 2 };
    let context = context(&spec, "cheaper");
    let mut solution = Solution::new(context.problem.generate_visits());
    for (day, visit) in [(0usize, 0usize), (3, 1)] {
        let mut voyage = Voyage::new_with_visit_ids(vec![visit], Some(day));
        voyage.vessel_id = Some(4); // a large vessel
        voyage.voyage_speed = Some(12.0);
        let route = context.tsp_solver.solve_for_voyage(&voyage);
        voyage.apply_tsp_result(route);
        solution.update_voyage_load(&mut voyage);
        solution.add_voyage(voyage);
    }
    let mut rng = StdRng::seed_from_u64(0);
    FleetAndCostReduction { lambda_max: 35 }.apply(&mut solution, &context, &mut rng);
    for cell in &solution.voyages {
        assert_eq!(context.problem.vessels[cell.borrow().vessel_id.unwrap()].deck_capacity, 75.0);
    }
    assert_valid(&solution, &context, "cheaper vessel");
}

#[test]
fn fleet_and_voyage_reduction_keep_every_rule() {
    for instance in 0..4 {
        let context = context(&random_spec(20 + instance, 10), &format!("reduction{instance}"));
        for seed in 0..10 {
            let mut solution = perturbed(&context, seed);
            let mut rng = StdRng::seed_from_u64(seed);
            VoyageNumberReduction { search_k: 1 }.apply(&mut solution, &context, &mut rng);
            assert_valid(&solution, &context, "after voyage reduction");
            FleetAndCostReduction { lambda_max: 35 }.apply(&mut solution, &context, &mut rng);
            assert_valid(&solution, &context, "after fleet reduction");
        }
    }
}

#[test]
fn incremental_moves_equal_rebuilding_the_solution() {
    let (mut moves_checked, mut feasible) = (0, 0);
    for instance in 0..3 {
        let context = context(&random_spec(40 + instance, 7), &format!("moves{instance}"));
        for seed in 0..4 {
            let solution = perturbed(&context, seed);
            let base = solution.cost_with_context(&context);
            let moves = Moves::new(&solution, &context);
            let visits: Vec<(usize, usize, usize)> = solution
                .all_visits()
                .iter()
                .map(|v| (v.id(), moves.index_of(v.assigned_voyage_id.unwrap()).unwrap(), v.installation_id()))
                .collect();
            let rebuilt = |out: &[usize], placed: &[(usize, usize)]| -> Option<f64> {
                let mut candidate = solution.clone();
                candidate.unassign_visits(out);
                candidate.ensure_schedule_is_updated();
                if !placed.iter().all(|&(v, voyage)| candidate.visit_insertion_is_possible(&context, v, voyage)) {
                    return None;
                }
                for &(v, voyage) in placed {
                    candidate.greedy_insert_visit(v, voyage, &context).ok()?;
                    candidate.ensure_schedule_is_updated();
                }
                candidate.ensure_consistency_updated(&context);
                candidate.is_fully_feasible(&context).then(|| candidate.cost_with_context(&context) - base)
            };
            let mut compare = |fast: Option<f64>, slow: Option<f64>, what: String| {
                moves_checked += 1;
                match (fast, slow) {
                    (Some(a), Some(b)) => {
                        feasible += 1;
                        assert!((a - b).abs() < 1e-4, "{what}: {a} vs {b}");
                    }
                    (None, None) => {}
                    _ => panic!("{what}: feasibility differs ({fast:?} vs {slow:?})"),
                }
            };
            for &(visit, from, _) in &visits {
                for to in 0..moves.voyages.len() {
                    if to != from {
                        compare(moves.relocation(visit, from, to), rebuilt(&[visit], &[(visit, moves.voyages[to].id)]),
                            format!("relocate {visit} {from}->{to}"));
                    }
                }
            }
            for (i, &(a, voyage_a, inst_a)) in visits.iter().enumerate() {
                for &(b, voyage_b, inst_b) in &visits[i + 1..] {
                    if voyage_a != voyage_b && inst_a != inst_b {
                        compare(moves.swap(a, voyage_a, b, voyage_b),
                            rebuilt(&[a, b], &[(a, moves.voyages[voyage_b].id), (b, moves.voyages[voyage_a].id)]),
                            format!("swap {a} {b}"));
                    }
                }
            }
        }
    }
    println!("{moves_checked} moves compared, {feasible} feasible");
    assert!(feasible > 300);
}

#[test]
fn removal_savings_equal_the_full_recomputation() {
    let context = context(&random_spec(50, 9), "savings");
    for seed in 0..8 {
        let solution = perturbed(&context, seed);
        let total = solution.cost_with_context(&context);
        for (visit, saving) in solution.removal_savings(&context) {
            let full = total - solution.cost_without_visit_full(visit, &context);
            assert!((saving - full).abs() < 1e-4, "visit {visit}: {saving} vs {full}");
        }
    }
}

#[test]
fn every_solution_the_search_keeps_obeys_the_rules() {
    for (instance, mode) in [(0u64, ALNSAlgorithmMode::Baseline), (1, ALNSAlgorithmMode::Kisialiou), (2, ALNSAlgorithmMode::Kisialiou)] {
        let dir = write(&random_spec(60 + instance, 10), &format!("engine{instance}"));
        let mut engine = ALNSEngine::new_from_instance(
            dir.to_str().unwrap(), 42, 10_000.0, 7.0, 50, 0.85, 300, mode, None,
        )
        .unwrap();
        let labels = engine.destroy_operator_labels.clone();
        let pick = |name: &str| labels.iter().position(|l| l == name).unwrap();
        let destroy = ["shaw_removal_kisialiou_small_v1", "random_visit_removal_kisialiou_small_v1", "worst_visit_removal_kisialiou_small_v1"].map(pick);
        let repair: Vec<usize> = ["deep_greedy_rank_1", "k_regret_2", "k_regret_3", "first_fit_insertion_v1"]
            .iter()
            .map(|n| engine.repair_operator_labels.iter().position(|l| l == n).unwrap())
            .collect();
        let mut rng = StdRng::seed_from_u64(instance);
        for iteration in 0..120 {
            let d = destroy[rng.gen_range(0..destroy.len())];
            let r = repair[rng.gen_range(0..repair.len())];
            engine.run_iteration(ALNSRunMode::Explicit(d, r), iteration, None).unwrap();
            assert_valid(&engine.current_solution.clone(), &engine.context, &format!("{mode:?} current, iteration {iteration}"));
        }
        assert_valid(&engine.best_solution.clone(), &engine.context, "best");
    }
}
