// Defect check D2 (2026-11-26): what insertion cost does the engine rank by?  See docs/PAPER1_FROZEN_EXPERIMENT.md.
// Output on data/exp12/processed/alns/small/test/small_test_tw000_df3_01 (engine at tag paper1-triple-v1):
//   engine cost = actual increase of the voyage duration + the voyage's departure time (16 h on day 0, 88 h on day 3, 160 h on day 6).
// Run from a throwaway crate outside the repo whose Cargo.toml has `rust_alns = { path = "<repo>/rust_alns" }` and `[workspace]`,
// with this file as src/main.rs:
//   PYO3_PYTHON=<py312> RUSTFLAGS="-L <conda>/lib -C link-arg=-lpython3.12 -C link-arg=-Wl,-rpath,<conda>/lib" \
//   cargo run --release --target x86_64-apple-darwin -- <instance folder>
use rust_alns_py::structs::{context::Context, data_loader, problem_data::ProblemData, voyage::Voyage};
use rust_alns_py::utils::tsp_solver::TSPSolver;

fn main() {
    let dir = std::env::args().nth(1).expect("instance dir");
    let data = data_loader::read_data(&format!("{dir}/installations.csv"), &format!("{dir}/vessels.csv"), &format!("{dir}/base.csv")).unwrap();
    let problem = ProblemData::new(data.vessels.clone(), data.installations.clone(), data.base.clone());
    let tsp_solver = TSPSolver::new_from_problem_data(&problem);
    let ctx = Context { problem, tsp_solver };
    let visits = ctx.problem.generate_visits();
    let a = 0usize;
    let b = visits.iter().position(|v| v.installation_id() != visits[a].installation_id()).unwrap();
    println!("voyage before | departure day | insertion cost used by the engine (h) | actual increase of voyage duration (h) | difference (h)");
    for empty in [true, false] {
        for day in [0usize, 3, 6] {
            let mut voyage = if empty { Voyage::empty() } else { Voyage::new_with_visit_ids(vec![a], Some(day)) };
            voyage.vessel_id = Some(0);
            voyage.departure_day = Some(day);
            voyage.voyage_speed = Some(ctx.problem.vessels[0].speed);
            let start = voyage.start_time().unwrap();
            if empty { voyage.arrival_time = Some(start); } else { voyage.update_details(&ctx.tsp_solver); }
            let r = ctx.tsp_solver.evaluate_greedy_insertion(&voyage, b);
            let engine = voyage.added_cost_from_result(&r, &ctx);
            let actual = (r.arrival_time - start) - (voyage.arrival_time.unwrap() - start);
            println!("{} | {day} | {engine:.2} | {actual:.2} | {:.2}", if empty { "empty" } else { "one visit" }, engine - actual);
        }
    }
}
