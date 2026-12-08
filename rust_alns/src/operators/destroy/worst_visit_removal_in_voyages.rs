use crate::operators::traits::DestroyOperator;
use crate::structs::{context::Context, solution::Solution};
use log::info;
use rand::Rng;
use rand::RngCore;

pub struct WorstVisitRemovalInVoyages {
    pub xi_min: f64,
    pub xi_max: f64,
    pub p: f64, // determinism parameter
}

impl DestroyOperator for WorstVisitRemovalInVoyages {
    fn apply(&self, solution: &mut Solution, context: &Context, rng: &mut dyn RngCore) {
        info!(target: "operator::destroy", "[WorstVisitRemovalInVoyages] Invoked");
        // Determine number of visits to remove
        let n_visits = solution
            .voyages
            .iter()
            .map(|v| v.borrow().visit_ids.len())
            .sum::<usize>();
        if n_visits == 0 {
            return;
        }
        let frac = self.xi_min + rng.gen_range(0.0..1.0) * (self.xi_max - self.xi_min);
        let to_remove = ((frac * n_visits as f64).round() as usize).min(n_visits);
        for _ in 0..to_remove {
            solution.ensure_consistency_updated(context);
            // 1. Saving of removing each visit: the cost of the solution with it minus without it
            let mut savings = solution.removal_savings(context);
            if savings.is_empty() {
                break;
            }
            // Sort by saving, descending
            savings.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
            // Select index using p-deterministic selection
            let r: f64 = rng.gen_range(0.0..1.0);
            let idx = ((r.powf(self.p)) * (savings.len() as f64)).floor() as usize;
            let (visit_id, _) = savings[idx.min(savings.len() - 1)];
            // Remove the visit immediately
            solution.unassign_visits(&[visit_id]);
            solution.schedule.set_need_update(true);
        }
        info!(target: "operator::destroy", "[WorstVisitRemovalInVoyages] Completed");
    }
}
