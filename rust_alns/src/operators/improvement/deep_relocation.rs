use crate::operators::improvement::moves::{Moves, MIN_IMPROVEMENT};
use crate::operators::traits::ImprovementOperator;
use crate::structs::{context::Context, solution::Solution};
use log::{debug, error, info};
use rand::RngCore;

/// Relocates assigned visits greedily while strict improvements exist (Kisialiou et al. 2018, section 3.6.3).
/// `max_moves`: cap on how many relocations to apply per invocation; `None` = unlimited.
pub struct DeepRelocation {
    pub max_moves: Option<usize>,
}

impl DeepRelocation {
    /// (visit, target voyage id, cost change) of the best strictly improving relocation.
    pub fn find_best_relocation(solution: &Solution, context: &Context) -> Option<(usize, usize, f64)> {
        let moves = Moves::new(solution, context);
        let mut best: Option<(usize, usize, f64)> = None;
        for visit in solution.all_visits() {
            let Some(from) = visit.assigned_voyage_id.and_then(|id| moves.index_of(id)) else {
                continue;
            };
            for to in 0..moves.voyages.len() {
                if let Some(delta) = moves.relocation(visit.id(), from, to) {
                    if delta < -MIN_IMPROVEMENT && best.map_or(true, |(_, _, d)| delta < d) {
                        best = Some((visit.id(), moves.voyages[to].id, delta));
                    }
                }
            }
        }
        best
    }
}

impl ImprovementOperator for DeepRelocation {
    fn apply(&self, solution: &mut Solution, context: &Context, _rng: &mut dyn RngCore) {
        info!(target: "operator::improvement", "[DeepRelocation] Invoked (max_moves={:?})", self.max_moves);
        solution.ensure_consistency_updated(context);
        let mut moves_applied = 0;
        while self.max_moves.map_or(true, |limit| moves_applied < limit) {
            let Some((visit_id, target, delta)) = Self::find_best_relocation(solution, context) else {
                break;
            };
            debug!(target: "operator::improvement", "[DeepRelocation] Relocate visit {} to voyage {} (delta={:.2})", visit_id, target, delta);
            let before = solution.clone();
            solution.unassign_visits(&[visit_id]);
            solution.ensure_schedule_is_updated();
            if let Err(err) = solution.greedy_insert_visit(visit_id, target, context) {
                error!(target: "operator::improvement", "[DeepRelocation] Failed to apply relocation: {}", err);
                *solution = before;
                break;
            }
            solution.ensure_consistency_updated(context);
            moves_applied += 1;
        }
    }
}
