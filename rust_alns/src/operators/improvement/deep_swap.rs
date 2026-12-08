use crate::operators::improvement::moves::{Moves, MIN_IMPROVEMENT};
use crate::operators::traits::ImprovementOperator;
use crate::structs::{context::Context, solution::Solution};
use log::{debug, error, info};
use rand::RngCore;

/// Swaps pairs of assigned visits greedily while strict improvements exist (Kisialiou et al. 2018, section 3.6.4).
/// `max_moves`: cap on how many swaps to apply per invocation; `None` = unlimited.
pub struct DeepSwap {
    pub max_moves: Option<usize>,
}

impl DeepSwap {
    /// (visit a, voyage of b, visit b, voyage of a, cost change) of the best strictly improving swap.
    pub fn find_best_swap(solution: &Solution, context: &Context) -> Option<(usize, usize, usize, usize, f64)> {
        let moves = Moves::new(solution, context);
        let mut best: Option<(usize, usize, usize, usize, f64)> = None;
        let visits = solution.all_visits();
        for (index, a) in visits.iter().enumerate() {
            let Some(from_a) = a.assigned_voyage_id.and_then(|id| moves.index_of(id)) else {
                continue;
            };
            for b in &visits[index + 1..] {
                if a.installation_id() == b.installation_id() {
                    continue;
                }
                let Some(from_b) = b.assigned_voyage_id.and_then(|id| moves.index_of(id)) else {
                    continue;
                };
                if let Some(delta) = moves.swap(a.id(), from_a, b.id(), from_b) {
                    if delta < -MIN_IMPROVEMENT && best.map_or(true, |(.., d)| delta < d) {
                        best = Some((a.id(), moves.voyages[from_b].id, b.id(), moves.voyages[from_a].id, delta));
                    }
                }
            }
        }
        best
    }
}

impl ImprovementOperator for DeepSwap {
    fn apply(&self, solution: &mut Solution, context: &Context, _rng: &mut dyn RngCore) {
        info!(target: "operator::improvement", "[DeepSwap] Invoked (max_moves={:?})", self.max_moves);
        solution.ensure_consistency_updated(context);
        let mut moves_applied = 0;
        while self.max_moves.map_or(true, |limit| moves_applied < limit) {
            let Some((a, voyage_of_b, b, voyage_of_a, delta)) = Self::find_best_swap(solution, context) else {
                break;
            };
            debug!(target: "operator::improvement", "[DeepSwap] Swap visits {} and {} (delta={:.2})", a, b, delta);
            let before = solution.clone();
            solution.unassign_visits(&[a, b]);
            solution.ensure_schedule_is_updated();
            let applied = solution.greedy_insert_visit(a, voyage_of_b, context).and_then(|_| {
                solution.ensure_schedule_is_updated();
                solution.greedy_insert_visit(b, voyage_of_a, context)
            });
            if let Err(err) = applied {
                error!(target: "operator::improvement", "[DeepSwap] Failed to apply swap: {}", err);
                *solution = before;
                break;
            }
            solution.ensure_consistency_updated(context);
            moves_applied += 1;
        }
    }
}
