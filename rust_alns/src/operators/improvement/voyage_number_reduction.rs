//! Number of voyages reduction (Kisialiou et al. 2018, section 3.6.2).
//!
//! For each voyage, try to move all its visits into the other voyages with deep greedy insertion (the cheapest
//! visit first). Among the voyages that can be emptied, remove the one that raises the cost least, even if the
//! cost goes up: the point is to free vessel time for the fleet reduction that follows. Repeat while a voyage
//! can be removed.

use crate::operators::traits::ImprovementOperator;
use crate::structs::{context::Context, solution::Solution};
use rand::RngCore;

pub struct VoyageNumberReduction {
    /// Kept for the operator variants' names; deep greedy insertion needs only the cheapest candidate.
    pub search_k: usize,
}

impl VoyageNumberReduction {
    /// The solution without `voyage_id`, if all its visits fit elsewhere.
    fn without_voyage(solution: &Solution, context: &Context, voyage_id: usize, visit_ids: &[usize]) -> Option<Solution> {
        let mut candidate = solution.clone();
        candidate.unassign_visits(visit_ids);
        // drops the emptied voyage, so nothing can be moved back into it
        candidate.ensure_consistency_updated(context);
        debug_assert!(candidate.voyages.iter().all(|v| v.borrow().id != voyage_id));
        let mut remaining = visit_ids.to_vec();
        while !remaining.is_empty() {
            let (visit_id, target) = remaining
                .iter()
                .filter_map(|&v| {
                    candidate
                        .top_k_visit_insertion_costs(context, v, 1)
                        .first()
                        .map(|&(voyage, cost)| (v, voyage, cost))
                })
                .min_by(|a, b| a.2.partial_cmp(&b.2).unwrap())
                .map(|(v, voyage, _)| (v, voyage))?;
            candidate.greedy_insert_visit(visit_id, target, context).ok()?;
            candidate.ensure_schedule_is_updated();
            remaining.retain(|&v| v != visit_id);
        }
        candidate.ensure_consistency_updated(context);
        Some(candidate)
    }
}

impl ImprovementOperator for VoyageNumberReduction {
    fn apply(&self, solution: &mut Solution, context: &Context, _rng: &mut dyn RngCore) {
        solution.ensure_consistency_updated(context);
        loop {
            let current_cost = solution.cost_with_context(context);
            let voyages: Vec<(usize, Vec<usize>)> = solution
                .voyages
                .iter()
                .map(|cell| {
                    let voyage = cell.borrow();
                    (voyage.id, voyage.visit_ids.clone())
                })
                .filter(|(_, visits)| !visits.is_empty())
                .collect();
            let mut best: Option<(f64, Solution)> = None;
            for (voyage_id, visit_ids) in &voyages {
                if let Some(candidate) = Self::without_voyage(solution, context, *voyage_id, visit_ids) {
                    let increase = candidate.cost_with_context(context) - current_cost;
                    if best.as_ref().map_or(true, |(least, _)| increase < *least) {
                        best = Some((increase, candidate));
                    }
                }
            }
            match best {
                Some((_, candidate)) => *solution = candidate,
                None => break,
            }
        }
    }
}
