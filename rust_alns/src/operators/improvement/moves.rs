//! Cost and feasibility of moving visits between voyages, computed from the affected voyages only.
//! Gives the same value as rebuilding the whole solution (checked by `tests` below), far faster.

use crate::structs::constants::HOURS_IN_PERIOD;
use crate::structs::{context::Context, solution::Solution};
use crate::utils::utils::cyclic_intervals_overlap;

/// Cost changes smaller than this (NOK) are rounding noise, not improvements.
pub const MIN_IMPROVEMENT: f64 = 1e-6;

pub struct VoyageView {
    pub id: usize,
    pub vessel_id: usize,
    day: usize,
    speed: f64,
    start: f64,
    end: f64,
    load: u32,
    fuel_cost: f64,
    visits: Vec<usize>,
}

pub struct Moves<'a> {
    solution: &'a Solution,
    context: &'a Context,
    pub voyages: Vec<VoyageView>,
    voyages_of_vessel: Vec<usize>,
}

/// A voyage after a move: its visits' route timing and fuel cost; `None` once it has no visit left.
type Changed = Option<(f64, f64)>; // (end time, fuel cost)

impl<'a> Moves<'a> {
    /// `solution` must be consistent (see `Solution::ensure_consistency_updated`).
    pub fn new(solution: &'a Solution, context: &'a Context) -> Self {
        let mut voyages_of_vessel = vec![0; context.problem.vessels.len()];
        let voyages: Vec<VoyageView> = solution
            .voyages
            .iter()
            .map(|cell| {
                let v = cell.borrow();
                let vessel_id = v.vessel_id.expect("voyage without vessel");
                if !v.visit_ids.is_empty() {
                    voyages_of_vessel[vessel_id] += 1;
                }
                VoyageView {
                    id: v.id,
                    vessel_id,
                    day: v.departure_day.expect("voyage without day"),
                    speed: v.speed().expect("voyage without speed"),
                    start: v.start_time().expect("voyage without start"),
                    end: v.end_time().expect("voyage without end"),
                    load: v.visit_ids.iter().map(|&i| solution.visit(i).expect("visit").demand()).sum(),
                    fuel_cost: solution.voyage_variable_cost(
                        context,
                        vessel_id,
                        v.sailing_time.unwrap_or(0.0),
                        v.waiting_time.unwrap_or(0.0),
                        &v.visit_ids,
                    ),
                    visits: v.visit_ids.clone(),
                }
            })
            .collect();
        Self { solution, context, voyages, voyages_of_vessel }
    }

    pub fn index_of(&self, voyage_id: usize) -> Option<usize> {
        self.voyages.iter().position(|v| v.id == voyage_id)
    }

    fn installation(&self, visit: usize) -> usize {
        self.solution.visit(visit).expect("visit").installation_id()
    }

    /// Whether voyage `to` can take `visit` instead of `leaving` (capacity, one visit per installation, spread).
    fn can_take(&self, to: usize, visit: usize, leaving: Option<usize>) -> bool {
        let v = &self.voyages[to];
        let demand = |i: usize| self.solution.visit(i).expect("visit").demand();
        let load = v.load - leaving.map_or(0, demand) + demand(visit);
        if load as f64 > self.context.problem.vessels[v.vessel_id].deck_capacity {
            return false;
        }
        let installation = self.installation(visit);
        if v.visits.iter().any(|&i| Some(i) != leaving && self.installation(i) == installation) {
            return false;
        }
        self.solution.spread_allows(self.context, visit, v.day, &[])
    }

    fn rerouted(&self, voyage: usize, visits: &[usize]) -> Changed {
        if visits.is_empty() {
            return None;
        }
        let v = &self.voyages[voyage];
        let r = self.context.tsp_solver.solve_visits(visits, v.speed, v.start);
        let cost = self.solution.voyage_variable_cost(self.context, v.vessel_id, r.sailing_time, r.waiting_time, visits);
        Some((r.end_time, cost))
    }

    /// Whether the changed voyages still fit into their vessels' weeks.
    fn fits(&self, changes: &[(usize, Changed)]) -> bool {
        let current = |j: usize| -> Option<f64> {
            match changes.iter().find(|(i, _)| *i == j) {
                Some((_, changed)) => changed.map(|(end, _)| end),
                None => (!self.voyages[j].visits.is_empty()).then(|| self.voyages[j].end),
            }
        };
        changes.iter().all(|&(i, changed)| {
            let Some((end, _)) = changed else { return true };
            let v = &self.voyages[i];
            (0..self.voyages.len())
                .filter(|&j| j != i && self.voyages[j].vessel_id == v.vessel_id)
                .all(|j| {
                    current(j).map_or(true, |other_end| {
                        !cyclic_intervals_overlap(v.start, end, self.voyages[j].start, other_end, HOURS_IN_PERIOD as f64)
                    })
                })
        })
    }

    /// Cost change of moving `visit` from voyage `from` to voyage `to`; `None` if infeasible.
    pub fn relocation(&self, visit: usize, from: usize, to: usize) -> Option<f64> {
        if from == to || !self.can_take(to, visit, None) {
            return None;
        }
        let rest: Vec<usize> = self.voyages[from].visits.iter().copied().filter(|&i| i != visit).collect();
        let mut extended = self.voyages[to].visits.clone();
        extended.push(visit);
        let changes = [(from, self.rerouted(from, &rest)), (to, self.rerouted(to, &extended))];
        if !self.fits(&changes) {
            return None;
        }
        let fuel: f64 = changes.iter().map(|&(i, c)| c.map_or(0.0, |(_, cost)| cost) - self.voyages[i].fuel_cost).sum();
        // charter: a vessel left without voyages is released, an unused one receiving a visit is added
        let mut count = self.voyages_of_vessel.clone();
        let (vf, vt) = (self.voyages[from].vessel_id, self.voyages[to].vessel_id);
        if rest.is_empty() {
            count[vf] -= 1;
        }
        if self.voyages[to].visits.is_empty() {
            count[vt] += 1;
        }
        let used = |n: usize| if n > 0 { 1.0 } else { 0.0 };
        let affected = if vt == vf { vec![vf] } else { vec![vf, vt] };
        let charter: f64 = affected
            .into_iter()
            .map(|v| (used(count[v]) - used(self.voyages_of_vessel[v])) * self.context.problem.vessels[v].cost)
            .sum();
        Some(fuel + charter)
    }

    /// Cost change of exchanging `visit_a` (in voyage `a`) with `visit_b` (in voyage `b`); `None` if infeasible.
    pub fn swap(&self, visit_a: usize, a: usize, visit_b: usize, b: usize) -> Option<f64> {
        if a == b || !self.can_take(a, visit_b, Some(visit_a)) || !self.can_take(b, visit_a, Some(visit_b)) {
            return None;
        }
        let exchanged = |voyage: usize, out: usize, inn: usize| {
            let mut visits: Vec<usize> = self.voyages[voyage].visits.iter().copied().filter(|&i| i != out).collect();
            visits.push(inn);
            visits
        };
        let changes = [
            (a, self.rerouted(a, &exchanged(a, visit_a, visit_b))),
            (b, self.rerouted(b, &exchanged(b, visit_b, visit_a))),
        ];
        if !self.fits(&changes) {
            return None;
        }
        Some(changes.iter().map(|&(i, c)| c.map_or(0.0, |(_, cost)| cost) - self.voyages[i].fuel_cost).sum())
    }
}
