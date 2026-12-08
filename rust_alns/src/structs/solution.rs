use crate::structs::{context::Context, schedule::Schedule, visit::Visit, voyage::Voyage};
use std::cell::RefCell;

#[derive(Clone)]
pub struct Solution {
    pub voyages: Vec<RefCell<Voyage>>, // All voyages, assigned to vesels
    _visits: Vec<Visit>,               // All visits, including unserved ones (private)
    pub schedule: Schedule,            // Informational class on how voyages are assigned to vessels
    pub total_cost: f64,
    pub is_feasible: bool,
}

impl Solution {
    /// Creates a new solution object
    pub fn new(visits: Vec<Visit>) -> Self {
        Self {
            voyages: Vec::new(),
            _visits: visits,
            schedule: Schedule::empty(),
            total_cost: 0.0,
            is_feasible: false,
        }
    }
    // Assumed that voyage is feasible and insertion is valid
    pub fn add_voyage(&mut self, voyage: Voyage) {
        self.schedule.assign_voyage(&voyage, &self._visits);
        let day = voyage.departure_day.expect("voyage without a departure day");
        for visit_id in &voyage.visit_ids {
            let visit = self._visits.get_mut(*visit_id).expect("Invalid visit_id");
            visit.assign_to_voyage(voyage.id(), day);
        }
        self.voyages.push(RefCell::new(voyage));
        self.schedule.set_need_update(true);
    }
    pub fn construct_initial_solution(&mut self, _context: &Context) {
        // Initialize the solution with a greedy or random approach
        // This is a placeholder for the actual implementation
        // You can call the construct_initial_solution function here
        // e.g., construct_initial_solution(&self.visits, &context.problem.vessels);
    }

    pub fn unassign_visits(&mut self, visit_ids: &[usize]) {
        for visit_index in visit_ids {
            if let Some(visit) = self._visits.get_mut(*visit_index) {
                visit.unassign();
            }
        }
        for voyage_cell in &self.voyages {
            let mut voyage = voyage_cell.borrow_mut();
            let removed = voyage.remove_visits(visit_ids);
            if removed > 0 {
                voyage.route_dirty = true;
                voyage.state_dirty = true;
            }
        }
        self.schedule.set_need_update(true);
    }

    pub fn optimize_voyage_route(&mut self, voyage: &mut Voyage, context: &Context) {
        let result = context.tsp_solver.solve_for_voyage(voyage);
        voyage.apply_tsp_result(result);
    }

    pub fn get_visits_for_voyage(&self, voyage: &Voyage) -> Vec<&Visit> {
        voyage
            .visit_ids
            .iter()
            .filter_map(|id| self._visits.iter().find(|v| v.id() == *id))
            .collect()
    }

    /// Checks if the solution is complete, meaning all visits are assigned to voyages.
    /// This does not check feasibility, only completeness.
    pub fn is_complete_solution(&self) -> bool {
        if self._visits.iter().any(|v| !v.is_assigned) {
            return false;
        }
        true
    }

    /// Checks if the solution meets all the constraints. Might be incomplete.
    pub fn is_fully_feasible(&mut self, context: &Context) -> bool {
        self.ensure_consistency_updated(context);
        use crate::structs::constants::HOURS_IN_PERIOD;
        use crate::utils::utils::cyclic_intervals_overlap;
        use itertools::Itertools;
        let mut vessel_voyages: std::collections::HashMap<usize, Vec<_>> =
            std::collections::HashMap::new();
        for voyage_cell in &self.voyages {
            let voyage = voyage_cell.borrow();
            if let Some(vessel_id) = voyage.vessel_id {
                vessel_voyages
                    .entry(vessel_id)
                    .or_default()
                    .push(voyage.clone());
            }
        }
        for (vessel_id, voyages) in &vessel_voyages {
            for (a, b) in voyages.iter().tuple_combinations() {
                if let (Some(a_start), Some(a_end), Some(b_start), Some(b_end)) =
                    (a.start_time(), a.end_time(), b.start_time(), b.end_time())
                {
                    if cyclic_intervals_overlap(
                        a_start,
                        a_end,
                        b_start,
                        b_end,
                        HOURS_IN_PERIOD as f64,
                    ) {
                        log::debug!(
                            "Infeasible: Vessel {} has overlapping voyages {} and {}",
                            vessel_id,
                            a.id,
                            b.id
                        );
                        return false;
                    }
                }
            }
        }

        // All visits must be linked back correctly
        for visit in &self._visits {
            if let Some(voyage_id) = visit.assigned_voyage_id {
                if !self.voyages.iter().any(|v| {
                    let v = v.borrow();
                    v.id == voyage_id && v.visit_ids.contains(&visit.id())
                }) {
                    log::debug!("Infeasible: Visit {} assigned to voyage {} but not found in voyage's visit_ids", visit.id(), voyage_id);
                    return false;
                }
            }
        }
        // Check voyage and schedule consistency
        for voyage_cell in &self.voyages {
            let voyage = voyage_cell.borrow();
            let voyage_id = voyage.id;
            if !self.schedule.voyage_start_times.contains_key(&voyage_id) {
                log::debug!(
                    "Infeasible: Voyage {} missing from schedule.voyage_start_times",
                    voyage_id
                );
                return false;
            }
            if !self.schedule.voyage_end_times.contains_key(&voyage_id) {
                log::debug!(
                    "Infeasible: Voyage {} missing from schedule.voyage_end_times",
                    voyage_id
                );
                return false;
            }
            let vessel_day_key = (voyage.vessel_id.unwrap(), voyage.departure_day.unwrap());
            if let Some(&scheduled_voyage_id) =
                self.schedule.vessel_day_voyages.get(&vessel_day_key)
            {
                if scheduled_voyage_id != voyage_id {
                    log::debug!("Infeasible: Schedule vessel_day_voyages for vessel {:?} day {:?} points to voyage {} but expected {}", voyage.vessel_id, voyage.departure_day, scheduled_voyage_id, voyage_id);
                    return false;
                }
            } else {
                log::debug!(
                    "Infeasible: No entry in schedule.vessel_day_voyages for vessel {:?} day {:?}",
                    voyage.vessel_id,
                    voyage.departure_day
                );
                return false;
            }
            for visit_id in &voyage.visit_ids {
                let inst_id = self._visits[*visit_id].installation_id();
                if let Some(set) = self.schedule.departures_by_installation.get(&inst_id) {
                    if !set.contains(visit_id) {
                        log::debug!("Infeasible: Visit {} (installation {}) not found in schedule.departures_by_installation", visit_id, inst_id);
                        return false;
                    }
                } else {
                    log::debug!("Infeasible: No entry in schedule.departures_by_installation for installation {}", inst_id);
                    return false;
                }
            }
        }

        // Capacity of the vessel that sails each voyage
        for voyage_cell in &self.voyages {
            let voyage = voyage_cell.borrow();
            let load: u32 = voyage.visit_ids.iter().map(|&v| self._visits[v].demand()).sum();
            let fits = voyage
                .vessel_id
                .and_then(|id| context.problem.vessels.get(id))
                .map_or(false, |vessel| load as f64 <= vessel.deck_capacity);
            if !fits {
                log::debug!("Infeasible: voyage {} load {} on vessel {:?}", voyage.id, load, voyage.vessel_id);
                return false;
            }
        }

        // Spread of departures, taken from the days of the voyages that hold the visits
        use crate::structs::constants::DAYS_IN_PERIOD;
        let period = DAYS_IN_PERIOD as i32;
        let mut days_by_installation: std::collections::HashMap<usize, Vec<i32>> =
            std::collections::HashMap::new();
        for voyage_cell in &self.voyages {
            let voyage = voyage_cell.borrow();
            let Some(day) = voyage.departure_day else { return false };
            for &visit_id in &voyage.visit_ids {
                days_by_installation
                    .entry(self._visits[visit_id].installation_id())
                    .or_default()
                    .push(day as i32);
            }
        }
        for (installation_id, days) in &days_by_installation {
            let spread = match context.problem.get_installation_by_id(*installation_id) {
                Some(installation) => installation.departure_spread as i32,
                None => continue,
            };
            for (i, day_a) in days.iter().enumerate() {
                for day_b in days.iter().skip(i + 1) {
                    let diff = (day_a - day_b).abs();
                    if diff.min(period - diff) < spread {
                        log::debug!(
                            "Infeasible: installation {} departures on days {} and {} (spread {})",
                            installation_id, day_a, day_b, spread
                        );
                        return false;
                    }
                }
            }
        }

        true
    }

    pub fn ensure_consistency_updated(&mut self, context: &Context) {
        // Remove all empty voyages before any updates
        let before = self.voyages.len();
        self.voyages.retain(|voyage_cell| {
            let voyage = voyage_cell.borrow();
            !voyage.is_empty()
        });
        let after = self.voyages.len();
        let removed = before - after;
        if removed > 0 {
            log::debug!(
                "Removed {} empty voyages from solution ({} -> {})",
                removed,
                before,
                after
            );
        } else {
            log::debug!("No empty voyages removed. Total voyages: {}", after);
        }
        let mut route_updates = 0;
        let mut state_updates = 0;
        for voyage_cell in &self.voyages {
            let mut voyage = voyage_cell.borrow_mut();
            // A changed voyage is re-sequenced (cached by composition, so this is cheap)
            if voyage.route_dirty {
                let result = context.tsp_solver.solve_for_voyage(&voyage);
                voyage.apply_tsp_result(result);
                route_updates += 1;
            }
            // Always update load and other state if state_dirty is set
            if voyage.state_dirty {
                self.update_voyage_load(&mut voyage);
                state_updates += 1;
            }
        }
        if route_updates > 0 || state_updates > 0 {
            log::debug!(
                "Updated {} voyage routes and {} voyage states",
                route_updates,
                state_updates
            );
        } else {
            log::debug!("No voyage route/state updates needed");
        }
        if self.schedule.needs_update() {
            log::debug!("Schedule marked as needing update, rebuilding schedule");
            self.ensure_schedule_is_updated();
        } else {
            log::debug!("Schedule is up-to-date, no rebuild needed");
        }
    }

    // WARNING: This function deletes all empty voyages and idle vessels from the solution.
    pub fn ensure_schedule_is_updated(&mut self) {
        if !self.is_schedule_up_to_date() {
            // Rebuild the schedule from current voyages and visits
            self.schedule = Schedule::empty();
            for voyage_cell in &self.voyages {
                let voyage = voyage_cell.borrow();
                // Skip empty voyages (idle voyages)
                if voyage.is_empty() {
                    continue;
                }
                self.schedule.assign_voyage(&voyage, &self._visits);
            }
            self.schedule.set_need_update(false);
        }
    }

    pub fn is_schedule_up_to_date(&self) -> bool {
        !self.schedule.needs_update()
    }

    // Returns unassigned visits
    pub fn get_unassigned_visits(&self) -> Vec<&Visit> {
        self._visits.iter().filter(|v| !v.is_assigned).collect()
    }

    /// Whether a vessel already has a voyage with visits (its weekly charter is then paid).
    pub fn vessels_in_use(&self, context: &Context) -> Vec<bool> {
        let mut used = vec![false; context.problem.vessels.len()];
        for voyage_cell in &self.voyages {
            let voyage = voyage_cell.borrow();
            if let Some(id) = voyage.vessel_id {
                if !voyage.visit_ids.is_empty() && id < used.len() {
                    used[id] = true;
                }
            }
        }
        used
    }

    /// Fuel cost of a voyage: sailing at the sailing rate, waiting and servicing at the standby rate.
    pub fn voyage_variable_cost(
        &self,
        context: &Context,
        vessel_id: usize,
        sailing_time: f64,
        waiting_time: f64,
        visit_ids: &[usize],
    ) -> f64 {
        if visit_ids.is_empty() {
            return 0.0;
        }
        let vessel = &context.problem.vessels[vessel_id];
        let service_time: f64 = visit_ids.iter().map(|&v| self._visits[v].service_time()).sum();
        (sailing_time * vessel.fcs + (waiting_time + service_time) * vessel.fcw) * context.problem.fuel_price()
    }

    /// Returns the top-k cheapest feasible insertions of a visit as (voyage id, increase of the solution cost).
    /// The increase is the change in fuel cost of the re-sequenced voyage, plus the weekly charter when the
    /// voyage belongs to a vessel that is not used yet (Kisialiou et al. 2018, section 3.5.1).
    ///
    /// # Schedule Consistency
    /// The caller is responsible for ensuring the schedule is up-to-date before calling this function.
    /// This method assumes `schedule.needs_update() == false`.
    pub fn top_k_visit_insertion_costs(
        &self,
        context: &Context,
        visit: usize,
        k: usize,
    ) -> Vec<(usize, f64)> {
        debug_assert!(
            !self.schedule.needs_update(),
            "Schedule must be up-to-date before calling top_k_visit_insertion_costs."
        );
        let used = self.vessels_in_use(context);
        let mut costs = Vec::new();
        for voyage_cell in self.voyages.iter() {
            let voyage = voyage_cell.borrow();
            if !self.insertion_respects_constraints(context, visit, &voyage) {
                continue;
            }
            let vessel_id = match voyage.vessel_id {
                Some(id) => id,
                None => continue,
            };
            let result = context.tsp_solver.evaluate_insertion(&voyage, visit);
            let start = voyage.start_time().unwrap_or(0.0);
            if self.overlaps_with_real_voyages(vessel_id, voyage.id, start, result.end_time) {
                continue;
            }
            let new_cost = self.voyage_variable_cost(
                context, vessel_id, result.sailing_time, result.waiting_time, &result.visit_ids_seq,
            );
            let old_cost = self.voyage_variable_cost(
                context,
                vessel_id,
                voyage.sailing_time.unwrap_or(0.0),
                voyage.waiting_time.unwrap_or(0.0),
                &voyage.visit_ids,
            );
            let charter = if used[vessel_id] { 0.0 } else { context.problem.vessels[vessel_id].cost };
            costs.push((voyage.id(), new_cost - old_cost + charter));
        }
        costs.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap());
        costs.truncate(k);
        costs
    }

    /// Capacity, one visit per installation in a voyage, and spread of departures for this insertion.
    /// Vessel time overlaps are checked separately, because they depend on the new voyage duration.
    pub fn visit_insertion_is_possible(
        &self,
        context: &Context,
        visit_id: usize,
        voyage_id: usize,
    ) -> bool {
        self.voyages
            .iter()
            .map(|v| v.borrow())
            .find(|v| v.id == voyage_id)
            .map_or(false, |voyage| self.insertion_respects_constraints(context, visit_id, &voyage))
    }

    fn insertion_respects_constraints(&self, context: &Context, visit_id: usize, voyage: &Voyage) -> bool {
        let Some(visit) = self.visit(visit_id) else { return false };
        let installation_id = visit.installation_id();
        if voyage.visit_ids.iter().any(|&v| self._visits[v].installation_id() == installation_id) {
            return false;
        }
        let Some(vessel) = voyage.vessel_id.and_then(|id| context.problem.vessels.get(id)) else {
            return false;
        };
        let load: u32 = voyage.visit_ids.iter().map(|&v| self._visits[v].demand()).sum();
        if (load + visit.demand()) as f64 > vessel.deck_capacity {
            return false;
        }
        let Some(day) = voyage.departure_day else { return false };
        self.spread_allows(context, visit_id, day, &[])
    }

    /// Whether `visit_id` may sail on `day`, given the days of the other assigned visits of its installation.
    /// Visits in `ignored` (being moved by the same exchange) are left out.
    pub fn spread_allows(&self, context: &Context, visit_id: usize, day: usize, ignored: &[usize]) -> bool {
        let installation_id = self._visits[visit_id].installation_id();
        let Some(installation) = context.problem.get_installation_by_id(installation_id) else {
            return false;
        };
        let spread = installation.departure_spread as i32;
        let period = crate::structs::constants::DAYS_IN_PERIOD as i32;
        // the visits of one installation have consecutive ids
        let mut first = visit_id;
        while first > 0 && self._visits[first - 1].installation_id() == installation_id {
            first -= 1;
        }
        self._visits[first..]
            .iter()
            .take_while(|other| other.installation_id() == installation_id)
            .filter(|other| other.is_assigned && other.id() != visit_id && !ignored.contains(&other.id()))
            .all(|other| match other.departure_day {
                Some(other_day) => {
                    let diff = (day as i32 - other_day as i32).abs();
                    diff.min(period - diff) >= spread
                }
                None => true,
            })
    }

    pub fn greedy_insert_visit(
        &mut self,
        visit_id: usize,
        voyage_id: usize,
        context: &Context,
    ) -> Result<(), String> {
        let voyage_cell = self
            .voyages
            .iter()
            .find(|v| v.borrow().id == voyage_id)
            .ok_or_else(|| format!("Voyage {} not found", voyage_id))?;

        let day = {
            let mut voyage = voyage_cell.borrow_mut();
            let result = context.tsp_solver.evaluate_insertion(&voyage, visit_id);
            voyage.apply_tsp_result(result);
            // Update the voyage load after insertion
            self.update_voyage_load(&mut voyage);
            voyage.departure_day.ok_or_else(|| format!("Voyage {} has no departure day", voyage_id))?
        };
        let visit = self
            .visit_mut(visit_id)
            .ok_or_else(|| format!("Visit {} not found", visit_id))?;
        visit.assign_to_voyage(voyage_id, day);
        self.schedule.set_need_update(true);
        Ok(())
    }

    pub fn update_voyage_load(&self, voyage: &mut Voyage) {
        let mut total_load = 0;
        for visit_id in &voyage.visit_ids {
            if let Some(visit) = self._visits.get(*visit_id) {
                total_load += visit.demand();
            }
        }
        voyage.finalize_state(total_load);
    }

    /// Returns the number of visits in the solution.
    pub fn visit_count(&self) -> usize {
        self._visits.len()
    }

    /// Returns a reference to the visit at the given id (index).
    pub fn visit(&self, id: usize) -> Option<&Visit> {
        self._visits.get(id)
    }

    /// Returns a mutable reference to the visit at the given id (index).
    pub fn visit_mut(&mut self, id: usize) -> Option<&mut Visit> {
        self._visits.get_mut(id)
    }

    /// Returns a slice of all visits (read-only).
    pub fn all_visits(&self) -> &[Visit] {
        &self._visits
    }

    /// Returns a mutable slice of all visits.
    pub fn all_visits_mut(&mut self) -> &mut [Visit] {
        &mut self._visits
    }

    // Ensure schedule is up-to-date before output/visualization
    pub fn get_schedule(&mut self, context: &Context) -> &Schedule {
        self.ensure_consistency_updated(context);
        &self.schedule
    }

    /// Adds the unused vessel with the largest deck capacity (ties: lower charter, then lower id), as in
    /// Kisialiou et al. (2018), section 3.4, and gives it and every used vessel an empty voyage on each day
    /// without a departure.
    pub fn add_idle_vessel_and_add_empty_voyages(&mut self, context: &Context) {
        use crate::structs::constants::DAYS_IN_PERIOD;
        self.ensure_schedule_is_updated();
        let vessels = &context.problem.vessels;
        let mut has_voyage = vec![false; vessels.len()];
        for voyage_cell in &self.voyages {
            if let Some(id) = voyage_cell.borrow().vessel_id {
                if id < has_voyage.len() {
                    has_voyage[id] = true;
                }
            }
        }
        let idle = (0..vessels.len()).filter(|&v| !has_voyage[v]).min_by(|&a, &b| {
            vessels[b].deck_capacity
                .partial_cmp(&vessels[a].deck_capacity)
                .unwrap()
                .then(vessels[a].cost.partial_cmp(&vessels[b].cost).unwrap())
                .then(a.cmp(&b))
        });
        if let Some(id) = idle {
            has_voyage[id] = true;
        }
        for vessel_id in idle.into_iter().chain((0..vessels.len()).filter(|&v| has_voyage[v] && Some(v) != idle)) {
            for day in 0..DAYS_IN_PERIOD as usize {
                if self.schedule.vessel_day_voyages.contains_key(&(vessel_id, day)) {
                    continue;
                }
                let mut voyage = Voyage::empty();
                voyage.vessel_id = Some(vessel_id);
                voyage.departure_day = Some(day);
                voyage.voyage_speed = Some(vessels[vessel_id].speed);
                voyage.sailing_time = Some(0.0);
                voyage.waiting_time = Some(0.0);
                let start_time = voyage.start_time().unwrap_or(0.0);
                voyage.arrival_time = Some(start_time);
                voyage.end_time_at_base = Some(start_time);
                voyage.load = Some(0);
                self.schedule.assign_voyage(&voyage, &self._visits);
                self.voyages.push(std::cell::RefCell::new(voyage));
            }
        }
        // The schedule now holds empty voyages
        self.schedule.set_need_update(true);
    }

    /// Returns true if the voyage is an empty (idle) voyage (no visits).
    pub fn is_empty_voyage(voyage: &Voyage) -> bool {
        voyage.visit_ids.is_empty()
    }

    /// Returns true if the voyage with the given id is empty (no visits).
    pub fn is_empty_voyage_by_id(&self, voyage_id: usize) -> bool {
        // Try to find the voyage in the current solution
        if let Some(voyage) = self.voyages.iter().find_map(|v| {
            let v = v.borrow();
            if v.id == voyage_id {
                Some(v)
            } else {
                None
            }
        }) {
            return Self::is_empty_voyage(&voyage);
        }
        false
    }

    /// Checks for overlaps with real (non-empty) voyages only.
    pub fn overlaps_with_real_voyages(
        &self,
        vessel_id: usize,
        voyage_id: usize,
        start_time: f64,
        end_time: f64,
    ) -> bool {
        self.schedule.overlaps_with_other_voyages(
            vessel_id,
            voyage_id,
            start_time,
            end_time,
            Some(|id| self.is_empty_voyage_by_id(id)),
        )
    }

    /// Returns (fixed_cost, variable_cost) for the solution.
    ///
    /// fixed cost = number of vessels used * vessel cost
    /// variable cost = sailing_time * fcs * fuel_cost + (wait_time + service_time) * fcw * fuel_cost
    pub fn cost_breakdown_with_context(&self, context: &Context) -> (f64, f64) {
        let mut variable_cost = 0.0;
        let used = self.vessels_in_use(context);
        for voyage_cell in &self.voyages {
            let voyage = voyage_cell.borrow();
            let Some(vessel_id) = voyage.vessel_id else { continue };
            if vessel_id >= used.len() {
                continue;
            }
            variable_cost += self.voyage_variable_cost(
                context,
                vessel_id,
                voyage.sailing_time.unwrap_or(0.0),
                voyage.waiting_time.unwrap_or(0.0),
                &voyage.visit_ids,
            );
        }
        // summed in vessel order, so equal schedules give bit-identical totals
        let fixed_cost: f64 = used
            .iter()
            .zip(&context.problem.vessels)
            .filter(|(used, _)| **used)
            .map(|(_, vessel)| vessel.cost)
            .sum();
        (fixed_cost, variable_cost)
    }

    /// Returns the total cost of the solution (fixed_cost + variable_cost).
    /// See `cost_breakdown_with_context` for the fixed/variable split.
    pub fn cost_with_context(&self, context: &Context) -> f64 {
        let (fixed_cost, variable_cost) = self.cost_breakdown_with_context(context);
        fixed_cost + variable_cost
    }

    /// Cost of the solution without one visit: unassign it, re-sequence its voyage and recompute.
    pub fn cost_without_visit_full(&self, visit_id: usize, context: &Context) -> f64 {
        let mut cloned = self.clone();
        // Unassign the visit
        cloned.unassign_visits(&[visit_id]);
        // Ensure consistency is updated after unassignment (recalculates voyage details and schedule)
        cloned.ensure_consistency_updated(context);
        cloned.cost_with_context(context)
    }

    /// For every assigned visit, how much cheaper the solution is without it (same value as
    /// `cost_with_context - cost_without_visit_full`, computed from the affected voyage only).
    /// Requires a consistent solution (see `ensure_consistency_updated`).
    pub fn removal_savings(&self, context: &Context) -> Vec<(usize, f64)> {
        let mut voyages_of_vessel = vec![0usize; context.problem.vessels.len()];
        for voyage_cell in &self.voyages {
            let voyage = voyage_cell.borrow();
            if let Some(id) = voyage.vessel_id {
                if !voyage.visit_ids.is_empty() {
                    voyages_of_vessel[id] += 1;
                }
            }
        }
        let mut savings = Vec::new();
        for voyage_cell in &self.voyages {
            let voyage = voyage_cell.borrow();
            let Some(vessel_id) = voyage.vessel_id else { continue };
            let (speed, start) = match (voyage.speed(), voyage.start_time()) {
                (Some(speed), Some(start)) => (speed, start),
                _ => continue,
            };
            let with = self.voyage_variable_cost(
                context,
                vessel_id,
                voyage.sailing_time.unwrap_or(0.0),
                voyage.waiting_time.unwrap_or(0.0),
                &voyage.visit_ids,
            );
            for &visit_id in &voyage.visit_ids {
                let rest: Vec<usize> = voyage.visit_ids.iter().copied().filter(|&v| v != visit_id).collect();
                let mut saving = with;
                if rest.is_empty() {
                    if voyages_of_vessel[vessel_id] == 1 {
                        saving += context.problem.vessels[vessel_id].cost;
                    }
                } else {
                    let result = context.tsp_solver.solve_visits(&rest, speed, start);
                    saving -= self.voyage_variable_cost(
                        context, vessel_id, result.sailing_time, result.waiting_time, &rest,
                    );
                }
                savings.push((visit_id, saving));
            }
        }
        savings
    }

    /// Identifies the schedule up to the exchange of identical vessels: for every used vessel its class and
    /// its voyages (day, installations). Used to tell whether a schedule was accepted before.
    pub fn signature(&self, context: &Context) -> u64 {
        use std::collections::hash_map::DefaultHasher;
        use std::collections::BTreeMap;
        use std::hash::{Hash, Hasher};
        let mut weeks: BTreeMap<usize, Vec<(usize, Vec<usize>)>> = BTreeMap::new();
        for voyage_cell in &self.voyages {
            let voyage = voyage_cell.borrow();
            let (Some(vessel_id), Some(day)) = (voyage.vessel_id, voyage.departure_day) else { continue };
            if voyage.visit_ids.is_empty() {
                continue;
            }
            let mut installations: Vec<usize> =
                voyage.visit_ids.iter().map(|&v| self._visits[v].installation_id()).collect();
            installations.sort_unstable();
            weeks.entry(vessel_id).or_default().push((day, installations));
        }
        let mut fleet: Vec<([u64; 5], Vec<(usize, Vec<usize>)>)> = weeks
            .into_iter()
            .map(|(vessel_id, mut voyages)| {
                let v = &context.problem.vessels[vessel_id];
                voyages.sort_unstable();
                ([v.cost, v.deck_capacity, v.speed, v.fcs, v.fcw].map(f64::to_bits), voyages)
            })
            .collect();
        fleet.sort_unstable();
        let mut hasher = DefaultHasher::new();
        fleet.hash(&mut hasher);
        hasher.finish()
    }

    /// Updates the total_cost field using the current state and context.
    pub fn update_total_cost(&mut self, context: &Context) {
        self.total_cost = self.cost_with_context(context);
    }
}
