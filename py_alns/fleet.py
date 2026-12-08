"""The heterogeneous fleet of the final experiment (2026-12).

Three platform-supply-vessel classes around the previous single vessel (100 deck units, about 1,000 m2).
Charter cost grows with deck capacity to the power CHARTER_ELASTICITY (0.6), i.e. less than proportionally:
20 % less deck is 13 % cheaper, 20 % more deck is 12 % dearer. The large-to-small premium (+27 % for +50 % deck)
sits in the range North Sea brokers report for large against medium PSVs (roughly 25-40 %, lower in weak
spot markets). Fuel burn grows with capacity to the power 0.67 (hull resistance goes with displacement^2/3).
All classes sail at 12 knots.

The fleet is 50 % larger than the previous one (rounded up), split evenly over the classes; remainders go to
the medium, then to the large class, so at least as many vessels of 100 units or more exist as before.
"""

from __future__ import annotations

import math
from typing import Dict, List

BASE_CAPACITY = 100.0
BASE_CHARTER = 1_750_000.0          # NOK per week, the previous single class
BASE_FCS, BASE_FCW = 0.575, 0.22    # t/h sailing, t/h waiting and servicing
CHARTER_ELASTICITY = 0.6
FUEL_ELASTICITY = 0.67
SPEED = 12
FLEET_GROWTH = 1.5


def _class(name: str, capacity: float) -> Dict:
    ratio = capacity / BASE_CAPACITY
    return {
        "type": name,
        "deck_capacity": int(capacity),
        "bulk_capacity": int(capacity * 10),
        "speed": SPEED,
        "cost": int(round(BASE_CHARTER * ratio ** CHARTER_ELASTICITY, -4)),
        "fcs": round(BASE_FCS * ratio ** FUEL_ELASTICITY, 3),
        "fcw": round(BASE_FCW * ratio ** FUEL_ELASTICITY, 3),
    }


CLASSES: List[Dict] = [_class("small", 80), _class("medium", 100), _class("large", 120)]


def class_counts(total: int) -> List[int]:
    """Vessels per class (small, medium, large) for a fleet of `total`."""
    counts = [total // 3] * 3
    for k in (1, 2)[: total % 3]:
        counts[k] += 1
    return counts


def grown(previous_fleet_size: int) -> int:
    return int(math.ceil(previous_fleet_size * FLEET_GROWTH))


def fleet_config(previous_fleet_size: int, name_prefix: str = "v") -> List[Dict]:
    """Entries for `fleet_generation_params` of py_alns/resource/generation_config.yaml."""
    counts = class_counts(grown(previous_fleet_size))
    return [dict(vessel_class, num=n, name_prefix=name_prefix) for vessel_class, n in zip(CLASSES, counts)]


def vessel_rows(previous_fleet_size: int) -> List[Dict]:
    """Rows of vessels.csv, ids 0..n-1, small vessels first."""
    rows: List[Dict] = []
    for vessel_class, n in zip(CLASSES, class_counts(grown(previous_fleet_size))):
        for _ in range(n):
            idx = len(rows)
            rows.append({
                "idx": idx,
                "name": idx,
                "deck_capacity": vessel_class["deck_capacity"],
                "bulk_capacity": vessel_class["bulk_capacity"],
                "speed": vessel_class["speed"],
                "vessel_type": vessel_class["type"],
                "fcs": vessel_class["fcs"],
                "fcw": vessel_class["fcw"],
                "cost": vessel_class["cost"],
            })
    return rows


VESSEL_COLUMNS = ["idx", "name", "deck_capacity", "bulk_capacity", "speed", "vessel_type", "fcs", "fcw", "cost"]
