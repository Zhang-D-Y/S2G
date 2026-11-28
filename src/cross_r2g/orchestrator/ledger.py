"""Flow-cost and signoff-yield accounting ledger for reviewer-grade evaluation."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List


@dataclass
class FlowCostLedger:
    """Tracks partial vs. full PnR invocations and wall-clock time per design."""

    design_name: str
    platform: str
    synth_only_runs: int = 0       # Cheap post-Yosys funnel evaluations
    place_early_stops: int = 0     # Halted at `3_place` before CTS / Detailed Route
    full_route_signoff_runs: int = 0  # Expensive full CTS + Route + RCX + DRC/LVS runs
    total_eda_wall_s: float = 0.0
    strict_signed_off: bool = False
    events: List[str] = field(default_factory=list)

    def record_synth_probe(self, wall_s: float, note: str = "") -> None:
        self.synth_only_runs += 1
        self.total_eda_wall_s += wall_s
        self.events.append(f"synth_probe({wall_s:.1f}s){': ' + note if note else ''}")

    def record_place_early_stop(self, wall_s: float, action: str) -> None:
        self.place_early_stops += 1
        self.total_eda_wall_s += wall_s
        self.events.append(f"place_early_stop({wall_s:.1f}s)->{action}")

    def record_full_signoff(self, wall_s: float, passed: bool) -> None:
        self.full_route_signoff_runs += 1
        self.total_eda_wall_s += wall_s
        if passed:
            self.strict_signed_off = True
        self.events.append(f"full_signoff({wall_s:.1f}s)->{'PASS' if passed else 'FAIL'}")
