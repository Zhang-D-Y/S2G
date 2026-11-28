"""CrossR2G: Cross-PDK Stage-Graph Triage & Distilled RTL-to-GDS Closure."""

from . import adapters, core, frontend, models, orchestrator, pdk, rewrites, triage, verify

__version__ = "0.2.0"

__all__ = [
    "adapters",
    "core",
    "frontend",
    "models",
    "orchestrator",
    "pdk",
    "rewrites",
    "triage",
    "verify",
]
