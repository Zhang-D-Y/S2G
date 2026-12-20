"""Workspace binding resolver connecting CrossR2G to the user-space r2g-env toolchain and agent-r2g."""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re
from typing import Any, Dict, Tuple


@dataclass(frozen=True)
class BoundPaths:
    repo_root: Path
    toolchain_prefix: Path
    toolchain_env_sh: Path
    agent_r2g_root: Path
    def_graph_skill: Path
    signoff_loop_skill: Path
    eda_install_skill: Path
    dataset_roots: Tuple[Path, ...]
    runs_root: Path

    @classmethod
    def load(cls, config_path: Path | None = None) -> "BoundPaths":
        repo_root = Path(__file__).resolve().parents[3]
        if config_path is None:
            local_cfg = repo_root / "configs" / "paths.local.json"
            config_path = local_cfg if local_cfg.is_file() else (repo_root / "configs" / "paths.example.json")
        raw: Dict[str, Any] = json.loads(config_path.read_text(encoding="utf-8"))
        if raw.get("schema") != "cross_r2g.paths.v2":
            raise ValueError(f"Unexpected paths schema in {config_path}: {raw.get('schema')!r}")
        return cls(
            repo_root=repo_root,
            toolchain_prefix=Path(raw["toolchain_prefix"]),
            toolchain_env_sh=Path(raw["toolchain_env_sh"]),
            agent_r2g_root=Path(raw["agent_r2g_root"]),
            def_graph_skill=Path(raw["def_graph_skill"]),
            signoff_loop_skill=Path(raw["signoff_loop_skill"]),
            eda_install_skill=Path(raw["eda_install_skill"]),
            dataset_roots=tuple(Path(p) for p in raw.get("dataset_roots", [])),
            runs_root=Path(raw["runs_root"]),
        )

    def resolve_pinned_tools(self) -> Dict[str, str]:
        """Parse `export KEY="VAL"` lines from the bootstrapped `env.sh` / `env.local.sh`."""
        env_file = self.toolchain_env_sh
        if not env_file.is_file():
            fallback = self.signoff_loop_skill / "references" / "env.local.sh"
            env_file = fallback
        if not env_file.is_file():
            return {}
        pins: Dict[str, str] = {}
        for line in env_file.read_text(encoding="utf-8", errors="replace").splitlines():
            m = re.match(r'^export\s+([A-Z0-9_]+)="?([^"]*)"?$', line.strip())
            if m:
                pins[m.group(1)] = m.group(2)
        # Prefer bundled toolchain KLayout 0.30.x over older host `/usr/bin/klayout` (0.29.x)
        bundled_kl = sorted(self.toolchain_prefix.glob("r2g-toolchain-*klayout*/klayout/klayout"))
        if bundled_kl and bundled_kl[-1].is_file():
            pins["KLAYOUT_CMD"] = str(bundled_kl[-1])
        return pins

    def check_entrypoints(self) -> Dict[str, Dict[str, Any]]:
        """Verify internal migrated assets plus external agent-r2g skill entrypoints."""
        targets = {
            "def_graph_stage_dataset": self.def_graph_skill / "scripts" / "flow" / "run_stage_dataset.sh",
            "def_graph_stage_images": self.def_graph_skill / "scripts" / "flow" / "run_stage_images.sh",
            "signoff_loop_orfs": self.signoff_loop_skill / "scripts" / "flow" / "run_orfs.sh",
            "signoff_loop_diagnose": self.signoff_loop_skill / "scripts" / "reports" / "diagnose_signoff_fix.py",
            "eda_install_bootstrap": self.eda_install_skill / "bootstrap.sh",
            "internal_instrument_tcl": self.repo_root / "assets" / "tcl" / "instrument.tcl",
            "internal_nangate45_lvs": self.repo_root / "assets" / "platforms" / "nangate45" / "nangate45_s2g.lylvs",
            "internal_alu_vocab": self.repo_root / "configs" / "alu_actions.json",
            "internal_benchmark_mul8": self.repo_root / "assets" / "benchmarks" / "mul8" / "spec.json",
            "internal_benchmark_riscv_alu32": self.repo_root / "assets" / "benchmarks" / "riscv_alu32" / "alu_ir.json",
        }
        return {
            name: {"path": str(path), "exists": path.is_file()}
            for name, path in targets.items()
        }
