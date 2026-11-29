"""Decoupled online stage-cutoff feature graph builder and run-bound post-route label backfiller.

Resolves Audit Round-1 (P0-3) and Round-2 (P0-2, P1-4):
1. `export_cutoff_feature_graphs(...)` (Online Pre-Route Entrypoint):
   - Operates strictly on stage-cutoff-legal artifacts (`1_2_yosys.v`, optional `2_floorplan.{odb,def}`,
     `3_place.{odb,def}`, `sdc`, `config.mk`).
   - NEVER requires or reads `4_cts*`, `5_route*`, or `6_final.spef`.
   - Stamps `run_id`, `parent_rtl_sha256`, `frozen_sdc_sha256`, and `pdk_binding.json` (actual active
     PVT corner + collateral SHA256s via `extract_run_bound_pdk_anchor`) into `<out_dir>/generated/`.
   - Produces topology/edge indices identical to offline R2G2.0 graphs and floating-point features
     consistent within numerical tolerance (`atol=rtol=1e-6`).
2. `backfill_post_route_labels(...)` (Run-ID-Bound Post-Route Backfill Entrypoint):
   - Verifies fail-closed `run_id` consensus between the pre-exported `3_place` bundle, `run_dir`,
     and `reports/*.json`.
   - When ORFS + RCX completed (`final_measurements_valid == True` and `6_final.spef` exists):
     attaches full post-route node/edge/pin labels (`y`, `y_valid_mask`) onto the preserved `3_place`
     graphs after verifying feature parity (`atol=rtol=1e-6`).
   - When DRT timed out / aborted without `6_final.spef`, OR when CTS aborted before entering Detailed
     Route (`route_state == NOT_REACHED`): NEVER invokes the SPEF-dependent four-stage builder!
     Instead, preserves the `3_place` feature graphs untouched, masks all unmeasured area/timing/parasitic
     labels (`y_valid_mask = False`), and backfills only the verified stage outcome (`route_fail=1, valid=1`
     for DRT timeout/abort vs `route_fail_valid=0` for CTS abort).
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
from typing import Any, Dict, Mapping, Sequence, Tuple

import torch
from torch_geometric.data import HeteroData

from ..data.report_outcomes import SignoffOutcomeRecord, parse_reports_directory
from ..pdk.extractor import extract_run_bound_pdk_anchor, save_sample_pdk_binding
from .workspace_paths import BoundPaths

FORBIDDEN_ONLINE_FILENAME_TOKENS = (
    "4_cts",
    "5_route",
    "6_final",
    ".spef",
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _tensors_close_with_nan(a: torch.Tensor, b: torch.Tensor, *, atol: float = 1e-6, rtol: float = 1e-6) -> bool:
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    na = torch.isnan(a)
    nb = torch.isnan(b)
    if not torch.equal(na, nb):
        return False
    return bool(torch.allclose(a[~na], b[~nb], atol=atol, rtol=rtol))


def _detect_top_module(netlist_v: Path) -> str:
    names = []
    pat = re.compile(r"^\s*module\s+\\?([A-Za-z_][\w$.\\\[\]]*)")
    with netlist_v.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            m = pat.match(line)
            if m:
                names.append(m.group(1).replace("\\", ""))
    if not names:
        raise ValueError(f"No Verilog module declaration found in {netlist_v}")
    return names[-1]


def _third_routing_pitch_um(tech_lef: Path) -> float | None:
    if not tech_lef.is_file():
        return None
    layers = []
    cur = ""
    blk: Dict[str, Any] = {}
    with tech_lef.open("r", encoding="utf-8", errors="replace") as f:
        for raw in f:
            toks = raw.replace(";", " ").split()
            if not toks:
                continue
            if toks[0] == "LAYER" and len(toks) >= 2:
                cur, blk = toks[1], {"type": "", "pitch": []}
            elif not cur:
                continue
            elif toks[0] == "TYPE" and len(toks) >= 2:
                blk["type"] = toks[1].upper()
            elif toks[0] == "PITCH":
                for t in toks[1:]:
                    try:
                        blk["pitch"].append(float(t))
                    except ValueError:
                        pass
            elif toks[0] == "END":
                if blk.get("type") == "ROUTING" and blk.get("pitch"):
                    layers.append((cur, max(blk["pitch"])))
                cur, blk = "", {}
    return layers[2][1] if len(layers) >= 3 else None


def _tap_master_patterns(def_graph_skill: Path, platform: str) -> list[str]:
    import sys
    extract_dir = def_graph_skill / "scripts" / "extract"
    if extract_dir.is_dir():
        added = str(extract_dir) not in sys.path
        if added:
            sys.path.insert(0, str(extract_dir))
        try:
            from techlib.profile import get_profile  # type: ignore
            return [str(t).upper() for t in get_profile(platform).tap_patterns]
        finally:
            if added and str(extract_dir) in sys.path:
                sys.path.remove(str(extract_dir))
    return ["TAP"]


def _load_r2g2_assembler_module(def_graph_skill: Path) -> Any:
    asm_py = def_graph_skill / "scripts" / "r2g2" / "04_assemble_heterograph.py"
    if not asm_py.is_file():
        raise FileNotFoundError(f"Missing R2G2.0 assembler script: {asm_py}")
    spec = importlib.util.spec_from_file_location("_r2g2_04_assemble", asm_py)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {asm_py}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _assert_online_cutoff_whitelist(path: Path | None, role: str, cutoff_stage: str) -> None:
    if path is None:
        return
    name_low = path.name.lower()
    for bad in FORBIDDEN_ONLINE_FILENAME_TOKENS:
        if bad in name_low:
            raise ValueError(
                f"Online cutoff whitelist violation ({cutoff_stage}): {role}={path} references post-placement artifact {bad!r}"
            )
    if cutoff_stage == "synth" and (".def" in name_low or ".odb" in name_low):
        raise ValueError(f"Online synth cutoff cannot accept physical layout artifact {role}={path}")


def _build_pinned_env(bound: BoundPaths, pins: Mapping[str, str], work_tmp_dir: Path) -> Dict[str, str]:
    orfs_root = Path(pins.get("ORFS_ROOT", str(bound.toolchain_prefix / "OpenROAD-flow-scripts")))
    env = dict(os.environ)
    for k, v in pins.items():
        env[k] = v
    extra_bin_dirs = [
        str(Path(pins[k]).parent)
        for k in ("YOSYS_EXE", "OPENROAD_EXE", "IVERILOG_EXE")
        if pins.get(k) and Path(pins[k]).is_file()
    ]
    if extra_bin_dirs:
        env["PATH"] = ":".join(extra_bin_dirs + [env.get("PATH", "")])
    env["ORFS_ROOT"] = str(orfs_root)
    env["FLOW_DIR"] = str(orfs_root / "flow")
    work_tmp_dir.mkdir(parents=True, exist_ok=True)
    env["TMPDIR"] = str(work_tmp_dir)
    env["R2G_LOCK_DIR"] = str(work_tmp_dir)
    for leak_var in ("PYTHONHOME", "PYTHONEXECUTABLE", "PYTHONNOUSERSITE"):
        env.pop(leak_var, None)
    return env


def _assemble_feature_only_heterograph(
    asm_mod: Any,
    *,
    config_path: Path,
    cfg: Dict[str, Any],
    base_path: Path,
    feature_dir: Path,
    prediction_stage: str,
    out_path: Path,
    run_id: str,
) -> HeteroData:
    """Assemble feature-only `HeteroData` using `04_assemble_heterograph.py`'s exact primitives."""
    encode_map_path, encoding_maps, _ = asm_mod.load_encode_maps(config_path, cfg)
    design = str(cfg.get("design_name") or config_path.stem)
    profile = "pre_route"

    base = torch.load(base_path, map_location="cpu", weights_only=False)
    if dict(base.cell_type_map) != encoding_maps.get("cell_type_id", {}):
        raise ValueError("base_graph.pt cell_type_map disagrees with encode_map.csv")

    tables = {
        "metadata": asm_mod.read_csv(feature_dir / "metadata.csv"),
        "gate": asm_mod.read_csv(feature_dir / "nodes_gate.csv"),
        "net": asm_mod.read_csv(feature_dir / "nodes_net.csv"),
        "io_pin": asm_mod.read_csv(feature_dir / "nodes_iopin.csv"),
        "pin": asm_mod.read_csv(feature_dir / "nodes_pin.csv"),
        "gate_pin": asm_mod.read_csv(feature_dir / "edges_gate_pin.csv"),
        "pin_net": asm_mod.read_csv(feature_dir / "edges_pin_net.csv"),
        "io_net": asm_mod.read_csv(feature_dir / "edges_iopin_net.csv"),
    }
    if len(tables["metadata"]) != 1:
        raise ValueError("metadata.csv must have exactly 1 row")
    meta_row = tables["metadata"][0]
    if meta_row.get("prediction_stage") != prediction_stage:
        raise ValueError(
            f"Feature CSV stage {meta_row.get('prediction_stage')!r} != {prediction_stage!r}"
        )

    gate_index = asm_mod.index_unique(tables["gate"], ("inst_name",), "nodes_gate.csv")
    net_index = asm_mod.index_unique(tables["net"], ("net_name",), "nodes_net.csv")
    io_index = asm_mod.index_unique(tables["io_pin"], ("iopin_name",), "nodes_iopin.csv")
    pin_index = asm_mod.index_unique(tables["pin"], ("inst_name", "pin_name"), "nodes_pin.csv")

    gate_keys = list(base.gate_names)
    net_keys = list(base.net_names)
    pin_keys = list(dict.fromkeys(zip(base.connection_inst_names, base.connection_pin_names)))
    io_keys = sorted(io_index)

    asm_mod.require_same_keys(set(gate_keys), set(gate_index), "nodes_gate.csv")
    asm_mod.require_same_keys(set(net_keys), set(net_index), "nodes_net.csv")
    asm_mod.require_same_keys(set(pin_keys), set(pin_index), "nodes_pin.csv")
    asm_mod.require_same_keys({str(x) for x in base.io_pin_names}, set(io_index), "nodes_iopin.csv")

    schemas = asm_mod.feature_schemas(profile)
    data = HeteroData()
    data["gate"].x = asm_mod.matrix(gate_keys, gate_index, schemas["gate"])
    data["net"].x = asm_mod.matrix(net_keys, net_index, schemas["net"])
    data["io_pin"].x = asm_mod.matrix(io_keys, io_index, schemas["io_pin"])
    data["pin"].x = asm_mod.matrix(pin_keys, pin_index, schemas["pin"])

    gate_map = {k: i for i, k in enumerate(gate_keys)}
    net_map = {k: i for i, k in enumerate(net_keys)}
    io_map = {k: i for i, k in enumerate(io_keys)}
    pin_map = {k: i for i, k in enumerate(pin_keys)}

    data["gate", "has", "pin"].edge_index = asm_mod.edge_tensor(
        tables["gate_pin"],
        lambda r: r["inst_name"],
        lambda r: (r["inst_name"], r["pin_name"]),
        gate_map,
        pin_map,
        "gate-has-pin",
    )
    data["gate", "has", "pin"].edge_attr = asm_mod.edge_attributes(
        tables["gate_pin"], ["cell_type_id", "pin_type_id"]
    )
    data["pin", "connects_to", "net"].edge_index = asm_mod.edge_tensor(
        tables["pin_net"],
        lambda r: (r["inst_name"], r["pin_name"]),
        lambda r: r["net_name"],
        pin_map,
        net_map,
        "pin-connects_to-net",
    )
    data["pin", "connects_to", "net"].edge_attr = asm_mod.edge_attributes(
        tables["pin_net"], ["pin_type_id", "net_type_id"]
    )
    data["io_pin", "connects_to", "net"].edge_index = asm_mod.edge_tensor(
        tables["io_net"],
        lambda r: r["iopin_name"],
        lambda r: r["net_name"],
        io_map,
        net_map,
        "io_pin-connects_to-net",
    )
    data["io_pin", "connects_to", "net"].edge_attr = asm_mod.edge_attributes(
        tables["io_net"], ["pin_direction_id", "net_type_id"]
    )

    geom_edge_index, geom_edge_attr, _, geom_stats = asm_mod.build_congestion_geom_edges(
        gate_keys,
        gate_index,
        dict(cfg),
        prediction_stage,
        asm_mod.finite_float(meta_row.get("die_left_um")),
        asm_mod.finite_float(meta_row.get("die_bottom_um")),
    )
    if bool(geom_stats["enabled"]):
        data[asm_mod.CONGESTION_GEOM_EDGE_TYPE].edge_index = geom_edge_index
        data[asm_mod.CONGESTION_GEOM_EDGE_TYPE].edge_attr = geom_edge_attr

    data["gate"].inst_name = gate_keys
    data["net"].net_name = net_keys
    data["io_pin"].iopin_name = io_keys
    data["pin"].inst_name = [k[0] for k in pin_keys]
    data["pin"].pin_name = [k[1] for k in pin_keys]

    global_columns = asm_mod.global_schema(profile)
    data.global_features = torch.tensor(
        [[asm_mod.raw_float(meta_row.get(col)) for col in global_columns]],
        dtype=torch.float32,
    )
    data.global_feature_schema = global_columns
    data.design_name = design
    data.prediction_stage = prediction_stage
    data.feature_cutoff = str(meta_row.get("feature_cutoff", ""))
    data.task_stage = prediction_stage
    data.input_stage = data.feature_cutoff
    data.topology_source = getattr(base, "topology_source", "verilog")
    data.data_contract_version = "r2g2_four_stage_hetero_pipeline_v3"
    data.online_feature_only = True
    data.run_id = run_id

    for ntype, cols in schemas.items():
        data[ntype].x_schema = [*cols, "graph_id"]
    data["gate", "has", "pin"].edge_schema = ["cell_type_id", "pin_type_id"]
    data["pin", "connects_to", "net"].edge_schema = ["pin_type_id", "net_type_id"]
    data["io_pin", "connects_to", "net"].edge_schema = ["pin_direction_id", "net_type_id"]
    if asm_mod.CONGESTION_GEOM_EDGE_TYPE in data.edge_types:
        data[asm_mod.CONGESTION_GEOM_EDGE_TYPE].edge_schema = list(asm_mod.CONGESTION_GEOM_EDGE_COLUMNS)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    asm_mod.atomic_torch_save(data, out_path)
    return data


@dataclass(frozen=True)
class OnlineCutoffBundle:
    """Feature-only R2G2.0 `HeteroData` bundle built strictly from stage-cutoff artifacts."""

    design_name: str
    platform: str
    cutoff_stage: str  # "synth" or "place"
    run_id: str
    out_dir: Path
    sample_dir: Path
    config_path: Path
    stage_graphs: Mapping[str, HeteroData]
    stage_pt_paths: Mapping[str, Path]


@dataclass(frozen=True)
class BackfillResult:
    """Result of run-ID-bound post-route label backfilling onto a stage-cutoff sample directory."""

    sample_dir: Path
    run_id: str
    label_tier: str  # "full_post_route_spef" | "cutoff_outcome_only"
    outcome: SignoffOutcomeRecord
    training_targets: Mapping[str, float]


def export_cutoff_feature_graphs(
    *,
    design_name: str,
    platform: str,
    yosys_netlist: str | Path,
    out_dir: str | Path,
    cutoff_stage: str = "place",
    run_id: str = "",
    parent_rtl_sha256: str = "",
    candidate_rtl_sha256: str = "",
    design_family: str = "",
    place_def_or_odb: str | Path | None = None,
    floorplan_def_or_odb: str | Path | None = None,
    sdc_path: str | Path | None = None,
    config_mk_path: str | Path | None = None,
    bound_paths: BoundPaths | None = None,
) -> OnlineCutoffBundle:
    """Export R2G2.0 feature-only `floorplan` (and `cts` when `cutoff_stage='place'`) graphs.

    Requires ZERO post-placement artifacts (`4_cts`, `5_route`, `6_final.spef` need not exist).
    Persists per-run `pdk_binding.json`, `constraints/`, and `metadata.json` (`run_id`) in `<out_dir>/generated`.
    """
    if cutoff_stage not in ("synth", "place"):
        raise ValueError(f"cutoff_stage must be 'synth' or 'place', got {cutoff_stage!r}")
    if cutoff_stage == "place" and place_def_or_odb is None:
        raise ValueError("cutoff_stage='place' requires `place_def_or_odb` (e.g. `3_place.odb` or `3_place.def`)")

    bound = bound_paths or BoundPaths.load()
    pins = bound.resolve_pinned_tools()
    graph_py = pins.get("R2G_GRAPH_PYTHON")
    orfs_root = Path(pins.get("ORFS_ROOT", str(bound.toolchain_prefix / "OpenROAD-flow-scripts")))
    if not graph_py or not Path(graph_py).is_file():
        raise FileNotFoundError(f"Missing R2G_GRAPH_PYTHON interpreter: {graph_py!r}")

    netlist_p = Path(yosys_netlist).resolve()
    if not netlist_p.is_file():
        raise FileNotFoundError(f"Missing post-Yosys netlist: {netlist_p}")
    place_in = Path(place_def_or_odb).resolve() if place_def_or_odb is not None else None
    fp_in = Path(floorplan_def_or_odb).resolve() if floorplan_def_or_odb is not None else None
    sdc_p = Path(sdc_path).resolve() if (sdc_path and Path(sdc_path).is_file()) else None
    cfg_mk_p = Path(config_mk_path).resolve() if (config_mk_path and Path(config_mk_path).is_file()) else None

    _assert_online_cutoff_whitelist(netlist_p, "yosys_netlist", cutoff_stage)
    _assert_online_cutoff_whitelist(place_in, "place_def_or_odb", cutoff_stage)
    _assert_online_cutoff_whitelist(fp_in, "floorplan_def_or_odb", cutoff_stage)
    _assert_online_cutoff_whitelist(sdc_p, "sdc_path", cutoff_stage)

    # Infer `run_id` from `.../RUN_xxx/results/...` when not explicitly passed
    resolved_run_id = run_id.strip()
    if not resolved_run_id:
        for cand_p in (place_in, fp_in, netlist_p):
            if cand_p is None:
                continue
            for anc in cand_p.parents:
                if anc.name.startswith("RUN_"):
                    resolved_run_id = anc.name
                    break
            if resolved_run_id:
                break
    if not resolved_run_id:
        resolved_run_id = f"ONLINE_{design_name}_{cutoff_stage}"

    out_root = Path(out_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    stage_def_dir = out_root / "stage_defs"
    stage_def_dir.mkdir(parents=True, exist_ok=True)
    env = _build_pinned_env(bound, pins, out_root / "_tmp")

    def _run(cmd: Sequence[str], what: str) -> str:
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"{what} failed (rc={proc.returncode}):\n{(proc.stderr or proc.stdout)[-2500:]}")
        return proc.stdout

    # 1. Resolve platform LIB_FILES & LEF via def-graph's shared resolver
    resolver_sh = bound.def_graph_skill / "scripts" / "flow" / "resolve_platform_paths.sh"
    res_out = _run(["bash", str(resolver_sh), str(cfg_mk_p or ""), platform], f"resolve_platform_paths {platform}")
    kv: Dict[str, str] = {}
    for line in res_out.splitlines():
        if "=" in line and not line.startswith(" "):
            k, _, v = line.partition("=")
            if k.strip().isupper():
                kv[k.strip()] = v.strip()

    def _split(val: str) -> list[Path]:
        return [Path(t) for t in val.split() if t.strip() and Path(t).is_file()]

    libs = list(dict.fromkeys(_split(kv.get("LIB_FILES", "")) + _split(kv.get("ADDITIONAL_LIBS", ""))))
    lefs = list(dict.fromkeys(
        _split(kv.get("TECH_LEF", "")) + _split(kv.get("SC_LEF", "")) + _split(kv.get("ADDITIONAL_LEFS", ""))
    ))
    if not libs or not lefs:
        raise ValueError(f"No valid libs/lefs resolved for {platform}: {kv}")

    # 2. Convert `.odb -> .def` ONLY for permitted stage cutoffs
    odb_to_def_py = bound.def_graph_skill / "scripts" / "extract" / "graph" / "odb_to_def.py"

    def _materialize_def(src: Path | None, target_name: str) -> Path | None:
        if src is None:
            return None
        if not src.is_file():
            raise FileNotFoundError(f"Stage artifact not found: {src}")
        if src.suffix.lower() == ".def":
            return src
        dst = stage_def_dir / target_name
        _run(
            [graph_py, str(odb_to_def_py), str(src), "--def", str(dst), "--orfs-root", str(orfs_root)],
            f"odb_to_def {src.name}",
        )
        return dst

    fp_def = _materialize_def(fp_in, "2_floorplan.def")
    place_def = _materialize_def(place_in, "3_place.def") if cutoff_stage == "place" else None

    # 3. Build `encode_map.csv`
    encode_map = out_root / "encode_map.csv"
    build_encode_py = bound.def_graph_skill / "scripts" / "stage_dataset" / "build_encode_map.py"
    enc_cmd = [graph_py, str(build_encode_py), "--platform", platform, "--out", str(encode_map)]
    for lb in libs:
        enc_cmd += ["--lib", str(lb)]
    for lf in lefs:
        enc_cmd += ["--lef", str(lf)]
    _run(enc_cmd, "build_encode_map.py")

    # 4. Write stage-cutoff-only raw manifest (ZERO 4_cts / 5_route / 6_final.spef entries!)
    top_module = _detect_top_module(netlist_p)
    manifest_path = out_root / "manifest.online_cutoff.json"
    synth_sha = _sha256_file(netlist_p)
    artifacts: Dict[str, Any] = {
        "yosys_netlist": {
            "path": os.path.relpath(netlist_p, manifest_path.parent),
            "sha256": synth_sha,
            "semantics": "post_synthesis_netlist",
        }
    }
    if fp_def is not None:
        artifacts["floorplan_def"] = {
            "path": os.path.relpath(fp_def, manifest_path.parent),
            "sha256": _sha256_file(fp_def),
            "semantics": "post_floorplan_snapshot",
        }
    if place_def is not None:
        artifacts["placement_def"] = {
            "path": os.path.relpath(place_def, manifest_path.parent),
            "sha256": _sha256_file(place_def),
            "semantics": "post_placement_snapshot",
        }
    manifest_path.write_text(
        json.dumps(
            {
                "schema": "r2g2_raw_sample_manifest_v1",
                "generator": "cross_r2g/adapters/online_stage_probe.py",
                "sample_id": design_name,
                "run_id": resolved_run_id,
                "top_module": top_module,
                "platform": platform,
                "cutoff_stage": cutoff_stage,
                "artifacts": artifacts,
            },
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )

    pitch_um = _third_routing_pitch_um(lefs[0]) or 0.14
    generated_dir = out_root / "generated"
    cfg: Dict[str, Any] = {
        "schema": "r2g2_four_stage_sample_v1",
        "design_name": design_name,
        "sample_id": design_name,
        "design_family": design_family or design_name,
        "version": f"online_{cutoff_stage}",
        "top_module": top_module,
        "platform": platform,
        "topology_source": "verilog",
        "raw_manifest": str(manifest_path),
        "encode_map": str(encode_map),
        "yosys_v": str(netlist_p),
        "lib": [str(p) for p in libs],
        "lef": [str(p) for p in lefs],
        "feature_profile": "pre_route",
        "congestion_grid_tracks": 15,
        "congestion_grid_pitch_um": pitch_um,
        "tap_master_patterns": _tap_master_patterns(bound.def_graph_skill, platform),
        "output_dir": str(generated_dir),
        "timing_enabled": False,
    }
    if fp_def is not None:
        cfg["floorplan_def"] = str(fp_def)
    if place_def is not None:
        cfg["place_def"] = str(place_def)
    if sdc_p is not None:
        cfg["sdc"] = str(sdc_p)
    if cfg_mk_p is not None:
        cfg["config_mk"] = str(cfg_mk_p)

    cfg_path = out_root / f"{design_name}.online_cutoff.json"
    cfg_path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

    # 5. Run `01_build_base_graph.py` and per-stage `02_extract_features.py`
    r2g2_dir = bound.def_graph_skill / "scripts" / "r2g2"
    _run([graph_py, str(r2g2_dir / "01_build_base_graph.py"), "--config", str(cfg_path)], "01_build_base_graph")

    target_stages: Tuple[str, ...] = ("floorplan", "cts") if cutoff_stage == "place" else ("floorplan",)
    for stg in target_stages:
        _run(
            [graph_py, str(r2g2_dir / "02_extract_features.py"), "--config", str(cfg_path), "--stage", stg],
            f"02_extract_features --stage {stg}",
        )

    # 6. Assemble feature-only `HeteroData` for each permitted stage and verify entity alignment
    asm_mod = _load_r2g2_assembler_module(bound.def_graph_skill)
    base_pt = generated_dir / "base_graph" / "base_graph.pt"
    stage_graphs: Dict[str, HeteroData] = {}
    stage_pts: Dict[str, Path] = {}
    for stg in target_stages:
        fdir = generated_dir / "stages" / stg / "features"
        opt = generated_dir / "stages" / stg / "heterograph.pt"
        stage_graphs[stg] = _assemble_feature_only_heterograph(
            asm_mod,
            config_path=cfg_path,
            cfg=cfg,
            base_path=base_pt,
            feature_dir=fdir,
            prediction_stage=stg,
            out_path=opt,
            run_id=resolved_run_id,
        )
        stage_pts[stg] = opt

    if "floorplan" in stage_graphs and "cts" in stage_graphs:
        from ..data.stage_dataset import PairedStageDataset
        PairedStageDataset._assert_canonical_alignment(
            stage_graphs["floorplan"], stage_graphs["cts"], f"{platform}:{design_name}"
        )

    # 7. Persist constraints, per-run `pdk_binding.json`, and `metadata.json` inside `generated_dir`
    c_out = generated_dir / "constraints"
    c_out.mkdir(parents=True, exist_ok=True)
    saved_cfg_mk: Path | None = None
    if cfg_mk_p is not None and cfg_mk_p.is_file():
        saved_cfg_mk = c_out / "config.mk"
        shutil.copy2(cfg_mk_p, saved_cfg_mk)
    saved_sdc: Path | None = None
    if sdc_p is not None and sdc_p.is_file():
        saved_sdc = c_out / "constraint.sdc"
        shutil.copy2(sdc_p, saved_sdc)

    pdk_anchor, pdk_binding = extract_run_bound_pdk_anchor(
        platform.lower(),
        config_mk=saved_cfg_mk or cfg_mk_p,
        def_graph_skill_dir=bound.def_graph_skill,
        orfs_root=orfs_root,
    )
    save_sample_pdk_binding(generated_dir, pdk_anchor, pdk_binding)

    meta_doc = {
        "schema": "cross_r2g.sample_metadata.v2",
        "design_name": design_name,
        "top": top_module,
        "design_family": design_family or design_name,
        "platform": platform.lower(),
        "run_id": resolved_run_id,
        "cutoff_stage": cutoff_stage,
        "parent_rtl_sha256": parent_rtl_sha256.lower(),
        "candidate_rtl_sha256": (candidate_rtl_sha256 or parent_rtl_sha256).lower(),
        "frozen_sdc_sha256": _sha256_file(saved_sdc) if saved_sdc else "",
        "config_mk_sha256": pdk_binding.config_mk_sha256,
        "synth_netlist_sha256": synth_sha,
        "backfill_state": "pending_post_route",
    }
    (generated_dir / "metadata.json").write_text(json.dumps(meta_doc, indent=2) + "\n", encoding="utf-8")

    return OnlineCutoffBundle(
        design_name=design_name,
        platform=platform.lower(),
        cutoff_stage=cutoff_stage,
        run_id=resolved_run_id,
        out_dir=out_root,
        sample_dir=generated_dir,
        config_path=cfg_path,
        stage_graphs=stage_graphs,
        stage_pt_paths=stage_pts,
    )


def _attach_cutoff_outcome_only_masks(sample_dir: Path, run_id: str) -> Dict[str, int]:
    """Attach explicit `y=NaN, y_valid_mask=False` onto preserved `floorplan`/`cts` graphs when SPEF is absent."""
    node_counts: Dict[str, int] = {}
    for stg in ("floorplan", "cts"):
        pt = sample_dir / "stages" / stg / "heterograph.pt"
        if not pt.is_file():
            raise FileNotFoundError(
                f"Cannot backfill SPEF-less outcome without preserved 3_place graph: {pt}"
            )
        g = torch.load(pt, map_location="cpu", weights_only=False)
        rec_run = str(getattr(g, "run_id", "")).strip()
        if rec_run and rec_run != run_id:
            raise ValueError(
                f"Graph run_id mismatch on {pt}: graph has {rec_run!r}, backfill run_id is {run_id!r}"
            )
        for nt in ("gate", "net", "pin", "io_pin"):
            n_rows = int(g[nt].x.shape[0])
            if stg == "floorplan":
                node_counts[f"nodes_{'iopin' if nt == 'io_pin' else nt}.csv"] = n_rows
            g[nt].y = torch.full((n_rows, 2), float("nan"), dtype=torch.float32)
            g[nt].y_valid_mask = torch.zeros((n_rows, 2), dtype=torch.bool)
        g.label_tier = "cutoff_outcome_only"
        g.backfilled_run_id = run_id
        tmp = pt.with_suffix(".pt.tmp")
        torch.save(g, tmp)
        tmp.replace(pt)
    return node_counts


def backfill_post_route_labels(
    *,
    project_dir: str | Path,
    run_dir: str | Path,
    out_dir: str | Path,
    platform: str,
    cutoff_bundle_dir: str | Path | None = None,
    expected_run_id: str | None = None,
    signoff_gate_mode: str = "warn",
    bound_paths: BoundPaths | None = None,
) -> BackfillResult:
    """Backfill post-route outcome (and SPEF node/pin labels ONLY when valid) by `run_id`.

    - Never requires `6_final.spef` on DRT timeouts, route aborts, or CTS aborts!
    - Enforces `run_id` consensus across `cutoff_bundle_dir`, `run_dir`, and `reports/*.json`.
    """
    bound = bound_paths or BoundPaths.load()
    pins = bound.resolve_pinned_tools()
    orfs_root = Path(pins.get("ORFS_ROOT", str(bound.toolchain_prefix / "OpenROAD-flow-scripts")))
    proj_p = Path(project_dir).resolve()
    run_p = Path(run_dir).resolve()
    if not run_p.is_dir():
        raise FileNotFoundError(f"Backend run_dir does not exist: {run_p}")

    actual_run_id = run_p.name
    if expected_run_id and expected_run_id.strip() != actual_run_id:
        raise ValueError(
            f"Backfill expected_run_id={expected_run_id!r} disagrees with run_dir={actual_run_id!r}"
        )

    out_root = Path(out_dir).resolve()
    if cutoff_bundle_dir is not None:
        cdir = Path(cutoff_bundle_dir).resolve()
        sample_dir = cdir / "generated" if (cdir / "generated" / "stages").is_dir() else cdir
    else:
        sample_dir = out_root / "generated"
    sample_dir.mkdir(parents=True, exist_ok=True)

    meta_path = sample_dir / "metadata.json"
    meta: Dict[str, Any] = (
        json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
    )
    recorded_run_id = str(meta.get("run_id", "")).strip()
    if recorded_run_id and recorded_run_id != actual_run_id:
        raise ValueError(
            f"run_id mismatch during post-route backfill: 3_place bundle recorded {recorded_run_id!r}, "
            f"but run_dir is {actual_run_id!r}"
        )

    env = _build_pinned_env(bound, pins, out_root / "_tmp")
    env["R2G_SIGNOFF_GATE"] = signoff_gate_mode

    # 1. Ensure `ppa.json` and `route.json` exist in `proj_p/reports` and sync all reports to `sample_dir/reports`
    proj_reports = proj_p / "reports"
    proj_reports.mkdir(parents=True, exist_ok=True)
    sl_extract = bound.signoff_loop_skill / "scripts" / "extract"
    if not (proj_reports / "ppa.json").is_file() and (sl_extract / "extract_ppa.py").is_file():
        subprocess.run(
            ["python3", str(sl_extract / "extract_ppa.py"), str(proj_p), str(proj_reports / "ppa.json")],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
            check=False,
        )
    if not (proj_reports / "route.json").is_file() and (sl_extract / "extract_route.py").is_file():
        subprocess.run(
            ["python3", str(sl_extract / "extract_route.py"), str(proj_p), str(proj_reports / "route.json")],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
            check=False,
        )

    dst_reports = sample_dir / "reports"
    dst_reports.mkdir(parents=True, exist_ok=True)
    for rpt in proj_reports.glob("*.json"):
        shutil.copy2(rpt, dst_reports / rpt.name)

    # Verify report `run_tag` / `backend_run` does not name a foreign run!
    for rpt_name in ("route.json", "drc.json", "lvs.json", "timing_check.json"):
        rp = dst_reports / rpt_name
        if not rp.is_file():
            continue
        doc = json.loads(rp.read_text(encoding="utf-8"))
        tag = str(
            doc.get("run_tag")
            or doc.get("backend_run")
            or (doc.get("provenance") or {}).get("run_tag")
            or ""
        ).strip()
        if tag and tag != actual_run_id:
            raise ValueError(
                f"Foreign report {rpt_name} attributed to {tag!r} cannot backfill run {actual_run_id!r}"
            )

    outcome = parse_reports_directory(dst_reports, run_dir=run_p)

    # 2. Check whether full SPEF-backed post-route measurements exist
    res_sub = run_p / "results" if (run_p / "results").is_dir() else run_p
    has_spef = (res_sub / "6_final.spef").is_file() or (proj_p / "rcx" / "6_final.spef").is_file()
    has_route_layout = any(
        (res_sub / fn).is_file() for fn in ("5_route.odb", "5_route.def", "6_final.def")
    )

    if outcome.final_measurements_valid and has_spef and has_route_layout:
        runner = bound.def_graph_skill / "scripts" / "flow" / "run_stage_dataset.sh"
        if not runner.is_file():
            raise FileNotFoundError(f"Missing R2G four-stage dataset runner: {runner}")

        # Ensure `<run_p>/results/6_final.spef` is staged if SPEF lives under `<proj_p>/rcx/6_final.spef`
        if not (res_sub / "6_final.spef").is_file() and (proj_p / "rcx" / "6_final.spef").is_file():
            res_sub.mkdir(parents=True, exist_ok=True)
            shutil.copy2(proj_p / "rcx" / "6_final.spef", res_sub / "6_final.spef")

        stage_work = out_root / "_full_backfill_build"
        shutil.rmtree(stage_work, ignore_errors=True)
        stage_work.mkdir(parents=True, exist_ok=True)

        cmd = [
            "bash",
            str(runner),
            str(proj_p),
            "--run-dir",
            str(run_p),
            "--out-dir",
            str(stage_work),
            "--platform",
            platform,
        ]
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env, check=False)
        if proc.returncode != 0:
            raise RuntimeError(
                f"run_stage_dataset.sh backfill failed (rc={proc.returncode}):\n{(proc.stderr or proc.stdout)[-3000:]}"
            )

        built_gen = stage_work / "generated"
        # Verify feature parity within numerical tolerance (`atol=rtol=1e-6`) against pre-exported 3_place graphs!
        for stg in ("floorplan", "cts"):
            pre_pt = sample_dir / "stages" / stg / "heterograph.pt"
            off_pt = built_gen / "stages" / stg / "heterograph.pt"
            if pre_pt.is_file():
                g_pre = torch.load(pre_pt, map_location="cpu", weights_only=False)
                g_off = torch.load(off_pt, map_location="cpu", weights_only=False)
                if not _tensors_close_with_nan(g_pre["global_features"], g_off["global_features"]):
                    raise ValueError(f"Backfill global_features diverged from 3_place cutoff graph at {stg}")
                for nt in ("gate", "net", "io_pin", "pin"):
                    if not _tensors_close_with_nan(g_pre[nt].x, g_off[nt].x):
                        raise ValueError(f"Backfill {nt}.x diverged from 3_place cutoff graph at {stg}")
                    g_pre[nt].y = g_off[nt].y
                    g_pre[nt].y_valid_mask = g_off[nt].y_valid_mask
                    if hasattr(g_off[nt], "y_schema"):
                        g_pre[nt].y_schema = g_off[nt].y_schema
                g_pre.label_tier = "full_post_route_spef"
                g_pre.backfilled_run_id = actual_run_id
                tmp = pre_pt.with_suffix(".pt.tmp")
                torch.save(g_pre, tmp)
                tmp.replace(pre_pt)
            else:
                (sample_dir / "stages" / stg).mkdir(parents=True, exist_ok=True)
                shutil.copy2(off_pt, pre_pt)

        for extra_stg in ("placement", "route"):
            src_pt = built_gen / "stages" / extra_stg / "heterograph.pt"
            if src_pt.is_file():
                dst_pt = sample_dir / "stages" / extra_stg / "heterograph.pt"
                dst_pt.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src_pt, dst_pt)

        val_src = built_gen / "four_stage.validation.json"
        if val_src.is_file():
            val_doc = json.loads(val_src.read_text(encoding="utf-8"))
            val_doc["label_tier"] = "full_post_route_spef"
            val_doc["run_id"] = actual_run_id
            (sample_dir / "four_stage.validation.json").write_text(
                json.dumps(val_doc, indent=2) + "\n", encoding="utf-8"
            )
        shutil.rmtree(stage_work, ignore_errors=True)
        label_tier = "full_post_route_spef"
    else:
        # SPEF-independent backfill for DRT timeouts, route residuals without SPEF, and CTS aborts!
        counts = _attach_cutoff_outcome_only_masks(sample_dir, actual_run_id)
        val_doc = {
            "status": "PASS",
            "label_tier": "cutoff_outcome_only",
            "run_id": actual_run_id,
            "route_state": outcome.route_state.value,
            "stages": {"floorplan": counts, "cts": counts},
        }
        (sample_dir / "four_stage.validation.json").write_text(
            json.dumps(val_doc, indent=2) + "\n", encoding="utf-8"
        )
        label_tier = "cutoff_outcome_only"

    # 3. Ensure `constraints/` and `pdk_binding.json` are present in `sample_dir`
    c_out = sample_dir / "constraints"
    c_out.mkdir(parents=True, exist_ok=True)
    for fn in ("config.mk", "constraint.sdc"):
        src_c = proj_p / "constraints" / fn
        if src_c.is_file() and not (c_out / fn).is_file():
            shutil.copy2(src_c, c_out / fn)

    if not (sample_dir / "pdk_binding.json").is_file():
        cfg_mk_use = (c_out / "config.mk") if (c_out / "config.mk").is_file() else None
        pdk_anchor, pdk_binding = extract_run_bound_pdk_anchor(
            platform.lower(),
            config_mk=cfg_mk_use,
            def_graph_skill_dir=bound.def_graph_skill,
            orfs_root=orfs_root,
        )
        save_sample_pdk_binding(sample_dir, pdk_anchor, pdk_binding)

    targets = outcome.to_training_targets()
    meta.update({
        "schema": "cross_r2g.sample_metadata.v2",
        "design_name": meta.get("design_name") or proj_p.name,
        "platform": platform.lower(),
        "run_id": actual_run_id,
        "backfill_state": "complete",
        "label_tier": label_tier,
        "route_state": outcome.route_state.value,
        "strict_verdict": outcome.strict_verdict.value,
        "training_targets": targets,
    })
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    return BackfillResult(
        sample_dir=sample_dir,
        run_id=actual_run_id,
        label_tier=label_tier,
        outcome=outcome,
        training_targets=targets,
    )
