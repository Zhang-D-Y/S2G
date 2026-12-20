"""Discovery, validation, and leak-free splitting of R2G2.0 four-stage heterograph samples.

Resolves Audit Round-1 (P0-1, P0-2, P0-3, P1-5, P1-6) and Round-2 (P0-2, P1-3, P1-4, P1-5):
1. Uses `parse_reports_directory` (`report_outcomes.py`) to separate `NOT_REACHED` (e.g. CTS abort)
   from `TIMEOUT`/`FAIL`/`ABORT`, keeping unmeasured area/timing/parasitic labels invalid.
2. Enforces 3-way pairwise family disjointness (`train ∩ val == ∅`, `train ∩ test == ∅`,
   `val ∩ test == ∅`) in `split_leave_one_pdk_out` for BOTH Zero-Shot (`K=0`) and Few-Shot (`K>0`)
   by freezing family assignments BEFORE placing target-PDK adaptation samples into `train`.
3. Loads and cryptographically verifies per-sample `pdk_binding.json` (actual active PVT corner,
   temperature, voltage, and Liberty/LEF/RC SHA256s) on the main `PairedStageDataset` path, and
   resolves legacy samples unconditionally per `(platform, config_mk_sha256)` without any `0.20 V`
   voltage-threshold gate.
4. Binds `pool_group_id` to `(platform, parent_rtl_sha256, frozen_sdc_sha256)` so samples lacking
   verified parent RTL + frozen constraint provenance never cross-pair as rewrite candidates.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import hashlib
import json
from pathlib import Path
import random
import re
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple

import torch
from torch.utils.data import Dataset

from ..adapters.workspace_paths import BoundPaths
from ..pdk.extractor import (
    CollateralBinding,
    extract_run_bound_pdk_anchor,
    load_and_verify_sample_pdk_binding,
)
from ..pdk.normalizer import PDKAnchor, load_pdk_anchors
from ..pdk.tensor_transform import CrossPDKTensorTransform
from .report_outcomes import SignoffOutcomeRecord, is_valid_sha256, parse_reports_directory

ALL_PREDICTION_STAGES: Tuple[str, ...] = ("floorplan", "placement", "cts", "route")

_VARIANT_SUFFIX_RE = re.compile(
    r"(?:__.*|_cand\d+.*|_var\d+.*|_rewrite\d*.*|_seed\d+.*|_util\d+.*|_run\d+.*)$",
    flags=re.IGNORECASE,
)


class CrossPDKTransferRegime(str, Enum):
    UNSEEN_DESIGN_UNSEEN_PDK = "unseen_design_unseen_pdk"
    SEEN_DESIGN_UNSEEN_PDK = "seen_design_unseen_pdk"


def infer_design_family(design_name: str, top_module: str = "", explicit_family: str = "") -> str:
    """Derive canonical root design lineage for leak-free train/val/test splitting."""
    if explicit_family.strip():
        return _VARIANT_SUFFIX_RE.sub("", explicit_family.strip()).lower()
    base = _VARIANT_SUFFIX_RE.sub("", design_name.strip()).lower()
    return base or top_module.strip().lower() or "unknown_family"


def _sha256_file(path: Path | None) -> str:
    if path is None or not path.is_file():
        return ""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _hash_rtl_dir(rtl_dir: Path) -> str:
    if not rtl_dir.is_dir():
        return ""
    files = sorted(
        list(rtl_dir.rglob("*.v")) + list(rtl_dir.rglob("*.sv")),
        key=lambda p: p.name,
    )
    if not files:
        return ""
    if len(files) == 1:
        return _sha256_file(files[0])
    h = hashlib.sha256()
    for p in files:
        h.update(p.name.encode("utf-8") + b"\0")
        h.update(p.read_bytes())
        h.update(b"\0")
    return h.hexdigest()


def build_candidate_pool_key(
    *,
    platform: str,
    sample_id: str,
    sample_dir: Path,
    parent_rtl_sha256: str,
    frozen_sdc_sha256: str,
    explicit_pool_id: str = "",
) -> str:
    """Construct `pool_group_id` strictly bound to `(platform, parent_rtl_sha256, frozen_sdc_sha256)`.

    Samples missing either verified 64-hex digest are isolated into unique singleton keys so
    unrelated designs never pair in candidate-pool ranking or Top-1 regret evaluation.
    """
    plat = platform.strip().lower()
    if is_valid_sha256(parent_rtl_sha256) and is_valid_sha256(frozen_sdc_sha256):
        pr = parent_rtl_sha256.lower()[:12]
        sd = frozen_sdc_sha256.lower()[:12]
        if explicit_pool_id.strip():
            return f"{plat}:{explicit_pool_id.strip()}:rtl_{pr}:sdc_{sd}"
        return f"{plat}:rtl_{pr}:sdc_{sd}"
    dir_sig = hashlib.sha256(str(sample_dir).encode("utf-8")).hexdigest()[:10]
    return f"unverified_singleton:{sample_id}:{dir_sig}"


@dataclass(frozen=True)
class FourStageSampleRecord:
    """Metadata, signoff verdict, PDK binding pointer, and file paths for one R2G2.0 sample."""

    sample_id: str
    design_name: str
    top_module: str
    design_family: str
    platform: str
    pool_group_id: str
    parent_rtl_sha256: str
    candidate_rtl_sha256: str
    frozen_sdc_sha256: str
    label_tier: str
    sample_dir: Path
    config_mk_path: Path | None
    sdc_path: Path | None
    pdk_binding_path: Path | None
    stage_pt_paths: Mapping[str, Path]
    stage_image_paths: Mapping[str, Path]
    outcome: SignoffOutcomeRecord
    graph_targets: Mapping[str, float]
    node_counts: Mapping[str, int]
    validation_passed: bool


def discover_four_stage_samples(
    roots: Iterable[str | Path],
    *,
    require_validation_pass: bool = True,
    require_pdk_binding: bool = False,
    required_stages: Sequence[str] = ("floorplan", "cts"),
) -> List[FourStageSampleRecord]:
    """Recursively discover R2G2.0 four-stage design directories under `roots`."""
    discovered: Dict[Path, FourStageSampleRecord] = {}
    for root in roots:
        root_p = Path(root)
        if not root_p.exists():
            continue
        for fp_pt in sorted(root_p.rglob("stages/floorplan/heterograph.pt")):
            sample_dir = fp_pt.parents[2].resolve()
            if sample_dir in discovered:
                continue
            stage_pts: Dict[str, Path] = {}
            for stg in ALL_PREDICTION_STAGES:
                cand = sample_dir / "stages" / stg / "heterograph.pt"
                if cand.is_file():
                    stage_pts[stg] = cand
            if not all(req in stage_pts for req in required_stages):
                continue

            val_json_path = sample_dir / "four_stage.validation.json"
            val_ok = True
            label_tier = "full_post_route_spef"
            node_counts: Dict[str, int] = {}
            if val_json_path.is_file():
                val_data = json.loads(val_json_path.read_text(encoding="utf-8"))
                val_ok = str(val_data.get("status", "")).upper() == "PASS"
                label_tier = str(val_data.get("label_tier") or "full_post_route_spef")
                fp_info = val_data.get("stages", {}).get("floorplan", {})
                node_counts = {
                    "gate": int(fp_info.get("nodes_gate.csv", 0)),
                    "net": int(fp_info.get("nodes_net.csv", 0)),
                    "io_pin": int(fp_info.get("nodes_iopin.csv", 0)),
                    "pin": int(fp_info.get("nodes_pin.csv", 0)),
                }
            if require_validation_pass and not val_ok:
                continue

            meta_path = sample_dir / "metadata.json"
            meta: Dict[str, Any] = (
                json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
            )
            design_name = str(meta.get("design_name") or sample_dir.name)
            top_module = str(meta.get("top") or design_name)
            platform = str(meta.get("platform") or "nangate45").lower()
            family = infer_design_family(
                design_name,
                top_module=top_module,
                explicit_family=str(meta.get("design_family", "")),
            )

            cfg_mk = sample_dir / "constraints" / "config.mk"
            sdc_p = sample_dir / "constraints" / "constraint.sdc"
            pdk_bind_p = sample_dir / "pdk_binding.json"
            if require_pdk_binding and not pdk_bind_p.is_file():
                raise ValueError(f"Sample {sample_dir} lacks mandatory pdk_binding.json")
            if pdk_bind_p.is_file():
                # Verify recorded corner & SHA256 integrity eagerly on discovery
                load_and_verify_sample_pdk_binding(sample_dir, verify_on_disk_files=True)

            disk_rtl_sha = _hash_rtl_dir(sample_dir / "rtl")
            parent_rtl_sha = str(
                meta.get("parent_rtl_sha256")
                or meta.get("source_digest")
                or disk_rtl_sha
            ).strip().lower()
            cand_rtl_sha = str(
                meta.get("candidate_rtl_sha256")
                or disk_rtl_sha
                or parent_rtl_sha
            ).strip().lower()
            frozen_sdc_sha = str(
                meta.get("frozen_sdc_sha256")
                or _sha256_file(sdc_p)
            ).strip().lower()

            explicit_case_id = str(meta.get("case_id", "")).strip()
            sample_id = f"{platform}:{explicit_case_id}" if explicit_case_id else f"{platform}:{design_name}"
            pool_group_id = build_candidate_pool_key(
                platform=platform,
                sample_id=sample_id,
                sample_dir=sample_dir,
                parent_rtl_sha256=parent_rtl_sha,
                frozen_sdc_sha256=frozen_sdc_sha,
                explicit_pool_id=str(meta.get("candidate_pool_id", "")),
            )

            stage_imgs: Dict[str, Path] = {}
            for stg in ALL_PREDICTION_STAGES:
                for cand_img in (
                    sample_dir / "stage_images" / f"{stg}.pt",
                    sample_dir / "stages" / stg / "stage_image.pt",
                ):
                    if cand_img.is_file():
                        stage_imgs[stg] = cand_img
                        break

            meta_run_id = str(meta.get("run_id") or "").strip()
            co_located_run_dir = (
                (sample_dir.parent.parent / "backend" / meta_run_id)
                if meta_run_id and (sample_dir.parent.parent / "backend" / meta_run_id).is_dir()
                else None
            )
            outcome = parse_reports_directory(sample_dir / "reports", run_dir=co_located_run_dir)
            discovered[sample_dir] = FourStageSampleRecord(
                sample_id=sample_id,
                design_name=design_name,
                top_module=top_module,
                design_family=family,
                platform=platform,
                pool_group_id=pool_group_id,
                parent_rtl_sha256=parent_rtl_sha,
                candidate_rtl_sha256=cand_rtl_sha,
                frozen_sdc_sha256=frozen_sdc_sha,
                label_tier=str(meta.get("label_tier") or label_tier),
                sample_dir=sample_dir,
                config_mk_path=cfg_mk if cfg_mk.is_file() else None,
                sdc_path=sdc_p if sdc_p.is_file() else None,
                pdk_binding_path=pdk_bind_p if pdk_bind_p.is_file() else None,
                stage_pt_paths=stage_pts,
                stage_image_paths=stage_imgs,
                outcome=outcome,
                graph_targets=outcome.to_training_targets(),
                node_counts=node_counts,
                validation_passed=val_ok,
            )
    return sorted(discovered.values(), key=lambda r: (r.platform, r.design_name, str(r.sample_dir)))


def split_by_design_family(
    records: Sequence[FourStageSampleRecord],
    *,
    ratios: Tuple[float, float, float] = (0.6, 0.2, 0.2),
    seed: int = 42,
) -> Dict[str, List[FourStageSampleRecord]]:
    """Group-isolated train/val/test split where every `design_family` stays in one split."""
    if len(ratios) != 3 or any(r < 0 for r in ratios) or sum(ratios) <= 0:
        raise ValueError(f"Invalid split ratios: {ratios}")
    total_r = sum(ratios)
    norm_r = (ratios[0] / total_r, ratios[1] / total_r, ratios[2] / total_r)

    by_family: Dict[str, List[FourStageSampleRecord]] = {}
    for rec in records:
        by_family.setdefault(rec.design_family, []).append(rec)

    families = sorted(by_family.keys())
    rng = random.Random(seed)
    rng.shuffle(families)

    n_fam = len(families)
    if n_fam >= 3:
        n_val = max(1, int(round(n_fam * norm_r[1]))) if norm_r[1] > 0 else 0
        n_test = max(1, int(round(n_fam * norm_r[2]))) if norm_r[2] > 0 else 0
        while n_val + n_test >= n_fam:
            if n_val >= n_test and n_val > 1:
                n_val -= 1
            elif n_test > 1:
                n_test -= 1
            else:
                break
        n_train = n_fam - n_val - n_test
    elif n_fam == 2:
        if norm_r[2] > 0:
            n_train, n_val, n_test = 1, 0, 1
        elif norm_r[1] > 0:
            n_train, n_val, n_test = 1, 1, 0
        else:
            n_train, n_val, n_test = 2, 0, 0
    else:
        n_train, n_val, n_test = n_fam, 0, 0

    train_fams = set(families[:n_train])
    val_fams = set(families[n_train : n_train + n_val])
    test_fams = set(families[n_train + n_val :])

    assert not (train_fams & val_fams) and not (train_fams & test_fams) and not (val_fams & test_fams)
    return {
        "train": [r for f in families if f in train_fams for r in by_family[f]],
        "val": [r for f in families if f in val_fams for r in by_family[f]],
        "test": [r for f in families if f in test_fams for r in by_family[f]],
    }


def split_leave_one_pdk_out(
    records: Sequence[FourStageSampleRecord],
    held_out_platform: str,
    *,
    regime: CrossPDKTransferRegime | str = CrossPDKTransferRegime.UNSEEN_DESIGN_UNSEEN_PDK,
    few_shot_k_families: int = 0,
    target_test_family_fraction: float = 0.30,
    val_ratio_source: float = 0.2,
    seed: int = 42,
) -> Dict[str, List[FourStageSampleRecord]]:
    """Fail-closed Leave-One-PDK-Out split with 3-way pairwise family isolation across train/val/test.

    - Freezes `(train_fams, val_fams, test_fams)` BEFORE placing target-PDK `few_shot_k_families`
      adaptation samples into `train`, guaranteeing `train_fams ∩ val_fams == ∅` for all `K >= 0`.
    - Under `UNSEEN_DESIGN_UNSEEN_PDK` (default): enforces ALL THREE pairwise intersections empty:
      `train_fams ∩ val_fams == ∅`, `train_fams ∩ test_fams == ∅`, `val_fams ∩ test_fams == ∅`.
    - Under `SEEN_DESIGN_UNSEEN_PDK`: permits source-PDK circuits to reappear on `target_pdk` in
      `test`, while STILL keeping `train_fams ∩ val_fams == ∅` and `adapt_fams ∩ (val_fams | test_fams) == ∅`.
    """
    reg = CrossPDKTransferRegime(regime)
    target_pdk = held_out_platform.strip().lower()
    target_recs = [r for r in records if r.platform == target_pdk]
    source_recs = [r for r in records if r.platform != target_pdk]

    if not target_recs:
        raise ValueError(
            f"Leave-One-PDK-Out invalid: 0 samples found for held_out_platform={target_pdk!r}. "
            f"Available platforms: {sorted({r.platform for r in records})}"
        )
    if not source_recs:
        raise ValueError(
            f"Leave-One-PDK-Out invalid: 0 source-PDK samples remain after holding out {target_pdk!r}."
        )

    target_by_fam: Dict[str, List[FourStageSampleRecord]] = {}
    for r in target_recs:
        target_by_fam.setdefault(r.design_family, []).append(r)

    rng = random.Random(seed)
    target_fams = sorted(target_by_fam.keys())
    rng.shuffle(target_fams)

    if few_shot_k_families < 0:
        raise ValueError(f"few_shot_k_families must be >= 0, got {few_shot_k_families}")
    if few_shot_k_families >= len(target_fams):
        raise ValueError(
            f"few_shot_k_families={few_shot_k_families} leaves 0 target families for evaluation "
            f"(target {target_pdk!r} has {len(target_fams)} families)."
        )

    # 1. Freeze `adapt_fams` strictly into `train` (excluded from BOTH `val` and `test`!)
    adapt_fams = set(target_fams[:few_shot_k_families])
    candidate_eval_fams = target_fams[few_shot_k_families:]

    if reg == CrossPDKTransferRegime.UNSEEN_DESIGN_UNSEEN_PDK:
        source_fams = {r.design_family for r in source_recs}
        avail_source_non_adapt = source_fams - adapt_fams
        disjoint_source_fams = avail_source_non_adapt - set(candidate_eval_fams)
        if disjoint_source_fams:
            eval_target_fams = set(candidate_eval_fams)
        else:
            if len(candidate_eval_fams) < 2 and not adapt_fams:
                raise ValueError(
                    f"Cannot construct disjoint UNSEEN_DESIGN_UNSEEN_PDK split: only {len(candidate_eval_fams)} "
                    "design family exists across source and target PDKs."
                )
            reserve_non_test = 1 if len(candidate_eval_fams) >= 2 else 0
            max_eval = max(1, len(candidate_eval_fams) - reserve_non_test)
            n_eval = max(1, min(max_eval, int(round(len(candidate_eval_fams) * target_test_family_fraction))))
            eval_target_fams = set(candidate_eval_fams[:n_eval])

        # Source samples in `adapt_fams` are locked to `train`; only `source - eval_target_fams - adapt_fams`
        # can participate in the `train / val` split!
        adapt_source_recs = [r for r in source_recs if r.design_family in adapt_fams]
        splittable_source = [
            r for r in source_recs if r.design_family not in eval_target_fams and r.design_family not in adapt_fams
        ]
    else:
        eval_target_fams = set(candidate_eval_fams)
        adapt_source_recs = [r for r in source_recs if r.design_family in adapt_fams]
        splittable_source = [r for r in source_recs if r.design_family not in adapt_fams]

    src_splits = (
        split_by_design_family(
            splittable_source,
            ratios=(1.0 - val_ratio_source, val_ratio_source, 0.0),
            seed=seed,
        )
        if splittable_source
        else {"train": [], "val": [], "test": []}
    )
    adapt_target_recs = [r for f in sorted(adapt_fams) for r in target_by_fam[f]]
    train_out = src_splits["train"] + adapt_source_recs + adapt_target_recs
    val_out = src_splits["val"]
    test_out = [r for f in sorted(eval_target_fams) for r in target_by_fam[f]]

    if not train_out or not test_out:
        raise ValueError(
            f"Leave-One-PDK-Out produced empty split (train={len(train_out)}, test={len(test_out)}) "
            f"for held_out_platform={target_pdk!r}, regime={reg.value!r}."
        )

    train_fams = {r.design_family for r in train_out}
    val_fams = {r.design_family for r in val_out}
    test_fams = {r.design_family for r in test_out}

    if train_fams & val_fams:
        raise AssertionError(f"Lineage leakage between train and val splits: {sorted(train_fams & val_fams)}")

    if reg == CrossPDKTransferRegime.UNSEEN_DESIGN_UNSEEN_PDK:
        if train_fams & test_fams:
            raise AssertionError(f"Lineage leakage between train and test splits: {sorted(train_fams & test_fams)}")
        if val_fams & test_fams:
            raise AssertionError(f"Lineage leakage between val and test splits: {sorted(val_fams & test_fams)}")
    else:
        if adapt_fams & (val_fams | test_fams):
            raise AssertionError(
                f"Target-PDK adaptation families leaked into val/test: {sorted(adapt_fams & (val_fams | test_fams))}"
            )

    return {
        "train": train_out,
        "val": val_out,
        "test": test_out,
    }


class PairedStageDataset(Dataset):
    """Loads aligned `(student=floorplan, teacher=cts)` Cross-PDK transformed HeteroData pairs."""

    def __init__(
        self,
        records: Sequence[FourStageSampleRecord],
        *,
        student_stage: str = "floorplan",
        teacher_stage: str = "cts",
        anchors: Mapping[str, PDKAnchor] | None = None,
        transform_mode: str = "physics_dedim",
        cache_in_memory: bool = True,
        verify_entity_alignment: bool = True,
        require_pdk_binding: bool = False,
        verify_pdk_collateral_files: bool = True,
        use_static_anchors_only: bool = False,
    ) -> None:
        self.records = list(records)
        self.student_stage = student_stage
        self.teacher_stage = teacher_stage
        self.anchors = dict(anchors or load_pdk_anchors())
        self.transform_mode = transform_mode
        self.cache_in_memory = cache_in_memory
        self.verify_entity_alignment = verify_entity_alignment
        self.require_pdk_binding = require_pdk_binding
        self.verify_pdk_collateral_files = verify_pdk_collateral_files
        self.use_static_anchors_only = use_static_anchors_only
        self._cache: Dict[int, Dict[str, Any]] = {}
        self._run_binding_cache: Dict[Tuple[str, str], Tuple[PDKAnchor, CollateralBinding]] = {}

    def __len__(self) -> int:
        return len(self.records)

    def _resolve_anchor_for_sample(self, rec: FourStageSampleRecord) -> Tuple[PDKAnchor, CollateralBinding | None]:
        """Verify per-sample `pdk_binding.json` or resolve exact per-run corner from `config.mk`."""
        if rec.pdk_binding_path is not None and rec.pdk_binding_path.is_file():
            anchor, binding = load_and_verify_sample_pdk_binding(
                rec.sample_dir,
                verify_on_disk_files=self.verify_pdk_collateral_files,
            )
            return anchor, binding

        if self.require_pdk_binding:
            raise ValueError(
                f"Sample {rec.sample_id} ({rec.sample_dir}) lacks mandatory `pdk_binding.json`"
            )

        if self.use_static_anchors_only:
            if rec.platform not in self.anchors:
                raise KeyError(f"Missing PDKAnchor for platform {rec.platform!r} (sample {rec.sample_id})")
            return self.anchors[rec.platform], None

        # Unconditionally resolve per-(platform, config_mk_sha256) via ORFS Make (NO 0.20V threshold!)
        cfg_sha = _sha256_file(rec.config_mk_path) if rec.config_mk_path else "default_orfs_corner"
        cache_key = (rec.platform, cfg_sha)
        if cache_key not in self._run_binding_cache:
            bound = BoundPaths.load()
            pins = bound.resolve_pinned_tools()
            orfs_root = Path(pins.get("ORFS_ROOT", str(bound.toolchain_prefix / "OpenROAD-flow-scripts")))
            run_anchor, run_binding = extract_run_bound_pdk_anchor(
                rec.platform,
                config_mk=rec.config_mk_path,
                def_graph_skill_dir=bound.def_graph_skill,
                orfs_root=orfs_root,
            )
            self._run_binding_cache[cache_key] = (run_anchor, run_binding)
        return self._run_binding_cache[cache_key]

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        if self.cache_in_memory and idx in self._cache:
            return self._cache[idx]

        rec = self.records[idx]
        raw_s = torch.load(rec.stage_pt_paths[self.student_stage], map_location="cpu", weights_only=False)
        raw_t = torch.load(rec.stage_pt_paths[self.teacher_stage], map_location="cpu", weights_only=False)

        if self.verify_entity_alignment:
            self._assert_canonical_alignment(raw_s, raw_t, rec.sample_id)

        anchor, collateral_binding = self._resolve_anchor_for_sample(rec)

        tf_student = CrossPDKTensorTransform(
            anchor,
            expected_stage=self.student_stage,
            include_spatial_edges=False,
            mode=self.transform_mode,
        )
        tf_teacher = CrossPDKTensorTransform(
            anchor,
            expected_stage=self.teacher_stage,
            include_spatial_edges=True,
            mode=self.transform_mode,
        )

        g_student = tf_student(raw_s, graph_targets=rec.graph_targets)
        g_teacher = tf_teacher(raw_t, graph_targets=rec.graph_targets)

        item: Dict[str, Any] = {
            "sample_id": rec.sample_id,
            "design_name": rec.design_name,
            "design_family": rec.design_family,
            "platform": rec.platform,
            "pool_group_id": rec.pool_group_id,
            "parent_rtl_sha256": rec.parent_rtl_sha256,
            "candidate_rtl_sha256": rec.candidate_rtl_sha256,
            "strict_verdict": rec.outcome.strict_verdict.value,
            "synth_area_ge": float(g_student["synth_area_ge"].item()),
            "pdk_anchor": anchor,
            "collateral_binding": collateral_binding,
            "student": g_student,
            "teacher": g_teacher,
        }
        if self.teacher_stage in rec.stage_image_paths:
            img_obj = torch.load(rec.stage_image_paths[self.teacher_stage], map_location="cpu", weights_only=False)
            if isinstance(img_obj, torch.Tensor):
                item["teacher_image"] = img_obj.to(torch.float32)
            elif isinstance(img_obj, dict) and "image" in img_obj:
                item["teacher_image"] = img_obj["image"].to(torch.float32)

        if self.cache_in_memory:
            self._cache[idx] = item
        return item

    @staticmethod
    def _assert_canonical_alignment(raw_s: Any, raw_t: Any, sample_id: str) -> None:
        """Fail-closed entity identity alignment across all 4 node stores (NEVER falls back to count check)."""
        simple_checks = (
            ("gate", "inst_name"),
            ("net", "net_name"),
            ("io_pin", "iopin_name"),
        )
        for nt, attr in simple_checks:
            n_s = int(raw_s[nt].x.shape[0])
            n_t = int(raw_t[nt].x.shape[0])
            if n_s != n_t:
                raise AssertionError(f"Node count mismatch on {sample_id} [{nt}]: {n_s} vs {n_t}")
            names_s = getattr(raw_s[nt], attr, None)
            names_t = getattr(raw_t[nt], attr, None)
            if names_s is None or names_t is None:
                raise AssertionError(
                    f"Missing mandatory canonical identity attribute `{nt}.{attr}` on {sample_id}"
                )
            if len(names_s) != n_s or len(names_t) != n_t or list(names_s) != list(names_t):
                raise AssertionError(f"Canonical entity order mismatch on {sample_id} [{nt}.{attr}]")

        # Pin store uniquely identified by `(inst_name, pin_name)` pair
        np_s = int(raw_s["pin"].x.shape[0])
        np_t = int(raw_t["pin"].x.shape[0])
        if np_s != np_t:
            raise AssertionError(f"Node count mismatch on {sample_id} [pin]: {np_s} vs {np_t}")
        p_inst_s = getattr(raw_s["pin"], "inst_name", None)
        p_name_s = getattr(raw_s["pin"], "pin_name", None)
        p_inst_t = getattr(raw_t["pin"], "inst_name", None)
        p_name_t = getattr(raw_t["pin"], "pin_name", None)
        if any(x is None for x in (p_inst_s, p_name_s, p_inst_t, p_name_t)):
            raise AssertionError(
                f"Missing mandatory canonical pin identity `(inst_name, pin_name)` on {sample_id}"
            )
        keys_s = list(zip(p_inst_s, p_name_s))
        keys_t = list(zip(p_inst_t, p_name_t))
        if len(keys_s) != np_s or len(keys_t) != np_t or keys_s != keys_t:
            raise AssertionError(f"Canonical pin `(inst_name, pin_name)` order mismatch on {sample_id}")
