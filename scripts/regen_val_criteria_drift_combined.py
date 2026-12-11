#!/usr/bin/env python3
"""Write only the combined validation-criteria | drift figure for saved runs.

For each run directory, load ``RUN_DIR/loss_model.pckl`` and let
``regenerate_training_figures`` redraw the training figures into a
temporary directory. Only the combined file(s)
``vis_training_val_criteria_vs_drift_<tag>...png`` are then copied into
``RUN_DIR/vis_during_training`` (or ``--out-dir``). The other figures in
the run directory are not touched.

Usage:
  python scripts/regen_val_criteria_drift_combined.py RUN_DIR [RUN_DIR ...] \\
      [--sweep SWEEP_DIR] [--out-dir DIR] [--drift-norm varnorm] [--y-scale log]
"""

from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if SRC.is_dir() and str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dvae.training_history import (  # noqa: E402
    load_training_history,
    regenerate_training_figures,
)

_CRITERIA_PREFIX = "vis_training_val_criteria_"
_COMBINED_PREFIX = "vis_training_val_criteria_vs_drift_"


def _tag_from_run(run_dir: Path, history: dict):
    """Filename tag of the figures already in this run, or None.

    Reads it from ``vis_training_val_criteria_<tag>_varnorm_log.png`` (or
    the ``_log`` copy). None lets the redraw use the tag stored in the
    history, as the redraw CLI does.
    """
    vis = run_dir / "vis_during_training"
    if not vis.is_dir():
        return None
    for suffix in ("_varnorm_log.png", "_log.png", ".png"):
        found = []
        for path in sorted(vis.glob(f"{_CRITERIA_PREFIX}*{suffix}")):
            name = path.name
            if name.startswith(_COMBINED_PREFIX):
                continue
            tag = name[len(_CRITERIA_PREFIX) : -len(suffix)]
            if tag:
                found.append(tag)
        if found:
            stored = history.get("tag")
            return stored if stored in found else found[0]
    return None


def _collect_runs(run_dirs, sweep):
    ordered = []
    seen = set()
    for run in run_dirs:
        path = Path(run)
        if path.resolve() not in seen:
            seen.add(path.resolve())
            ordered.append(path)
    if sweep is not None:
        sweep = Path(sweep)
        if not sweep.is_dir():
            raise SystemExit(f"{sweep} is not a directory")
        for child in sorted(p for p in sweep.iterdir() if p.is_dir()):
            if (child / "loss_model.pckl").is_file() and child.resolve() not in seen:
                seen.add(child.resolve())
                ordered.append(child)
    return ordered


def _write_run(run_dir: Path, out_dir, drift_norm: str, y_scale: str) -> None:
    history_path = run_dir / "loss_model.pckl"
    if not history_path.is_file():
        print(f"skip {run_dir}: no loss_model.pckl")
        return
    history = load_training_history(history_path)
    tag = _tag_from_run(run_dir, history)
    with tempfile.TemporaryDirectory() as tmp:
        written = regenerate_training_figures(
            history, tmp, tag=tag, drift_norm=drift_norm, y_scale=y_scale
        )
        combined = sorted(
            Path(p) for p in written if Path(p).name.startswith(_COMBINED_PREFIX)
        )
        if not combined:
            print(f"skip {run_dir}: no drift series, so no combined figure")
            return
        dest = Path(out_dir) if out_dir is not None else run_dir / "vis_during_training"
        dest.mkdir(parents=True, exist_ok=True)
        for path in combined:
            target = dest / path.name
            shutil.copyfile(path, target)
            print(target)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Write the combined validation-criteria vs drift figure from "
            "loss_model.pckl. Does not redraw the other training figures."
        )
    )
    parser.add_argument("run_dirs", nargs="*", type=Path)
    parser.add_argument(
        "--sweep",
        type=Path,
        default=None,
        help="Process every immediate subdirectory that contains loss_model.pckl.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output directory. Default: RUN_DIR/vis_during_training.",
    )
    parser.add_argument(
        "--drift-norm", choices=("raw", "varnorm", "both"), default="varnorm"
    )
    parser.add_argument("--y-scale", choices=("log", "linear", "both"), default="log")
    args = parser.parse_args(argv)
    if not args.run_dirs and args.sweep is None:
        parser.error("pass RUN_DIR or --sweep")
    for run in _collect_runs(args.run_dirs, args.sweep):
        _write_run(run, args.out_dir, args.drift_norm, args.y_scale)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
