"""Command line interface for the 2024 customer segmentation pipeline."""

from __future__ import annotations

import argparse
from pathlib import Path

from .pipeline import ROOT, predict_command, run


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("run", help="full 2024-only pipeline")
    p.add_argument("--data-dir", type=Path, default=ROOT / "data")
    p.add_argument("--output-root", type=Path, default=ROOT / "runs")
    p.add_argument("--source", choices=["raw", "intermediate", "verified"], default="raw")
    p.add_argument("--input-run", type=Path, help="previous run directory for --source verified")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--k-min", type=int, default=6)
    p.add_argument("--k-max", type=int, default=6)
    p.add_argument("--pca-variance", type=float, default=0.97,
                   help="minimum explained variance retained by PCA candidate (default: 0.97)")
    p.add_argument("--min-segment-share", type=float, default=None)
    p.add_argument("--min-segment-count", type=int, default=None,
                   help="minimum clients per segment; overrides --min-segment-share")
    p.add_argument("--min-stability-ari", type=float, default=0.75)
    p.add_argument("--silhouette-sample-size", type=int, default=2000)
    p.add_argument("--minibatch-threshold", type=int, default=50000)
    p.add_argument("--scale-weight", type=float, default=1.0)
    p.add_argument("--category-weight", type=float, default=1.0)
    p.add_argument("--regularity-weight", type=float, default=1.0)
    p.add_argument("--channel-weight", type=float, default=1.0)
    p.set_defaults(func=run)
    p = sub.add_parser("predict", help="assign segments with a fitted pipeline")
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--features", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--overwrite", action="store_true")
    p.set_defaults(func=predict_command)
    args = parser.parse_args()
    args.func(args)

