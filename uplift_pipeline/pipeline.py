"""Run panel construction, uplift estimation and validation together."""

import argparse
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory, mkdtemp

from uplift_pipeline.handoff import prepare_inputs


ROOT = Path(__file__).resolve().parents[1]


def run_stage(module: str, *arguments: object) -> None:
    subprocess.run(
        [sys.executable, "-B", "-m", module, *map(str, arguments)],
        cwd=ROOT,
        check=True,
        env=os.environ.copy(),
    )


def run(data: Path, segmentation_run: Path, output: Path) -> Path:
    data = data.resolve()
    segmentation_run = segmentation_run.resolve()
    output = output.resolve()
    if output.exists():
        raise FileExistsError(f"Output directory already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".uplift-", dir=output.parent) as temporary:
        work = Path(temporary)
        adapted = work / "inputs"
        panel = work / "panel.parquet"
        results = work / "results"
        results.mkdir()
        prepare_inputs(data, segmentation_run, adapted)
        run_stage("uplift_pipeline.panel", "--data", adapted, "--output", panel)
        run_stage("uplift_pipeline.model", "--data", adapted, "--panel", panel,
                  "--artifacts", results)
        run_stage("uplift_pipeline.check", "--data", adapted, "--panel", panel,
                  "--predictions", results / "uplift_predictions.parquet")
        results.replace(output)
    print(f"Uplift results: {output}", flush=True)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--segmentation-run", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--runs-dir", type=Path, default=ROOT / "runs")
    args = parser.parse_args()
    if args.out is None:
        args.runs_dir.mkdir(parents=True, exist_ok=True)
        output = Path(mkdtemp(prefix="uplift-", dir=args.runs_dir)) / "results"
    else:
        output = args.out
    run(args.data, args.segmentation_run, output)


if __name__ == "__main__":
    main()
