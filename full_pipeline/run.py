"""Run the cashback pipeline end to end and report the first failing stage."""

import argparse
from contextlib import contextmanager
import os
from pathlib import Path
import subprocess
import sys
from tempfile import mkdtemp
from time import perf_counter

from full_pipeline.validation import validate_artifacts


ROOT = Path(__file__).resolve().parents[1]


@contextmanager
def stage(name: str):
    start = perf_counter()
    print(f"[RUN] {name}", flush=True)
    try:
        yield
    except Exception as exc:
        print(f"[FAIL] {name}: {exc}", file=sys.stderr, flush=True)
        raise SystemExit(1) from exc
    print(f"[PASS] {name} ({perf_counter() - start:.1f}s)", flush=True)


def command(log: Path, *args: object, env: dict[str, str]) -> None:
    invocation = [sys.executable, "-B", *map(str, args)]
    with log.open("w", encoding="utf-8") as stream:
        stream.write(f"Command: {invocation!r}\n")
        stream.flush()
        result = subprocess.run(invocation, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT)
    if result.returncode:
        tail = "\n".join(log.read_text(encoding="utf-8", errors="replace").splitlines()[-25:])
        print(tail, file=sys.stderr)
        raise RuntimeError(f"exit code {result.returncode}, log: {log}")


def run(args: argparse.Namespace) -> None:
    with stage("inputs"):
        from full_pipeline.artifacts import publish_artifacts
        from uplift_pipeline.handoff import RAW_INPUTS

        for file in RAW_INPUTS:
            if not (args.data / file).is_file():
                raise FileNotFoundError(f"Missing {args.data / file}")
        args.runs_dir.mkdir(parents=True, exist_ok=True)
        job = Path(mkdtemp(prefix="e2e-", dir=args.runs_dir))
        print(f"Run directory and logs: {job}", flush=True)
        env = os.environ.copy()
        env.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                   POLARS_MAX_THREADS="2", PYTHONUNBUFFERED="1")
        env.setdefault("MPLCONFIGDIR", str(job / "matplotlib"))

    segment_root = job / "segmentation"
    with stage("segmentation pipeline"):
        command(job / "01-segmentation.log", "-m", "segmentation_pipeline", "run",
                "--source", "raw", "--data-dir", args.data, "--output-root", segment_root, env=env)
        runs = list(segment_root.glob("*/run_metrics.json"))
        if len(runs) != 1:
            raise RuntimeError(f"Expected exactly one completed segmentation run in {segment_root}")
        segmentation_run = runs[0].parent

    uplift_dir = job / "uplift"
    with stage("uplift pipeline"):
        command(job / "02-uplift.log", "-m", "uplift_pipeline", "--data", args.data,
                "--segmentation-run", segmentation_run, "--out", uplift_dir, env=env)

    final = job / "final"
    with stage("final artifact assembly"):
        command(job / "03-build-artifacts.log", "-m", "full_pipeline.artifacts",
                "--data", args.data, "--segmentation-run", segmentation_run,
                "--uplift-dir", uplift_dir, "--artifacts", final, "--objective", args.objective, env=env)
    with stage("final artifact checks"):
        validate_artifacts(args.data, final)
    with stage("publish final artifacts"):
        publish_artifacts(final, args.artifacts)
    print(f"Published {args.artifacts}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--artifacts", type=Path, default=ROOT / "artifacts")
    parser.add_argument("--runs-dir", type=Path, default=ROOT / "runs")
    parser.add_argument("--objective", choices=("uplift", "profit", "score"), default="uplift")
    checks = parser.add_mutually_exclusive_group()
    checks.add_argument("--check-only", action="store_true", help="Validate existing artifacts without training")
    checks.add_argument(
        "--check-dashboard", action="store_true", help="Validate dashboard artifacts and nominal budget from Parquet",
    )
    args = parser.parse_args()
    args.data, args.artifacts, args.runs_dir = (
        args.data.resolve(), args.artifacts.resolve(), args.runs_dir.resolve()
    )
    if args.check_only or args.check_dashboard:
        with stage("final artifact checks"):
            validate_artifacts(args.data, args.artifacts, require_submission=not args.check_dashboard)
    else:
        run(args)


if __name__ == "__main__":
    main()
