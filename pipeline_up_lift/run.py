"""Build, validate and publish the quarterly uplift table from raw Parquet."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def main():
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=root / "data")
    parser.add_argument("--artifacts", type=Path, default=root / "artifacts")
    args = parser.parse_args()
    args.artifacts.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "POLARS_MAX_THREADS"):
        env[variable] = "2"

    def stage(name, *arguments):
        script = Path(__file__).with_name(name + ".py")
        subprocess.run([sys.executable, script, "--data", args.data, *arguments], check=True, env=env)

    with tempfile.TemporaryDirectory(dir=args.artifacts) as temporary:
        work = Path(temporary)
        panel = work / "panel.parquet"
        output = work / "results"
        output.mkdir()
        predictions = output / "uplift_predictions.parquet"
        stage("panel", "--output", panel)
        stage("model", "--panel", panel, "--artifacts", output)
        stage("check", "--panel", panel, "--predictions", predictions)
        for report in sorted(output.iterdir()):
            if report != predictions:
                os.replace(report, args.artifacts / report.name)
        os.replace(predictions, args.artifacts / predictions.name)
    print(args.artifacts / predictions.name)


if __name__ == "__main__":
    main()
