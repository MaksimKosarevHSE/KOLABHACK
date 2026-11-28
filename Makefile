PYTHON ?= .venv/bin/python3
DATA_DIR ?= data
RUNS_DIR ?= runs
RUN ?=
OUT ?= $(RUN)/predicted_segments.parquet
RUN_ARGS ?=
export MPLCONFIGDIR ?= /tmp/kolabhack-mpl
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 1
export MKL_NUM_THREADS := 1

.PHONY: help install run rerun predict test

help:
	@echo "make install                 Install Python dependencies into .venv"
	@echo "make run                     Build 2024 features and train k=6 from raw Parquet"
	@echo "make rerun RUN=runs/<id>     Retrain from a verified previous run"
	@echo "make predict RUN=runs/<id>   Assign segments using a saved model"
	@echo "make test                    Run the test suite"
	@echo "Optional: RUN_ARGS='--k-min 2 --k-max 20' or OUT=path/to/output.parquet"

install:
	python3 -m venv .venv
	$(PYTHON) -m pip install -r requirements.txt

run:
	$(PYTHON) -m segmentation run --source raw --data-dir "$(DATA_DIR)" --output-root "$(RUNS_DIR)" $(RUN_ARGS)

rerun:
	@test -n "$(RUN)" || { echo "Set RUN=runs/<id>" >&2; exit 2; }
	$(PYTHON) -m segmentation run --source verified --input-run "$(RUN)" --data-dir "$(DATA_DIR)" --output-root "$(RUNS_DIR)" $(RUN_ARGS)

predict:
	@test -n "$(RUN)" || { echo "Set RUN=runs/<id>" >&2; exit 2; }
	$(PYTHON) -m segmentation predict --model "$(RUN)/fitted_pipeline.joblib" --features "$(RUN)/client_features_2024.parquet" --out "$(OUT)"

test:
	$(PYTHON) -m pytest tests -q
