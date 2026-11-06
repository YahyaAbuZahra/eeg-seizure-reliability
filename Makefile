# One-word commands for every pipeline step.  Run `make help`.
.PHONY: help check download verify audit audit-quick preprocess preprocess-quick explore splits train-quick train-all summarize stress-all stress-summary false-alarms explain-all compare calibrate app snapshot update revision revision-estimate revision-smoke test lint

N_JOBS ?= 32
GPU ?= 0
GPUS ?= 0 1 2 3 4
CONFIG ?= configs/train.yaml

help:
	@echo "make check             record server specs                (step 00)"
	@echo "make download          download CHB-MIT, resumable        (step 01, run in tmux)"
	@echo "make verify            verify SHA256 checksums            (step 02)"
	@echo "make audit-quick       audit chb01 + chb21 only           (step 03, smoke test)"
	@echo "make audit             audit the whole dataset            (step 03)"
	@echo "make preprocess-quick  preprocess chb01 + chb12 only      (step 04, smoke test)"
	@echo "make preprocess        preprocess everything [N_JOBS=32]  (step 04)"
	@echo "make explore           EDA figures + tables               (step 05)"
	@echo "make splits            subject-level CV splits            (step 06)"
	@echo "make train-quick       2-epoch smoke test, fold 0      (step 07) [GPU=0]"
	@echo "make train-all         5 folds in parallel            (step 07) [GPUS=\"0 1 2 3 4\"]"
	@echo "make summarize         combine folds into summary.md  (step 08)"
	@echo "make stress-all        stress tests, 5 folds in parallel (step 09-10)"
	@echo "make stress-summary    re-build stress tables + figures  (step 10)"
	@echo "make false-alarms      when / what are the false alarms  (step 11) [CONFIG]"
	@echo "make explain-all       Integrated Gradients, 5 folds     (step 12) [GPUS, CONFIG]"
	@echo "make compare           baseline vs v6 vs EEGNet table    (step 13)"
	@echo "make calibrate         temperature scaling + patient-adaptive thresholds (step 15)"
	@echo "make snapshot          compact results snapshot for the audit (step 16)"
	@echo "make app               reliability lab web app (step 14) [GPU=5]; then forward port 8000"
	@echo "make update            after unpacking a new version: tests + restart the lab [GPU=5]"
	@echo "make revision          whole revision pipeline, resumable (run in tmux) [GPUS=4,5 TUAR_DIR=]"
	@echo "make revision-estimate wall-time estimate of the revision pipeline"
	@echo "make revision-smoke    end-to-end test on synthetic data, CPU [SMOKE_DIR=]"
	@echo "make test              run unit tests"

check:
	bash scripts/00_check_server.sh

download:
	bash scripts/01_download_chbmit.sh

verify:
	bash scripts/02_verify_checksums.sh

audit-quick:
	python scripts/03_audit_dataset.py --cases chb01 chb21

audit:
	python scripts/03_audit_dataset.py

preprocess-quick:
	python scripts/04_preprocess.py --cases chb01 chb12 --n-jobs 16

preprocess:
	python scripts/04_preprocess.py --n-jobs $(N_JOBS)

explore:
	python scripts/05_explore.py

splits:
	python scripts/06_make_splits.py --k 5 --seed 42

train-quick:
	python scripts/07_train.py --config $(CONFIG) --fold 0 --gpu $(GPU) --quick

train-all:
	GPUS="$(GPUS)" CONFIG=$(CONFIG) bash scripts/07_train_all.sh

summarize:
	python scripts/08_summarize.py --config $(CONFIG)

stress-all:
	GPUS="$(GPUS)" CONFIG=$(CONFIG) bash scripts/09_stress_all.sh

stress-summary:
	python scripts/10_stress_summary.py --config $(CONFIG)

false-alarms:
	python scripts/11_false_alarms.py --config $(CONFIG)

explain-all:
	GPUS="$(GPUS)" CONFIG=$(CONFIG) bash scripts/12_explain_all.sh

RUNS ?= configs/train.yaml configs/train_cnn1d_aug.yaml configs/train_cnn1d_aug_w8.yaml configs/train_eegnet.yaml \
        configs/train_ctx_transformer.yaml
compare:
	python scripts/13_compare_runs.py --configs $(RUNS)

app:
	python scripts/14_app.py --gpu $(GPU)

calibrate:
	python scripts/15_calibration.py --configs $(RUNS)

snapshot:
	python scripts/16_snapshot.py

update:
	bash scripts/update_server.sh $(GPU)

revision:
	bash scripts/run_revision.sh

revision-estimate:
	bash scripts/run_revision.sh --estimate-only

revision-smoke:
	python scripts/dev/smoke_revision.py $${SMOKE_DIR:-/tmp/eegrel_smoke}

test:
	CUDA_VISIBLE_DEVICES="" pytest -q

lint:
	ruff check src scripts tests
