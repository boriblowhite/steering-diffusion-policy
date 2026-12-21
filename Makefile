# One target per reported artifact. `make help` lists them.
PY ?= python
SEEDS ?= 0 1 2 3 4
TRAIN_SEEDS ?= 42 43 44
EVAL := configs/eval_checkpoint.yaml
STEER := configs/steer.yaml

.PHONY: help setup lint test assets table1 states fig1 sweep table2 fig2 fig3 ablation fig4 \
        convergence fig5 demo startbias nonlinear fig7 report-ko report all

help:
	@grep -E '^[a-z0-9]+:.*##' $(MAKEFILE_LIST) | sed 's/:.*## /\t/'

setup: ## virtual environment with the official repo's pinned packages (see README)
	bash scripts/setup_env.sh

lint: ## ruff
	ruff check src scripts tests

test: ## unit tests (CPU, seconds)
	pytest -q

assets: ## download the public checkpoint, its logs, the Push-T demos and the official code
	bash scripts/download_assets.sh

table1: ## Table 1: reproduce the Push-T score (public checkpoint, samplers, short training)
	for s in $(SEEDS); do \
	  $(PY) scripts/eval_checkpoint.py --config $(EVAL) --seed $$s; \
	  $(PY) scripts/eval_checkpoint.py --config $(EVAL) --seed $$s --name eval_n20 sampler.num_steps=20; \
	  $(PY) scripts/eval_checkpoint.py --config $(EVAL) --seed $$s --name eval_n20_eta0.3 sampler.num_steps=20 sampler.eta=0.3; \
	done
	$(PY) scripts/eval_official.py --config $(EVAL) --seed 0
	for s in $(TRAIN_SEEDS); do $(PY) scripts/train_short.py --config configs/train_short.yaml --seed $$s; done
	$(PY) scripts/make_figures.py --table 1

states: ## choose the bimodal evaluation states (base policy only)
	$(PY) scripts/find_states.py --config $(EVAL)

fig1: ## Fig. 1: left/right mode fractions of the base policy
	for s in $(SEEDS); do $(PY) scripts/analyze_modes.py --config $(EVAL) --seed $$s; done
	$(PY) scripts/make_figures.py --fig 1

sweep: ## all steering runs: 4 methods x 4 beta x 5 seeds
	bash scripts/run_sweep.sh

table2: ## Table 2: every steering run, mean ± std over seeds
	$(PY) scripts/make_figures.py --table 2

fig2: ## Fig. 2: measured vs predicted left-mode fraction over beta
	$(PY) scripts/make_figures.py --fig 2

fig3: ## Fig. 3: task score over beta
	$(PY) scripts/make_figures.py --fig 3

ablation: ## memoryless ablation: adjoint matching under samplers with eta = 0.1 .. 1
	$(PY) scripts/memory_diagnostic.py --config $(STEER) --seed 0
	bash scripts/run_ablation.sh

fig4: ## Fig. 4: error of adjoint matching against the memory of the sampler
	$(PY) scripts/make_figures.py --fig 4

convergence: ## adjoint matching at other learning rates and lengths (beta = 1, seed 0)
	bash scripts/run_convergence.sh

fig5: ## Fig. 5: convergence of adjoint matching
	$(PY) scripts/make_figures.py --fig 5

demo: ## beta sweep of the action distribution at one state (demo/beta_sweep.gif)
	$(PY) scripts/make_demo.py --config $(STEER)

startbias: ## base samples grouped by initial noise; Table 3 (initial-value bias, L22 Thm 3.3)
	$(PY) scripts/start_bias.py --config $(STEER) --seed 0
	$(PY) scripts/start_bias_analysis.py

nonlinear: ## quadratic reward: 5 methods x 4 beta x 5 seeds, and SMC under the linear reward
	bash scripts/run_nonlinear.sh

fig7: ## Fig. 7: distribution of the lateral offset per method (L22 slide 15 style)
	$(PY) scripts/make_figures.py --fig 7

report-ko: ## Korean working draft (xelatex)
	cd report && latexmk -xelatex -interaction=nonstopmode report_ko.tex

report: ## English report for submission (pdflatex) -> report/report.pdf
	cd report && latexmk -pdf -interaction=nonstopmode report.tex

all: table1 states fig1 sweep table2 fig2 fig3 ablation fig4 convergence fig5 demo startbias nonlinear fig7 ## everything in the report
