# Steering a Diffusion Policy with Adjoint Matching

**Do reward-tilted actions keep their modes?**

> Final project for **Topics in Signal Processing: Generative Diffusion Models (ECE 430.758)**,
> Seoul National University, Fall 2026. It reproduces
> [Diffusion Policy](https://arxiv.org/abs/2303.04137) on Push-T and extends it with reward
> alignment. Report: [`report/report.pdf`](report/report.pdf).

[![CI](https://github.com/boriblowhite/steering-diffusion-policy/actions/workflows/ci.yml/badge.svg)](https://github.com/boriblowhite/steering-diffusion-policy/actions/workflows/ci.yml)
![Python 3.10](https://img.shields.io/badge/python-3.10-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

A Diffusion Policy trained on Push-T learns both ways of approaching the block, from the left
and from the right. This project puts a reward that prefers one side into that policy and
measures whether the two modes are re-weighted **by exactly the amount the theory predicts**,
for adjoint matching and for four alternatives (adjoint matching without the memoryless
sampler, gradient guidance, best-of-N, SMC).

<p align="center"><img src="figures/fig2_left_fraction_vs_beta.png" width="560"></p>
<p align="center"><em>Share of action chunks that pass the block on the left after steering,
against the prediction of p* (dashed). Four bimodal Push-T states, mean ± std over 5 seeds.</em></p>

## The question

Reward fine-tuning of a diffusion model targets the tilted distribution

$$p^*(a \mid o) \;\propto\; p_{\text{base}}(a \mid o)\, e^{\,r(a)/\beta}.$$

If the base policy is a mixture of a left mode and a right mode with weights $w_k$, the tilted
policy is again a mixture, with weights

$$w_k^* \;=\; \frac{w_k\, \mathbb{E}_k\!\left[e^{\,r/\beta}\right]}{\sum_j w_j\, \mathbb{E}_j\!\left[e^{\,r/\beta}\right]}.$$

Everything on the right-hand side can be estimated from samples of the base policy, because the
reward here is a closed-form function of the action chunk and not a learned model. So Push-T
gives a setting where the *correct* answer for the mode ratio is known, and a steering method
can be checked against it rather than against task success alone.

Adjoint matching ([Domingo-Enrich et al., 2025](https://arxiv.org/abs/2409.08861)) is
guaranteed to reach $p^*$ when the sampler is memoryless. The experiments ask whether that
guarantee is visible in action space, and how far the ratio moves away from $w_k^*$ when the
guarantee is dropped.

**Mode and reward.** With $p_0$ the end-effector position and $c$ the block centre at the time
of the observation, the *lateral offset* $m$ of an action chunk is its mean signed distance
(pixels) from the line $p_0 \to c$, positive on the left. A chunk is *left* if $m > 10$,
*right* if $m < -10$, otherwise *none*. The reward is $r = m / 75$.

| Method | Trains the policy | Expected to match $w_k^*$ |
|---|---|---|
| Adjoint matching, memoryless sampler ($\eta = 1$) | yes | yes |
| Adjoint matching, sampler with memory ($\eta = 0.3$) | yes | no (ablation) |
| Gradient guidance on the denoised estimate | no | no |
| Best-of-N ($N = 16$) | no | no |
| SMC / Feynman–Kac steering, 16 particles (added after the linear results) | no | no |

## Results

Every number below is produced by the code in this repository and stored under `results/`;
all tables, with every seed count, are in [`docs/RESULTS_TABLES.md`](docs/RESULTS_TABLES.md).

### Reproduction

[Diffusion Policy](https://arxiv.org/abs/2303.04137) (Chi et al., 2023), state-based CNN
policy on Push-T. Score is the benchmark's metric: the maximum target coverage of an episode,
divided by 0.95 and clipped to 1, averaged over the 50 test episodes.

| Policy / evaluation | Score |
|---|---|
| Authors' training logs, 3 runs: best checkpoint / mean of last 10 evaluations | 0.946 ± 0.031 / 0.904 ± 0.016 |
| Public checkpoint, official `eval.py` (deterministic, one value) | 0.909 |
| Public checkpoint, our rollout code, DDPM 100 steps, 5 sampling seeds | 0.924 ± 0.023 |
| Public checkpoint, 20 strided steps, $\eta = 1$ (the extension's sampler), 5 seeds | 0.896 ± 0.003 |
| Ours, trained 500 epochs with the official code, 3 seeds: best / mean of last 5 evaluations | 0.950 ± 0.008 / 0.921 ± 0.015 |
| Authors' logs at the same 500 epochs, 3 runs: best / mean of last 5 evaluations | 0.933 ± 0.037 / 0.914 ± 0.036 |

The value in the checkpoint's file name, 0.969, is the best of the evaluations made every 50
epochs during training; re-evaluating the same weights gives 0.91 to 0.95.

**Both modes are learned, and a rollout commits to one** (Fig. 1). At four initial states
where the policy is bimodal, action chunks split 44% left / 55% right / 1% neither, and in
closed loop 95.5% ± 1.2% of rollouts stay on the side of their first chunk.

<p align="center"><img src="figures/fig1_mode_fractions.png" width="640"></p>

### Extension

Left-mode share after steering, averaged over the four states (base policy: 0.44).
"Recovered" is (measured − base) / (predicted − base).

| $\beta$ | Predicted by $p^*$ | AM, memoryless | AM, $\eta = 0.3$ | Gradient guidance | Best-of-16 |
|---|---|---|---|---|---|
| 4 | 0.549 | 0.528 ± 0.008 | 0.462 ± 0.006 | 0.554 ± 0.005 | 0.999 ± 0.001 |
| 2 | 0.653 | 0.614 ± 0.008 | 0.486 ± 0.006 | 0.658 ± 0.003 | 0.999 ± 0.001 |
| 1 | 0.818 | 0.761 ± 0.003 | 0.534 ± 0.006 | 0.824 ± 0.002 | 0.999 ± 0.001 |
| 0.5 | 0.961 | 0.919 ± 0.008 | 0.632 ± 0.007 | 0.972 ± 0.003 | 0.999 ± 0.001 |
| Recovered | 1 | 0.81 – 0.92 | 0.21 – 0.37 | 1.01 – 1.05 | 1.07 – 5.13 |
| Task score (base 0.896) | | 0.89 – 0.91 | 0.88 – 0.89 | 0.88 – 0.90 | 0.84 |

What the numbers say:

- **Both modes survive and the ratio moves with $\beta$ in the predicted direction** for
  memoryless adjoint matching, but it stops short of $p^*$: 81% to 92% of the predicted shift.
  The shortfall does not go away with a lower learning rate, more iterations, no gradient
  clipping or 50 sampler steps instead of 20 (Fig. 5, Table 4), and we do not have an
  explanation for it.
- **Without the memoryless sampler the re-weighting largely disappears**: 21% to 37% of the
  predicted shift at $\eta = 0.3$. Across $\eta$ the recovered share falls as the initial noise
  decides more of the mode (Fig. 4): 0.85, 0.79, 0.58, 0.25, 0.03 for $\eta$ = 1, 0.7, 0.5,
  0.3, 0.1.
- **Gradient guidance matched the mode ratio, against our hypothesis**: within 0.01 on
  average over the states, and within 0.02 to 0.03 at each state (adjoint matching: 0.02 to
  0.06). It overshoots the mean reward (1.04 against 0.94 at $\beta = 0.5$), so it is not
  sampling $p^*$, but its error is inside the modes and not in their weights. The reward is
  linear, which may be the favourable case for guidance; no other reward was tried.
- **Best-of-N has no temperature**: with $N = 16$ nearly every chunk is on the left, whatever
  $\beta$ is, and it shows the clearest drop in task score (0.844 ± 0.015 against 0.896).

| Figure | Shows | Command |
|---|---|---|
| Fig. 1 | Mode shares of the base policy, chunks and rollouts | `make fig1` |
| Fig. 2 | Measured against predicted left-mode share, 4 methods | `make sweep fig2` |
| Fig. 3 | Task score after steering | `make fig3` |
| Fig. 4 | Memoryless ablation over $\eta$ | `make ablation fig4` |
| Fig. 5 | Adjoint matching against its learning rate | `make convergence fig5` |
| Fig. 6, demo | Action chunks at one state as $\beta$ is lowered | `make demo` |

<p align="center"><img src="demo/beta_sweep.gif" width="380"></p>

**[Live β slider](https://boriblowhite.github.io/steering-diffusion-policy/demo/beta_slider.html)**
(the GIF above shows the same five frames, 0.5 s each; `demo/beta_slider.html` also opens
locally in a browser).

How to read it: each line is one action chunk, the next 16 end-effector positions the policy
plans at this state (300 samples per frame). **Green** is the target pose of the T block,
**grey** the block now, the **blue dot** the end-effector. **Blue** chunks pass the block on
the left (seen from the end-effector looking at the block), **orange** on the right. The
block does not move because these are plans sampled at one fixed state, not an executed
rollout. The reward prefers the left side; lowering β strengthens the tilt, and each title
compares the measured left share with the share $p^*$ predicts.

## Reproduce

```bash
git clone https://github.com/boriblowhite/steering-diffusion-policy
cd steering-diffusion-policy
make assets     # public checkpoint, its logs, Push-T demonstrations, the official code
make setup      # .venv with the official code's pinned packages (Python 3.10)
source .venv/bin/activate
make all        # every table and figure in the report
```

One command per artifact (GPU-hours measured on one RTX A6000):

| Artifact | Command | Compute |
|---|---|---|
| Table 1 | `make table1` | 0.2 GPU-h evaluation, 1.2 GPU-h for the three 500-epoch trainings |
| Evaluation states | `make states` | 4 minutes |
| Fig. 1 | `make fig1` | 10 minutes |
| Steering runs (4 methods × 4 β × 5 seeds) | `make sweep` | 4.5 GPU-h: 7 minutes per adjoint-matching run, 1 minute per training-free run |
| Table 2, Fig. 2, Fig. 3 | `make table2 fig2 fig3` | seconds, from stored metrics |
| Fig. 4 | `make ablation fig4` | 1 GPU-h |
| Fig. 5 | `make convergence fig5` | 2 GPU-h |
| Demo | `make demo` | 1 minute, needs the fine-tuned weights of the sweep |
| Initial-value bias of samplers with memory | `make startbias` | 5 minutes |
| Quadratic reward (5 methods × 4 β × 5 seeds) and SMC under the linear reward | `make nonlinear` | 7.5 GPU-h |
| Fig. 7 | `make fig7` | seconds, from stored metrics |

`make table1` must run before `make sweep`: fine-tuning draws observations from the rollouts
it stores. A single run, with any config value overridden on the command line:

```bash
python scripts/steer.py --config configs/steer.yaml --method am_memoryless --beta 1 --seed 0 \
    adjoint_matching.iterations=200
```

Each run writes `metrics.json` next to the `config.yaml` that produced it and a `meta.json`
with the command line:

```
results/steer/am_memoryless/beta=1/seed=0/{metrics.json, config.yaml, meta.json, train_log.json}
```

The metrics files are committed, so the figures can be rebuilt without a GPU
(`pip install -e . && python scripts/make_figures.py --fig 2`). Fine-tuned weights
(`model.pt`, 260 MB per run) are not committed.

## Layout

```
configs/            one YAML per experiment
scripts/            one entry point per experiment, plus make_figures.py
src/steerdp/
  envs.py           rollouts in the official Push-T environment
  policy.py         loading the pretrained policy; a sampler that exposes each step's mean
  modes.py          left / right / none from the lateral offset
  reward.py         the analytic side-preference reward
  theory.py         predicted mode weights under p*
  steering/         adjoint matching (memoryless and not), guidance, best-of-N
  results.py        run directories, metrics, mean ± std over seeds
  plotting.py       figures and tables from stored metrics
tests/              unit tests; CI runs them on every push
results/            metrics and configs of every reported run
figures/            generated figures
docs/               result tables
report/             the 4-page report
third_party/        the official Diffusion Policy code (cloned by `make assets`, not committed)
```

## Limitations

- **Adjoint matching depends on its learning rate.** The left share keeps rising with the
  learning rate (0.75 at 5e-6, 0.97 at 4e-4, prediction 0.82), so the rate cannot be picked
  by agreement with the prediction. The reported runs use 1e-5, chosen by a criterion that
  does not see the prediction: the path-space KL to the optimal control, which adjoint
  matching minimises (0.13 nats at 1e-5, 0.80 at 1e-4). The runs are in
  `results/convergence/`.
- **The remaining gap of memoryless adjoint matching is unexplained.** One 50-step run did not
  shrink it; 100 steps, the checkpoint's own sampler, was not tried.
- **The ablation at small $\eta$ is partly confounded by optimisation quality.** With the
  same learning rate the path-space KL is much larger at small $\eta$ (0.97 at $\eta = 0.3$,
  5.3 at $\eta = 0.1$). At $\eta = 0.3$ this was checked: learning rates of 3e-6 and 1e-6
  lower the KL to a floor of about 0.58 and leave the left share at 0.53, so there the
  shortfall is not an optimisation artefact. At $\eta = 0.1$ it was not checked.
- **Four states, two rewards.** The mode ratio is measured at four initial states selected for
  being bimodal (23 of 400 random states have both modes above 20%), with a linear reward and
  a quadratic one. The quadratic reward and SMC were added after seeing the linear results.
  The result for gradient guidance in particular should not be read beyond that.
- **The mode rule has a threshold** (10 px). At these states 1% to 2% of chunks fall under it.
- **State-based policy only.** The image-based policy was not used.
- **Baselines.** LSTM-GMM, IBC and BET were not run; what the paper says about their modes is
  not checked here.
- **Compute.** 21.2 GPU-hours in total against a budget of about 10.

  | Use | GPU-h |
  |---|---|
  | Reproduction: checkpoint evaluation, mode analysis, three 500-epoch trainings | 1.5 |
  | Linear-reward sweep, 80 runs | 5.5 |
  | $\eta$ ablation, 9 runs | 1.0 |
  | Learning-rate selection and sensitivity of adjoint matching, development runs | 5.2 |
  | Quadratic reward (100 runs), SMC under the linear reward (20 runs), initial-value bias | 7.8 |

## Acknowledgements

Built on the public code, checkpoints and data of
[Diffusion Policy](https://github.com/real-stanford/diffusion_policy) (MIT License) and on the
adjoint matching method of Domingo-Enrich et al.

```bibtex
@inproceedings{chi2023diffusion,
  title     = {Diffusion Policy: Visuomotor Policy Learning via Action Diffusion},
  author    = {Chi, Cheng and Feng, Siyuan and Du, Yilun and Xu, Zhenjia and Cousineau, Eric and Burchfiel, Benjamin and Song, Shuran},
  booktitle = {Robotics: Science and Systems},
  year      = {2023}
}
@inproceedings{domingoenrich2025adjoint,
  title     = {Adjoint Matching: Fine-tuning Flow and Diffusion Generative Models with Memoryless Stochastic Optimal Control},
  author    = {Domingo-Enrich, Carles and Drozdzal, Michal and Karrer, Brian and Chen, Ricky T. Q.},
  booktitle = {International Conference on Learning Representations},
  year      = {2025}
}
```

Use of generative AI tools is declared in the report.

## License

[MIT](LICENSE)
