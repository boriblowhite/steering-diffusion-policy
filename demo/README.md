# β slider demo

How the action distribution at one bimodal Push-T state moves as the temperature β of the
tilt is lowered, for adjoint matching with the memoryless sampler (seed 0 of the sweep).

- `beta_sweep.gif`: one frame per β (base policy, then β = 4, 2, 1, 0.5).
- `beta_slider.html`: the same frames behind a slider; a self-contained file, open it in a
  browser.

Green is the target pose of the T block, grey the block now, the blue dot the end-effector.
The block does not move: the lines are action chunks planned at one fixed state, not an
executed rollout. Live slider:
<https://boriblowhite.github.io/steering-diffusion-policy/demo/beta_slider.html>.

Blue chunks pass the block on the left (as seen from the end-effector looking at the block),
orange ones on the right, grey ones are within 10 px of the line to the block. Each frame's
title gives the measured left share of its 300 chunks and the share that p* predicts.

Rebuild with `make demo` (needs the fine-tuned weights `results/steer/am_memoryless/beta=*/seed=0/model.pt`,
which `make sweep` writes and which are not committed).
