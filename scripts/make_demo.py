"""β-slider demo: how the action distribution at one state moves as β changes.

Samples action chunks from the base policy and from the adjoint-matching (memoryless)
fine-tuned weights of the sweep (``results/steer/am_memoryless/beta=*/seed=<seed>/model.pt``)
and writes

    demo/beta_sweep.gif        one frame per β
    demo/beta_slider.html      the same frames behind a slider (self-contained file)
    figures/fig6_beta_strip.*  the frames side by side, for the report

    python scripts/make_demo.py --config configs/steer.yaml --seed 0 --state 0
"""

from __future__ import annotations

import base64
import copy
import io
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from _cli import base_parser  # noqa: E402

from steerdp import envs, plotting, policy  # noqa: E402
from steerdp.config import load_config  # noqa: E402
from steerdp.modes import classify_offsets, lateral_offset  # noqa: E402
from steerdp.seed import seed_everything  # noqa: E402


def scene(state):
    """Polygons of the block and of the goal, and the agent position, in pixels."""
    env = envs.make_env(reset_to_state=np.asarray(state, dtype=float))
    env.reset()
    base = env.unwrapped
    goal_body = base._get_goal_pose_body(base.goal_pose)

    def polys(body):
        return [np.array([body.local_to_world(v) for v in shape.get_vertices()])
                for shape in base.block.shapes]

    return polys(base.block), polys(goal_body), np.array(base.agent.position)


def draw(ax, block, goal, agent, chunks, labels, title, annotate=True, fontsize=6.5):
    for poly in goal:
        ax.fill(poly[:, 0], poly[:, 1], color="#b7e4b7", lw=0)
    for poly in block:
        ax.fill(poly[:, 0], poly[:, 1], color="#778899", lw=0)
    for chunk, lab in zip(chunks, labels):
        ax.plot(chunk[:, 0], chunk[:, 1], color=plotting.COLORS[lab], alpha=0.12, lw=0.8)
    ax.add_patch(plt.Circle(agent, 15, color="#4169e1", zorder=5))
    ax.set_xlim(0, 512)
    ax.set_ylim(512, 0)  # image coordinates
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for side in ("top", "right"):
        ax.spines[side].set_visible(True)
    ax.set_title(title, fontsize=8)
    if annotate:
        g, b = np.concatenate(goal), np.concatenate(block)
        kw = dict(fontsize=fontsize, ha="center", zorder=6)
        ax.text(g[:, 0].mean(), g[:, 1].max() + 26, "target pose", color="#2e8b57",
                **{**kw, "ha": "right"})
        ax.text(b[:, 0].max() + 10, b[:, 1].mean() + 34, "T block", color="#556677",
                **{**kw, "ha": "left"})
        ax.text(agent[0], agent[1] - 26, "end-effector", color="#4169e1", **kw)


def legend(fig, fontsize=6.5, y=0.0):
    """What the colours of the planned action chunks mean."""
    from matplotlib.lines import Line2D

    handles = [Line2D([], [], color=plotting.COLORS[k], lw=2) for k in ("left", "right", "none")]
    fig.legend(handles, ["planned chunk passing on the left of the block",
                         "on the right", "undecided"],
               loc="lower center", ncol=3, fontsize=fontsize, frameon=False,
               bbox_to_anchor=(0.5, y), handlelength=1.2, columnspacing=1.0)


PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Steering a Diffusion Policy: the β slider</title>
<style>
  :root { --left:#0072B2; --right:#D55E00; --none:#b5b5b5; --ink:#16202a; --mute:#5d6b78;
          --line:#e3e8ee; --bg:#f5f7fa; --card:#fff; --goal:#7ccf7c; --block:#778899;
          --agent:#4169e1; }
  * { box-sizing:border-box; }
  body { margin:0; background:var(--bg); color:var(--ink);
         font:16px/1.5 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif; }
  main { max-width:980px; margin:0 auto; padding:36px 20px 48px; }
  .eyebrow { font-size:12px; letter-spacing:.12em; text-transform:uppercase; color:var(--mute);
             margin:0 0 6px; }
  h1 { font-size:30px; line-height:1.2; margin:0 0 8px; letter-spacing:-.01em; }
  .lede { color:var(--mute); margin:0 0 26px; max-width:640px; }
  .grid { display:grid; grid-template-columns:minmax(0,1.05fr) minmax(0,1fr); gap:22px;
          align-items:start; }
  .card { background:var(--card); border:1px solid var(--line); border-radius:16px;
          box-shadow:0 1px 2px rgba(16,32,48,.04),0 8px 24px rgba(16,32,48,.05); }
  .stage { padding:10px; }
  .stage img { display:block; width:100%; border-radius:10px; }
  .legend { display:flex; flex-wrap:wrap; gap:6px 14px; padding:10px 8px 6px; font-size:13px;
            color:var(--mute); }
  .legend span { display:inline-flex; align-items:center; gap:6px; white-space:nowrap; }
  .sw { width:14px; height:14px; border-radius:3px; display:inline-block; }
  .ln { width:18px; height:3px; border-radius:2px; display:inline-block; }
  .dot { width:12px; height:12px; border-radius:50%; display:inline-block; }
  .panel { padding:22px; display:flex; flex-direction:column; gap:20px; }
  .label { font-size:12px; letter-spacing:.08em; text-transform:uppercase; color:var(--mute);
           margin:0 0 8px; }
  .seg { display:grid; grid-template-columns:repeat(5,1fr); gap:6px; }
  .seg button { font:inherit; font-weight:600; padding:10px 0; border-radius:10px; cursor:pointer;
                border:1px solid var(--line); background:#fff; color:var(--ink); }
  .seg button small { display:block; font-weight:400; font-size:11px; color:var(--mute); }
  .seg button[aria-pressed=true] { background:var(--ink); color:#fff; border-color:var(--ink); }
  .seg button[aria-pressed=true] small { color:#c9d3dd; }
  input[type=range] { width:100%; accent-color:var(--ink); margin:10px 0 0; }
  .ends { display:flex; justify-content:space-between; font-size:12px; color:var(--mute); }
  .tiles { display:grid; grid-template-columns:1fr 1fr; gap:12px; }
  .tile { border:1px solid var(--line); border-radius:12px; padding:12px 14px; }
  .tile .n { font-size:38px; font-weight:700; line-height:1.1; font-variant-numeric:tabular-nums; }
  .tile .n.left { color:var(--left); }
  .tile .c { font-size:13px; color:var(--mute); }
  .bar { position:relative; height:26px; border-radius:8px; overflow:hidden; display:flex;
         background:var(--line); }
  .bar div { height:100%; transition:width .35s ease; }
  .mark { position:absolute; top:0; height:34px; width:0; border-left:2px dashed var(--ink);
          transition:left .35s ease; }
  .barwrap { position:relative; padding:6px 0 22px; }
  .marklab { position:absolute; bottom:0; font-size:12px; transform:translateX(-50%);
             white-space:nowrap; transition:left .35s ease; }
  .barkey { display:flex; justify-content:space-between; font-size:12px; color:var(--mute); }
  .verdict { font-size:14px; color:var(--ink); background:var(--bg); border-radius:10px;
             padding:10px 12px; min-height:62px; }
  .row { display:flex; gap:10px; align-items:center; }
  .play { font:inherit; font-weight:600; border:1px solid var(--line); background:#fff;
          border-radius:10px; padding:8px 14px; cursor:pointer; }
  .notes { display:grid; grid-template-columns:repeat(3,1fr); gap:14px; margin-top:22px; }
  .note { padding:16px 18px; }
  .note h3 { margin:0 0 4px; font-size:15px; }
  .note p { margin:0; font-size:14px; color:var(--mute); }
  footer { margin-top:22px; font-size:13px; color:var(--mute); }
  footer a { color:inherit; }
  @media (max-width:820px) { .grid, .notes { grid-template-columns:1fr; } h1 { font-size:25px; } }
</style>
</head>
<body>
<main>
  <p class="eyebrow">Push-T · Diffusion Policy · reward alignment</p>
  <h1>Turn the reward up, watch the modes re-weight</h1>
  <p class="lede">At this state the policy has two ways to reach the block. A reward that prefers
  the left one is switched on, and β sets how strongly it counts.</p>

  <div class="grid">
    <div class="card stage">
      <img id="frame" alt="Planned action chunks at one Push-T state">
      <div class="legend">
        <span><i class="ln" style="background:var(--left)"></i>plan passing left</span>
        <span><i class="ln" style="background:var(--right)"></i>plan passing right</span>
        <span><i class="sw" style="background:var(--goal)"></i>target pose</span>
        <span><i class="sw" style="background:var(--block)"></i>T block now</span>
        <span><i class="dot" style="background:var(--agent)"></i>end-effector</span>
      </div>
    </div>

    <div class="card panel">
      <div>
        <p class="label">Temperature <span style="text-transform:none">β</span>
          &nbsp;(lower = stronger reward)</p>
        <div class="seg" id="seg"></div>
        <input id="s" type="range" min="0" max="4" step="1" value="0" aria-label="beta">
        <div class="ends"><span>no reward</span><span>strong reward</span></div>
      </div>

      <div class="tiles">
        <div class="tile"><div class="n left" id="meas">–</div>
          <div class="c">of plans go left (measured)</div></div>
        <div class="tile"><div class="n" id="pred">–</div>
          <div class="c">is what p* prescribes</div></div>
      </div>

      <div>
        <p class="label">Share of the 300 plans</p>
        <div class="barwrap">
          <div class="bar"><div id="bl" style="background:var(--left)"></div>
            <div id="bn" style="background:var(--none)"></div>
            <div id="br" style="background:var(--right)"></div></div>
          <div class="mark" id="mark"></div><div class="marklab" id="marklab">p*</div>
        </div>
        <div class="barkey"><span>left</span><span>right</span></div>
      </div>

      <div class="verdict" id="verdict"></div>
      <div class="row"><button class="play" id="play">▶ Play</button>
        <span style="font-size:13px;color:var(--mute)">or use ← → keys</span></div>
    </div>
  </div>

  <div class="notes">
    <div class="card note"><h3>What the lines are</h3><p>Each line is one plan: the next 16
      end-effector positions sampled from the policy. Nothing is executed, so the block stays
      put.</p></div>
    <div class="card note"><h3>What should happen</h3><p>The target p* ∝ p_base · e^(r/β) keeps
      both modes and only shifts their weights, by an amount that can be computed exactly.</p></div>
    <div class="card note"><h3>What does happen</h3><p>Adjoint matching (memoryless sampler)
      moves the share in the right direction but stops a little short of p* at every β.</p></div>
  </div>

  <footer>Final project for Topics in Signal Processing: Generative Diffusion Models
    (ECE 430.758), Seoul National University ·
    <a href="https://github.com/boriblowhite/steering-diffusion-policy">code and report</a></footer>
</main>
<script>
const D = __DATA__;
const $ = id => document.getElementById(id), pct = x => Math.round(100 * x) + '%';
const s = $('s'), seg = $('seg');
D.forEach((d, i) => {
  const b = document.createElement('button');
  b.innerHTML = d.label === 'base' ? 'base<small>β = ∞</small>' : d.label + '<small>β</small>';
  b.onclick = () => { s.value = i; show(); };
  seg.appendChild(b);
});
function show() {
  const i = +s.value, d = D[i];
  $('frame').src = d.img;
  [...seg.children].forEach((b, k) => b.setAttribute('aria-pressed', k === i));
  $('meas').textContent = pct(d.left);
  $('bl').style.width = 100 * d.left + '%';
  $('bn').style.width = 100 * d.none + '%';
  $('br').style.width = 100 * d.right + '%';
  const has = d.pred !== null;
  $('pred').textContent = has ? pct(d.pred) : '–';
  $('mark').style.display = $('marklab').style.display = has ? '' : 'none';
  if (has) { $('mark').style.left = $('marklab').style.left = 100 * d.pred + '%';
             $('marklab').textContent = 'p* ' + pct(d.pred); }
  $('verdict').innerHTML = has
    ? 'At β = ' + d.label + ', <b>' + pct(d.left) + '</b> of plans pass on the left; the exact ' +
      'tilt asks for <b>' + pct(d.pred) + '</b>. Both modes are still there.'
    : 'No reward yet: the base policy splits <b>' + pct(d.left) + '</b> left and <b>' +
      pct(d.right) + '</b> right. Pick a β to switch the reward on.';
}
s.oninput = show;
let timer = null;
$('play').onclick = () => {
  if (timer) { clearInterval(timer); timer = null; $('play').textContent = '▶ Play'; return; }
  $('play').textContent = '❚❚ Pause';
  timer = setInterval(() => { s.value = (+s.value + 1) % D.length; show(); }, 1400);
};
document.addEventListener('keydown', e => {
  if (e.key === 'ArrowRight') { s.value = Math.min(D.length - 1, +s.value + 1); show(); }
  if (e.key === 'ArrowLeft') { s.value = Math.max(0, +s.value - 1); show(); }
});
show();
</script>
</body>
</html>
"""


def main() -> None:
    parser = base_parser(__doc__)
    parser.add_argument("--state", type=int, default=0)
    parser.add_argument("--num", type=int, default=300)
    parser.add_argument("--method", default="am_memoryless")
    args = parser.parse_args()
    cfg = load_config(args.config, args.overrides)
    seed_everything(args.seed)
    dev = cfg["device"]
    model = policy.load_policy(cfg["policy"]["checkpoint"], dev)
    base_eps = policy.eps_fn_of(model.model)
    schedule = policy.schedule_for(model, cfg["sampler"]["num_steps"], cfg["sampler"]["eta"])
    s = json.loads(Path(cfg["states"]).read_text())["states"][args.state]
    obs = torch.tensor(s["obs"], device=dev)[None].repeat(args.num, 1, 1)
    cond, mask = policy.make_condition(model, obs)
    block, goal, agent = scene(s["state"])

    frames = []
    for beta in [None, *cfg["betas"]]:
        gen = torch.Generator(device=dev).manual_seed(args.seed)
        pred = None
        if beta is None:
            eps_fn = base_eps
        else:
            run = (Path(args.results) / "steer" / args.method / f"beta={beta:g}"
                   / f"seed={args.seed}")
            net = copy.deepcopy(model.model)
            net.load_state_dict(torch.load(run / "model.pt", map_location=dev))
            eps_fn = policy.eps_fn_of(net.eval())
            pred = json.loads((run / "metrics.json").read_text())["per_state"][args.state][
                "predicted_left_fraction"]
        with torch.no_grad():
            x = policy.sample(schedule, eps_fn, cond, mask, generator=gen, last_eps_fn=base_eps)
            chunks = policy.actions_from_sample(model, x)
            m = lateral_offset(chunks[:, 1:], obs[:, -1]).cpu().numpy()
        labels = classify_offsets(m, cfg["eval"]["threshold"])
        left = float(np.mean(labels == "left"))
        title = f"base policy: {left:.0%} left" if beta is None else \
            rf"$\beta$ = {beta:g}: {left:.0%} left  ($p^*$: {pred:.0%})"
        stats = {"label": "base" if beta is None else f"{beta:g}", "left": left,
                 "right": float(np.mean(labels == "right")),
                 "none": float(np.mean(labels == "none")), "pred": pred}
        frames.append((beta, chunks[:, 1:].cpu().numpy(), labels, title, stats))

    plotting.use_style()
    pngs = []
    for _beta, chunks, labels, title, _stats in frames:
        fig, ax = plt.subplots(figsize=(3.6, 4.0))
        draw(ax, block, goal, agent, chunks, labels, title)
        legend(fig, fontsize=5.5)
        fig.tight_layout(rect=(0, 0.05, 1, 1))
        buf = io.BytesIO()
        with plt.rc_context({"savefig.bbox": "standard"}):  # same pixel size for every frame
            fig.savefig(buf, format="png", dpi=150)
        plt.close(fig)
        pngs.append(buf.getvalue())

    demo = Path("demo")
    demo.mkdir(exist_ok=True)
    import imageio.v2 as imageio

    imageio.mimsave(demo / "beta_sweep.gif", [imageio.imread(io.BytesIO(p)) for p in pngs],
                    duration=500, loop=0)  # milliseconds per frame
    clean = []  # the page draws its own title, numbers and legend
    for _beta, chunks, labels, _title, _stats in frames:
        fig, ax = plt.subplots(figsize=(4.0, 4.0))
        draw(ax, block, goal, agent, chunks, labels, "", fontsize=7.5)
        fig.subplots_adjust(0.01, 0.01, 0.99, 0.99)
        buf = io.BytesIO()
        with plt.rc_context({"savefig.bbox": "standard"}):
            fig.savefig(buf, format="png", dpi=160)
        plt.close(fig)
        clean.append("data:image/png;base64," + base64.b64encode(buf.getvalue()).decode())
    data = [{**stats, "img": img} for (*_rest, stats), img in zip(frames, clean)]
    (demo / "beta_slider.html").write_text(PAGE.replace("__DATA__", json.dumps(data)))
    fig, axes = plt.subplots(1, len(frames), figsize=(1.7 * len(frames), 2.15))
    for k, (ax, (_beta, chunks, labels, title, _stats)) in enumerate(zip(axes, frames)):
        draw(ax, block, goal, agent, chunks, labels, title.replace("base policy: ", "base: "),
             annotate=k == 0, fontsize=5)
        ax.title.set_fontsize(6)
    legend(fig, fontsize=6)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    paths = plotting.save(fig, "figures", "fig6_beta_strip")
    print(demo / "beta_sweep.gif", demo / "beta_slider.html", *paths, sep="\n")


if __name__ == "__main__":
    main()
