"""Config, result I/O and figures: the parts every reported number passes through."""

import json

import pytest

from steerdp import plotting
from steerdp.config import load_config
from steerdp.modes import mode_fractions
from steerdp.results import load_runs, mean_std, run_dir, save_run


def test_config_overrides(tmp_path):
    path = tmp_path / "c.yaml"
    path.write_text("eval:\n  num_episodes: 50\ndevice: cuda\n")
    cfg = load_config(path, ["eval.num_episodes=10", "device=cpu", "new.key=0.5"])
    assert cfg == {"eval": {"num_episodes": 10}, "device": "cpu", "new": {"key": 0.5}}
    with pytest.raises(ValueError):
        load_config(path, ["no_equals_sign"])


def test_save_and_load_runs(tmp_path):
    parent = tmp_path / "steer" / "guidance" / "beta=0.5"
    for seed, value in enumerate([0.6, 0.8]):
        save_run(run_dir(tmp_path, "steer", "guidance", "beta=0.5", seed=seed),
                 {"left_fraction": value}, {"beta": 0.5})
    runs = load_runs(parent)
    assert [r["seed"] for r in runs] == [0, 1]
    assert (parent / "seed=0" / "config.yaml").exists()
    assert "git_commit" in json.loads((parent / "seed=0" / "meta.json").read_text())
    mean, std = mean_std([r["left_fraction"] for r in runs])
    assert mean == pytest.approx(0.7)
    assert std == pytest.approx(0.1414, abs=1e-4)


def test_mean_std_single_seed():
    assert mean_std([0.3]) == (0.3, 0.0)


def test_mode_fractions():
    assert mode_fractions(["left", "left", "right", "none"]) == {
        "left": 0.5, "right": 0.25, "none": 0.25,
    }


def test_figures_from_stored_metrics(tmp_path):
    results, out = tmp_path / "results", tmp_path / "figures"
    for seed in range(3):
        save_run(run_dir(results, "reproduce", "modes", seed=seed),
                 {"left": 0.5, "right": 0.4, "none": 0.1}, {})
        for beta in (0.1, 1.0):
            save_run(run_dir(results, "steer", "am_memoryless", f"beta={beta:g}", seed=seed),
                     {"left_fraction": 0.9, "predicted_left_fraction": 0.88, "coverage": 0.9}, {})
    paths = plotting.fig_mode_fractions(results, out)
    paths += plotting.fig_over_beta(results, out, "left_fraction", "left", "fig2",
                                    theory_key="predicted_left_fraction")
    assert all(p.stat().st_size > 0 for p in paths)


def test_figures_fail_loudly_without_runs(tmp_path):
    with pytest.raises(FileNotFoundError):
        plotting.fig_over_beta(tmp_path, tmp_path, "coverage", "coverage", "fig3")
    with pytest.raises(FileNotFoundError):
        plotting.table_reproduction(tmp_path)
