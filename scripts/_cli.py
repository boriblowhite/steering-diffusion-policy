"""Argument parsing shared by the scripts."""

from __future__ import annotations

import argparse


def base_parser(description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--results", default="results")
    parser.add_argument(
        "overrides", nargs="*", help="config overrides, e.g. eval.num_episodes=10"
    )
    return parser
