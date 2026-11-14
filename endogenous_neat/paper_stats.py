"""Statistics for the experiments reported in the paper.

Guess-word scores are the last logged generation (early solutions are already
the last row). Sum-of-squares scores are the historical maximum of
``best_fitness``. ``--mode compare`` reports that historical maximum for every
task; this module follows the paper's definition instead.

The evolutionary random generator was not seeded, so a new launch repeats the
design and not the per-run numbers. This script reads the saved logs.
"""

from __future__ import annotations

import argparse
import csv
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from endogenous_neat.theta import THETA_FIELD_NAMES

FIVE_ARMS = (
    "standard",
    "standard-random",
    "inherited-theta",
    "meta-theta",
    "random-theta",
)
ABLATION_ARMS = ("meta-theta",) + tuple(
    f"meta-theta-{name}" for name in THETA_FIELD_NAMES
)
ARM_LABELS = {
    "standard": "Standard",
    "standard-random": "Standard-random",
    "inherited-theta": "Inherited-theta",
    "meta-theta": "Meta-theta",
    "random-theta": "Random-theta",
    "meta-theta-node_add_prob": "node_add_prob",
    "meta-theta-node_delete_prob": "node_delete_prob",
    "meta-theta-conn_add_prob": "conn_add_prob",
    "meta-theta-conn_delete_prob": "conn_delete_prob",
    "meta-theta-weight_mutate_rate": "weight_mutate_rate",
    "meta-theta-weight_mutate_power": "weight_mutate_power",
    "meta-theta-bias_mutate_rate": "bias_mutate_rate",
    "meta-theta-enable_disable_rate": "enable_disable_rate",
}


@dataclass(frozen=True)
class Experiment:
    """One reported comparison and the logs it is allowed to read."""

    title: str
    root: str
    kind: str
    threshold: float
    arms: tuple[str, ...]
    stamps: dict[str, str]
    control: str | None = None


EXPERIMENTS = (
    Experiment(
        title="Sum-of-squares, 2,000 generations",
        root="experiments/sos_compare_2000_50",
        kind="peak",
        threshold=24.5,
        arms=FIVE_ARMS,
        stamps={
            "standard": "20261017_192730",
            "standard-random": "20261017_192730",
            "inherited-theta": "20261017_192730",
            "meta-theta": "20261017_192730",
            "random-theta": "20261017_192856",
        },
    ),
    Experiment(
        title="Guess-word, 19 characters, 250 generations",
        root="experiments/guess_word",
        kind="endpoint",
        threshold=0.0,
        arms=FIVE_ARMS,
        stamps={
            "standard": "20261010_193132",
            "standard-random": "20261010_193132",
            "inherited-theta": "20261010_193132",
            "meta-theta": "20261010_193132",
            "random-theta": "20261013_175303",
        },
    ),
    Experiment(
        title="Guess-word, 35 characters, 2,000 generations",
        root="experiments/guess_word_evolutionary_2000_50",
        kind="endpoint",
        threshold=0.0,
        arms=FIVE_ARMS,
        stamps={arm: "20261020_203504" for arm in FIVE_ARMS},
    ),
    Experiment(
        title="Guess-word ablation, 19 characters, 250 generations",
        root="experiments/guess_word_ablation_50",
        kind="endpoint",
        threshold=0.0,
        arms=ABLATION_ARMS,
        stamps={arm: "20261011_185130" for arm in ABLATION_ARMS},
        control="meta-theta",
    ),
    Experiment(
        title="Sum-of-squares ablation, 2,000 generations",
        root="experiments/sos_ablation_2000_50",
        kind="peak",
        threshold=24.5,
        arms=ABLATION_ARMS,
        stamps={arm: "20261024_120152" for arm in ABLATION_ARMS},
        control="meta-theta",
    ),
)


def wilson_interval(successes: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion."""
    if n <= 0:
        raise ValueError("n must be positive")
    if successes == 0:
        phat = 0.0
    elif successes == n:
        phat = 1.0
    else:
        phat = successes / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (phat + z2 / (2.0 * n)) / denom
    half = z * np.sqrt(phat * (1.0 - phat) / n + z2 / (4.0 * n * n)) / denom
    lower = 0.0 if successes == 0 else center - half
    upper = 1.0 if successes == n else center + half
    return float(max(0.0, lower)), float(min(1.0, upper))


def holm(p_values: list[float]) -> list[float]:
    """Holm step-down adjusted p-values, in the input order."""
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i])
    adjusted = [1.0] * m
    running = 0.0
    for rank, index in enumerate(order):
        value = min(1.0, (m - rank) * p_values[index])
        running = max(running, value)
        adjusted[index] = running
    return adjusted


def hodges_lehmann(left: np.ndarray, right: np.ndarray) -> float:
    """Median of all pairwise differences left - right."""
    differences = (left[:, None] - right[None, :]).ravel()
    return float(np.median(differences))


def cliffs_delta(left: np.ndarray, right: np.ndarray) -> float:
    """P(left > right) - P(left < right)."""
    differences = left[:, None] - right[None, :]
    return float(np.mean(differences > 0) - np.mean(differences < 0))


def load_best_fitness(path: Path) -> np.ndarray:
    """Return the per-generation best fitness from a run log."""
    values: list[float] = []
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            values.append(float(row["best_fitness"]))
    if not values:
        raise ValueError(f"{path} has no generations")
    return np.asarray(values, dtype=float)


def score_of(curve: np.ndarray, kind: str) -> float:
    """Paper score: last generation, or the historical peak."""
    if kind == "endpoint":
        return float(curve[-1])
    if kind == "peak":
        return float(np.max(curve))
    raise ValueError(f"unknown score kind {kind!r}")


def is_success(curve: np.ndarray, kind: str, threshold: float) -> bool:
    """Exact guess-word match, or a sum-of-squares peak at the threshold."""
    if kind == "endpoint":
        return bool(np.any(curve == 0.0))
    return bool(np.max(curve) >= threshold)


def run_dirs(root: Path, arm: str, stamp: str) -> list[Path]:
    """Run directories for one arm, matched on the longest name suffix."""
    found = []
    suffix = f"_{arm}"
    for path in root.iterdir():
        if not path.is_dir() or not path.name.startswith(stamp + "_"):
            continue
        if path.name.endswith(suffix) and (path / "fitness.csv").is_file():
            found.append(path)
    return sorted(found, key=lambda path: path.name)


def arm_samples(
    experiment: Experiment, base: Path
) -> tuple[dict[str, np.ndarray], dict[str, int]]:
    """Score each run. The array length is the number of runs found."""
    root = base / experiment.root
    if not root.is_dir():
        raise FileNotFoundError(f"missing experiment directory {root}")
    samples: dict[str, np.ndarray] = {}
    solved: dict[str, int] = {}
    for arm in experiment.arms:
        dirs = run_dirs(root, arm, experiment.stamps[arm])
        if not dirs:
            raise FileNotFoundError(
                f"no {arm} runs for stamp {experiment.stamps[arm]} in {root}"
            )
        curves = [load_best_fitness(path / "fitness.csv") for path in dirs]
        samples[arm] = np.asarray(
            [score_of(curve, experiment.kind) for curve in curves], dtype=float
        )
        solved[arm] = sum(
            is_success(curve, experiment.kind, experiment.threshold) for curve in curves
        )
    return samples, solved


def _iqr(values: np.ndarray) -> tuple[float, float, float]:
    q1, median, q3 = np.percentile(values, [25, 50, 75])
    return float(q1), float(median), float(q3)


def _fmt_p(value: float) -> str:
    if value >= 0.001:
        return f"{value:.3f}"
    return f"{value:.3e}"


def _fmt_score(value: float, kind: str) -> str:
    if kind == "endpoint":
        rounded = round(value, 1)
        if abs(rounded - round(rounded)) < 1e-9:
            return f"{int(round(rounded))}"
        return f"{rounded:.1f}"
    return f"{value:.3f}"


def _require_scipy():
    try:
        from scipy import stats
    except ImportError as exc:
        raise SystemExit(
            "paper statistics need scipy. Install it with: pip install scipy"
        ) from exc
    return stats


def _permutation_chi2(solved: list[int], n_per_arm: list[int], n_perm: int, seed: int) -> tuple[float, float]:
    """Permutation p-value of the Pearson chi-square on the success table.

    The reported p is (extreme + 1) / (n_perm + 1). A table with no successes
    has no chi-square statistic.
    """
    stats = _require_scipy()
    if sum(solved) == 0 or sum(solved) == sum(n_per_arm):
        return float("nan"), float("nan")
    outcomes = np.concatenate(
        [np.array([1] * k + [0] * (n - k), dtype=int) for k, n in zip(solved, n_per_arm)]
    )
    cuts = np.cumsum([0, *n_per_arm])

    def statistic(labels: np.ndarray) -> float:
        table = []
        for start, stop in zip(cuts[:-1], cuts[1:]):
            k = int(labels[start:stop].sum())
            n = stop - start
            table.append([k, n - k])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            chi2, _, _, _ = stats.chi2_contingency(np.asarray(table))
        return float(chi2)

    observed = statistic(outcomes)
    rng = np.random.default_rng(seed)
    extreme = 0
    for _ in range(n_perm):
        if statistic(rng.permutation(outcomes)) >= observed - 1e-9:
            extreme += 1
    return observed, (extreme + 1) / (n_perm + 1)


def _bias_summary(root: Path, stamp: str, arm: str) -> str | None:
    below = 0
    above = 0
    values: list[float] = []
    for path in run_dirs(root, arm, stamp):
        theta_path = path / "theta_best.csv"
        if not theta_path.is_file():
            return None
        last = None
        with theta_path.open(newline="") as handle:
            for row in csv.DictReader(handle):
                last = row
        if last is None or "bias_mutate_rate" not in last:
            return None
        value = float(last["bias_mutate_rate"])
        values.append(value)
        below += int(value < 0.05)
        above += int(value > 0.5)
    if not values:
        return None
    return (
        f"final transmitted bias_mutate_rate median {np.median(values):.4f}, "
        f"{below}/{len(values)} below 0.05, {above}/{len(values)} above 0.5 "
        "(last row of theta_best.csv, after the score was recorded)"
    )


def render_experiment(experiment: Experiment, base: Path, n_perm: int, seed: int) -> str:
    """Text tables and tests for one experiment."""
    stats = _require_scipy()
    packed, solved_map = arm_samples(experiment, base)
    lines = [experiment.title, "=" * len(experiment.title)]
    score_name = "last-generation fitness" if experiment.kind == "endpoint" else "historical peak fitness"
    lines.append(f"Score: {score_name}. Success threshold: {experiment.threshold:g}.")
    lines.append("")
    header = f"{'Condition':<28} {'Solved':>7} {'Wilson 95%':>15} {'Median':>10} {'IQR':>18}"
    lines.append(header)
    lines.append("-" * len(header))
    solved_list = []
    n_list = []
    for arm in experiment.arms:
        values = packed[arm]
        k = solved_map[arm]
        n = len(values)
        lo, hi = wilson_interval(k, n)
        q1, median, q3 = _iqr(values)
        wilson = f"{100 * lo:.1f}--{100 * hi:.1f}%"
        iqr = (
            f"{_fmt_score(q1, experiment.kind)} to {_fmt_score(q3, experiment.kind)}"
        )
        lines.append(
            f"{ARM_LABELS.get(arm, arm):<28} {f'{k}/{n}':>7} {wilson:>15} "
            f"{_fmt_score(median, experiment.kind):>10} {iqr:>18}"
        )
        solved_list.append(k)
        n_list.append(n)
    lines.append("")
    chi2, perm_p = _permutation_chi2(solved_list, n_list, n_perm, seed)
    if np.isnan(chi2):
        lines.append("Success-rate permutation test: not defined (the table has no variation in success).")
    else:
        lines.append(
            f"Success-rate permutation chi-square = {chi2:.2f}, "
            f"p = {_fmt_p(perm_p)} ({n_perm} permutations, seed {seed}, (count+1)/(N+1))."
        )
    samples = [packed[arm] for arm in experiment.arms]
    h_stat, kw_p = stats.kruskal(*samples)
    lines.append(f"Kruskal-Wallis H = {h_stat:.2f}, p = {_fmt_p(float(kw_p))}.")

    if experiment.control is None:
        pairs = [
            (experiment.arms[i], experiment.arms[j])
            for i in range(len(experiment.arms))
            for j in range(i + 1, len(experiment.arms))
        ]
    else:
        pairs = [(experiment.control, arm) for arm in experiment.arms if arm != experiment.control]

    fisher_p = []
    score_p = []
    details = []
    for left, right in pairs:
        table = [
            [solved_map[left], n_list[experiment.arms.index(left)] - solved_map[left]],
            [solved_map[right], n_list[experiment.arms.index(right)] - solved_map[right]],
        ]
        _, fp = stats.fisher_exact(table, alternative="two-sided")
        mw = stats.mannwhitneyu(packed[left], packed[right], alternative="two-sided")
        fisher_p.append(float(fp))
        score_p.append(float(mw.pvalue))
        details.append(
            (
                left,
                right,
                (solved_map[left] - solved_map[right]) / n_list[experiment.arms.index(left)],
                hodges_lehmann(packed[left], packed[right]),
                cliffs_delta(packed[left], packed[right]),
            )
        )
    fisher_adj = holm(fisher_p)
    score_adj = holm(score_p)
    lines.append("")
    lines.append(
        "Pairwise tests. Holm is applied within this family only. "
        "A positive shift means the first condition has higher fitness."
    )
    pair_header = f"{'Contrast':<42} {'RD':>7} {'Fisher Holm':>12} {'HL':>8} {'Cliff':>7} {'Score Holm':>12}"
    lines.append(pair_header)
    lines.append("-" * len(pair_header))
    for (left, right, rd, shift, delta), fp, sp in zip(details, fisher_adj, score_adj):
        label = f"{ARM_LABELS.get(left, left)} - {ARM_LABELS.get(right, right)}"
        lines.append(
            f"{label:<42} {rd:+7.2f} {_fmt_p(fp):>12} {shift:+8.3f} {delta:+7.2f} {_fmt_p(sp):>12}"
        )
    if experiment.control == "meta-theta":
        root = base / experiment.root
        for arm in ("meta-theta", "meta-theta-bias_mutate_rate"):
            summary = _bias_summary(root, experiment.stamps[arm], arm)
            if summary:
                lines.append(f"{ARM_LABELS.get(arm, arm)}: {summary}")
    lines.append("")
    return "\n".join(lines)


def render_report(base: Path, n_perm: int = 20000, seed: int = 0) -> str:
    """Full report for every paper experiment under ``base``."""
    parts = [
        "Paper experiment statistics",
        "Guess-word uses the last logged generation. Sum-of-squares uses the historical peak.",
        "Success for guess-word is any logged score of 0. Success for sum-of-squares is a peak at or above 24.5.",
        "",
    ]
    for experiment in EXPERIMENTS:
        parts.append(render_experiment(experiment, base, n_perm, seed))
    return "\n".join(parts)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--base",
        type=Path,
        default=Path("."),
        help="Repository root that contains experiments/ (default: current directory).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Also write the report to this path.",
    )
    parser.add_argument("--permutations", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    report = render_report(args.base, args.permutations, args.seed)
    print(report, end="" if report.endswith("\n") else "\n")
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report if report.endswith("\n") else report + "\n")


if __name__ == "__main__":
    main()
