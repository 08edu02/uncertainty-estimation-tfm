"""How much a number could move if the test sample had been another.

Two tools answer two different questions:

* the **bootstrap** answers "how much of this metric is sampling noise of the
  test set?", by recomputing it on resamples drawn with replacement;
* the **Wilcoxon signed-rank test** answers "do these two methods differ across
  seeds?", by pairing their per-seed values.

Neither tool turns five seeds into a proof. With five pairs the smallest
two-sided exact p-value is ``2 / 2**5 = 0.0625``, so a difference cannot reach
0.05 however large it is. That is a property of the sample size, not of the
methods. The thesis reports the effect size next to the p-value and says
explicitly that the test is underpowered; it never presents a non-significant
result as evidence that two methods are equal.

The bootstrap receives an *index* function rather than arrays. The caller
decides what to recompute, and a statistic may return several metrics at once
so that one pass over the resamples fills a whole table.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
from scipy import stats

VectorStatistic = Callable[[np.ndarray], np.ndarray]
DEFAULT_RESAMPLES = 1000
DEFAULT_CONFIDENCE = 0.95


@dataclass(frozen=True)
class PairedTest:
    """Result of a Wilcoxon signed-rank test on paired per-seed values.

    Attributes
    ----------
    statistic:
        Wilcoxon statistic returned by SciPy.
    p_value:
        Two-sided p-value.
    n_pairs:
        Pairs with both values defined.
    effect_size:
        Matched-pairs rank-biserial correlation in ``[-1, 1]``. Positive means
        ``a`` tends to be larger than ``b``. It does not depend on the sample
        size, which is why it is reported when the p-value cannot be small.
    note:
        How many pairs entered the test and how many were zero.
    """

    statistic: float
    p_value: float
    n_pairs: int
    effect_size: float
    note: str


def bootstrap_values(
    statistic: VectorStatistic,
    n_samples: int,
    *,
    n_resamples: int = DEFAULT_RESAMPLES,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate ``statistic`` on the full sample and on bootstrap resamples.

    Parameters
    ----------
    statistic:
        Function that receives an array of row indices and returns a 1-D array
        of metrics computed on those rows. The length must not change between
        calls.
    n_samples:
        Number of rows in the split the metric is computed on.
    n_resamples:
        Number of bootstrap resamples.
    seed:
        Seed of the resampling. Two calls with the same seed return the same
        values, which is what makes the interval reproducible.

    Returns
    -------
    estimate:
        The statistic on the complete sample, shape ``(n_metrics,)``.
    values:
        One row per resample, shape ``(n_resamples, n_metrics)``. Rows are kept
        even if a value is ``nan``; :func:`percentile_interval` decides what to
        do with them.
    """
    if n_samples < 1:
        raise ValueError(f"n_samples must be positive, got {n_samples}")
    if n_resamples < 1:
        raise ValueError(f"n_resamples must be positive, got {n_resamples}")

    rng = np.random.default_rng(seed)
    estimate = np.asarray(statistic(np.arange(n_samples)), dtype=float)
    if estimate.ndim != 1:
        raise ValueError(f"the statistic must return a 1-D array, got shape {estimate.shape}")

    rows = []
    for _ in range(n_resamples):
        row = np.asarray(statistic(rng.integers(0, n_samples, size=n_samples)), dtype=float)
        if row.shape != estimate.shape:
            raise ValueError(
                f"the statistic changed shape between calls: {estimate.shape} and {row.shape}"
            )
        rows.append(row)

    return estimate, np.vstack(rows)


def percentile_interval(
    values: np.ndarray,
    *,
    confidence: float = DEFAULT_CONFIDENCE,
) -> tuple[float, float]:
    """Percentile interval of the defined values of one bootstrap column.

    ``nan`` values are left out (a resample where the metric was undefined);
    if no value is defined, the interval does not exist and this fails loudly.
    """
    if not 0.0 < confidence < 1.0:
        raise ValueError(f"confidence must be in (0, 1), got {confidence}")

    defined = np.asarray(values, dtype=float)
    defined = defined[np.isfinite(defined)]
    if defined.size == 0:
        raise ValueError("the bootstrap produced no defined value")
    low, high = np.quantile(defined, [(1.0 - confidence) / 2.0, (1.0 + confidence) / 2.0])
    return float(low), float(high)


def wilcoxon_paired(
    values_a: Sequence[float | None], values_b: Sequence[float | None]
) -> PairedTest:
    """Two-sided Wilcoxon signed-rank test on paired per-seed values.

    Parameters
    ----------
    values_a, values_b:
        The metric of each method, one value per seed, in the same order.
        ``None`` and non-finite pairs are dropped together.

    Notes
    -----
    With fewer than six pairs the exact two-sided p-value cannot be below
    0.0625. The effect size is the part of the result that remains informative.
    """
    if len(values_a) != len(values_b):
        raise ValueError(
            f"the two sequences must have the same length, got {len(values_a)} and {len(values_b)}"
        )

    pairs = [
        (float(a), float(b))
        for a, b in zip(values_a, values_b, strict=True)
        if a is not None and b is not None and np.isfinite(a) and np.isfinite(b)
    ]
    if len(pairs) < 2:
        raise ValueError(f"at least two complete pairs are needed, got {len(pairs)}")

    array_a = np.asarray([pair[0] for pair in pairs], dtype=float)
    array_b = np.asarray([pair[1] for pair in pairs], dtype=float)
    differences = array_a - array_b
    nonzero = differences[differences != 0.0]

    if nonzero.size == 0:
        return PairedTest(
            statistic=0.0,
            p_value=1.0,
            n_pairs=len(pairs),
            effect_size=0.0,
            note=f"all {len(pairs)} differences are zero",
        )

    result = stats.wilcoxon(
        array_a,
        array_b,
        zero_method="wilcox",
        alternative="two-sided",
        method="auto",
    )

    ranks = stats.rankdata(np.abs(nonzero))
    positive = float(ranks[nonzero > 0.0].sum())
    negative = float(ranks[nonzero < 0.0].sum())
    effect_size = (positive - negative) / (positive + negative)

    return PairedTest(
        statistic=float(result.statistic),
        p_value=float(result.pvalue),
        n_pairs=len(pairs),
        effect_size=float(effect_size),
        note=f"{len(pairs)} pairs, {nonzero.size} with a non-zero difference",
    )
