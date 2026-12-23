"""Subgroups used to slice the test results without retraining.

The subgroups are fixed from attributes the data already carries: sex, education
and age in the credit scenario, and the true class in the image scenario. Every
function returns a tuple of :class:`Subgroup`, one per group, with a boolean mask
aligned with the order of the test rows. Nothing here fits a model or looks at a
metric; the slices only describe the predictions that were already evaluated.

The labels of the returned groups are the ones shown in the tables of the
thesis, in Spanish. The codes are the ones published by UCI (Yeh, 2009): sex
``1`` is male and ``2`` is female; education ``1`` is graduate school, ``2`` is
university, ``3`` is high school and ``4`` is others, while ``0``, ``5`` and
``6`` are not documented in the official file and are grouped with others.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

#: Sex codes of the published dataset and their table labels.
SEX_GROUPS: tuple[tuple[int, str], ...] = (
    (1, "hombre (1)"),
    (2, "mujer (2)"),
)

#: Documented education levels with their own row in the tables.
EDUCATION_GROUPS: tuple[tuple[int, str], ...] = (
    (1, "nivel 1 (posgrado)"),
    (2, "nivel 2 (universidad)"),
    (3, "nivel 3 (secundaria)"),
)

#: Education codes collected into the "others" group: 4 is others and 0, 5, 6
#: are not described in the official documentation.
OTHER_EDUCATION_CODES: tuple[int, ...] = (0, 4, 5, 6)


@dataclass(frozen=True)
class Subgroup:
    """One subgroup and its boolean mask over the test rows.

    Attributes
    ----------
    attribute:
        Name of the variable, for example ``"Sexo"``.
    value:
        Label of the group inside the variable, for example ``"hombre (1)"``.
    mask:
        Boolean array of shape ``(n_test,)`` that selects the rows of the group.
    """

    attribute: str
    value: str
    mask: np.ndarray

    @property
    def label(self) -> str:
        """Text that identifies the subgroup in a table."""
        return f"{self.attribute}: {self.value}"


def credit_subgroups(frame: pd.DataFrame, indices: Sequence[int]) -> tuple[Subgroup, ...]:
    """Build the credit subgroups from the test positions of a partition.

    Parameters
    ----------
    frame:
        Cleaned credit frame, as returned by :func:`uq.data.credit.load`.
    indices:
        Positions of the test rows in ``frame``, in the order the model saw
        them. Repeated or out-of-range positions raise ``ValueError``.

    Returns
    -------
    tuple of Subgroup
        Two groups for sex, four for education (levels 1, 2, 3 and the rest of
        codes) and four age bands (under 30, 30-39, 40-49 and 50 or more).

    Raises
    ------
    ValueError
        If the frame lacks a needed column, the indices are not valid positions
        or a row does not fall into exactly one group of each variable.
    """
    missing = [column for column in ("sex", "education", "age") if column not in frame.columns]
    if missing:
        raise ValueError(f"credit frame is missing columns: {missing}")

    positions = np.asarray(indices)
    if positions.ndim != 1 or positions.size == 0:
        raise ValueError(f"indices must be a non-empty 1-D sequence, got shape {positions.shape}")
    if not np.issubdtype(positions.dtype, np.integer):
        raise ValueError(f"indices must be integers, got dtype {positions.dtype}")
    if positions.min() < 0 or positions.max() >= len(frame):
        raise ValueError(f"indices must lie in [0, {len(frame) - 1}]")
    if np.unique(positions).size != positions.size:
        raise ValueError("indices must not repeat a test row")

    rows = frame.iloc[positions]
    sex = rows["sex"].to_numpy()
    education = rows["education"].to_numpy()
    age = rows["age"].to_numpy()

    known_sex = {code for code, _ in SEX_GROUPS}
    unexpected_sex = set(np.unique(sex)) - known_sex
    if unexpected_sex:
        raise ValueError(f"unexpected sex codes: {sorted(unexpected_sex)}")

    known_education = {code for code, _ in EDUCATION_GROUPS} | set(OTHER_EDUCATION_CODES)
    unexpected_education = set(np.unique(education)) - known_education
    if unexpected_education:
        raise ValueError(f"unexpected education codes: {sorted(unexpected_education)}")

    if not np.isfinite(age).all() or (age < 0).any():
        raise ValueError("age must be a finite, non-negative number")

    groups: list[Subgroup] = []
    for code, label in SEX_GROUPS:
        groups.append(Subgroup("Sexo", label, sex == code))

    for code, label in EDUCATION_GROUPS:
        groups.append(Subgroup("Educación", label, education == code))
    others_mask = np.isin(education, OTHER_EDUCATION_CODES)
    groups.append(Subgroup("Educación", "otros (0, 4-6)", others_mask))

    age_groups = (
        ("< 30 años", age < 30),
        ("30-39 años", (age >= 30) & (age < 40)),
        ("40-49 años", (age >= 40) & (age < 50)),
        ("≥ 50 años", age >= 50),
    )
    for label, mask in age_groups:
        groups.append(Subgroup("Edad", label, mask))

    _check_each_row_once(groups, rows.shape[0])
    return tuple(groups)


def class_subgroups(
    labels: np.ndarray,
    *,
    attribute: str = "Clase verdadera",
    value_labels: Mapping[int, str] | None = None,
) -> tuple[Subgroup, ...]:
    """Build one subgroup per true class in ``labels``.

    Parameters
    ----------
    labels:
        True class labels, shape ``(n_test,)``.
    attribute:
        Name of the variable shown in the table.
    value_labels:
        Optional mapping from class code to the label shown in the table. A
        code without a label falls back to its number.

    Returns
    -------
    tuple of Subgroup
        One subgroup per class, ordered by class code.

    Raises
    ------
    ValueError
        If ``labels`` is not a non-empty one-dimensional array.
    """
    array = np.asarray(labels)
    if array.ndim != 1 or array.size == 0:
        raise ValueError(f"labels must be a non-empty 1-D array, got shape {array.shape}")
    names = dict(value_labels or {})

    groups: list[Subgroup] = []
    for code in np.unique(array):
        integer_code = int(code)
        text = names.get(integer_code, str(integer_code))
        groups.append(Subgroup(attribute, text, array == integer_code))
    return tuple(groups)


def _check_each_row_once(groups: Sequence[Subgroup], n_rows: int) -> None:
    """Fail if an attribute leaves a test row out or assigns it twice."""
    attributes = list(dict.fromkeys(group.attribute for group in groups))
    for attribute in attributes:
        masks = [group.mask for group in groups if group.attribute == attribute]
        total = np.sum(masks, axis=0)
        if total.shape != (n_rows,) or not np.all(total == 1):
            raise ValueError(f"the {attribute} subgroups do not cover each test row exactly once")
