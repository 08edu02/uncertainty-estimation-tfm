"""Tests for the subgroup masks used by the tables."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from uq.subgroups import class_subgroups, credit_subgroups


def sample_credit_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "sex": [1, 2, 1, 2, 1, 2, 1, 2],
            "education": [1, 2, 3, 4, 0, 5, 6, 2],
            "age": [25, 35, 45, 55, 29, 30, 39, 40],
        }
    )


def test_credit_subgroups_cover_every_selected_row_once() -> None:
    frame = sample_credit_frame()
    indices = [0, 1, 2, 3, 4, 5, 6, 7]

    groups = credit_subgroups(frame, indices)

    attributes = list(dict.fromkeys(group.attribute for group in groups))
    assert attributes == ["Sexo", "Educación", "Edad"]
    for attribute in attributes:
        masks = [group.mask for group in groups if group.attribute == attribute]
        assert all(mask.dtype == bool for mask in masks)
        total = np.sum(masks, axis=0)
        assert np.all(total == 1)


def test_credit_subgroups_follow_the_declared_codes_and_age_bins() -> None:
    frame = sample_credit_frame()
    indices = [0, 1, 2, 3, 4, 5, 6, 7]

    groups = {group.label: group.mask for group in credit_subgroups(frame, indices)}

    assert groups["Sexo: hombre (1)"].tolist() == [
        True,
        False,
        True,
        False,
        True,
        False,
        True,
        False,
    ]
    assert groups["Educación: otros (0, 4-6)"].tolist() == [
        False,
        False,
        False,
        True,
        True,
        True,
        True,
        False,
    ]
    assert groups["Edad: < 30 años"][[0, 4]].all()
    assert groups["Edad: 30-39 años"][[1, 5, 6]].all()
    assert groups["Edad: 40-49 años"][[2, 7]].all()
    assert groups["Edad: ≥ 50 años"][3]


def test_credit_subgroups_respect_the_order_of_the_indices() -> None:
    frame = sample_credit_frame()

    groups = credit_subgroups(frame, [7, 0])

    by_label = {group.label: group.mask.tolist() for group in groups}
    assert by_label["Sexo: hombre (1)"] == [False, True]
    assert by_label["Edad: 40-49 años"] == [True, False]
    assert by_label["Edad: < 30 años"] == [False, True]


@pytest.mark.parametrize(
    ("indices", "message"),
    [
        ([0, 0], "repeat"),
        ([0, 8], "lie in"),
        ([], "non-empty"),
        ([0.0, 1.0], "integers"),
    ],
)
def test_credit_subgroups_reject_invalid_indices(indices, message) -> None:
    with pytest.raises(ValueError, match=message):
        credit_subgroups(sample_credit_frame(), indices)


def test_credit_subgroups_reject_missing_columns() -> None:
    with pytest.raises(ValueError, match="missing columns"):
        credit_subgroups(sample_credit_frame().drop(columns=["age"]), [0, 1])


def test_credit_subgroups_reject_unknown_education_codes() -> None:
    frame = sample_credit_frame()
    frame.loc[0, "education"] = 9

    with pytest.raises(ValueError, match="unexpected education codes"):
        credit_subgroups(frame, [0, 1])


def test_class_subgroups_split_the_rows_by_true_label() -> None:
    labels = np.array([0, 1, 0, 1, 1])

    groups = class_subgroups(
        labels,
        value_labels={0: "normal (0)", 1: "neumonía (1)"},
    )

    assert [group.label for group in groups] == [
        "Clase verdadera: normal (0)",
        "Clase verdadera: neumonía (1)",
    ]
    assert groups[0].mask.tolist() == [True, False, True, False, False]
    assert groups[1].mask.tolist() == [False, True, False, True, True]


def test_a_label_without_a_name_falls_back_to_its_number() -> None:
    groups = class_subgroups(np.array([0, 0]))

    assert len(groups) == 1
    assert groups[0].attribute == "Clase verdadera"
    assert groups[0].value == "0"
    assert groups[0].mask.tolist() == [True, True]
