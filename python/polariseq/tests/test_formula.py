"""Formulas and design matrices for bulk comparisons.

The expected column names and codings are what R 4.6's ``model.matrix`` gave
for the same formula over the same sheet.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from polariseq._formula import confounded, design_matrix, parse

SHEET = pd.DataFrame(
    {
        "a": ["a1", "a2", "a3"] * 4,
        "b": (["b1"] * 3 + ["b2"] * 3) * 2,
        "x": np.linspace(-1.0, 1.0, 12),
        "num": [1, 2, 3, 4] * 3,
        "flag": [True, False] * 6,
    },
    index=[f"s{i + 1}" for i in range(12)],
)

AB = ["(Intercept)", "aa2", "aa3", "bb2"]

COLUMNS = {
    "~ 1": ["(Intercept)"],
    "~ a": ["(Intercept)", "aa2", "aa3"],
    "~ a + b": AB,
    "~ b + a": ["(Intercept)", "bb2", "aa2", "aa3"],
    "~ a*b": [*AB, "aa2:bb2", "aa3:bb2"],
    "~ b*a": ["(Intercept)", "bb2", "aa2", "aa3", "bb2:aa2", "bb2:aa3"],
    "~ b:a + a": ["(Intercept)", "aa2", "aa3", "bb2:aa1", "bb2:aa2", "bb2:aa3"],
    "~ a:b": ["(Intercept)", "aa1:bb1", "aa2:bb1", "aa3:bb1", "aa1:bb2", "aa2:bb2", "aa3:bb2"],
    "~ 0 + a": ["aa1", "aa2", "aa3"],
    "~ a - 1": ["aa1", "aa2", "aa3"],
    "~ 0 + a + b": ["aa1", "aa2", "aa3", "bb2"],
    "~ 0 + b + a": ["bb1", "bb2", "aa2", "aa3"],
    "~ 0 + a*b": ["aa1", "aa2", "aa3", "bb2", "aa2:bb2", "aa3:bb2"],
    "~ x": ["(Intercept)", "x"],
    "~ x*a": ["(Intercept)", "x", "aa2", "aa3", "x:aa2", "x:aa3"],
    "~ x:a": ["(Intercept)", "x:aa1", "x:aa2", "x:aa3"],
    "~ a + x:a": ["(Intercept)", "aa2", "aa3", "aa1:x", "aa2:x", "aa3:x"],
    "~ 0 + x + a": ["x", "aa1", "aa2", "aa3"],
    "~ flag": ["(Intercept)", "flagTRUE"],
    "~ C(num)": ["(Intercept)", "C(num)2", "C(num)3", "C(num)4"],
    "~ num + a": ["(Intercept)", "num", "aa2", "aa3"],
}


@pytest.mark.parametrize("formula", list(COLUMNS))
def test_column_names_are_r_s(formula):
    assert design_matrix(formula, SHEET).columns == COLUMNS[formula]


def test_values_of_a_crossed_design():
    design = design_matrix("~ a*b", SHEET)
    row = design.matrix[4]  # a2, b2
    assert dict(zip(design.columns, row, strict=True)) == {
        "(Intercept)": 1,
        "aa2": 1,
        "aa3": 0,
        "bb2": 1,
        "aa2:bb2": 1,
        "aa3:bb2": 0,
    }


def test_numeric_interaction_values():
    design = design_matrix("~ x:a", SHEET)
    assert design.matrix[4].tolist() == [1.0, 0.0, SHEET["x"].iloc[4], 0.0]


def test_reference_level_from_argument_dtype_and_sorting():
    assert design_matrix("~ a", SHEET, reference={"a": "a3"}).columns == ["(Intercept)", "aa1", "aa2"]
    ordered = SHEET.assign(a=pd.Categorical(SHEET["a"], categories=["a2", "a1", "a3", "unused"]))
    assert design_matrix("~ a", ordered).columns == ["(Intercept)", "aa1", "aa3"]
    assert design_matrix("~ a", ordered).levels["a"] == ["a2", "a1", "a3"]
    # Numbers forced to labels sort as numbers, and print without ".0".
    sheet = pd.DataFrame({"n": [10.0, 2.0, 10.0, 2.0]})
    assert design_matrix("~ C(n)", sheet).columns == ["(Intercept)", "C(n)10"]


def test_an_unknown_reference_level_names_the_closest():
    with pytest.raises(KeyError, match="Did you mean 'a2'"):
        design_matrix("~ a", SHEET, reference={"a": "A2"})


def test_parsing_of_operators():
    assert parse("~ a*b*c").terms == (
        ("a",), ("b",), ("c",), ("a", "b"), ("a", "c"), ("b", "c"), ("a", "b", "c"),
    )  # fmt: skip
    assert parse("~a*b:c").terms == (("a",), ("b", "c"), ("a", "b", "c"))
    assert parse("~ a + b + a + b:a").terms == (("a",), ("b",), ("a", "b"))
    assert parse("~ -1 + a").intercept is False
    assert parse("~ a + 0").intercept is False
    assert parse("~ 1 + a").intercept is True


def test_backticks_name_columns_with_spaces():
    sheet = pd.DataFrame({"cell line": ["x", "y", "x", "y"]})
    assert design_matrix("~ `cell line`", sheet).columns == ["(Intercept)", "cell liney"]


def test_unknown_column_names_the_closest():
    sheet = pd.DataFrame({"condition": list("abab")})
    with pytest.raises(KeyError, match="Did you mean 'condition'") as err:
        design_matrix("~ conditon", sheet)
    assert "Sample columns: 'condition'" in str(err.value)


def test_missing_values_name_the_samples():
    sheet = pd.DataFrame({"condition": ["a", None, "b", "a"], "age": [1.0, 2.0, np.inf, 4.0]}, index=list("wxyz"))
    with pytest.raises(ValueError, match="'condition' has no value for sample\\(s\\) 'x'"):
        design_matrix("~ condition", sheet)
    with pytest.raises(ValueError, match="'age' has no value for sample\\(s\\) 'y'"):
        design_matrix("~ age", sheet)


def test_a_column_with_one_value_is_refused():
    with pytest.raises(ValueError, match="for every sample"):
        design_matrix("~ c", pd.DataFrame({"c": ["a", "a"]}))


@pytest.mark.parametrize(
    "formula, says",
    [
        ("condition", "must start with '~'"),
        ("y ~ a", "must start with '~'"),
        ("~ log(x)", "function log"),
        ("~ a + b - a", "only supported as '- 1'"),
        ("~ .", "not supported"),
        ("~ a +", "column name is missing"),
        ("~ a b", "unexpected 'b'"),
        ("~ (a + b)", "unexpected '\\('"),
        ("~ a^2", "not understood"),
        ("~ 2 + a", "number 2"),
        ("~ C(a) + a", "both with and without C"),
    ],
)
def test_what_is_not_supported_says_so(formula, says):
    with pytest.raises(ValueError, match=says):
        parse(formula)


def test_nothing_in_a_formula_is_run(tmp_path):
    target = tmp_path / "made"
    with pytest.raises(ValueError):
        parse(f"~ __import__('pathlib').Path('{target}').touch()")
    assert not target.exists()


def test_confounded_designs_name_the_columns():
    sheet = pd.DataFrame({"batch": list("aabb"), "condition": list("ccdd")})
    design = design_matrix("~ batch + condition", sheet)
    message = confounded(design.matrix, design.columns)
    assert "'conditiond'" in message and "'batchb'" in message
    empty = design_matrix("~ batch:condition", sheet)
    assert "no sample has that combination" in confounded(empty.matrix, empty.columns)
    full = design_matrix("~ a + b", SHEET)
    assert confounded(full.matrix, full.columns) is None
