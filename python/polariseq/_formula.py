"""Model formulas and design matrices for bulk RNA-seq comparisons.

A small reader for the part of R's formula language that expression designs
use: ``~ a + b``, ``a:b``, ``a*b``, ``C(x)``, ``0 +`` and ``- 1``. The text is
split into tokens and parsed here; no part of it is ever evaluated as code.
Term order, coding and column names follow what R's ``model.matrix`` returns
for the same formula with treatment contrasts.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
import pandas as pd

from polariseq._checks import InputError, listing, suggest

_TOKEN = re.compile(
    r"\s*(?:(?P<quoted>`[^`]+`)|(?P<number>\d+(?![\w.]))|(?P<name>(?:[^\W\d]|\.)[\w.]*)|(?P<op>[~+\-*:()])|(?P<other>\S))"
)
_SUPPORTED = "use column names with +, :, *, C(column), 0 + or - 1"


@dataclass(frozen=True)
class Formula:
    """A parsed formula.

    ``variables`` holds the column names in order of first appearance, and each
    term is a tuple of them in that order. ``forced`` are the ones written as
    ``C(column)``. Terms are ordered as R orders them: main effects first, then
    two-way interactions, and so on.
    """

    text: str
    variables: tuple[str, ...]
    forced: frozenset
    terms: tuple[tuple[str, ...], ...]
    intercept: bool

    def label(self, variable: str) -> str:
        """The name a variable takes in design column names."""
        return f"C({variable})" if variable in self.forced else variable


def _tokens(text: str) -> list[tuple[str, str]]:
    out, at = [], 0
    text = text.rstrip()
    while at < len(text):
        m = _TOKEN.match(text, at)
        kind = m.lastgroup
        value = m.group(kind)
        if kind == "other":
            raise ValueError(f"formula {text!r}: {value!r} is not understood; {_SUPPORTED}")
        out.append((kind, value))
        at = m.end()
    return out


def parse(text: str) -> Formula:
    """Parse a one-sided formula such as ``"~ batch + condition"``."""
    if not isinstance(text, str):
        raise TypeError(f"formula must be a string such as '~ condition', got {type(text).__name__}")
    tokens = _tokens(text)
    if not tokens or tokens[0] != ("op", "~"):
        raise ValueError(f"formula {text!r} must start with '~', for example '~ condition'")
    at = 1
    variables: list[str] = []
    plain, forced = set(), set()

    def peek():
        return tokens[at] if at < len(tokens) else (None, None)

    def take():
        nonlocal at
        token = peek()
        at += 1
        return token

    def fail(why):
        raise ValueError(f"formula {text!r}: {why}; {_SUPPORTED}")

    def variable(kind, value):
        name = value[1:-1] if kind == "quoted" else value
        if name == ".":
            fail("'.' for all columns is not supported, name each column")
        if name not in variables:
            variables.append(name)
        return name

    def atom():
        """One variable, or 0/1 for the intercept."""
        kind, value = take()
        if kind == "number":
            if value not in ("0", "1"):
                fail(f"the number {value} is not a column")
            return value
        if kind == "name" and peek() == ("op", "("):
            if value != "C":
                fail(f"the function {value}() is not supported; make that column in the sample sheet first")
            take()
            kind, value = take()
            if kind not in ("name", "quoted"):
                fail("C() takes one column name")
            name = variable(kind, value)
            forced.add(name)
            if take() != ("op", ")"):
                fail("C() takes one column name")
            return frozenset([name])
        if kind in ("name", "quoted"):
            name = variable(kind, value)
            plain.add(name)
            return frozenset([name])
        fail("a column name is missing" if kind is None else f"unexpected {value!r}")

    def interaction():
        parts = [atom()]
        while peek() == ("op", ":"):
            take()
            parts.append(atom())
        if len(parts) == 1:
            return parts[0]
        if any(isinstance(p, str) for p in parts):
            fail("0 and 1 cannot be part of an interaction")
        return frozenset().union(*parts)

    def cross():
        value = interaction()
        if isinstance(value, str):
            if peek() == ("op", "*"):
                fail("0 and 1 cannot be crossed")
            return value
        terms = [value]
        while peek() == ("op", "*"):
            take()
            other = interaction()
            if isinstance(other, str):
                fail("0 and 1 cannot be crossed")
            terms += [other] + [t | other for t in terms]
        return terms

    terms: list[frozenset] = []
    intercept = True
    sign = "+"
    if peek() == ("op", "-"):
        sign = take()[1]
    while True:
        value = cross()
        if isinstance(value, str):
            if sign == "+":
                intercept = value == "1"
            elif value == "1":
                intercept = False
            else:
                fail("'- 0' is not supported, write '- 1' to drop the intercept")
        elif sign == "-":
            fail("'-' is only supported as '- 1'")
        else:
            terms += [t for t in ([value] if isinstance(value, frozenset) else value) if t not in terms]
        kind, op = take()
        if kind is None:
            break
        if op not in ("+", "-"):
            fail(f"unexpected {op!r}")
        sign = op

    both = sorted(plain & forced)
    if both:
        fail(f"{listing(both)} appears both with and without C()")
    ordered = sorted(terms, key=len)  # stable: order of appearance within a degree
    return Formula(
        text=text,
        variables=tuple(variables),
        forced=frozenset(forced),
        terms=tuple(tuple(v for v in variables if v in t) for t in ordered),
        intercept=intercept,
    )


def level_label(value) -> str:
    """A factor level as text, written the way R writes it."""
    if isinstance(value, (bool, np.bool_)):
        return "TRUE" if value else "FALSE"
    if isinstance(value, (float, np.floating)):
        return str(int(value)) if float(value).is_integer() else format(float(value), ".15g")
    return str(value)


def _is_categorical(column: pd.Series) -> bool:
    return pd.api.types.is_bool_dtype(column) or not pd.api.types.is_numeric_dtype(column)


def _levels(column: pd.Series) -> list[str]:
    """Levels in use: a categorical column's own order, otherwise sorted."""
    if isinstance(column.dtype, pd.CategoricalDtype):
        used = set(column)
        values = [v for v in column.cat.categories if v in used]
    else:
        values = list(pd.unique(column))
        try:
            values.sort()
        except TypeError:
            values.sort(key=level_label)
    return list(dict.fromkeys(level_label(v) for v in values))


def find_level(levels: list[str], value, column: str) -> str:
    """The level matching ``value``, or a message naming the closest one."""
    label = level_label(value)
    if label in levels:
        return label
    raise InputError(
        f"column {column!r} has no level {label!r} in these samples.{suggest(label, levels)} Levels: {listing(levels)}."
    )


@dataclass
class Design:
    """A design matrix with the coding that made it.

    ``matrix`` is samples x coefficients and ``columns`` names the
    coefficients. ``levels`` holds each categorical variable's levels, the
    reference first.
    """

    formula: Formula
    matrix: np.ndarray
    columns: list[str]
    levels: dict[str, list[str]]
    coding: list[list[tuple[str, bool]]]

    def rows(self, frame: pd.DataFrame) -> np.ndarray:
        """Code other rows of values the same way as the samples."""
        return _build(self.formula, self.coding, self.levels, frame)[0]


def _build(formula, coding, levels, frame):
    """The matrix and its column names for one coding."""
    n = len(frame)
    values = {}
    for v in formula.variables:
        if v in levels:
            labels = np.array([level_label(x) for x in frame[v]], dtype=object)
            values[v] = [(level, (labels == level).astype(np.float64)) for level in levels[v]]
        else:
            values[v] = np.asarray(frame[v], dtype=np.float64)
    names, columns = [], []
    if formula.intercept:
        names.append("(Intercept)")
        columns.append(np.ones(n))
    for term in coding:
        block = [("", np.ones(n))]
        for variable, contrasts in term:
            label = formula.label(variable)
            if variable in levels:
                pieces = [(label + level, x) for level, x in values[variable][1 if contrasts else 0 :]]
            else:
                pieces = [(label, values[variable])]
            # The first variable of a term changes fastest, as in model.matrix.
            block = [
                (f"{name}:{piece}" if name else piece, column * x) for piece, x in pieces for name, column in block
            ]
        names += [name for name, _ in block]
        columns += [column for _, column in block]
    matrix = np.column_stack(columns) if columns else np.empty((n, 0))
    return matrix, names


def design_matrix(formula, samples: pd.DataFrame, reference: dict | None = None) -> Design:
    """The design matrix of ``formula`` over a sample sheet.

    ``reference`` maps a categorical column to the level that should come first
    (the one the others are compared with).
    """
    if not isinstance(formula, Formula):
        formula = parse(formula)
    reference = reference or {}
    available = [str(c) for c in samples.columns]
    levels = {}
    for v in formula.variables:
        if v not in samples.columns:
            have = listing(available, limit=20) if available else "none (give a sample sheet with samples=)"
            raise InputError(
                f"formula {formula.text!r}: there is no sample column {v!r}.{suggest(v, available)} "
                f"Sample columns: {have}."
            )
        column = samples[v]
        if isinstance(column, pd.DataFrame):
            raise ValueError(f"the sample sheet has more than one column called {v!r}; rename all but one")
        missing = column.isna().to_numpy()
        if not missing.any() and not _is_categorical(column):
            missing = ~np.isfinite(np.asarray(column, dtype=np.float64))
        if missing.any():
            raise ValueError(
                f"column {v!r} has no value for sample(s) {listing([str(s) for s in samples.index[missing]])}; "
                "fill it in the sample sheet or drop those samples with data.drop([...])"
            )
        if v in formula.forced or _is_categorical(column):
            found = _levels(column)
            if len(found) < 2:
                raise ValueError(
                    f"column {v!r} is {listing(found)} for every sample, so it cannot be part of a comparison; "
                    "take it out of the formula"
                )
            if v in reference:
                first = find_level(found, reference[v], v)
                found = [first] + [x for x in found if x != first]
            levels[v] = found

    # Which categorical variables are coded against a reference (True) and which
    # get one column per level (False): the rule R's model.matrix follows.
    coding, previous = [], []
    constant = formula.intercept
    for term in formula.terms:
        coded = []
        for v in term:
            rest = set(term) - {v}
            if v not in levels:
                contrasts = False
            elif rest:
                contrasts = any(rest <= seen for seen in previous)
            else:
                contrasts, constant = constant, True
            coded.append((v, contrasts))
        coding.append(coded)
        previous.append(set(term))

    matrix, names = _build(formula, coding, levels, samples)
    if not names:
        raise ValueError(f"formula {formula.text!r} has no columns: there is nothing to fit")
    repeated = sorted({x for x in names if names.count(x) > 1})
    if repeated:
        raise ValueError(f"two design columns are both called {listing(repeated)}; rename a column or a level")
    return Design(formula, matrix, names, levels, coding)


def confounded(matrix: np.ndarray, columns: list[str]) -> str | None:
    """A message naming the design columns that carry the same information, or None."""
    norms = np.linalg.norm(matrix, axis=0)
    empty = [c for c, x in zip(columns, norms, strict=True) if x == 0]
    if empty:
        return (
            f"design column(s) {listing(empty)} are zero for every sample, because no sample has that "
            "combination of levels. Drop the interaction, or join the two columns into one and compare its levels."
        )
    scaled = matrix / norms
    independent: list[int] = []
    for j in range(scaled.shape[1]):
        if np.linalg.matrix_rank(scaled[:, independent + [j]]) > len(independent):
            independent.append(j)
            continue
        weights = np.linalg.lstsq(scaled[:, independent], scaled[:, j], rcond=None)[0]
        partners = [columns[i] for i, w in zip(independent, weights, strict=True) if abs(w) > 1e-8]
        return (
            f"the design is confounded: column {columns[j]!r} is fully determined by {listing(partners)}, "
            "so their effects cannot be told apart. Take one of those variables out of the formula "
            "(or add samples that separate them)."
        )
    return None
