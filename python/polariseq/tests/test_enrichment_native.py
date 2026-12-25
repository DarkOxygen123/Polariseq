"""The native enrichment functions against fgsea, R's phyper and exact enumeration.

The references in data/enrichment_reference.json come from
reproduce/benchmarks/relicence/enrichment_reference.R (fgsea and R run as black boxes).
Run this file as a script to print the differences.

Ties in the statistic: the functions take genes already ranked, so equal statistics stay in the
order the caller gives them. Another order of tied genes can give another score. fgsea's
calcGseaStat does the same with the same order, which is what the tied cases compare.

NES and p are Monte Carlo estimates in Polariseq and in fgsea, so they are compared as means
over many seeds against the standard errors of those means.
"""

import hashlib
import json
import subprocess
import sys
from fractions import Fraction
from functools import lru_cache
from itertools import chain, combinations
from math import comb
from pathlib import Path

import numpy as np
import pytest
from polariseq import _polariseq as native

DATA = Path(__file__).parent / "data"
REFERENCE = json.loads((DATA / "enrichment_reference.json").read_text())
SCORES = {c["name"]: c for c in REFERENCE["score"]}
MONTE = REFERENCE["monte"]
ES_TOL = 1e-12
ORA_RTOL = 1e-10
# Largest accepted difference of two means, in standard errors of the difference. The seeds
# are fixed, so the outcome does not change from run to run.
Z_MAX = 4.0
# Exact cases: 30 genes, sets of 6, all 593,775 of them.
EXACT_N, EXACT_K = 30, 6
EXACT_SETS = {
    "top": [0, 1, 2, 3, 4, 5],
    "near_top": [0, 1, 2, 3, 5, 8],
    "upper": [0, 2, 4, 7, 9, 13],
    "middling": [1, 6, 11, 16, 21, 26],
    "lower": [14, 19, 22, 24, 27, 29],
    "bottom": [24, 25, 26, 27, 28, 29],
}
FIELDS = ("es", "nes", "p_value", "log2err", "peak")


def flat(sets):
    """set_offsets and set_genes of a list of sets."""
    offsets = np.cumsum([0] + [len(s) for s in sets]).astype(np.int64)
    genes = np.fromiter(chain.from_iterable(sets), dtype=np.uint32, count=int(offsets[-1]))
    return offsets, genes


def gsea(stats, sets, **options):
    return native.gsea_prerank(np.asarray(stats, dtype=np.float64), *flat(sets), **options)


# ── score and peak ────────────────────────────────────────────────────────


def score_differences(case):
    """The largest difference of the scores and the number of differing peaks."""
    got = gsea(case["stats"], case["sets"], exponent=float(case["exponent"]), permutations=10)
    es = np.array(case["es"], dtype=np.float64)
    gap = float(np.max(np.abs(got["es"] - es)))
    # fgsea has no peak for a score of 0 (jsonlite writes NA as a string).
    peaks = sum(
        int(ours) != theirs for ours, theirs, score in zip(got["peak"], case["peak"], es, strict=True)
        if score != 0.0
    )
    return gap, peaks


@pytest.mark.parametrize("name", list(SCORES))
def test_score_and_peak_are_fgseas(name):
    gap, peaks = score_differences(SCORES[name])
    assert gap <= ES_TOL
    assert peaks == 0


def test_a_balanced_set_scores_zero():
    got = gsea([3.0, 2.0, 1.0, -1.0, -2.0, -3.0], [[0, 5]])
    assert got["es"][0] == 0.0


# ── NES and p against fgsea ───────────────────────────────────────────────


@lru_cache(maxsize=1)
def monte_runs():
    """log10 p and NES of the reference sets, one row per seed."""
    runs = [
        gsea(MONTE["stats"], MONTE["sets"], permutations=MONTE["permutations"], seed=seed)
        for seed in range(MONTE["seeds"])
    ]
    return np.log10([r["p_value"] for r in runs]), np.array([r["nes"] for r in runs])


def monte_table():
    """Per set and quantity: our mean, fgsea's mean, both standard errors and z."""
    log_p, nes = monte_runs()
    seeds = MONTE["seeds"]
    out = {}
    for key, ours in (("log10_p", log_p), ("nes", nes)):
        mean = ours.mean(axis=0)
        se = ours.std(axis=0, ddof=1) / np.sqrt(seeds)
        theirs = np.array(MONTE[f"mean_{key}"])
        their_se = np.array(MONTE[f"sd_{key}"]) / np.sqrt(seeds)
        z = (mean - theirs) / np.hypot(se, their_se)
        out[key] = (mean, se, theirs, their_se, z)
    return out


def test_the_reference_sets_cover_the_range_of_p():
    log_p = np.array(MONTE["mean_log10_p"])
    assert MONTE["seeds"] >= 20
    assert log_p.max() > np.log10(0.5) and log_p.min() < -20


@pytest.mark.parametrize("key", ["log10_p", "nes"])
def test_means_over_seeds_agree_with_fgsea(key):
    z = monte_table()[key][4]
    assert np.abs(z).max() < Z_MAX, np.round(z, 2)


# ── p against every gene set ──────────────────────────────────────────────


def exact_stats():
    return np.sort(np.random.default_rng(5).normal(size=EXACT_N))[::-1].copy()


def numpy_scores(weights, sets):
    """Enrichment score of every row of `sets`, written apart from the Rust code."""
    n, k = weights.size, sets.shape[1]
    w = weights[sets]
    cum = np.cumsum(w, axis=1)
    total = cum[:, -1:]
    tops = cum / total - (sets - np.arange(k)) / (n - k)
    bottoms = tops - w / total
    high, low = tops.max(axis=1), bottoms.min(axis=1)
    return np.where(high == -low, 0.0, np.where(high > -low, high, low))


@lru_cache(maxsize=1)
def exact_p():
    """The share of same-sign sets at least as extreme, over every set of the size."""
    stats = exact_stats()
    weights = np.abs(stats)
    total = comb(EXACT_N, EXACT_K)
    every = np.fromiter(
        chain.from_iterable(combinations(range(EXACT_N), EXACT_K)),
        dtype=np.int16,
        count=total * EXACT_K,
    ).reshape(total, EXACT_K)
    null = numpy_scores(weights, every)
    observed = numpy_scores(weights, np.array(list(EXACT_SETS.values())))
    out = []
    for es in observed:
        if es >= 0:
            out.append(np.count_nonzero(null >= es * (1 - 1e-12)) / np.count_nonzero(null >= 0))
        else:
            out.append(np.count_nonzero(null <= es * (1 - 1e-12)) / np.count_nonzero(null <= 0))
    return observed, np.array(out)


def exact_table(seeds=30):
    """Exact p, our mean log10 p over `seeds` seeds and its standard error."""
    sets = list(EXACT_SETS.values())
    log_p = np.log10([gsea(exact_stats(), sets, seed=s)["p_value"] for s in range(seeds)])
    es, p = exact_p()
    return es, p, log_p.mean(axis=0), log_p.std(axis=0, ddof=1) / np.sqrt(seeds)


def test_p_agrees_with_the_enumeration_of_every_set():
    es, p, mean, se = exact_table()
    got = gsea(exact_stats(), list(EXACT_SETS.values()))
    np.testing.assert_allclose(got["es"], es, rtol=0, atol=ES_TOL)
    # Both routes are reached: p that 1,000 permutations resolve and p far below that.
    assert p.min() < 1e-5 and p.max() > 0.1
    z = (mean - np.log10(p)) / se
    assert np.abs(z).max() < Z_MAX, np.round(z, 2)


# ── the null ──────────────────────────────────────────────────────────────


def null_p(seed=0):
    """p of 2,000 random sets of 100 sizes."""
    rng = np.random.default_rng(seed)
    stats = np.sort(rng.normal(size=3000))[::-1].copy()
    sets = [rng.choice(3000, size=size, replace=False) for size in range(10, 110) for _ in range(20)]
    return gsea(stats, sets, seed=seed)["p_value"]


def distance_from_uniform(p):
    """The Kolmogorov-Smirnov distance."""
    p = np.sort(p)
    steps = np.arange(p.size + 1) / p.size
    return float(max(np.max(steps[1:] - p), np.max(p - steps[:-1])))


def test_p_is_uniform_for_random_sets():
    p = null_p()
    assert np.isfinite(p).all() and p.min() > 0 and p.max() <= 1
    # The 0.1% point of the distance for 2,000 independent uniforms is 0.044.
    assert distance_from_uniform(p) < 0.044
    for level in (0.01, 0.05, 0.5):
        share = np.mean(p < level)
        assert abs(share - level) < 4 * np.sqrt(level * (1 - level) / p.size), (level, share)


# ── the same seed gives the same bytes ────────────────────────────────────


def digest(result):
    return hashlib.sha256(b"".join(result[f].tobytes() for f in FIELDS)).hexdigest()


def one_run(threads):
    """Run in a process of its own: the worker pool is sized once."""
    native.set_threads(threads)
    assert native.thread_count() == threads
    print(digest(gsea(MONTE["stats"], MONTE["sets"], seed=7)))


def test_same_bytes_with_1_and_8_threads():
    out = [
        subprocess.run(
            [sys.executable, __file__, "threads", str(threads)],
            capture_output=True, text=True, check=True,
        ).stdout
        for threads in (1, 8)
    ]
    assert out[0] == out[1] and len(out[0].strip()) == 64


def test_a_set_does_not_depend_on_the_other_sets_or_their_order():
    stats, sets = MONTE["stats"], MONTE["sets"]
    whole = gsea(stats, sets, seed=11)
    order = np.random.default_rng(1).permutation(len(sets))
    picks = [order, order[::2], order[1::2]] + [[i] for i in range(len(sets))]
    for pick in picks:
        part = gsea(stats, [sets[i] for i in pick], seed=11)
        for field in FIELDS:
            assert part[field].tobytes() == whole[field][pick].tobytes(), (field, list(pick))


def test_the_order_of_genes_within_a_set_does_not_matter():
    stats, sets = MONTE["stats"], MONTE["sets"]
    backwards = gsea(stats, [s[::-1] for s in sets], seed=11)
    assert digest(backwards) == digest(gsea(stats, sets, seed=11))


def test_another_seed_gives_another_estimate():
    stats, sets = MONTE["stats"], MONTE["sets"]
    a, b = gsea(stats, sets, seed=0), gsea(stats, sets, seed=1)
    assert a["es"].tobytes() == b["es"].tobytes()
    assert np.all(a["p_value"] != b["p_value"])


# ── the ends of the range ─────────────────────────────────────────────────


def test_p_below_eps_is_eps_without_an_error_estimate():
    stats, sets = MONTE["stats"], MONTE["sets"]
    got = gsea(stats, sets, eps=1e-10)
    deep = np.array(MONTE["mean_log10_p"]) < -13
    assert deep.any()
    assert np.all(got["p_value"][deep] == 1e-10) and np.isnan(got["log2err"][deep]).all()
    assert np.all(got["p_value"] >= 1e-10)


def test_p_is_not_zero_with_eps_zero():
    got = gsea(np.arange(400.0, 0.0, -1.0), [list(range(100))], eps=0.0)
    assert got["es"][0] == pytest.approx(1.0)
    assert 0.0 < got["p_value"][0] < 1e-60


def test_no_null_score_of_the_sign_gives_nan():
    # Every statistic but the last is 0, so a set with the last gene scores about -1 and a set
    # without it, scored with even weights, can be negative too. With two permutations some
    # seeds draw no negative one.
    stats = [0.0] * 9 + [-5.0]
    seen = False
    for seed in range(200):
        got = gsea(stats, [[9]], seed=seed, permutations=1)
        if np.isnan(got["p_value"][0]):
            seen = True
            assert np.isnan(got["nes"][0]) and np.isnan(got["log2err"][0])
        else:
            assert 0.0 < got["p_value"][0] <= 1.0
    assert seen


# ── over-representation ───────────────────────────────────────────────────


def ora_reference():
    """(ours, R's) over every reference row."""
    rows = REFERENCE["ora"]
    columns = {k: np.array(rows[k], dtype=np.float64) for k in ("N", "n", "K", "k", "p")}
    ours = np.full(columns["p"].shape, np.nan)
    pairs = np.stack([columns["N"], columns["n"]], axis=1)
    for background, selected in np.unique(pairs, axis=0):
        here = (columns["N"] == background) & (columns["n"] == selected)
        ours[here] = native.ora_test(
            columns["k"][here].astype(np.uint64),
            columns["K"][here].astype(np.uint64),
            int(selected),
            int(background),
        )
    return ours, columns


def test_ora_is_phyper():
    ours, columns = ora_reference()
    theirs = columns["p"]
    assert theirs.min() < 1e-300
    assert (columns["k"] == 0).any()
    assert ((columns["k"] == np.minimum(columns["K"], columns["n"])) & (columns["k"] > 0)).any()
    np.testing.assert_allclose(ours, theirs, rtol=ORA_RTOL, atol=0)
    assert ours.min() > 0 and ours.max() <= 1
    assert np.all(ours[columns["k"] == 0] == 1.0)


def exact_tail(overlap, size, selected, background):
    """P(X >= overlap) in integers."""
    ways = sum(
        comb(size, x) * comb(background - size, selected - x)
        for x in range(overlap, min(size, selected) + 1)
    )
    return Fraction(ways, comb(background, selected))


@pytest.mark.parametrize("background", [61_000, 1_000_000, 10_000_000])
def test_ora_holds_for_a_large_background(background):
    # ln(background!) is far larger than ln p, so differences of it must not lose its rounding.
    size, selected = 80, 400
    overlaps = [1, 2, 5, 20]
    got = native.ora_test(u64(*overlaps), u64(*[size] * len(overlaps)), selected, background)
    for p, overlap in zip(got, overlaps, strict=True):
        exact = exact_tail(overlap, size, selected, background)
        assert abs(float((Fraction(float(p)) - exact) / exact)) < 1e-12, (overlap, p)


# ── what is refused ───────────────────────────────────────────────────────

GOOD = dict(
    stats=np.array([3.0, 2.0, 1.0, -1.0]),
    set_offsets=np.array([0, 2], dtype=np.int64),
    set_genes=np.array([0, 1], dtype=np.uint32),
)
BAD_GSEA = {
    "unsorted": (dict(stats=np.array([1.0, 2.0, 0.0, -1.0])), "descending"),
    "not finite": (dict(stats=np.array([np.inf, 2.0, 1.0, -1.0])), "finite"),
    "one gene": (dict(stats=np.array([1.0])), "at least 2"),
    "first offset": (dict(set_offsets=np.array([1, 2], dtype=np.int64)), "start at 0"),
    "last offset": (dict(set_offsets=np.array([0, 1], dtype=np.int64)), "start at 0"),
    "falling offsets": (dict(set_offsets=np.array([0, 3, 2], dtype=np.int64)), "decrease"),
    "empty set": (dict(set_offsets=np.array([0, 0, 2], dtype=np.int64)), "at least 1"),
    "every gene": (
        dict(set_offsets=np.array([0, 4], dtype=np.int64),
             set_genes=np.arange(4, dtype=np.uint32)),
        "fewer than",
    ),
    "outside": (dict(set_genes=np.array([0, 4], dtype=np.uint32)), "outside"),
    "twice": (dict(set_genes=np.array([1, 1], dtype=np.uint32)), "twice"),
    "exponent": (dict(exponent=-1.0), "exponent"),
    "overflow": (dict(exponent=2000.0), "overflow"),
    "permutations": (dict(permutations=0), "permutations"),
    "eps": (dict(eps=2.0), "eps"),
}


@pytest.mark.parametrize("name", list(BAD_GSEA))
def test_gsea_refuses(name):
    change, message = BAD_GSEA[name]
    args = {**GOOD, **change}
    stats, offsets, genes = (args.pop(k) for k in ("stats", "set_offsets", "set_genes"))
    with pytest.raises(ValueError, match=message) as raised:
        native.gsea_prerank(stats, offsets, genes, **args)
    assert type(raised.value) is ValueError


def u64(*values):
    return np.array(values, dtype=np.uint64)


BAD_ORA = {
    "lengths": ((u64(1, 1), u64(2), 3, 10), "one value per set"),
    "selection": ((u64(1), u64(2), 11, 10), "more genes are selected"),
    "set": ((u64(1), u64(11), 3, 10), "larger than the background"),
    "overlap of the set": ((u64(3), u64(2), 5, 10), "overlap is larger"),
    "overlap of the selection": ((u64(4), u64(6), 3, 10), "overlap is larger"),
    "background": ((u64(1), u64(2), 3, 10**8), "at most"),
}


@pytest.mark.parametrize("name", list(BAD_ORA))
def test_ora_refuses(name):
    args, message = BAD_ORA[name]
    with pytest.raises(ValueError, match=message) as raised:
        native.ora_test(*args)
    assert type(raised.value) is ValueError


def test_no_sets_give_empty_results():
    got = gsea([2.0, 1.0], [])
    assert all(got[f].size == 0 for f in FIELDS)
    assert native.ora_test(u64(), u64(), 0, 10).size == 0


if __name__ == "__main__" and sys.argv[1:2] == ["threads"]:
    one_run(int(sys.argv[2]))
elif __name__ == "__main__":
    print("enrichment score and peak against fgsea::calcGseaStat")
    for name, case in SCORES.items():
        gap, peaks = score_differences(case)
        print(f"  {name:20s} sets {len(case['sets']):3d}  |ES| difference {gap:.1e}  peaks differing {peaks}")

    print(f"\nmeans over {MONTE['seeds']} seeds (ours, fgsea, difference in standard errors)")
    table = monte_table()
    for i, genes in enumerate(MONTE["sets"]):
        lp, nes = table["log10_p"], table["nes"]
        print(
            f"  s{i + 1:02d} size {len(genes):3d}  "
            f"log10 p {lp[0][i]:8.3f} ({lp[1][i]:.3f}) {lp[2][i]:8.3f} ({lp[3][i]:.3f}) z {lp[4][i]:5.2f}  "
            f"NES {nes[0][i]:6.3f} {nes[2][i]:6.3f} z {nes[4][i]:5.2f}"
        )
    for key, row in table.items():
        print(f"  {key}: largest |z| {np.abs(row[4]).max():.2f}, mean z {row[4].mean():.2f}")

    es, p, mean, se = exact_table()
    print(f"\nagainst all {comb(EXACT_N, EXACT_K):,} sets of {EXACT_K} of {EXACT_N} genes, 30 seeds")
    for name, e, exact, m, s in zip(EXACT_SETS, es, p, mean, se, strict=True):
        print(
            f"  {name:9s} ES {e:6.3f}  exact log10 p {np.log10(exact):7.3f}  "
            f"ours {m:7.3f} ({s:.3f})  z {(m - np.log10(exact)) / s:5.2f}"
        )

    print("\nrandom sets: distance of p from uniform (2,000 sets per seed)")
    for seed in range(5):
        p_null = null_p(seed)
        print(
            f"  seed {seed}: {distance_from_uniform(p_null):.4f}  share below 0.01 "
            f"{np.mean(p_null < 0.01):.4f}, 0.05 {np.mean(p_null < 0.05):.4f}"
        )

    ours, columns = ora_reference()
    theirs = columns["p"]
    print(
        f"\nORA against phyper: {theirs.size} rows, smallest p {theirs.min():.1e}, "
        f"largest relative difference {np.max(np.abs(ours - theirs) / theirs):.1e}"
    )
