"""The session's settings: the memory and thread budget, and the workflow."""

from __future__ import annotations

import os

from polariseq._polariseq import set_threads as _set_threads
from polariseq._polariseq import thread_count as _thread_count
from polariseq.resources import Budget, Resources, detect_resources

# The active budget: what Polariseq may use. Detected from the machine on
# first use and overridable with `set_budget`. Detection is lazy so that
# importing the package never shells out or touches the filesystem.
_BUDGET: Budget | None = None


def _apply_threads(b: Budget, *, asked: bool) -> Budget:
    """Size the worker pool from the budget, and never fatally; returns the budget
    with the thread count the pool really has.

    Rayon's global pool is built on first use and cannot be resized. When the
    count was asked for (``set_budget(threads=...)``) and parallel work has
    already sized the pool otherwise, that is worth a warning: silently
    ignoring it would leave the user believing a setting they do not have.
    When nobody asked (the budget detected on first use, or ``set_budget``
    without ``threads``), there is nothing to warn about: the budget takes the
    pool's count, so the memory estimates that depend on it stay true. Asking
    again for the count the pool already has is a no-op, so this runs every
    time a budget is set rather than only once: an earlier "only once" flag let
    `set_budget(threads=4)` return quietly after the detected count had been
    applied first (measured 2026-09-19: 12 threads on a 12-thread laptop, 48
    on a cluster node).
    """
    try:
        _set_threads(b.threads)
    except RuntimeError as exc:
        running = _thread_count()
        if asked:
            import warnings

            warnings.warn(
                f"could not set the worker pool to {b.threads} threads ({exc}); "
                f"continuing with {running}",
                RuntimeWarning,
                stacklevel=3,
            )
        return b.with_overrides(threads=running)
    return b

#: Which defaults the steps use when an argument is left out (see :func:`set_workflow`).
WORKFLOWS = ("polariseq", "scanpy")

#: POLARISEQ_WORKFLOW=scanpy starts a process in the 'scanpy' workflow (benchmark harnesses, tests).
_WORKFLOW = os.environ.get("POLARISEQ_WORKFLOW", "polariseq")

if _WORKFLOW not in WORKFLOWS:
    raise ValueError(f"POLARISEQ_WORKFLOW must be one of {WORKFLOWS}, not {_WORKFLOW!r}")


def set_workflow(name: str) -> None:
    """Choose the default settings of the analysis steps.

    ``'polariseq'`` (the default): genes are ranked as Scanpy's seurat flavor ranks them, among the
    genes detected in more than 1% of the cells. In the one-call pipeline, each cell is normalized
    again over the selected genes (to 1,000, then log, as Scarf does) and each gene is standardized
    before PCA. UMAP starts from the multilevel spectral start, with a minimum distance of 0.5 and 100
    rounds above 10,000 cells. On the human fetal atlas these defaults gave clusters closer to the
    published cell types (normalized mutual information 0.80 against 0.55) and one coherent UMAP of
    the 4 million cells.

    ``'scanpy'``: the steps as Scanpy defines them: the seurat ranking over all genes, no second
    normalization, and UMAP from the spectral start with a minimum distance of 0.1 and 500 rounds up
    to 10,000 cells, otherwise 200. Use it to compare with Scanpy step by step.

    An argument you give explicitly always wins over the workflow.

    Args:
        name: ``'polariseq'`` or ``'scanpy'``.

    Examples:
        ```python
        ps.set_workflow("scanpy")
        ps.workflow()          # "scanpy"
        ```

    See also:
        ``ps.workflow``.
    """
    global _WORKFLOW
    if name not in WORKFLOWS:
        raise ValueError(f"workflow must be one of {WORKFLOWS}, not {name!r}")
    _WORKFLOW = name


def workflow() -> str:
    """The workflow in force, set with ``set_workflow``.

    Returns:
        ``"polariseq"`` or ``"scanpy"``.

    See also:
        ``ps.set_workflow``.

    Examples:
        ```python
        ps.workflow()          # "polariseq" unless changed
        ```
    """
    return _WORKFLOW


def budget() -> Budget:
    """The budget in force: the memory and threads Polariseq may use.

    Detected the first time it is needed (three quarters of the available memory, and the machine's
    performance cores), unless ``set_budget`` set it.

    Returns:
        The budget.

    Examples:
        ```python
        print(ps.budget())
        ```

    See also:
        ``ps.set_budget``, ``ps.resources``.
    """
    global _BUDGET
    if _BUDGET is None:
        _BUDGET = _apply_threads(Budget.detect(), asked=False)
    return _BUDGET


def resources() -> Resources:
    """What this machine has: its memory (total and available), cores and scratch space.

    ``available_source`` says how the available memory was found, since a measured figure and an
    estimate deserve different trust.

    Returns:
        The machine's resources.

    Examples:
        ```python
        >>> ps.resources()
        Resources(ram=8.6 GB total, 3.1 GB available [vm_stat], cores=4P/8, ...)
        ```

    See also:
        ``ps.budget``, ``ps.set_budget``.
    """
    return detect_resources(budget().spill_dir)


def set_budget(
    *,
    ram_gb: float | None = None,
    threads: int | None = None,
    spill_dir: str | None = None,
    spill_gb: float | None = None,
    allow_lossy: bool | None = None,
) -> Budget:
    """Set the memory and threads Polariseq may use.

    Set it before the first step. Anything you leave out stays as detected. A pinned ``ram_gb`` also
    makes two runs of a script identical out of core, where the block size follows the budget.

    Args:
        ram_gb: The most memory, in gigabytes, Polariseq may hold.
        threads: The worker threads of every parallel step. They are set once per Python session.
        spill_dir: The folder for out-of-core scratch files.
        spill_gb: The most space those files may take.
        allow_lossy: Let the planner trade accuracy for fit. Off by default: Polariseq picks a slower
            exact plan over a faster approximate one unless asked, and reports any approximation it
            makes.

    Returns:
        The new budget.

    Examples:
        ```python
        ps.set_budget(ram_gb=6, threads=4)
        ```

    See also:
        ``ps.budget``, ``ps.plan``, ``ps.resources``.
    """
    global _BUDGET
    from polariseq import _checks

    for arg, value, whole in (("ram_gb", ram_gb, False), ("threads", threads, True),
                              ("spill_gb", spill_gb, False)):
        _checks.positive(arg, value, what="set_budget", integer=whole)
    # Not `budget()`: on first use that detects the machine *and* sizes the
    # worker pool from the detected cores, after which the pool cannot take
    # the thread count asked for here.
    base = _BUDGET if _BUDGET is not None else Budget.detect()
    _BUDGET = base.with_overrides(
        ram_gb=ram_gb,
        threads=threads,
        spill_dir=spill_dir,
        spill_gb=spill_gb,
        allow_lossy=allow_lossy,
    )
    if _BUDGET.spill_dir:
        import os

        os.makedirs(_BUDGET.spill_dir, exist_ok=True)
    _BUDGET = _apply_threads(_BUDGET, asked=threads is not None)
    return _BUDGET


def set_resources(
    max_ram_gb: float | None = None,
    max_ssd_gb: float | None = None,
    spill_dir: str | None = None,
) -> Budget:
    """Deprecated alias for :func:`set_budget`.

    Kept because it is documented in the beta quickstart. Note the change in
    behaviour: limits are now *detected* from the machine by default instead
    of defaulting to 8 GB regardless of what the machine has.
    """
    return set_budget(ram_gb=max_ram_gb, spill_gb=max_ssd_gb, spill_dir=spill_dir)


class BudgetWarning(UserWarning):
    """An in-memory load is predicted to exceed the active budget.

    The budget bounds the out-of-core mode only; a matrix held in memory is
    as large as the data. This warning is how the in-memory mode says so —
    it never stops the run. Silence it with
    ``warnings.filterwarnings("ignore", category=ps.BudgetWarning)``.
    """
