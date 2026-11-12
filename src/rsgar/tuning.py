r"""Operating-point selection on the calibration split (stage ``tune`` of
``scripts/run_rq_experiments.py``).

The restoration operating point (``severity_floor`` × veil ``dcp_power`` ×
``high_operator``, the latter one of ``native`` | ``li_brown`` | ``yang``) trades
suppression in contaminated regions against damage to clean regions.  The
selection rule is

1. split the calibration images into ``n_folds`` folds **grouped by
   transmission source** (:func:`rsgar.utils.group_folds`), so that crops of one
   photograph never appear in two folds;
2. for every setting and every image compute the *low-severity loss*: PSNR of
   the untouched input inside the oracle low-severity mask minus the PSNR of the
   output inside the same mask (positive = damage);
3. a setting is **admissible** only if, in *every* fold,

   a. the mean low-severity loss is at most ``max_low_loss`` dB (*mean
      condition*), and
   b. the share of images whose low-severity loss exceeds ``tail_loss`` dB
      (default: the same limit as (a)) is at most ``max_tail_share`` (*tail
      condition*);

4. among admissible settings pick the highest mean global PSNR over all
   images; if no setting is admissible, pick the least-violating one (see
   :func:`select_operating_point`) and flag the fallback.

Requiring the bound on each fold, rather than on the pooled mean, removes
settings that satisfy it only on average and miss it on a subset of sources –
the failure seen when the pooled rule transferred from calibration (0.93 dB) to
test (1.24 dB).  The tail condition removes settings whose fold *means* are fine
while a minority of images is damaged badly: with the mean condition alone the
worst calibration fold lost 0.77 dB but the test split lost 1.33 dB, driven by
the ~19 % of images that lose more than 1 dB.

:func:`select_simplest_variant` applies the same per-fold statistics
(:func:`fold_statistics`) to named pipeline variants and returns the simplest
one that is as good as the best.
"""

from __future__ import annotations

import copy
from typing import Dict, List, Mapping, Optional, Sequence

import numpy as np

from .utils import group_folds

RULE = ("max mean global PSNR subject to, in every one of {n_folds} source-grouped folds of the calibration split "
        "(worst fold), a mean low-severity PSNR loss <= {max_loss:g} dB and a share of images losing more than "
        "{tail_loss:g} dB in low-severity regions <= {max_tail_share:g}; if no setting qualifies, the setting with "
        "the smallest summed relative excess over the two limits")
RULE_ID = "worst_fold_tail"

DEFAULT_MAX_LOW_LOSS = 1.0      # dB
DEFAULT_MAX_TAIL_SHARE = 0.10   # config key: tuning.max_tail_share
# values of restoration.high_operator that the grid may search (the same tuple as
# rsgar.restoration.regime_operators.HIGH_OPERATORS; "yang" = severity-weighted Yang et al. 2019 solve)
HIGH_OPERATORS = ("native", "li_brown", "yang")

#: keys that :func:`fold_statistics` returns; they appear in every candidate / variant record
FOLD_STAT_KEYS = ("fold_low_loss", "fold_tail_share", "fold_n_low", "fold_n_tail", "worst_fold_low_loss",
                  "worst_fold_tail_share", "admissible_mean_loss", "admissible_tail", "admissible", "violation")

_SHARE_EPS = 1e-12


def _nanmean(values) -> float:
    v = np.asarray([np.nan if x is None else x for x in values], dtype=np.float64)
    v = v[np.isfinite(v)]
    return float(v.mean()) if len(v) else float("nan")


def _finite_max(values) -> float:
    v = [float(x) for x in values if np.isfinite(x)]
    return max(v) if v else float("nan")


def _check_limits(max_low_loss: float, max_tail_share: float, tail_loss: Optional[float]):
    max_low_loss = float(max_low_loss)
    max_tail_share = float(max_tail_share)
    tail_loss = max_low_loss if tail_loss is None else float(tail_loss)
    if not 0.0 <= max_tail_share <= 1.0:
        raise ValueError(f"max_tail_share must lie in [0, 1], got {max_tail_share}")
    if not (np.isfinite(max_low_loss) and np.isfinite(tail_loss)):
        raise ValueError("max_low_loss and tail_loss must be finite")
    return max_low_loss, max_tail_share, tail_loss


def fold_statistics(low_loss, fold_ids, n_folds: Optional[int] = None, max_low_loss: float = DEFAULT_MAX_LOW_LOSS,
                    max_tail_share: float = DEFAULT_MAX_TAIL_SHARE, tail_loss: Optional[float] = None) -> Dict:
    """Per-fold low-severity statistics of one setting and the two admissibility conditions.

    Parameters
    ----------
    low_loss
        Per-image low-severity PSNR loss in dB (input minus output, positive =
        damage).  Non-finite entries (NaN: the image has no low-severity region,
        or the result is missing) carry no information about clean-region damage
        and are **left out of both statistics**: they count neither in the fold
        mean nor in the numerator or denominator of the tail share.
    fold_ids
        Fold index (``0 .. n_folds-1``) of every image.
    n_folds
        Number of folds; default ``max(fold_ids) + 1``.
    max_low_loss, max_tail_share, tail_loss
        Limits of the mean condition and of the tail condition; ``tail_loss``
        (dB, the loss above which an image counts as a tail image) defaults to
        ``max_low_loss``.

    Returns a dict of plain floats / lists / bools (keys :data:`FOLD_STAT_KEYS`):

    * ``fold_low_loss`` – mean loss per fold (NaN for a fold without usable images);
    * ``fold_tail_share`` – share of usable images with loss ``> tail_loss`` per fold (NaN likewise);
    * ``fold_n_low`` / ``fold_n_tail`` – usable images / tail images per fold;
    * ``worst_fold_low_loss`` / ``worst_fold_tail_share`` – maxima over the folds
      that have usable images (NaN when no fold has any);
    * ``admissible_mean_loss`` – ``worst_fold_low_loss <= max_low_loss``;
    * ``admissible_tail`` – ``worst_fold_tail_share <= max_tail_share``;
    * ``admissible`` – both.  A fold without usable images is skipped (it cannot
      violate either condition); a setting with no usable image at all is not
      admissible;
    * ``violation`` – ``max(0, worst_fold_low_loss - max_low_loss) / max_low_loss
      + max(0, worst_fold_tail_share - max_tail_share) / max_tail_share`` (a zero
      limit is replaced by 1 in the denominator); 0 exactly when admissible, NaN
      when there is no usable image.
    """
    max_low_loss, max_tail_share, tail_loss = _check_limits(max_low_loss, max_tail_share, tail_loss)
    loss = np.asarray(low_loss, dtype=np.float64).ravel()
    fid = np.asarray(fold_ids, dtype=int).ravel()
    if loss.shape != fid.shape:
        raise ValueError(f"fold_statistics: {loss.size} losses but {fid.size} fold ids")
    k = int(n_folds) if n_folds is not None else (int(fid.max()) + 1 if fid.size else 0)
    means: List[float] = []
    shares: List[float] = []
    n_low: List[int] = []
    n_tail: List[int] = []
    for f in range(k):
        v = loss[fid == f]
        v = v[np.isfinite(v)]
        t = int(np.count_nonzero(v > tail_loss))
        n_low.append(int(v.size))
        n_tail.append(t)
        means.append(float(v.mean()) if v.size else float("nan"))
        shares.append(float(t / v.size) if v.size else float("nan"))
    worst_loss, worst_tail = _finite_max(means), _finite_max(shares)
    ok_loss = bool(np.isfinite(worst_loss) and worst_loss <= max_low_loss)
    ok_tail = bool(np.isfinite(worst_tail) and worst_tail <= max_tail_share + _SHARE_EPS)
    if not (np.isfinite(worst_loss) and np.isfinite(worst_tail)):
        violation = float("nan")
    else:
        ex_loss = 0.0 if ok_loss else (worst_loss - max_low_loss) / (max_low_loss if max_low_loss > 0 else 1.0)
        ex_tail = 0.0 if ok_tail else (worst_tail - max_tail_share) / (max_tail_share if max_tail_share > 0 else 1.0)
        violation = float(ex_loss + ex_tail)
    return {"fold_low_loss": means, "fold_tail_share": shares, "fold_n_low": n_low, "fold_n_tail": n_tail,
            "worst_fold_low_loss": worst_loss, "worst_fold_tail_share": worst_tail,
            "admissible_mean_loss": ok_loss, "admissible_tail": ok_tail, "admissible": bool(ok_loss and ok_tail),
            "violation": violation}


def operating_point_grid(floors: Sequence[float], powers: Sequence[float],
                         high_operators: Sequence[str] = ("native",),
                         medium_mixes: Sequence[float] = (0.0,)) -> List[Dict]:
    """Enumerate the tuning grid as restoration-config overrides.

    One dict per candidate, ``{"severity_floor": f, "veil": {"dcp_power": p},
    "high_operator": op}``, usable both as ``rcfg_override`` of
    ``RSGAR.restore`` and as ``candidates`` of :func:`select_operating_point`.
    ``high_operator`` is the outermost loop, so with ``("native", "li_brown")``
    the first ``len(floors) * len(powers)`` entries are the native grid in the
    historical order (floors outer, powers inner) and ties in mean PSNR are
    resolved in favour of the native operator (lower index wins).

    ``high_operators`` is a non-empty selection from :data:`HIGH_OPERATORS`
    (``native``, ``li_brown``, ``yang``); the candidates of an operator follow
    each other in the order given, so with ``("native",
    "li_brown", "yang")`` the ``yang`` candidates come last and lose ties
    against both other operators.  A ``yang`` candidate (the severity-weighted
    solve of Yang et al. 2019 as the High-regime operator, settings
    ``restoration.yang``) has the same shape as a native one: floor, DCP power
    and the operator name, nothing else.

    ``medium_mixes`` are the values of ``restoration.li_brown_medium_mix`` searched
    for the ``li_brown`` operator (the share of the Li & Brown output in the
    medium-regime branch); a native or yang candidate has no mix.  With the default
    ``(0.0,)`` a Li & Brown candidate carries ``li_brown_medium_mix: 0.0``.
    """
    ops = [str(o) for o in high_operators]
    bad = [o for o in ops if o not in HIGH_OPERATORS]
    if bad or not ops:
        raise ValueError(f"high_operators must be a non-empty subset of {HIGH_OPERATORS}, got {list(high_operators)}")
    mixes = [float(m) for m in medium_mixes]
    if not mixes or any(not 0.0 <= m <= 1.0 for m in mixes):
        raise ValueError(f"medium_mixes must be a non-empty list of values in [0, 1], got {list(medium_mixes)}")
    grid: List[Dict] = []
    for op in ops:
        for m in (mixes if op == "li_brown" else [None]):
            for f in floors:
                for p in powers:
                    cand = {"severity_floor": float(f), "veil": {"dcp_power": float(p)}, "high_operator": op}
                    if m is not None:
                        cand["li_brown_medium_mix"] = m
                    grid.append(cand)
    return grid


def _plain(obj):
    """Deep copy with NumPy scalars / arrays and tuples turned into plain Python (JSON-serialisable)."""
    if isinstance(obj, Mapping):
        return {str(k): _plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, np.ndarray)):
        return [_plain(v) for v in obj]
    if isinstance(obj, np.generic):
        return obj.item()
    return copy.deepcopy(obj)


def _high_operator(candidate: Optional[Mapping]) -> str:
    if not candidate:
        return "native"
    if "high_operator" in candidate:
        return str(candidate["high_operator"])
    nested = candidate.get("restoration")
    if isinstance(nested, Mapping) and "high_operator" in nested:
        return str(nested["high_operator"])
    return "native"


def select_operating_point(rows: Sequence[Mapping], n_configs: int, n_folds: int = 3,
                           max_low_loss: float = DEFAULT_MAX_LOW_LOSS,
                           max_tail_share: float = DEFAULT_MAX_TAIL_SHARE, tail_loss: Optional[float] = None,
                           candidates: Optional[Sequence[Mapping]] = None) -> Dict:
    """Apply the worst-fold mean + tail rule to per-image tuning results.

    Parameters
    ----------
    rows
        One mapping per (image, setting): ``image``, ``source``, ``config``
        (``"input"`` for the untouched mixture or the integer index of a grid
        setting), ``PSNR`` and ``PSNR_low`` (NaN when the image has no
        low-severity region).
    n_configs
        Number of grid settings (indices ``0 .. n_configs-1``).
    n_folds
        Number of source-grouped folds (fewer are used when there are fewer sources).
    max_low_loss
        Mean condition: largest admissible mean low-severity loss of a fold, in dB.
    max_tail_share
        Tail condition: largest admissible share of a fold's images whose
        low-severity loss exceeds ``tail_loss`` (config key ``tuning.max_tail_share``).
    tail_loss
        Per-image loss (dB) above which an image is a *tail* image; ``None`` = ``max_low_loss``.
    candidates
        Optional description of the grid: ``candidates[c]`` is the restoration
        override of setting ``c`` (e.g. an entry of :func:`operating_point_grid`).
        It is copied into the record and is where ``high_operator`` is read
        from (top-level key, or under ``"restoration"``).  A candidate without
        that key, and every candidate when ``candidates`` is ``None``, is
        reported as ``high_operator = "native"``.  ``len(candidates)`` must equal
        ``n_configs``.

    Rule
    ----
    The per-image low-severity loss of a setting is ``PSNR_low(input) -
    PSNR_low(setting)``.  Images for which it is not finite (no low-severity
    region, i.e. ``PSNR_low`` is NaN, or a missing row) are left out of both
    statistics of their fold: they enter neither the fold mean nor the tail
    share (numerator and denominator); a fold in which no image has a
    low-severity region is skipped.  A setting is admissible iff, in every
    remaining fold, the mean loss is ``<= max_low_loss`` **and** the share of
    images with loss ``> tail_loss`` is ``<= max_tail_share``.  Among admissible
    settings the highest mean global PSNR over all images wins (ties: lowest
    index, so put simpler candidates first).

    Fallback
    --------
    If no setting is admissible, the setting with the smallest ``violation`` is
    taken, where ``violation = max(0, worst_fold_low_loss - max_low_loss) /
    max_low_loss + max(0, worst_fold_tail_share - max_tail_share) /
    max_tail_share`` (the summed relative excess of the worst folds over the two
    limits; a zero limit is replaced by 1 in the denominator; a setting without
    any usable image ranks last).  Ties are broken by the smaller worst-fold
    mean loss, then the smaller worst-fold tail share, then the higher mean
    PSNR, then the lower index.  When only the mean condition is violated this
    is the previous fallback (smallest worst-fold loss).  The record then has
    ``fallback_used = True`` and ``any_admissible = False``.

    Returns a JSON-serialisable dict with

    * ``folds`` – per fold: ``fold``, ``n_images``, ``sources``, ``input_PSNR``, ``input_PSNR_low``;
    * ``table`` – per setting: ``index``, ``setting`` (copy of the candidate or
      ``None``), ``high_operator``, mean ``PSNR``, pooled ``low_loss_vs_input``,
      pooled ``tail_share``, ``fold_PSNR`` and the keys of
      :func:`fold_statistics` (``fold_low_loss``, ``fold_tail_share``,
      ``fold_n_low``, ``fold_n_tail``, ``worst_fold_low_loss``,
      ``worst_fold_tail_share``, ``admissible_mean_loss``, ``admissible_tail``,
      ``admissible``, ``violation``);
    * ``selected`` – index of the chosen setting; ``chosen`` – copy of its table
      entry; ``selected_setting`` – copy of its candidate with ``high_operator``
      filled in (``{"high_operator": "native"}`` when no candidates were given);
      ``selected_high_operator``;
    * ``any_admissible``, ``fallback_used``, ``selection`` (``"admissible_max_psnr"``
      or ``"fallback_least_violation"``);
    * the thresholds ``max_low_loss_db``, ``tail_loss_db``, ``max_tail_share``,
      ``n_folds`` (folds actually used), ``n_images``, ``rule`` and ``rule_id``.
    """
    max_low_loss, max_tail_share, tail_loss = _check_limits(max_low_loss, max_tail_share, tail_loss)
    n_configs = int(n_configs)
    if n_configs < 1:
        raise ValueError("select_operating_point: n_configs must be >= 1")
    if candidates is not None and len(candidates) != n_configs:
        raise ValueError(f"select_operating_point: {len(candidates)} candidates but n_configs={n_configs}")
    images = sorted({r["image"] for r in rows if r["config"] == "input"})
    if not images:
        raise ValueError("select_operating_point: no 'input' rows")
    source = {r["image"]: str(r.get("source", r["image"])) for r in rows if r["config"] == "input"}
    fold_ids = group_folds([source[i] for i in images], n_folds)
    k = int(fold_ids.max()) + 1
    by_cfg: Dict[object, Dict[str, Mapping]] = {}
    for r in rows:
        by_cfg.setdefault(r["config"], {})[r["image"]] = r

    def column(cfg, key) -> np.ndarray:
        d = by_cfg.get(cfg, {})
        vals = [d[i].get(key) if i in d else None for i in images]
        return np.asarray([np.nan if v is None else v for v in vals], dtype=np.float64)

    in_psnr, in_low = column("input", "PSNR"), column("input", "PSNR_low")
    folds = [{"fold": f, "n_images": int(np.count_nonzero(fold_ids == f)),
              "sources": sorted({source[i] for i, g in zip(images, fold_ids) if g == f}),
              "input_PSNR": _nanmean(in_psnr[fold_ids == f]), "input_PSNR_low": _nanmean(in_low[fold_ids == f])}
             for f in range(k)]
    table: List[Dict] = []
    for c in range(n_configs):
        cand = candidates[c] if candidates is not None else None
        psnr = column(c, "PSNR")
        loss = in_low - column(c, "PSNR_low")                     # per-image low-severity loss (NaN: no low region)
        finite = loss[np.isfinite(loss)]
        table.append({"index": c, "setting": _plain(cand) if cand is not None else None,
                      "high_operator": _high_operator(cand),
                      "PSNR": _nanmean(psnr),
                      "low_loss_vs_input": _nanmean(loss),
                      "tail_share": float(np.mean(finite > tail_loss)) if finite.size else float("nan"),
                      "fold_PSNR": [_nanmean(psnr[fold_ids == f]) for f in range(k)],
                      **fold_statistics(loss, fold_ids, k, max_low_loss, max_tail_share, tail_loss)})

    def psnr_or_worst(c):
        p = table[c]["PSNR"]
        return p if np.isfinite(p) else float("-inf")

    ok = [c for c in range(n_configs) if table[c]["admissible"]]
    if ok:
        selected = max(ok, key=lambda c: (psnr_or_worst(c), -c))
    else:
        def key(c):
            t = table[c]
            inf = float("inf")
            return (t["violation"] if np.isfinite(t["violation"]) else inf,
                    t["worst_fold_low_loss"] if np.isfinite(t["worst_fold_low_loss"]) else inf,
                    t["worst_fold_tail_share"] if np.isfinite(t["worst_fold_tail_share"]) else inf,
                    -psnr_or_worst(c), c)
        selected = min(range(n_configs), key=key)
    chosen = table[selected]
    setting = copy.deepcopy(chosen["setting"]) if chosen["setting"] is not None else {}
    nested = setting.get("restoration")
    if not (isinstance(nested, Mapping) and "high_operator" in nested):     # nested form already carries it
        setting["high_operator"] = chosen["high_operator"]
    return {"folds": folds, "table": table, "selected": int(selected), "chosen": copy.deepcopy(chosen),
            "selected_setting": setting, "selected_high_operator": chosen["high_operator"],
            "any_admissible": bool(ok), "fallback_used": not ok,
            "selection": "admissible_max_psnr" if ok else "fallback_least_violation",
            "n_folds": k, "n_images": len(images),
            "max_low_loss_db": max_low_loss, "tail_loss_db": tail_loss, "max_tail_share": max_tail_share,
            "rule_id": RULE_ID,
            "rule": RULE.format(max_loss=max_low_loss, n_folds=k, tail_loss=tail_loss,
                                max_tail_share=max_tail_share)}


# ---------------------------------------------------------------- simplification selector
SIMPLIFY_RULE = ("first variant in simplicity order whose mean global PSNR is within {tol:g} dB of the best variant "
                 "and which, in every one of {n_folds} source-grouped folds, has a mean low-severity PSNR loss "
                 "<= {max_loss:g} dB and a share of images losing more than {tail_loss:g} dB <= {max_tail_share:g}; "
                 "if none qualifies, the reference variant '{reference}'")

_PSNR_EPS = 1e-9


def variant_tables_from_rows(rows: Sequence[Mapping], input_config: str = "input") -> Dict:
    """Turn per-image rows into the aligned arrays :func:`select_simplest_variant` takes.

    ``rows`` has the format of :func:`select_operating_point` (``image``,
    ``source``, ``config``, ``PSNR``, ``PSNR_low``) with ``config`` holding
    ``input_config`` for the untouched mixture and a variant name otherwise.

    Returns ``{"images": [...], "groups": [...], "variants": {name: {"PSNR":
    [...], "low_loss": [...]}}}``: images sorted by id, ``groups`` their
    sources, and per variant (in order of first appearance, names as ``str``)
    the global PSNR and the low-severity loss ``PSNR_low(input) -
    PSNR_low(variant)`` of every image (NaN where the image has no low-severity
    region or the row is missing).
    """
    inputs = {r["image"]: r for r in rows if r["config"] == input_config}
    if not inputs:
        raise ValueError(f"variant_tables_from_rows: no '{input_config}' rows")
    images = sorted(inputs)
    pos = {i: n for n, i in enumerate(images)}

    def num(v) -> float:
        return float("nan") if v is None else float(v)

    in_low = np.asarray([num(inputs[i].get("PSNR_low")) for i in images], dtype=np.float64)
    psnr: Dict[str, np.ndarray] = {}
    low: Dict[str, np.ndarray] = {}
    for r in rows:
        if r["config"] == input_config or r["image"] not in pos:
            continue
        name = str(r["config"])
        if name not in psnr:
            psnr[name] = np.full(len(images), np.nan)
            low[name] = np.full(len(images), np.nan)
        psnr[name][pos[r["image"]]] = num(r.get("PSNR"))
        low[name][pos[r["image"]]] = num(r.get("PSNR_low"))
    return {"images": list(images),
            "groups": [str(inputs[i].get("source", i)) for i in images],
            "variants": {n: {"PSNR": psnr[n].tolist(), "low_loss": (in_low - low[n]).tolist()} for n in psnr}}


def select_simplest_variant(variants: Mapping[str, Mapping[str, Sequence[float]]], simplicity_order: Sequence[str],
                            reference: str, *, groups: Optional[Sequence] = None,
                            folds: Optional[Sequence[int]] = None, n_folds: int = 3, tol: float = 0.05,
                            max_low_loss: float = DEFAULT_MAX_LOW_LOSS,
                            max_tail_share: float = DEFAULT_MAX_TAIL_SHARE,
                            tail_loss: Optional[float] = None) -> Dict:
    """Pick the simplest pipeline variant that is as good as the best one (pure function).

    Parameters
    ----------
    variants
        ``{name: {"PSNR": [...], "low_loss": [...]}}`` – per-image calibration
        results of every variant, all of the same length and in the same image
        order: global PSNR (dB) and low-severity PSNR loss w.r.t. the input
        (dB, positive = damage, NaN when the image has no low-severity region).
        :func:`variant_tables_from_rows` builds this from per-image rows.
    simplicity_order
        Candidate names, **simplest first**.  The reference is appended as the
        last candidate when it is not listed.  Variants that are not listed are
        still evaluated and count for the best mean PSNR, but cannot be chosen.
    reference
        Name of the full pipeline; returned when no candidate qualifies.
    groups, folds
        Exactly one of them, one entry per image: ``groups`` are group labels
        (the transmission source) that :func:`rsgar.utils.group_folds` turns into
        ``n_folds`` folds; ``folds`` are ready-made fold labels.
    tol
        A variant is *within tolerance* when its mean PSNR is at least the best
        mean PSNR over all variants minus ``tol`` dB.
    max_low_loss, max_tail_share, tail_loss
        Limits of the per-fold rule of :func:`select_operating_point`
        (:func:`fold_statistics`); NaN losses are left out as described there.

    Rule
    ----
    The chosen variant is the first candidate in simplicity order that is
    within tolerance **and** meets the fold rule (mean condition and tail
    condition in every fold).  If no candidate qualifies – this includes the
    reference itself – the reference is returned with ``fallback_used = True``.

    Returns a JSON-serialisable dict with

    * ``chosen`` (name), ``reason`` – ``"simplest_qualifying_variant"`` (a
      candidate other than the reference qualified),
      ``"reference_is_simplest_qualifying"`` (every simpler candidate was
      rejected and the reference qualifies) or
      ``"fallback_no_variant_qualifies"`` – and ``fallback_used``;
    * ``reference``, ``simplicity_order`` (candidates as used), ``best_variant``,
      ``best_PSNR``, ``skipped`` (candidates before the chosen one, each
      ``{"variant", "rejected_because"}``);
    * ``variants`` – per variant: ``PSNR`` (mean), ``PSNR_minus_best``,
      ``PSNR_minus_reference``, ``low_loss`` (pooled mean), ``tail_share``
      (pooled), ``fold_PSNR``, the keys of :func:`fold_statistics`,
      ``within_tol``, ``qualifies``, ``candidate`` (listed in the order) and
      ``rejected_because`` (subset of ``"psnr_below_tol"``, ``"mean_loss"``,
      ``"tail_share"``; empty when the variant qualifies);
    * ``chosen_stats`` (copy of the chosen variant's entry), the thresholds
      ``tol_db``, ``max_low_loss_db``, ``tail_loss_db``, ``max_tail_share``, and
      ``n_folds``, ``fold_sizes``, ``n_images``, ``rule``.
    """
    max_low_loss, max_tail_share, tail_loss = _check_limits(max_low_loss, max_tail_share, tail_loss)
    tol = float(tol)
    if not tol >= 0:
        raise ValueError(f"tol must be >= 0, got {tol}")
    if not variants:
        raise ValueError("select_simplest_variant: no variants")
    reference = str(reference)
    names = [str(n) for n in variants]
    if reference not in names:
        raise ValueError(f"select_simplest_variant: reference '{reference}' is not among the variants {names}")
    order = [str(n) for n in simplicity_order]
    unknown = [n for n in order if n not in names]
    if unknown or len(set(order)) != len(order):
        raise ValueError(f"select_simplest_variant: simplicity_order {order} must list distinct variants of {names}")
    if reference not in order:
        order.append(reference)

    data = {}
    for n, v in variants.items():
        p = np.asarray(v["PSNR"], dtype=np.float64).ravel()
        l = np.asarray(v["low_loss"], dtype=np.float64).ravel()
        if p.shape != l.shape:
            raise ValueError(f"select_simplest_variant: variant '{n}' has {p.size} PSNR but {l.size} low_loss values")
        data[str(n)] = (p, l)
    n_images = data[reference][0].size
    if n_images == 0 or any(p.size != n_images for p, _ in data.values()):
        raise ValueError("select_simplest_variant: all variants need the same non-zero number of images")
    if (groups is None) == (folds is None):
        raise ValueError("select_simplest_variant: give exactly one of groups / folds")
    if groups is not None:
        if len(groups) != n_images:
            raise ValueError(f"select_simplest_variant: {len(groups)} groups for {n_images} images")
        fold_ids = group_folds(list(groups), n_folds)
    else:
        if len(folds) != n_images:
            raise ValueError(f"select_simplest_variant: {len(folds)} fold labels for {n_images} images")
        fold_ids = np.unique(np.asarray(list(folds)), return_inverse=True)[1].astype(int).ravel()
    k = int(fold_ids.max()) + 1

    stats: Dict[str, Dict] = {}
    for n in names:
        p, l = data[n]
        finite = l[np.isfinite(l)]
        stats[n] = {"PSNR": _nanmean(p), "low_loss": _nanmean(l),
                    "tail_share": float(np.mean(finite > tail_loss)) if finite.size else float("nan"),
                    "fold_PSNR": [_nanmean(p[fold_ids == f]) for f in range(k)],
                    **fold_statistics(l, fold_ids, k, max_low_loss, max_tail_share, tail_loss)}
    finite_names = [n for n in names if np.isfinite(stats[n]["PSNR"])]
    if not finite_names:
        raise ValueError("select_simplest_variant: no variant has a finite mean PSNR")
    best = max(finite_names, key=lambda n: stats[n]["PSNR"])     # first of equals (dict order)
    best_psnr = stats[best]["PSNR"]
    ref_psnr = stats[reference]["PSNR"]
    for n in names:
        s = stats[n]
        s["PSNR_minus_best"] = float(s["PSNR"] - best_psnr)
        s["PSNR_minus_reference"] = float(s["PSNR"] - ref_psnr)
        s["within_tol"] = bool(np.isfinite(s["PSNR"]) and s["PSNR"] >= best_psnr - tol - _PSNR_EPS)
        why = []
        if not s["within_tol"]:
            why.append("psnr_below_tol")
        if not s["admissible_mean_loss"]:
            why.append("mean_loss")
        if not s["admissible_tail"]:
            why.append("tail_share")
        s["rejected_because"] = why
        s["qualifies"] = not why
        s["candidate"] = n in order

    chosen = next((n for n in order if stats[n]["qualifies"]), None)
    fallback = chosen is None
    if fallback:
        chosen, reason = reference, "fallback_no_variant_qualifies"
        skipped = list(order)
    else:
        reason = "reference_is_simplest_qualifying" if chosen == reference else "simplest_qualifying_variant"
        skipped = order[:order.index(chosen)]
    return {"chosen": chosen, "reason": reason, "fallback_used": bool(fallback), "reference": reference,
            "simplicity_order": order, "best_variant": best, "best_PSNR": float(best_psnr),
            "skipped": [{"variant": n, "rejected_because": list(stats[n]["rejected_because"])} for n in skipped],
            "variants": stats, "chosen_stats": copy.deepcopy(stats[chosen]),
            "tol_db": tol, "max_low_loss_db": max_low_loss, "tail_loss_db": tail_loss,
            "max_tail_share": max_tail_share, "n_folds": k,
            "fold_sizes": [int(np.count_nonzero(fold_ids == f)) for f in range(k)], "n_images": int(n_images),
            "rule": SIMPLIFY_RULE.format(tol=tol, n_folds=k, max_loss=max_low_loss, tail_loss=tail_loss,
                                         max_tail_share=max_tail_share, reference=reference)}
