#!/usr/bin/env python3
r"""Figure: the old pair target and the real-pair target on a few real *training / validation* pairs.

    .venv/bin/python -I scripts/plot_real_target_examples.py            # -> results/real_severity/target_examples.png

Columns: mixture ``I``, transmission ``T``, reflection mask ``|I - T| > 5/255``, ``pair_severity_target(I, T)``,
``real_severity_target(I, T)`` (read from the training cache).  Rows: pairs of ``nature_train``,
``zhang_train_pairs`` and ``openrr_dev`` picked at fixed positions of the natural order (no selection by content).
No test image is read.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import train_severity_net_real as TR  # noqa: E402


def main() -> int:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from rsgar import real_data as RD
    from rsgar.evaluation import metrics as M
    from rsgar.severity_target import pair_severity_target
    picks = []
    for folder, positions in (("nature_train", (5, 60, 110)), ("zhang_train_pairs", (3, 15)), ("openrr_dev", (10, 55))):
        es = TR.real_entries((folder,))
        picks += [es[p] for p in positions if p < len(es)]
    cols = ("mixture I", "transmission T", "|I - T| > 5/255", "old pair target", "real-pair target")
    fig, axes = plt.subplots(len(picks), 5, figsize=(15, 2.9 * len(picks)), facecolor="#fcfcfb")
    for r, e in enumerate(picks):
        rec = RD.load_pair(e, TR.MAX_SIDE)
        with np.load(TR.REAL_CACHE / f"{TR._cache_key(e)}.npz") as z:
            real = z["target"].astype(np.float32) / 65535.0
        pair = pair_severity_target(rec.mixture, rec.transmission)
        mask = M.reflection_mask(rec.mixture, rec.transmission)
        panels = (rec.mixture, rec.transmission, mask.astype(np.float32), pair, real)
        for c, img in enumerate(panels):
            ax = axes[r, c]
            if img.ndim == 3:
                ax.imshow(np.clip(img, 0, 1))
            else:
                ax.imshow(img, cmap="magma", vmin=0, vmax=1)
            ax.set_xticks([])
            ax.set_yticks([])
            title = cols[c] if r == 0 else ""
            if c == 0:
                title = f"{e.subset}/{e.name}" + (f"\n{cols[0]}" if r == 0 else "")
            elif c == 2:
                title = (title + "\n" if title else "") + f"{mask.mean():.0%} of pixels"
            elif c in (3, 4):
                title = (title + "\n" if title else "") + f"mean {img.mean():.2f}, >=0.6: {(img >= 0.6).mean():.0%}"
            ax.set_title(title, fontsize=8, color="#1f1f1e")
    fig.tight_layout()
    out = ROOT / "results" / "real_severity" / "target_examples.png"
    fig.savefig(out, dpi=90, facecolor="#fcfcfb")
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
