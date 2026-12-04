"""Two-panel RQ6 figure from exp/layers/rq6_g{1,2}.json (scripts/layers_rq6.py).

Left: centered cosine between each braille word's last hidden state and its print twin's, per layer
(matched pairs; the gray band is the random-pair baseline range over inputs). Right: retrieval@1, the share of
braille words whose nearest print state (centered cosine, among all ~5,500 dev words) is their own twin.
(Logit-lens numbers stay in the JSON: the current word is rarely in the lens top 10 after layer 2 even for
print, so that panel did not separate the inputs.)
Grade 1 solid, Grade 2 dashed.

    python scripts/layers_figure.py --inp exp/layers --out docs/reports/fig_layers
"""
import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SERIES = [("stock_ascii", "Stock, Braille ASCII", "#7f7f7f"),
          ("stock_unicode", "Stock, Unicode braille", "#c7c7c7"),
          ("t3e2", "Transplant (T3 + E2)", "#1f77b4"),
          ("stageA", "Word encoder (Stage A)", "#d62728"),
          ("v2", "Word encoder (rev. 2)", "#ff7f0e")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inp", default="exp/layers")
    ap.add_argument("--out", default="docs/reports/fig_layers")
    a = ap.parse_args()
    data = {g: json.load(open(f"{a.inp}/rq6_g{g}.json")) for g in (1, 2)}
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.6, 2.5), constrained_layout=True)
    for g, ls in ((1, "-"), (2, "--")):
        d = data[g]
        x = list(range(d["layers"]))
        lo = [min(d["conditions"][c]["cos_centered_random"][i] for c, _, _ in SERIES if c in d["conditions"]) for i in x]
        hi = [max(d["conditions"][c]["cos_centered_random"][i] for c, _, _ in SERIES if c in d["conditions"]) for i in x]
        if g == 1:
            ax1.fill_between(x, lo, hi, color="#dddddd", lw=0, label="Random pairs")
        for c, name, col in SERIES:
            if c not in d["conditions"]:
                continue
            r = d["conditions"][c]
            ax1.plot(x, r["cos_centered"], ls, color=col, lw=1.2, label=name if g == 1 else None)
            ax2.plot(x, r["retrieval_at1"], ls, color=col, lw=1.2)
    ax1.set_xlabel("Layer")
    ax1.set_ylabel("Cosine to print twin (centered)")
    ax2.set_xlabel("Layer")
    ax2.set_ylabel("Print twin is nearest (%)")
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    fig.legend(h1 + h2, l1 + l2, loc="outside right center", frameon=False, fontsize=7)
    for ext in ("pdf", "png"):
        fig.savefig(f"{a.out}.{ext}", dpi=200)


if __name__ == "__main__":
    main()
