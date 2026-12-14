"""Component ablation of the noisy-channel decoder (docs/reports/decoder_ablation.md).

Variants, each using the setting that scripts/nc_dev.py tuned on dev for its set of priors:
  a  reader top-1 (no channel, no priors; nothing to tune)
  b  reader + channel, no priors      best "none" row among likelihoods that contain the channel
  c  reader + channel + braille prior best "braille" row (no LLM)
  d  reader + channel + LLM prior     best "llm" row (no braille prior)
  e  full                             best "both" row
Selection follows nc_dev.py: highest mean dev word accuracy on the tune half, first row on ties, the
profile-matched channel excluded.
"""
from __future__ import annotations

from .nc_decode import Weights

PRIOR = {"b": "none", "c": "braille", "d": "llm", "e": "both"}


def select_config(dev: dict, prior: str, liks: dict, need_chain: bool = True) -> str:
    """Key "<likelihood>|<prior>" of dev["table"] with the highest tune_mean. need_chain keeps only
    likelihoods with a channel term; without it this is nc_dev's own choice, dev["best"][prior]."""
    best, best_acc = None, None
    for key, row in dev["table"].items():
        lik, pr = key.rsplit("|", 1)
        if pr != prior or "matched" in lik:
            continue
        if need_chain and not liks[lik][3]:
            continue
        if best is None or row["tune_mean"] > best_acc:
            best, best_acc = key, row["tune_mean"]
    if best is None:
        raise ValueError(f"no dev row for prior {prior}")
    return best


def variant_setting(dev: dict, variant: str, liks: dict):
    """(config key, Weights, channel error rate) of variant b, c, d or e."""
    cfg = select_config(dev, PRIOR[variant], liks, need_chain=True)
    key, r, p, ch = liks[cfg.rsplit("|", 1)[0]]
    wt = dev["table"][cfg]["weights"]
    w = Weights(r=wt["s"] * r, p=wt["s"] * p, ch=wt["s"] * ch, br=wt["br"], llm=wt["llm"])
    return cfg, w, float(key[3:])


def readings(item, picks) -> list[str]:
    """Print text of each span of an item under `picks`."""
    return [" ".join(w.cands[j].y for w, j in zip(sp, ps)) for sp, ps in zip(item, picks)]
