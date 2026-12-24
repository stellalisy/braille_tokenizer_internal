"""Damaged Chinese braille inputs (Chinese damage experiment; docs/reports/chinese_damage.md).

Two tone bases of the same sentences:
  10per     data/zh/{dev,test}.jsonl, field braille (10% of tone cells kept)
  fulltone  the corpus's Full-Tone braille with the 10per word spaces put back,
            exp/zh/lora/fulltone/data/{dev,test}.jsonl (scripts/zh_lora.py fulltone); sentences that
            did not align are missing there, so fulltone conditions cover that subset only
Damage is brltok.noise.braille_noise on non-blank cells (word spaces kept), profile writing (w) or ocr
(o) at 5 or 10% of cells, seeded per (split, base, condition, sentence id).

Writes <out>/test_{base}_{cond}.jsonl for cond in clean, w5, w10, o5, o10, and <out>/dev_mixed.jsonl:
every dev sentence once, with a seeded base, profile (flip / writing / ocr) and rate (0, 2, 5, 10%).
Rows: id, zh, braille (the damaged input), braille_clean, base, profile, rate, seed, raw (the corpus's
id word followed by the damaged braille: the input format of the released Vision-Braille mT5).

    python scripts/zh_damage_inputs.py --out data/zh/damage
"""
import argparse, json, os, random, subprocess, sys
sys.path.insert(0, ".")
from brltok.noise import braille_noise, flip_dots  # noqa: E402
SEED = "zh-damage-v1"
CONDS = {"clean": (None, 0.0), "w5": ("writing", 0.05), "w10": ("writing", 0.10), "o5": ("ocr", 0.05), "o10": ("ocr", 0.10),
         # added 2026-12-24 to match the English track: dot flips, and the 2% rate
         "f2": ("flip", 0.02), "f5": ("flip", 0.05), "f10": ("flip", 0.10), "w2": ("writing", 0.02), "o2": ("ocr", 0.02)}


def load(p):
    return [json.loads(l) for l in open(p, encoding="utf8")]


def damage(b, prof, rate, seed):
    if not prof or rate <= 0:
        return b
    rng = random.Random(seed)
    return flip_dots(b, rate, rng) if prof == "flip" else braille_noise(b, rate, rng, prof)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/zh")
    ap.add_argument("--fulltone", default="exp/zh/lora/fulltone/data")
    ap.add_argument("--out", default="data/zh/damage")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    man = {"files": {}}

    def row(r, base, clean, prof, rate, seed):
        b = damage(clean, prof, rate, seed)
        idw = r["raw"].split()[0]
        assert idw.startswith("\u283c"), r["id"]
        return {"id": r["id"], "zh": r["zh"], "braille": b, "braille_clean": clean, "base": base,
                "profile": prof if rate > 0 else None, "rate": rate, "seed": seed if rate > 0 else None, "raw": f"{idw} {b}"}

    def dump(name, rows):
        with open(f"{a.out}/{name}.jsonl", "w", encoding="utf8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        cells = sum(len(r["braille_clean"].replace(" ", "")) for r in rows)
        diff = sum(sum(x != y for x, y in zip(r["braille"], r["braille_clean"])) + abs(len(r["braille"]) - len(r["braille_clean"])) for r in rows)
        man["files"][name] = {"n": len(rows), "cells_clean": cells, "sentences_changed": sum(r["braille"] != r["braille_clean"] for r in rows),
                              "rough_changed_positions": diff,
                              "spaces_kept": all(r["braille"].count(" ") == r["braille_clean"].count(" ") for r in rows)}
        print(name, man["files"][name], flush=True)

    for split in ("test", "dev"):
        recs = load(f"{a.data}/{split}.jsonl")
        ft = {r["id"]: r["braille"] for r in load(f"{a.fulltone}/{split}.jsonl")}
        base_of = {"10per": lambda r: r["braille"], "fulltone": lambda r: ft.get(r["id"])}
        if split == "test":
            for base in ("10per", "fulltone"):
                rs = [r for r in recs if base_of[base](r) is not None]
                for cond, (prof, rate) in CONDS.items():
                    dump(f"test_{base}_{cond}", [row(r, base, base_of[base](r), prof, rate, f"{SEED}|test|{base}|{cond}|{r['id']}") for r in rs])
        else:
            rows = []
            for r in recs:
                seed = f"{SEED}|dev|mixed|{r['id']}"
                rng = random.Random(seed)
                base = rng.choice(["10per", "fulltone"]); prof = rng.choice(["flip", "writing", "ocr"]); rate = rng.choice([0.0, 0.02, 0.05, 0.10])
                if base_of[base](r) is None:
                    base = "10per"
                rows.append(row(r, base, base_of[base](r), prof, rate, seed + "|cells"))
            dump("dev_mixed", rows)
            man["dev_mixed_counts"] = {f"{b}|{q}": sum(x["base"] == b and x["rate"] == q for x in rows) for b in ("10per", "fulltone") for q in (0.0, 0.02, 0.05, 0.10)}
    man.update({"seed": SEED, "command": "python " + " ".join(sys.argv),
                "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()})
    json.dump(man, open(f"{a.out}/manifest.json", "w"), indent=1)


if __name__ == "__main__":
    main()
