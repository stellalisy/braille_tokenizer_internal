"""Spell-checker baseline (brltok/spellfix.py) on the liblouis pipeline inputs and on the real-photo
liblouis readings. Writes pipe-style records <out>/{ds}/pipe_spell_g{g}_{cond}.jsonl for
scripts/phaseA_eval.py, and <out>/photos.json with word accuracy (scripts/realimg/realimg_score.score).

    python scripts/baseline_spellfix.py --out exp/baselines/inputs_spell
"""
import argparse
import json
import os
import subprocess
import sys
import time

sys.path.insert(0, ".")
sys.path.insert(0, "scripts/realimg")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--inputs", default="data/v2inputs")
    ap.add_argument("--train", default="data/phaseB/train.jsonl")
    ap.add_argument("--wordlist", default="data/vocab/vocab_words.json")
    ap.add_argument("--conds", default="p0,p10,w10,o10")
    a = ap.parse_args()
    import importlib.metadata as md
    from brltok import translate
    from brltok.spellfix import SpellFixer, build_counts
    from realimg_score import score
    t0 = time.time()
    fx = SpellFixer(build_counts(a.train, a.wordlist))
    print("dictionary", len(fx.known), f"{time.time() - t0:.0f}s", flush=True)
    changed = {}
    for ds in ("gsm8k", "commonsenseqa"):
        os.makedirs(f"{a.out}/{ds}", exist_ok=True)
        if not os.path.lexists(f"{a.out}/{ds}/print.jsonl"):
            os.symlink(os.path.abspath(f"{a.inputs}/{ds}/print.jsonl"), f"{a.out}/{ds}/print.jsonl")
        for g in (1, 2):
            for cond in a.conds.split(","):
                n = c = 0
                with open(f"{a.out}/{ds}/pipe_spell_g{g}_{cond}.jsonl", "w", encoding="utf8") as f:
                    for line in open(f"{a.inputs}/{ds}/pipe_g{g}_{cond}.jsonl", encoding="utf8"):
                        r = json.loads(line)
                        q = fx(r["question"])
                        n += 1
                        c += q != r["question"]
                        r["question"] = q
                        if r.get("choices"):
                            r["choices"] = [fx(x) for x in r["choices"]]
                        f.write(json.dumps(r, ensure_ascii=False) + "\n")
                changed[f"{ds}/g{g}_{cond}"] = round(100 * c / n, 1)
                print(ds, g, cond, "questions changed %", changed[f"{ds}/g{g}_{cond}"], flush=True)
    photos = {}
    for g in (1, 2):
        rows = json.load(open(f"exp/vocab/v2/g{g}_scratch_local_nonw_mix/realimg_score.json"))["rows"]
        rows = [x for x in rows if x["grade_used"] == g and x["obr"].strip()]
        tot = {"liblouis": [0, 0], "spell": [0, 0]}
        out_rows = []
        for x in rows:
            t = fx(x["obr_liblouis"])
            for k, txt in (("liblouis", x["obr_liblouis"]), ("spell", t)):
                s = score(txt, x["gt"])
                tot[k][0] += s[0]
                tot[k][1] += s[1]
            out_rows.append({"set": x["set"], "id": x["id"], "gt": x["gt"], "liblouis": x["obr_liblouis"], "spell": t})
        photos[f"g{g}"] = {"images": len(rows), **{k: round(100 * v[0] / max(1, v[1]), 1) for k, v in tot.items()},
                           "label_words": tot["liblouis"][1], "rows": out_rows}
        print("photos", g, {k: v for k, v in photos[f"g{g}"].items() if k != "rows"}, flush=True)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    json.dump({"photos": photos, "command": "python " + " ".join(sys.argv), "git_commit": commit},
              open(f"{a.out}/photos.json", "w"), ensure_ascii=False, indent=1)
    json.dump({"inputs_dir": a.inputs, "git_commit": commit, "tool": f"symspellpy {md.version('symspellpy')}",
               "wordfreq": md.version("wordfreq"), "liblouis": translate.version(), "max_edit": 2,
               "dictionary_words": len(fx.known), "questions_changed_pct": changed,
               "command": "python " + " ".join(sys.argv)}, open(f"{a.out}/manifest.json", "w"), indent=1)


if __name__ == "__main__":
    main()
