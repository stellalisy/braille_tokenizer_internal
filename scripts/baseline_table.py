"""Collect the correction-baseline QA results next to the pipeline, revision 3 joint decoding and print.

    python scripts/baseline_table.py > exp/baselines/table.md
"""
import json
import os

PRINT = {"qwen": {"commonsenseqa": 68.3, "gsm8k": 83.0}, "llama": {"commonsenseqa": 70.8, "gsm8k": 84.5}}


def load(path):
    return json.load(open(path)) if os.path.exists(path) else {}


def get(res, ds, cond):
    v = res.get(f"{ds}/{cond}")
    return None if v is None else v["primary"]


def main():
    pipe = {"qwen": load("exp/v2llm/print_pipe/result.json"),
            "llama": {**load("exp/v2llm/llama_print_pipe/result.json"), **load("exp/v2llm/llama_pipe_g2/result.json")}}
    rows = []
    for m in ("qwen", "llama"):
        spell = load(f"exp/baselines/qa_spell_{m}/result.json")
        fix = load(f"exp/baselines/qa_llmfix2_{m}/result.json")
        fix1 = load(f"exp/baselines/qa_llmfix_{m}/result.json")
        for g in (1, 2):
            nc = load(f"exp/nc/g{g}/qa_{m}/result.json")
            for c in ("p0", "p10", "w10", "o10"):
                cells = {}
                for ds in ("commonsenseqa", "gsm8k"):
                    cells[ds] = {"liblouis": get(pipe[m], ds, f"pipe_g{g}_{c}"),
                                 "spell": get(spell, ds, f"pipe_spell_g{g}_{c}"),
                                 "llmfix_v1": get(fix1, ds, f"pipe_llmfix_g{g}_{c}"),
                                 "llmfix": get(fix, ds, f"pipe_llmfix2_g{g}_{c}"),
                                 "nc_joint": get(nc, ds, f"pipe_ncjoint_g{g}_{c}"),
                                 "print": PRINT[m][ds]}
                rows.append((m, g, c, cells))
    cols = ("liblouis", "spell", "llmfix", "nc_joint")
    print("| Model | Grade | Input | liblouis | + spell check | + LLM correction | Rev. 3 joint | Recovered: spell / LLM fix / rev. 3 |")
    print("|---|---|---|---|---|---|---|---|")
    for m, g, c, cells in rows:
        f = lambda k: " / ".join("-" if cells[ds][k] is None else f"{cells[ds][k]:.1f}" for ds in ("commonsenseqa", "gsm8k"))
        rec = ""
        if c != "p0":
            parts = []
            for k in ("spell", "llmfix", "nc_joint"):
                vals = []
                for ds in ("commonsenseqa", "gsm8k"):
                    L, x, P = cells[ds]["liblouis"], cells[ds][k], cells[ds]["print"]
                    vals.append("-" if None in (L, x) else f"{100 * (x - L) / (P - L):.0f}%")
                parts.append(" / ".join(vals))
            rec = "; ".join(parts)
        print(f"| {m} | {g} | {c} | " + " | ".join(f(k) for k in cols) + f" | {rec} |")
    json.dump([{"model": m, "grade": g, "cond": c, **cells} for m, g, c, cells in rows],
              open("exp/baselines/table.json", "w"), indent=1)


if __name__ == "__main__":
    main()
