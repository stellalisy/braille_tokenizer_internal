"""Markdown tables of docs/reports/decoder_ablation.md from exp/nc/ablation/{ci,qgate}.json.

    python scripts/nc_ablation_tables.py
"""
import json

DS = {"gsm8k": "GSM8K", "commonsenseqa": "CSQA"}
CN = {"p0": "clean", "p10": "flips", "w10": "writing", "o10": "OCR"}
CONDS = ("p0", "p10", "w10", "o10")



def f1(x, sign=False, places="0.1"):
    """x rounded once, half up, from the stored 6-decimal value (never from an already rounded number)."""
    from decimal import Decimal, ROUND_HALF_UP
    q = Decimal(repr(round(float(x), 6))).quantize(Decimal(places), rounding=ROUND_HALF_UP)
    return f"{q:+}" if sign else str(q)


def f0(x):
    return f1(x, places="1")


def ci(d, p=False):
    s = f"{f1(d[0], True)} [{f1(d[1])}, {f1(d[2])}]"
    return s if (d[1] > 0 or d[2] < 0) else s + " n.s."


def main():
    r = json.load(open("exp/nc/ablation/ci.json"))
    cells = [(ds, g, c) for ds in DS for g in (1, 2) for c in CONDS]
    print("### accuracy\n\n| Data | Gr. | Input | Pipeline | (a) reader | (b) + channel | (c) + braille prior | (d) + LLM prior | (e) full | LoRA, 3 seeds |\n|---|---|---|---|---|---|---|---|---|---|")
    for ds, g, c in cells:
        x = r[f"{ds}_g{g}_{c}"]
        print(f"| {DS[ds]} | {g} | {CN[c]} | {f1(x['pipeline'])} | " + " | ".join(f"{f1(x[v]['acc'])}" if v in x else "" for v in "abcde") + f" | {f1(x['lora3'])} |")
    for key, title, vs in (("minus_pipeline", "variant minus pipeline", "abcde"), ("minus_full", "variant minus full decoder", "abcd"),
                           ("minus_lora3", "variant minus three-seed LoRA", "cde")):
        print(f"\n### {title}\n\n| Data | Gr. | Input | " + " | ".join(f"({v})" for v in vs) + " |\n|---|---|---|" + "---|" * len(vs))
        for ds, g, c in cells:
            x = r[f"{ds}_g{g}_{c}"]
            print(f"| {DS[ds]} | {g} | {CN[c]} | " + " | ".join(ci(x[v][key]) if v in x and key in x[v] else "" for v in vs) + " |")
    print("\n### relative: recovered share of the print-to-pipeline gap (%), and share of the full decoder's gain over the reader (%)\n")
    print("| Data | Gr. | Input | recovered a / b / c / d / e | share of (e) minus (a): b / c / d |\n|---|---|---|---|---|")
    for ds, g, c in cells:
        if c == "p0":
            continue
        x = r[f"{ds}_g{g}_{c}"]
        rec = " / ".join(f"{f0(x[v]['recovered'])}" if v in x else "-" for v in "abcde")
        sh = " / ".join(f"{f0(x[v]['share_of_full_gain_over_reader'])}" if v in x and x[v].get("share_of_full_gain_over_reader") is not None else "-" for v in "bcd")
        print(f"| {DS[ds]} | {g} | {CN[c]} | {rec} | {sh} |")
    print("\n### decoding seconds per question\n")
    print("| Gr. | Data | Input | Items | (a) | (b) | (c) | (d) | (e) | words changed b / c / d / e | e identical to stored |\n|---|---|---|---|---|---|---|---|---|---|---|")
    for g in (1, 2):
        t = r["_timing"][f"g{g}"]["subset"]
        for ds in DS:
            for c in CONDS:
                x = t.get(f"{ds}/{c}")
                if x:
                    print(f"| {g} | {DS[ds]} | {CN[c]} | {x['n']} | " + " | ".join(f"{x[v]:.3f}" if v in x else "" for v in "abcde") + " | "
                          + " / ".join(str(x.get(f"{v}_changed_words", "-")) for v in "bcde")
                          + f" | {'yes' if x.get('e_items_differing_from_existing') == 0 else x.get('e_items_differing_from_existing')} |")
    print("\nfull test sets:\n\n| Gr. | Data | Input | Items | (a) | (b) | (c) | (d) | (e), original job, both datasets | words | changed b / c / d |\n|---|---|---|---|---|---|---|---|---|---|---|")
    for g in (1, 2):
        t = r["_timing"][f"g{g}"]["full"]
        for ds in DS:
            for c in CONDS:
                x = t.get(f"{ds}/{c}")
                if x:
                    e = t.get(f"both/{c}", {}).get("e_job_seconds_per_question")
                    print(f"| {g} | {DS[ds]} | {CN[c]} | {x['n']} | " + " | ".join(f"{x[v]:.3f}" if v in x else "" for v in "abcd") + f" | {e} | {x['words']} | "
                          + " / ".join(str(x.get(f"{v}_changed_words", "-")) for v in "bcd") + " |")
    print("\nsettings:", json.dumps(r["_settings"]))

    q = json.load(open("exp/nc/ablation/qgate.json"))
    for g in (1, 2):
        x = q[f"g{g}"]
        print(f"\n### gate, Grade {g}: chosen detector {x['chosen']}; dev {x['dev_n']} questions, {x['dev_noisy']} noisy\n")
        print("| Detector | Threshold | Dev balanced accuracy | Test balanced accuracy |\n|---|---|---|---|")
        for n, d in x["detectors"].items():
            print(f"| {n} | {'>' if d['sign'] > 0 else '<'} {d['threshold']:.4f} | {f1(d['dev_balanced_accuracy'])} | {f1(d['test_balanced_accuracy'])} |")
        if "logistic" in x["detectors"]["all"]:
            print("\nlogistic:", json.dumps(x["detectors"]["all"]["logistic"]))
        for sp in ("dev", "test"):
            print(f"\n{sp} detection with the chosen detector:\n\n| Input | Questions | Truly changed | Judged noisy % | Missed (false negative) % | False alarm (false positive) % | Accuracy % |\n|---|---|---|---|---|---|---|")
            for c, d in x["detectors"][x["chosen"]][sp].items():
                f = lambda v: "" if v is None else f"{f1(v)}"
                print(f"| {c} | {d['n']} | {d['truly_noisy']} | {f1(d['judged_noisy_pct'])} | {f(d['false_negative_pct'])} ({d['missed']}) | {f(d['false_positive_pct'])} ({d['false_alarms']}) | {f1(d['accuracy_pct'])} |")
        for dn in ("full", "c"):
            print(f"\nend to end, decoder = {dn}:\n\n| Data | Input | Pipeline | Decoder | Gated | To decoder % | Gated minus pipeline | Gated minus decoder | Oracle gate |\n|---|---|---|---|---|---|---|---|---|")
            for ds in DS:
                for c in CONDS:
                    e = x["end_to_end"][f"{ds}_{c}"]
                    if dn not in e:
                        continue
                    s = e[dn][x["chosen"]]
                    print(f"| {DS[ds]} | {CN[c]} | {f1(e['pipeline'])} | {f1(e[dn]['decoder'])} | {f1(s['gated'])} | {f1(s['to_decoder_pct'])} | {ci(s['minus_pipeline'])} | {ci(s['minus_decoder'])} | {f1(e[dn]['oracle']['gated'])} |")


if __name__ == "__main__":
    main()
