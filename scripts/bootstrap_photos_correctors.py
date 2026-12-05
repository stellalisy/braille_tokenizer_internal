"""Paired bootstrap on real photos: revision 3 decoder against the liblouis correctors."""
import json, sys
sys.path.insert(0, "."); sys.path.insert(0, "scripts/realimg")
import numpy as np
from brltok.bootstrap import paired_ratio_ci, ratio_ci
from realimg_score import score
out = {}
for g in (1, 2):
    for m, tag in (("Qwen3-1.7B", "qwen"), ("Llama-3.1-8B-Instruct", "llama")):
        rows = json.load(open(f"exp/nc/g{g}/realimg/e5_{m}.json"))["rows"]
        key = lambda r: (r["set"], r["id"])
        ours = {key(r): r for r in rows}
        cors = {}
        for name, path in (("spell", "exp/baselines/inputs_spell/photos.json"),
                           (f"llmfix_{tag}", f"exp/baselines/inputs_llmfix2_{tag}/photos.json")):
            ph = json.load(open(path))["photos"]
            gk = [k for k in ph if str(g) in str(k)][0]
            cors[name] = {(r["set"], r["id"]): r for r in ph[gk]["rows"]}
        ids = [k for k in ours if all(k in c for c in cors.values())]
        def arr(get): return np.array([score(get(k), ours[k]["gt"])[:2] for k in ids], float)
        sys_ = {"nc_joint_ocr0.1": arr(lambda k: ours[k]["nc_joint_ocr0.1"])}
        for name, c in cors.items():
            fld = [f for f in c[ids[0]] if f not in ("set", "id", "gt", "obr", "obr_liblouis", "liblouis") and isinstance(c[ids[0]][f], str)]
            sys_[name] = arr(lambda k, c=c, f=fld[0]: c[k][f])
            out.setdefault("fields", {})[name] = fld[0]
        row = {k: [round(x, 2) for x in ratio_ci(v[:, 0], v[:, 1])] for k, v in sys_.items()}
        for name in cors:
            a, b = sys_["nc_joint_ocr0.1"], sys_[name]
            row[f"ours_minus_{name}"] = [round(x, 3) for x in paired_ratio_ci(a[:, 0], a[:, 1], b[:, 0], b[:, 1])]
        out[f"g{g}|{m}"] = {"n_images": len(ids), **row}
        print(g, m, len(ids), row, flush=True)
json.dump(out, open("exp/ci/photos_vs_correctors.json", "w"), indent=1)
