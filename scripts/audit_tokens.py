"""List decoding settings (max_tokens, temperature, thinking) and truncated-answer counts of QA result dirs."""
import glob, json, os, sys
roots = sys.argv[1:]
seen = set()
for r in roots:
    for cfg in sorted(glob.glob(os.path.join(r, "**", "config.json"), recursive=True)):
        d = os.path.dirname(cfg)
        if d in seen: continue
        seen.add(d)
        try: c = json.load(open(cfg))
        except Exception as e: print(d, "ERR", e); continue
        if "decoding" not in c: continue
        tr = n = 0; cells = 0
        rp = os.path.join(d, "result.json")
        if os.path.exists(rp):
            for k, v in json.load(open(rp)).items():
                if isinstance(v, dict) and "n" in v:
                    cells += 1; n += v["n"]; tr += v.get("truncated", 0) or 0
        print(f"{d}\t{c.get('model')}\tmax_tokens={c['decoding'].get('max_tokens')}\ttemp={c['decoding'].get('temperature')}\tthinking={c.get('thinking')}\tcells={cells}\ttruncated={tr}/{n}")
