"""What the reader fixes: reading quality of back-translation vs reader on GSM8K questions.
Usage: python3 scripts/nc_read_analysis.py  (run from repo root; CPU only)"""
import json,re,os,difflib,sys
def L(f): return [json.loads(l) for l in open(f)]
norm=lambda t:" ".join(t.replace("’","'").replace("‘","'").replace("“",'"').replace("”",'"').split())
NUM=re.compile(r"\d")
def stats(clean,hyp):
    cw,hw=clean.split(),hyp.split()
    sm=difflib.SequenceMatcher(None,cw,hw,autojunk=False)
    ok=[False]*len(cw)
    for a,b,n in sm.get_matching_blocks():
        for i in range(a,a+n): ok[i]=True
    nums=[i for i,w in enumerate(cw) if NUM.search(w)]
    return dict(exact=int(cw==hw), w_ok=sum(ok), w=len(cw), n_ok=sum(ok[i] for i in nums), n=len(nums),
                allnum=int(all(ok[i] for i in nums)))
out={}
for g in (1,2):
    for code,src in [("p2","curve"),("p5","curve"),("w2","curve"),("w5","curve"),("o2","curve"),("o5","curve"),("p10","main"),("w10","main"),("o10","main")]:
        if src=="curve":
            rd=f"exp/nc/g{g}/inputs_curve/gsm8k/pipe_nce_g{g}_{code}.jsonl"
            ra=f"exp/nc/g{g}/qa_curve_8k/gsm8k_pipe_nce_g{g}_{code}_details.jsonl"
            pa=f"exp/nc/curve/pipe_8k/gsm8k_pipe_g{g}_{code}_details.jsonl"
        else:
            rd=f"exp/nc/g{g}/inputs_qwen/gsm8k/pipe_ncjoint_g{g}_{code}.jsonl"
            ra=f"exp/nc/g{g}/qa_qwen_8k/gsm8k_pipe_ncjoint_g{g}_{code}_details.jsonl"
            pa=f"exp/phaseA/qwen3-1.7b-8k/gsm8k_pipe_g{g}_{code}_details.jsonl"
        if not all(os.path.exists(f) for f in (rd,ra,pa)): print("missing",g,code,[os.path.exists(f) for f in (rd,ra,pa)]); continue
        R,RA,PA=L(rd),L(ra),L(pa)
        agg={k:dict(exact=0,w_ok=0,w=0,n_ok=0,n=0,allnum=0,acc=0,acc_exact=0,acc_inexact=0,acc_allnum=0,acc_notallnum=0) for k in ("bt","reader")}
        for r,a,p in zip(R,RA,PA):
            clean=norm(r["clean_question"])
            for k,hyp,det in (("bt",norm(p["prompt"].split("Problem: ",1)[1]),p),("reader",norm(r["question"]),a)):
                st=stats(clean,hyp); A=agg[k]; c=det["metrics"]["math_verify"]
                for kk in ("exact","w_ok","w","n_ok","n","allnum"): A[kk]+=st[kk]
                A["acc"]+=c; A["acc_exact" if st["exact"] else "acc_inexact"]+=c
                A["acc_allnum" if st["allnum"] else "acc_notallnum"]+=c
        N=len(R); res={}
        for k,A in agg.items():
            res[k]=dict(exact=100*A["exact"]/N, word=100*A["w_ok"]/A["w"], number=100*A["n_ok"]/A["n"], allnum=100*A["allnum"]/N, acc=100*A["acc"]/N,
               acc_if_exact=100*A["acc_exact"]/max(1,A["exact"]), acc_if_not=100*A["acc_inexact"]/max(1,N-A["exact"]),
               acc_if_allnum=100*A["acc_allnum"]/max(1,A["allnum"]), acc_if_numwrong=100*A["acc_notallnum"]/max(1,N-A["allnum"]), n_items=N)
        out[f"g{g}_{code}"]=res
        print(f"g{g} {code}", " | ".join(f"{k}: exact {v['exact']:.1f} word {v['word']:.1f} num {v['number']:.1f} allnum {v['allnum']:.1f} acc {v['acc']:.1f} acc|exact {v['acc_if_exact']:.1f} acc|allnum {v['acc_if_allnum']:.1f} acc|numwrong {v['acc_if_numwrong']:.1f}" for k,v in res.items()))
os.makedirs("exp/nc/ablation",exist_ok=True); json.dump(out,open("exp/nc/ablation/read_analysis.json","w"),indent=1)
