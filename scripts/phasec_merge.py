"""Merge a Phase C LoRA adapter (<run>/adapter) into the base model and save it for vLLM.

    python scripts/phasec_merge.py --run exp/phaseC/g1_plain_lora_s0 --out $BRL_SCRATCH/phaseC_models/g1_plain_lora_s0
"""
import argparse
import json
import os

import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--revision", default="70d244cc86ccca08cf5af4e1e306ecf908b1ad5e")
    a = ap.parse_args()
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    m = AutoModelForCausalLM.from_pretrained(a.model, revision=a.revision, torch_dtype=torch.bfloat16)
    m = PeftModel.from_pretrained(m, f"{a.run}/adapter").merge_and_unload()
    os.makedirs(a.out, exist_ok=True)
    m.save_pretrained(a.out)
    AutoTokenizer.from_pretrained(a.model, revision=a.revision).save_pretrained(a.out)
    json.dump({"run": a.run, "base": a.model, "revision": a.revision}, open(f"{a.out}/merged_from.json", "w"))
    print("merged", a.out)


if __name__ == "__main__":
    main()
