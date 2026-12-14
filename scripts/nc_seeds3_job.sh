#!/bin/bash
# "Three reader seeds" (docs/reports/decoder_ablation.md): reader seeds 1 and 2 at 2% and 5% noise, the
# noise-trained LoRA and the stock model answering from their print, and the component variants at 10%.
# Reader seed RS lives in exp/nc/seeds/s$RS/g$G with its own dev-tuned settings (dev/e123_Qwen3-1.7B.json).
# usage: sbatch ... scripts/gpu_run.sbatch bash scripts/nc_seeds3_job.sh MODE ARGS
#   decode RS G COND DATASET        full decoder on data/curve_inputs (2% and 5% noise)
#   lora10 G LS RS                  LoRA (grade G, seed LS) answers reader seed RS's print, clean and 10%
#   lora25 G LS RS                  the same at 2% and 5%
#   stock25 RS G                    stock Qwen3-1.7B answers reader seed RS's print at 2% and 5%
#   lora25t G LS RS T, stock25t RS G T   the same for one noise type T (p, w or o)
#   abl_decode RS G VARIANTS CONDS  component variants b, c, d at 10% (reader seed RS)
#   abl_answer RS G                 stock model answers variants a (top reading), b, c, d at 10%
MODE=$1; shift
Q="--model Qwen/Qwen3-1.7B --revision 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
T="--max-tokens 8192 --max-model-len 10240"
run() { echo "== $*"; python scripts/phaseA_eval.py "$@" $T || echo "exit $? (teardown abort is benign if result.json is complete)"; }
conds() { p=$1; shift; c=""; for n in "$@"; do c="$c,${p}_$n"; done; echo ${c#,}; }
case $MODE in
  decode) RS=$1; G=$2; C=$3; DS=$4; D=exp/nc/seeds/s$RS/g$G
    python scripts/nc_ablation_decode.py --root $D --variants e --inputs data/curve_inputs --conds $C --datasets $DS --out $D/inputs_curve ;;
  lora10) G=$1; LS=$2; RS=$3; D=exp/nc/seeds/s$RS/g$G; M=/gpfs/scrubbed/stelli/braille/phaseC_models/g${G}_plainnz_lora_s$LS; O=exp/phaseC/g${G}_plainnz_lora_s$LS
    run --model $M --inputs $D/inputs_qwen --out $O/eval_dec_r$RS --datasets gsm8k --conditions $(conds pipe_ncjoint_g$G p10 w10 o10)
    run --model $M --inputs $D/inputs_qwen_csqa --out $O/eval_dec_csqa_r$RS --datasets commonsenseqa --conditions $(conds pipe_ncjoint_g$G p10 w10 o10)
    run --model $M --inputs $D/inputs_qwen_clean --out $O/eval_dec_clean_r$RS --conditions pipe_ncjoint_g${G}_p0 ;;
  lora25) G=$1; LS=$2; RS=$3; D=exp/nc/seeds/s$RS/g$G; M=/gpfs/scrubbed/stelli/braille/phaseC_models/g${G}_plainnz_lora_s$LS; O=exp/phaseC/g${G}_plainnz_lora_s$LS
    run --model $M --inputs $D/inputs_curve --out $O/eval_dec_curve_r$RS --conditions $(conds pipe_nce_g$G p2 p5 w2 w5 o2 o5) ;;
  # per noise type (T in p w o), so that answering can start as soon as that type's four decode jobs finish;
  # separate output directories keep each job's config.json and result.json its own
  lora25t) G=$1; LS=$2; RS=$3; N=$4; D=exp/nc/seeds/s$RS/g$G; M=/gpfs/scrubbed/stelli/braille/phaseC_models/g${G}_plainnz_lora_s$LS; O=exp/phaseC/g${G}_plainnz_lora_s$LS
    run --model $M --inputs $D/inputs_curve --out $O/eval_dec_curve_r${RS}$N --conditions $(conds pipe_nce_g$G ${N}2 ${N}5) ;;
  stock25t) RS=$1; G=$2; N=$3; D=exp/nc/seeds/s$RS/g$G
    run $Q --inputs $D/inputs_curve --out $D/qa_curve_8k_$N --conditions $(conds pipe_nce_g$G ${N}2 ${N}5) ;;
  stock25) RS=$1; G=$2; D=exp/nc/seeds/s$RS/g$G
    run $Q --inputs $D/inputs_curve --out $D/qa_curve_8k --conditions $(conds pipe_nce_g$G p2 p5 w2 w5 o2 o5) ;;
  abl_decode) RS=$1; G=$2; V=$3; C=$4; D=exp/nc/seeds/s$RS/g$G
    python scripts/nc_ablation_decode.py --root $D --variants $V --inputs data/v2inputs --conds $C --out $D/inputs_abl ;;
  abl_answer) RS=$1; G=$2; D=exp/nc/seeds/s$RS/g$G
    run $Q --inputs $D/inputs_abl --out $D/qa_abl_8k --conditions $(conds pipe_ncb_g$G p10 w10 o10),$(conds pipe_ncc_g$G p10 w10 o10),$(conds pipe_ncd_g$G p10 w10 o10)
    run $Q --inputs $D/inputs_qwen --out $D/qa_top_8k --datasets gsm8k --conditions $(conds pipe_nctop_g$G p10 w10 o10)
    run $Q --inputs $D/inputs_qwen_csqa --out $D/qa_top_csqa_8k --datasets commonsenseqa --conditions $(conds pipe_nctop_g$G p10 w10 o10) ;;
esac
