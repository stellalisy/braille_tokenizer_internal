#!/bin/bash -l
# One step of the English reader seed check (see scripts/nc_reader_seeds_submit.sh).
# usage: sbatch ... scripts/nc_reader_seed_job.sh {reader|small|dev|decode|qa|decode_csqa|decode_clean|qa_csqa|qa_clean} SEED GRADE [COND]
# Everything for seed S, grade G lives in exp/nc/seeds/s$S/g$G; seed-0 outputs (exp/nc/g$G) are never written.
set -euo pipefail
source /gpfs/projects/stf/stelli/braille_tokenizer_internal/scripts/env.sh
cd "$BRL_ROOT"
MODE=$1; S=$2; G=$3; COND=${4:-}
D=exp/nc/seeds/s$S/g$G
H=exp/vocab/v2/g${G}_scratch_local_nonw_mix
LLM=Qwen/Qwen3-1.7B; REV=70d244cc86ccca08cf5af4e1e306ecf908b1ad5e
mkdir -p $D
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
vllm_env() {
  deactivate 2>/dev/null || true
  source "$BRL_SCRATCH/venv-vllm/bin/activate"
  PATH=$(echo "$PATH" | tr ":" "\n" | while read -r d; do [ -r "$d" ] && [ -x "$d" ] && echo "$d"; done | paste -sd:); export PATH
}
case $MODE in
  reader)
    python scripts/nc_train.py --task reader --grade $G --out $D/reader --heldout-from $H --seed $S ;;
  small)
    python scripts/nc_train.py --task translator --grade $G --out $D/translator --heldout-from $H --seed $S
    python scripts/nc_train.py --task wordprior --grade $G --out $D/wordprior --heldout-from $H --seed $S
    python scripts/nc_train_cell_lm.py --grade $G --out $D/cell_lm --seed $S ;;
  dev)
    for c in reader translator wordprior cell_lm; do test -s $D/$c/model.pt; done
    vllm_env
    python scripts/nc_dev.py --root $D ;;
  decode)
    test -s $D/dev/e123_Qwen3-1.7B.json
    vllm_env
    python scripts/nc_decode_inputs.py --root $D --dev $D/dev/e123_Qwen3-1.7B.json --out $D/inputs_qwen --datasets gsm8k --conds $COND ;;
  qa)
    vllm_env
    conds=""
    for c in p10 w10 o10; do test -s $D/inputs_qwen/gsm8k/pipe_ncjoint_g${G}_$c.jsonl; conds="$conds,pipe_ncjoint_g${G}_$c"; done
    python scripts/phaseA_eval.py --model $LLM --revision $REV --inputs $D/inputs_qwen --out $D/qa_qwen --datasets gsm8k --conditions ${conds#,} ;;
  # Later additions: CommonsenseQA under noise and the clean condition, with the existing seed readers
  # and their dev-selected settings (no retraining, no re-tuning). Separate output directories so the
  # GSM8K decode metadata is not overwritten. Answers use the 8192-token setting.
  decode_csqa)
    test -s $D/dev/e123_Qwen3-1.7B.json
    vllm_env
    python scripts/nc_decode_inputs.py --root $D --dev $D/dev/e123_Qwen3-1.7B.json --out $D/inputs_qwen_csqa --datasets commonsenseqa --conds $COND ;;
  decode_clean)
    test -s $D/dev/e123_Qwen3-1.7B.json
    vllm_env
    python scripts/nc_decode_inputs.py --root $D --dev $D/dev/e123_Qwen3-1.7B.json --out $D/inputs_qwen_clean --datasets gsm8k,commonsenseqa --conds p0 ;;
  qa_csqa)
    vllm_env
    conds=""
    for c in p10 w10 o10; do test -s $D/inputs_qwen_csqa/commonsenseqa/pipe_ncjoint_g${G}_$c.jsonl; conds="$conds,pipe_ncjoint_g${G}_$c"; done
    python scripts/phaseA_eval.py --model $LLM --revision $REV --inputs $D/inputs_qwen_csqa --out $D/qa_qwen_csqa_8k --datasets commonsenseqa --conditions ${conds#,} --max-tokens 8192 --max-model-len 10240 ;;
  qa_clean)
    vllm_env
    for ds in gsm8k commonsenseqa; do test -s $D/inputs_qwen_clean/$ds/pipe_ncjoint_g${G}_p0.jsonl; done
    python scripts/phaseA_eval.py --model $LLM --revision $REV --inputs $D/inputs_qwen_clean --out $D/qa_qwen_clean_8k --conditions pipe_ncjoint_g${G}_p0 --max-tokens 8192 --max-model-len 10240 ;;
esac
echo DONE
