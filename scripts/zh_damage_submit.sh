#!/bin/bash
# Chinese braille with cell damage (docs/reports/chinese_damage.md): the chain after the two training
# jobs (damage-trained reader and LoRA). The damaged inputs (data/zh/damage, scripts/zh_damage_inputs.py)
# and the reference rows of the clean-trained LoRA and Vision-Braille mT5 (exp/zh/damage/ref_lora_clean,
# ref_vb_mt5) are built by separate jobs; the jobs here wait for the input files.
# usage: bash scripts/zh_damage_submit.sh READER_JOB LORA_JOB [INPUTS_JOB]   (Slurm ids of the running
#        jobs, or "none" for one that has finished)
set -e
R=/gpfs/projects/stf/stelli/braille_tokenizer_internal
L=/gpfs/scrubbed/stelli/braille/logs
cd $R
JR=$1; JL=$2; JI=${3:-none}
K=${K:-64}; KREF=${KREF:-16}
D=exp/zh/damage
G="-A argon -p gpu-h200 --qos=normal --gres=gpu:1 -c 8 --mem=100G"
C="-A argon -p gpu-h200 --gres=gpu:0 -c 8 --mem=32G"
TAGS="clean w5 w10 o5 o10"
CONDS=""; for b in 10per fulltone; do for t in $TAGS; do CONDS="$CONDS,${b}_$t"; done; done; CONDS=${CONDS#,}
dep() { d=""; for j in "$@"; do [ "$j" = none ] || d="$d,afterok:$j"; done; [ -z "$d" ] || echo "--dependency=${d#,}"; }
WAIT="n=0; while [ ! -s data/zh/damage/test_fulltone_o10.jsonl ] && [ \$n -lt 120 ]; do sleep 60; n=\$((n+1)); done; sleep 20"
mkdir -p $D
S=$D/STATE.md
say() { echo "- $*" | tee -a $S; }
echo "" >> $S; echo "Chain submitted $(date) at commit $(git rev-parse HEAD) (scripts/zh_damage_submit.sh $JR $JL $JI; K=$K KREF=$KREF):" >> $S

# reference row: the clean-trained reader (exp/zh/reader) with the weights it was tuned with
refs=""
for b in 10per fulltone; do
  cs=""; for t in $TAGS; do cs="$cs,${b}_$t"; done; cs=${cs#,}
  j=$(sbatch --parsable $G -t 05:00:00 $(dep $JI) -J zd-ref-$b -o $L/zd-%j.out scripts/zh_damage_beam.sh test $cs $KREF exp/zh/reader/model.pt $D/reader_clean/k$KREF/features $b)
  say "$j zd-ref-$b: clean-trained reader candidates (k=$KREF), test $cs, $D/reader_clean/k$KREF/features"
  refs="$refs:$j"
done
j=$(sbatch --parsable $C -t 00:30:00 --dependency=afterany$refs -J zd-ref-eval -o $L/zd-%j.out --wrap "source scripts/env.sh; cd $R; python scripts/zh_damage_eval.py fixed --dir $D/reader_clean/k$KREF/features --name reader_clean_k$KREF --tests $CONDS --weights-from exp/zh/eval_Qwen3-1.7B.json")
say "$j zd-ref-eval: clean-trained reader scored with its own tuned weights (exp/zh/eval_Qwen3-1.7B.json), $D/reader_clean_k$KREF"; jre=$j

# damage-trained LoRA on every condition
j=$(sbatch --parsable $G -t 03:30:00 $(dep $JL $JI) -J zd-lora-eval -o $L/zd-%j.out --wrap "source scripts/env.sh; cd $R; $WAIT; python scripts/zh_lora.py eval --run $D/lora_q1.7b --split test --conds $CONDS && echo DONE")
say "$j zd-lora-eval: damage-trained LoRA on every condition, $D/lora_q1.7b/test_<cond>.jsonl"; jle=$j

# damage-trained reader: candidates for the mixed dev set and every test condition
F=$D/reader/k$K/features
beams=""
j=$(sbatch --parsable $G -t 03:00:00 $(dep $JR $JI) -J zd-beam-dev -o $L/zd-%j.out scripts/zh_damage_beam.sh dev mixed $K $D/reader/model.pt $F mixed)
say "$j zd-beam-dev: damage-trained reader candidates (k=$K), mixed dev, $F"; beams="$beams:$j"
for b in 10per fulltone; do
  for pair in clean,w5 w10,o5 o10; do
    cs=""; for t in ${pair//,/ }; do cs="$cs,${b}_$t"; done; cs=${cs#,}
    j=$(sbatch --parsable $G -t 05:00:00 $(dep $JR $JI) -J zd-beam-$b -o $L/zd-%j.out scripts/zh_damage_beam.sh test $cs $K $D/reader/model.pt $F ${cs//,/+})
    say "$j zd-beam-$b: damage-trained reader candidates (k=$K), test $cs"; beams="$beams:$j"
  done
done
j=$(sbatch --parsable $C -t 03:00:00 --dependency=afterany$beams -J zd-eval -o $L/zd-%j.out --wrap "source scripts/env.sh; cd $R; python scripts/zh_damage_eval.py tune --dir $F --name ours --tests $CONDS")
say "$j zd-eval: channel and weights tuned on mixed dev; test outputs $D/ours, $D/ours_reader_top, $D/ours_tone_channel; $D/ours/eval.json"; je=$j

# the table and the paired bootstrap (ours against the damage-trained LoRA; the clean-trained LoRA if its files exist)
cc=""; for c in ${CONDS//,/ }; do cc="$cc --cond $c=$D/ours/test_$c.jsonl"; done
j=$(sbatch --parsable $C -t 01:00:00 --dependency=afterany:$je:$jle:$jre -J zd-ci -o $L/zd-%j.out --wrap "source scripts/env.sh; cd $R; python scripts/zh_damage_eval.py table --tests $CONDS --system ours=$D/ours/ --system ours_reader_top=$D/ours_reader_top/ --system ours_tone_channel=$D/ours_tone_channel/ --system lora_damage=$D/lora_q1.7b/ --system ref_lora_clean=$D/ref_lora_clean/ --system reader_clean_k$KREF=$D/reader_clean_k$KREF/ --system ref_vb_mt5=$D/ref_vb_mt5/ ; python scripts/zh_lora.py ci --no-bleu $cc --system lora_damage=$D/lora_q1.7b --out $D/ci.json; [ -s $D/ref_lora_clean/test_fulltone_o10.jsonl ] && python scripts/zh_lora.py ci --no-bleu $cc --system lora_clean=$D/ref_lora_clean --out $D/ci_lora_clean.json; echo DONE")
say "$j zd-ci: table ($D/table.json) and paired bootstrap, 10,000 resamples ($D/ci.json, $D/ci_lora_clean.json)"
echo "- every stage can be rerun by hand from the sbatch lines of scripts/zh_damage_submit.sh; a beam job skips work whose meta file exists" >> $S
cat $S
