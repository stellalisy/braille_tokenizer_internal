#!/bin/bash
# Chinese damage track, completing the comparison (2026-12-24):
#  (a) Qwen3-8B fine-tuned on damaged braille (recipe of exp/zh/lora/q8b_ascii_12k plus --train-noise 0.15), evaluated on
#      every condition and compared with the reader using the 8B prior (exp/zh/damage/ours_8b);
#  (b) the clean-trained reader with 64 candidates on every condition, so its row matches the 64 candidates of our reader.
set -e
R=/gpfs/projects/stf/stelli/braille_tokenizer_internal; L=/gpfs/scrubbed/stelli/braille/logs; cd $R
D=exp/zh/damage
G="-A argon -p gpu-h200 --qos=normal --gres=gpu:1 -c 8 --mem=100G"
C="-A argon -p gpu-h200 --gres=gpu:0 -c 8 --mem=32G"
CONDS=10per_clean,10per_w5,10per_w10,10per_o5,10per_o10,fulltone_clean,fulltone_w5,fulltone_w10,fulltone_o5,fulltone_o10
jt=$(sbatch --parsable $G -t 06:00:00 -J zd-lora8b -o $L/zd-%j.out scripts/phaseB.sbatch py scripts/zh_lora.py train --format ascii --model Qwen/Qwen3-8B --revision b968826d9c46dd6066d109eabc6255188de91218 --max-tokens 5000 --out $D/lora_q8b --steps 12000 --seed 0 --train-noise 0.15)
je=$(sbatch --parsable $G -t 03:30:00 --dependency=afterok:$jt -J zd-lora8b-eval -o $L/zd-%j.out --wrap "source scripts/env.sh; cd $R; python scripts/zh_lora.py eval --run $D/lora_q8b --split test --conds $CONDS && echo DONE")
cc=""; for c in ${CONDS//,/ }; do cc="$cc --cond $c=$D/ours_8b/test_$c.jsonl"; done
jc=$(sbatch --parsable $C -t 01:00:00 --dependency=afterok:$je -J zd-ci8b -o $L/zd-%j.out --wrap "source scripts/env.sh; cd $R; python scripts/zh_lora.py ci --no-bleu $cc --system lora_damage=$D/lora_q8b --out $D/ci_8b.json && echo DONE")
echo "lora8b train $jt eval $je ci $jc"
beams=""
for b in 10per fulltone; do for pair in clean,w5 w10,o5 o10; do
  cs=""; for t in ${pair//,/ }; do cs="$cs,${b}_$t"; done; cs=${cs#,}
  j=$(sbatch --parsable $G -t 05:00:00 -J zd-refk64 -o $L/zd-%j.out scripts/zh_damage_beam.sh test $cs 64 exp/zh/reader/model.pt $D/reader_clean/k64/features ${cs//,/+})
  beams="$beams:$j"
done; done
jr=$(sbatch --parsable $C -t 00:30:00 --dependency=afterok$beams -J zd-refk64-eval -o $L/zd-%j.out --wrap "source scripts/env.sh; cd $R; python scripts/zh_damage_eval.py fixed --dir $D/reader_clean/k64/features --name reader_clean_k64 --tests $CONDS --weights-from exp/zh/beam/k64/eval_Qwen3-1.7B.json && echo DONE")
echo "clean reader k64 beams $beams eval $jr"
