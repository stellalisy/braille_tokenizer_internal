#!/bin/bash
# Chinese damage track: the conditions that make it match the English track (2026-12-24): dot flips at 2, 5 and 10%
# and the writing and OCR profiles at 2%, on both tone bases. Reader (1.7B and 8B priors) and the damage-trained
# fine-tuned LLMs (1.7B; 8B after its training job $1 and first evaluation job $2).
set -e
R=/gpfs/projects/stf/stelli/braille_tokenizer_internal; L=/gpfs/scrubbed/stelli/braille/logs; cd $R
D=exp/zh/damage; F=$D/reader/k64/features
G="-A argon -p gpu-h200 --qos=normal --gres=gpu:1 -c 8 --mem=100G"
C="-A argon -p gpu-h200 --gres=gpu:0 -c 8 --mem=32G"
OLD=10per_clean,10per_w5,10per_w10,10per_o5,10per_o10,fulltone_clean,fulltone_w5,fulltone_w10,fulltone_o5,fulltone_o10
NEW=""; for b in 10per fulltone; do for t in f2 f5 f10 w2 o2; do NEW="$NEW,${b}_$t"; done; done; NEW=${NEW#,}
ALL=$OLD,$NEW
beams=""
for b in 10per fulltone; do for pair in f2,f5 f10,w2 o2; do
  cs=""; for t in ${pair//,/ }; do cs="$cs,${b}_$t"; done; cs=${cs#,}
  j=$(sbatch --parsable $G -t 05:00:00 -J zd-x-beam -o $L/zd-%j.out scripts/zh_damage_beam.sh test $cs 64 $D/reader/model.pt $F ${cs//,/+}); beams="$beams:$j"
done; done
jr=$(sbatch --parsable $G -t 02:00:00 --dependency=afterok$beams -J zd-x-8b -o $L/zd-%j.out scripts/zh_damage_rescore.sh $NEW extra)
j1=$(sbatch --parsable $C -t 03:00:00 --dependency=afterok$beams -J zd-x-eval -o $L/zd-%j.out --wrap "source scripts/env.sh; cd $R; python scripts/zh_damage_eval.py tune --dir $F --name ours --tests $ALL && echo DONE")
j8=$(sbatch --parsable $C -t 03:00:00 --dependency=afterok:$jr -J zd-x-eval8b -o $L/zd-%j.out --wrap "source scripts/env.sh; cd $R; python scripts/zh_damage_eval.py tune --dir $F --name ours_8b --llm Qwen3-8B --tests $ALL && echo DONE")
jl=$(sbatch --parsable $G -t 02:00:00 -J zd-x-lora -o $L/zd-%j.out --wrap "source scripts/env.sh; cd $R; python scripts/zh_lora.py eval --run $D/lora_q1.7b --split test --conds $NEW --tag _extra && echo DONE")
jl8=$(sbatch --parsable $G -t 03:00:00 --dependency=afterok:$1:$2 -J zd-x-lora8b -o $L/zd-%j.out --wrap "source scripts/env.sh; cd $R; python scripts/zh_lora.py eval --run $D/lora_q8b --split test --conds $NEW --tag _extra && echo DONE")
cc=""; c8=""; for c in ${ALL//,/ }; do cc="$cc --cond $c=$D/ours/test_$c.jsonl"; c8="$c8 --cond $c=$D/ours_8b/test_$c.jsonl"; done
ja=$(sbatch --parsable $C -t 01:00:00 --dependency=afterok:$j1:$jl -J zd-x-ci -o $L/zd-%j.out --wrap "source scripts/env.sh; cd $R; python scripts/zh_lora.py ci --no-bleu $cc --system lora_damage=$D/lora_q1.7b --out $D/ci_all.json && echo DONE")
jb=$(sbatch --parsable $C -t 01:00:00 --dependency=afterok:$j8:$jl8 -J zd-x-ci8b -o $L/zd-%j.out --wrap "source scripts/env.sh; cd $R; python scripts/zh_lora.py ci --no-bleu $c8 --system lora_damage=$D/lora_q8b --out $D/ci_8b_all.json && echo DONE")
echo "extra conditions: beams $beams, 8B rescore $jr, eval $j1 / $j8, lora eval $jl / $jl8, ci $ja / $jb"
