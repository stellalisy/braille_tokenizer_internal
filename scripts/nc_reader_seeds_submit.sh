#!/bin/bash
# Seed variation of our English noisy-channel reader. For each seed and grade: retrain the reader,
# the translator, the word prior and the braille cell LM (seed-0 recipe, only --seed changed), redo the
# dev selection of likelihood and weights (scripts/nc_dev.py, same grid), decode the GSM8K test items
# under 10% flips, writing and OCR noise at k=16 with joint decoding (same noisy items as seed 0), and
# answer with Qwen3-1.7B. Steps chain with afterany because vLLM jobs can abort at teardown after
# writing their outputs; each step checks that its inputs exist.
# usage: bash scripts/nc_reader_seeds_submit.sh [seeds, default "1 2"]
set -e
R=/gpfs/projects/stf/stelli/braille_tokenizer_internal
L=/gpfs/scrubbed/stelli/braille/logs
cd $R
SEEDS=${1:-"1 2"}
G="-A argon -p gpu-h200 --qos=normal --gres=gpu:1 -c 8 --mem=100G"
J=scripts/nc_reader_seed_job.sh
for s in $SEEDS; do for g in 1 2; do
  t=s${s}g$g
  jr=$(sbatch --parsable $G -t 01:30:00 -J nrs-reader-$t -o $L/nrs-%j.out $J reader $s $g)
  jm=$(sbatch --parsable $G -t 01:30:00 -J nrs-small-$t -o $L/nrs-%j.out $J small $s $g)
  jd=$(sbatch --parsable $G -t 01:00:00 --dependency=afterok:$jr:$jm -J nrs-dev-$t -o $L/nrs-%j.out $J dev $s $g)
  dec=""
  for c in p10 w10 o10; do
    j=$(sbatch --parsable $G -t 02:30:00 --dependency=afterany:$jd -J nrs-dec-$t-$c -o $L/nrs-%j.out $J decode $s $g $c)
    dec="$dec:$j"
  done
  jq=$(sbatch --parsable $G -t 00:30:00 --dependency=afterany$dec -J nrs-qa-$t -o $L/nrs-%j.out $J qa $s $g)
  echo "seed $s grade $g: reader $jr small $jm dev $jd decode ${dec#:} qa $jq"
done; done
