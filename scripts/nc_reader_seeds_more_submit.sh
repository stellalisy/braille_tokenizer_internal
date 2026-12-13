#!/bin/bash
# English reader seeds, second part: CommonsenseQA under 10% flips, writing and OCR noise, and the clean
# condition for both datasets, with the seed readers trained by scripts/nc_reader_seeds_submit.sh.
# usage: bash scripts/nc_reader_seeds_more_submit.sh [seeds, default "1 2"]
set -e
R=/gpfs/projects/stf/stelli/braille_tokenizer_internal
L=/gpfs/scrubbed/stelli/braille/logs
cd $R
SEEDS=${1:-"1 2"}
G="-A argon -p gpu-h200 --qos=normal --gres=gpu:1 -c 8 --mem=100G"
J=scripts/nc_reader_seed_job.sh
for s in $SEEDS; do for g in 1 2; do
  t=s${s}g$g
  dec=""
  for c in p10 w10 o10; do
    j=$(sbatch --parsable $G -t 01:30:00 -J nrc-dec-$t-$c -o $L/nrc-%j.out $J decode_csqa $s $g $c); dec="$dec:$j"
  done
  jq=$(sbatch --parsable $G -t 00:30:00 --dependency=afterany$dec -J nrc-qa-$t -o $L/nrc-%j.out $J qa_csqa $s $g)
  jc=$(sbatch --parsable $G -t 03:00:00 -J nrc-clean-$t -o $L/nrc-%j.out $J decode_clean $s $g)
  jcq=$(sbatch --parsable $G -t 00:30:00 --dependency=afterany:$jc -J nrc-qac-$t -o $L/nrc-%j.out $J qa_clean $s $g)
  echo "seed $s grade $g: csqa decode ${dec#:} qa $jq; clean decode $jc qa $jcq"
done; done
