#!/bin/bash
# Re-answer at max_tokens 8192 the print inputs that were first answered at 1024 (decoder outputs, reader
# seeds, k=64, correction baselines, Llama pipeline). Inputs are the existing decoded files; nothing is
# re-decoded. Outputs go to new directories with suffix _8k; the 1024 outputs are never written.
# Everything else is as in the stored 1024 commands (greedy, thinking off, chat template, seed 0); the
# 8192 runs add --max-model-len 10240, as the Qwen pipeline run (exp/v2llm/print_pipe) did.
# usage (inside the vLLM env): sbatch scripts/gpu_run.sbatch bash scripts/answer_8k.sh {qwen_a|qwen_b|llama_a|llama_b|llama_c|llama_d|llama_e|qwen_c}
Q="--model Qwen/Qwen3-1.7B --revision 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
LL="--model meta-llama/Llama-3.1-8B-Instruct"
T="--max-tokens 8192 --max-model-len 10240"
run() { echo "== $*"; python scripts/phaseA_eval.py "$@" $T || echo "exit $? (teardown abort is benign if result.json is complete)"; }
nc12() { g=$1; c=""; for r in top pw joint; do for n in p0 p10 w10 o10; do c="$c,pipe_nc${r}_g${g}_$n"; done; done; echo ${c#,}; }
ncj() { g=$1; c=""; for n in p0 p10 w10 o10; do c="$c,pipe_ncjoint_g${g}_$n"; done; echo ${c#,}; }
base8() { b=$1; c=""; for g in 1 2; do for n in p0 p10 w10 o10; do c="$c,pipe_${b}_g${g}_$n"; done; done; echo ${c#,}; }
case $1 in
  qwen_a)
    for g in 1 2; do
      run $Q --inputs exp/nc/g$g/inputs_qwen --out exp/nc/g$g/qa_qwen_8k --conditions $(nc12 $g)
      run $Q --inputs exp/nc/g$g/inputs_qwen_k64 --out exp/nc/g$g/qa_qwen_k64_8k --datasets commonsenseqa --conditions pipe_ncjoint_g${g}_o10
      run $Q --inputs exp/nc/g$g/inputs_qwen_k64_gsm --out exp/nc/g$g/qa_qwen_k64_gsm_8k --datasets gsm8k --conditions pipe_ncjoint_g${g}_o10
    done ;;
  qwen_b)
    for s in 1 2; do for g in 1 2; do D=exp/nc/seeds/s$s/g$g
      run $Q --inputs $D/inputs_qwen --out $D/qa_qwen_8k --datasets gsm8k --conditions pipe_ncjoint_g${g}_p10,pipe_ncjoint_g${g}_w10,pipe_ncjoint_g${g}_o10
    done; done
    run $Q --inputs exp/baselines/inputs_spell --out exp/baselines/qa_spell_qwen_8k --conditions $(base8 spell)
    run $Q --inputs exp/baselines/inputs_llmfix_qwen --out exp/baselines/qa_llmfix_qwen_8k --conditions $(base8 llmfix)
    run $Q --inputs exp/baselines/inputs_llmfix2_qwen --out exp/baselines/qa_llmfix2_qwen_8k --conditions $(base8 llmfix2) ;;
  llama_a)
    for g in 1 2; do run $LL --inputs exp/nc/g$g/inputs_llama --out exp/nc/g$g/qa_llama_8k --conditions $(nc12 $g); done
    run $LL --inputs data/v2inputs --out exp/v2llm/llama_print_pipe_8k --conditions print,pipe_g1_p0,pipe_g1_p10,pipe_g1_w10,pipe_g1_o10
    run $LL --inputs data/v2inputs --out exp/v2llm/llama_pipe_g2_8k --conditions pipe_g2_p0,pipe_g2_p10,pipe_g2_w10,pipe_g2_o10 ;;
  llama_b)
    run $LL --inputs exp/baselines/inputs_spell --out exp/baselines/qa_spell_llama_8k --conditions $(base8 spell)
    run $LL --inputs exp/baselines/inputs_llmfix_llama --out exp/baselines/qa_llmfix_llama_8k --conditions $(base8 llmfix)
    run $LL --inputs exp/baselines/inputs_llmfix2_llama --out exp/baselines/qa_llmfix2_llama_8k --conditions $(base8 llmfix2) ;;
  # Second round: finish the Llama rows and the cross-decoder runs. phaseA_eval resumes finished
  # conditions and partial detail files, so these continue the partial _8k directories of round one.
  # Only the joint-decoding conditions (the ones the paper reports) are answered here.
  llama_c)
    run $LL --inputs exp/nc/g2/inputs_llama --out exp/nc/g2/qa_llama_8k --conditions $(ncj 2)
    run $LL --inputs data/v2inputs --out exp/v2llm/llama_print_pipe_8k --conditions print,pipe_g1_p0,pipe_g1_p10,pipe_g1_w10,pipe_g1_o10
    run $LL --inputs data/v2inputs --out exp/v2llm/llama_pipe_g2_8k --conditions pipe_g2_p0,pipe_g2_p10,pipe_g2_w10,pipe_g2_o10 ;;
  llama_d)
    run $LL --inputs exp/baselines/inputs_llmfix_llama --out exp/baselines/qa_llmfix_llama_8k --conditions $(base8 llmfix)
    run $LL --inputs exp/baselines/inputs_llmfix2_llama --out exp/baselines/qa_llmfix2_llama_8k --conditions $(base8 llmfix2) ;;
  llama_e)
    for g in 1 2; do run $LL --inputs exp/nc/g$g/inputs_qwen --out exp/nc/g$g/qa_qwendec_llama_8k --conditions $(ncj $g); done ;;
  qwen_c)
    for g in 1 2; do run $Q --inputs exp/nc/g$g/inputs_llama --out exp/nc/g$g/qa_llamadec_qwen_8k --conditions $(ncj $g); done ;;
esac
