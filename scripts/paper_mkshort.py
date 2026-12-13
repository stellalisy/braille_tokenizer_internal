L=open('paper.tex').read().split('\n')
def find(prefix,start=0):
    for i in range(start,len(L)):
        if L[i].startswith(prefix): return i
    raise SystemExit('missing '+prefix)
i_m0=find('\\subsection{Braille tokens on a frozen model}')-1   # FloatBarrier before
assert L[i_m0]=='\\FloatBarrier'
i_setup=find('\\section{Experimental Setup}')-1                 # %==== line
i_frontier=find('\\paragraph{A frontier-scale answerer.}')
i_r0=find('\\subsection{Braille tokens: tokenizers and embeddings from scratch}')-1
assert L[i_r0]=='\\FloatBarrier'
i_ft=find('\\paragraph{Fine-tuning on noisy braille.}')
i_disc=find('\\section{Discussion}')-1
i_app=find('\\appendix')
M=L[i_m0:i_setup]
R=L[i_r0:i_ft]+L[i_ft+1:i_disc]
ft=L[i_ft].replace('We train the same plain LoRA on braille','We train a plain LoRA on the stock tokenizer (the same recipe as on clean braille, Appendix~\\ref{sec:res-ablations}) on braille',1)
assert ft!=L[i_ft]
M=[x.replace('\\subsection{Braille tokens on a frozen model}','\\subsection{Method}') if x.startswith('\\subsection{Braille tokens on a frozen model}') else x for x in M]
M=[x for x in M if not x.startswith('As a second approach we feed braille')]
msum=r'''\FloatBarrier
\subsection{Braille tokens on a frozen model}
\label{sec:tokens-short}
As a second approach we feed braille to the model directly through a new tokenizer and input embeddings, with the body frozen. We compare the model's own tokenizer (T0), one token per cell (T1), braille BPE (T2), one token per liblouis rule unit (T3) and a cell encoder that gives one vector per word (T4). New embeddings start at the mean of the existing ones (E1), at the mean of the model's embeddings of the print strings each token stands for (E2), or are computed from the token's dots (E3). Only the braille input is trained, with a language-modeling loss and a distillation loss toward the frozen model's hidden states on the print text. Appendix~\ref{app:tokens} gives the details.
'''.split('\n')
rsum=r'''\FloatBarrier
\subsection{Braille tokens on a frozen model}
\label{sec:res-tokens-short}
New braille tokens work, but they are not needed (Appendix~\ref{app:tokens}). With only the braille input trained, rule units initialized from print close 93\% and 94\% of the GSM8K gap between braille and print for Qwen3 1.7B (77.2 in Grade~1 against 3.4 for the stock tokenizer and 82.8 in print), with every weight of the model unchanged. The tokenizer matters more than the initialization: rule units and cells close 90\% to 95\% of the gap and braille BPE 67\% to 78\%. But two simpler systems do better on clean braille. Back-translation followed by the stock model closes 98\% with no training, and LoRA on the stock tokenizer reaches 87.3 in both grades. Under noise the braille tokens trail the noisy-channel decoder. What they keep is the frozen body, which lets us compare braille and print representations layer by layer: the frozen model aligns braille words with their print twins within its first quarter (Section~\ref{sec:res-layers}).
'''.split('\n')
apphead=['','\\section{Braille tokens on a frozen model}','\\label{app:tokens}','This appendix gives the method and full results for the braille-token study summarized in Sections~\\ref{sec:tokens-short} and~\\ref{sec:res-tokens-short}.','']
out=L[:i_m0]+msum+L[i_setup:i_frontier+1]+['',ft]+L[i_frontier+1:i_r0]+rsum+L[i_disc:i_app+1]+apphead+M+R+L[i_app+1:]
open('short.tex','w').write('\n'.join(out))
# --- tighten floats for the short version
L=open('short.tex').read().split('\n')
def find(prefix,start=0):
    for i in range(start,len(L)):
        if L[i].startswith(prefix): return i
    raise SystemExit('missing '+prefix)
for pre in ['\\subsection{Noisy braille: decoding','\\subsection{Chinese braille with dropped tones}','\\label{sec:res-tokens-short}']:
    i=find(pre)
    j=i-1 if L[i-1]=='\\FloatBarrier' else i-2
    assert L[j]=='\\FloatBarrier',pre
    del L[j]
e=find('\\label{tab:pipe-input}')+1
assert L[e]=='\\end{table}'
b=e
while not L[b].startswith('\\begin{table}'): b-=1
blk=L[b:e+1]; del L[b:e+2]
i=find('\\paragraph{Why the pipeline degrades.}')
assert 'Table~\\ref{tab:pipe-input} shows' in L[i]
L[i]=L[i].replace('Table~\\ref{tab:pipe-input} shows','Table~\\ref{tab:pipe-input} (Appendix~\\ref{app:noise}) shows')
k=find('\\section{Human-transcribed braille}')
L[k:k]=blk+['']
open('short.tex','w').write('\n'.join(L))
