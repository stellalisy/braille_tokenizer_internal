"""LLMScorer passes tensor parallelism to vLLM only when asked (a fake vllm module stands in)."""
import sys
import types

from brltok.nc_pipeline import LLMScorer


class _Tok:
    def __call__(self, text, add_special_tokens=True):
        return {"input_ids": [0] * len(text)}


class _LLM:
    last = None

    def __init__(self, **kw):
        _LLM.last = kw

    def get_tokenizer(self):
        return _Tok()


def _fake(monkeypatch):
    m = types.ModuleType("vllm")
    m.LLM = _LLM
    m.SamplingParams = lambda **kw: kw
    monkeypatch.setitem(sys.modules, "vllm", m)


def test_default_single_gpu(monkeypatch):
    _fake(monkeypatch)
    LLMScorer("m", mem=0.35)
    assert "tensor_parallel_size" not in _LLM.last
    assert _LLM.last["gpu_memory_utilization"] == 0.35


def test_tensor_parallel(monkeypatch):
    _fake(monkeypatch)
    monkeypatch.delenv("VLLM_WORKER_MULTIPROC_METHOD", raising=False)
    LLMScorer("m", mem=0.8, tp=4)
    assert _LLM.last["tensor_parallel_size"] == 4
    import os
    assert os.environ["VLLM_WORKER_MULTIPROC_METHOD"] == "spawn"
