"""ProcAI - non-transformer language model (PGLR recurrence + sliding-window attention), trained on GPU, built to run on CPU."""
from .torch_model import (ProcLM, ProcLMv2, ProcBlock, HybridBlock,
                          SlidingWindowAttn, RMSNorm, cosine_lr,
                          model_from_ckpt, surgery_v1_to_v2, cfg_key,
                          model_device)
from .bpe import BPETokenizer, ensure_bpe, resolve_tokenizer
from .sample import generate, generate_stateful, generate_batched, sample_next, sample_next_batch
from .muon import Muon, split_params
from .cachev import build_split_cache, load_split, has_split

__all__ = ["ProcLM", "ProcLMv2", "ProcBlock", "HybridBlock",
           "SlidingWindowAttn", "RMSNorm", "cosine_lr",
           "BPETokenizer", "ensure_bpe", "resolve_tokenizer", "generate", "generate_stateful",
           "generate_batched", "sample_next", "sample_next_batch", "Muon", "split_params",
           "build_split_cache", "load_split", "has_split",
           "model_from_ckpt", "surgery_v1_to_v2", "cfg_key", "model_device"]
