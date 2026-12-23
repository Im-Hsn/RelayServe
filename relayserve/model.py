"""Model side of RelayServe: load, prefill, decode, and KV cache <-> bytes. Only worker processes import this.

[STEP 7] - you arrive here from worker.py prefill(). This is the only file that knows about PyTorch / Hugging Face.
The distributed part (protocol, coordinator, worker) only sees token ids (ints) and a KV cache (bytes).

Key concepts:
  * Token     - a word piece; the model reads and writes integers (token ids). encode() turns text into ids.
  * KV cache  - while reading tokens, each attention layer computes a Key and a Value vector per token. Keeping them
                means the model never re-reads old tokens: to write the next token it only processes the LAST one.
                This cache is the "baton" the Reader hands to the Writers.
                Shape here: [layers, 2 (key/value), kv_heads, seq_len, head_dim], float32.
  * Greedy    - always pick the most likely next token (argmax). Together with the settings below, the same input
                always gives the same output, bit for bit. That is what makes the "MATCH" check possible: the
                distributed answer, even after a failover, must equal a single-process run.
Reading order: Model.__init__ -> encode -> forward -> prefill -> cache_to_array -> bytes_to_cache -> replay.
"""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')  # required by deterministic mode on CUDA
import numpy as np
import psutil
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

# Determinism settings: make every run produce bit-identical numbers (no faster-but-approximate math modes).
torch.backends.cuda.matmul.allow_tf32 = False  # full fp32 precision so greedy decoding is bit-reproducible
torch.backends.cudnn.allow_tf32 = False
torch.use_deterministic_algorithms(True)

MODELS = {'gpt2': 'gpt2', 'smollm': 'HuggingFaceTB/SmolLM2-135M-Instruct'}  # two small models that fit a laptop

def pin(cores):
    """Restrict this process to the given logical CPUs (scalability experiment E2). Call before Model()."""
    psutil.Process().cpu_affinity(cores)
    torch.set_num_threads(len(cores))

class Model:
    def __init__(self, name='gpt2', device=None):
        """Download (first time) and load the model + tokenizer, on the GPU if available.
        'eager' attention = the plain reference implementation (the fused fast versions are less reproducible)."""
        path = MODELS.get(name, name)
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.tok = AutoTokenizer.from_pretrained(path)
        self.lm = AutoModelForCausalLM.from_pretrained(
            path, torch_dtype=torch.float32, attn_implementation='eager').to(self.device).eval()
        self.legacy = self.lm.config.model_type == 'gpt2'  # GPT-2 takes tuple caches, Llama takes DynamicCache
        self.max_ctx = self.lm.config.max_position_embeddings
        self.eos = self.tok.eos_token_id

    def check_ctx(self, n_prompt, max_new):
        """Reject requests longer than the model's context window (it cannot attend beyond it)."""
        if n_prompt + max_new > self.max_ctx:
            raise ValueError(f'prompt ({n_prompt}) + max_new ({max_new}) exceeds context {self.max_ctx}')

    def encode(self, prompt):
        """Text -> token ids. Chat models get their chat format (user turn + "assistant, answer now" marker)."""
        if self.tok.chat_template:  # instruct models expect their chat format
            return self.tok.apply_chat_template([{'role': 'user', 'content': prompt}], add_generation_prompt=True)
        return self.tok.encode(prompt)

    @torch.inference_mode()
    def forward(self, ids, cache):
        """Run ids on top of cache (a tuple of (key, value) per layer). Returns (greedy next token, new cache).

        The single model call everything else is built on:
          * prefill:  forward(all prompt ids, None)        -> reads the whole prompt in one pass
          * decode:   forward([last token], cache)         -> one new token, re-using the cache
        It runs the model body, then the output layer (lm_head) on the LAST position only, because only the next
        token is needed (saves work). GPT-2 and Llama-style models store caches in different formats; this
        converts so the rest of the code always sees the same tuple format."""
        if cache is not None and not self.legacy:
            cache = DynamicCache.from_legacy_cache(cache)
        out = self.lm.base_model(input_ids=torch.tensor([ids], device=self.device), past_key_values=cache, use_cache=True)
        logits = self.lm.lm_head(out.last_hidden_state[:, -1])  # only the last position is needed
        cache = out.past_key_values
        return int(logits[0].argmax()), cache.to_legacy_cache() if hasattr(cache, 'to_legacy_cache') else cache

    def prefill(self, ids, max_new=1):
        """Read the whole prompt in one pass. Returns (first token t0, prompt-only KV cache).
        -> NEXT: cache_to_array() - how this cache becomes bytes for the baton."""
        self.check_ctx(len(ids), max_new)
        return self.forward(ids, None)

    def decode(self, cache, tokens, max_new, stop_at_eos=True, replay=True):
        """Continue from cache. tokens = answer so far [t0..tk]. With replay=True the cache covers only the prompt
        and tokens[:-1] are fed one at a time (same kernel shapes as the original run -> bit-identical). With
        replay=False the cache already covers tokens[:-1]. max_new counts t0 (index 0). Ends at max_new tokens or EOS; the Writer then sends
        DONE {n_tokens, reason: 'eos'|'max'} so the Coordinator needs no tokenizer.
        (Used by the single-process baseline and the tests; the cluster decodes step by step in worker.step_all.)"""
        if not tokens:
            raise ValueError('decode needs at least t0')
        if replay:
            self.check_ctx(cache[0][0].shape[-2], max_new)
        tokens = list(tokens)
        if replay:
            cache = self.replay(cache, tokens)
        while len(tokens) < max_new and not (stop_at_eos and tokens[-1] == self.eos):
            nxt, cache = self.forward([tokens[-1]], cache)
            tokens.append(nxt)
        return tokens

    def replay(self, cache, tokens):
        """Feed tokens[:-1] one at a time onto a prompt-only cache. Returns a cache ready to continue after tokens[-1].

        [STEP 12c] Failover with a backup copy. The backup holds the cache for the PROMPT only; the dead primary had
        also written tokens t0..tk. To continue, the backup must rebuild the cache for those tokens too. It feeds
        them ONE AT A TIME, exactly as the primary originally did, so every computation has the same shape and gives
        bit-identical numbers (one big pass would be faster but could differ in the last decimal places and change
        a later greedy choice). As a safety check, each predicted token must equal the delivered one.
        -> NEXT: back to worker.py resume(), then step_all() continues the answer. Last stop: maybe_fail() [STEP 13]."""
        for i in range(len(tokens) - 1):
            nxt, cache = self.forward([tokens[i]], cache)
            if nxt != tokens[i + 1]:
                raise RuntimeError(f'replay diverged at token {i + 1}')
        return cache

    def generate(self, ids, max_new, stop_at_eos=True):
        """Single-process baseline: the same prefill + decode loop, no network."""
        t0, cache = self.prefill(ids, max_new)
        return self.decode(cache, [t0], max_new, stop_at_eos=stop_at_eos)

    def cache_to_array(self, cache):
        """Stack per-layer (key, value) into one contiguous fp32 array [layers, 2, kv_heads, seq, head_dim].
        Conn.send() accepts it directly, without an extra copy.

        Why one array: the model keeps the cache as dozens of separate tensors (2 per layer). Stacking them into
        one block of memory lets it go over TCP as a single raw blob, with its shape sent in the JSON meta.
        -> NEXT: bytes_to_cache(), the Writer's side of the same operation."""
        return torch.stack([torch.stack([k[0], v[0]]) for k, v in cache]).cpu().numpy()

    def piece(self, token):
        """Token id -> its text, so the client can print the answer without loading a tokenizer."""
        return self.tok.decode([token])

    def bytes_to_cache(self, blob, shape):
        """Inverse of cache_to_array. Builds a fresh cache, so the stored bytes are never modified.
        Raw bytes -> float32 array of the given shape -> tensor on this worker's device -> tuple of (key, value)
        per layer, i.e. exactly the format forward() expects.
        -> NEXT (end of STEP 7): back to worker.py handle(), branch T.BATON, where the Writer uses this [STEP 8]."""
        t = torch.from_numpy(np.frombuffer(blob, dtype=np.float32).reshape(shape).copy()).to(self.device)
        return tuple((t[i, 0][None], t[i, 1][None]) for i in range(shape[0]))
