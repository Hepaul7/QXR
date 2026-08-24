"""Hugging Face backend for the consistency oracle.

The only module that needs ``torch`` and ``transformers``; install with
``pip install "qxr[hf]"``. The rest of the package works without it.

Example
-------
>>> from qxr.hf import HuggingFaceConsistencyOracle
>>> from qxr import FactStore, MonotoneOracleCache, qxr_global
>>> from qxr.oracle import make_id_oracle_from_text_oracle
>>> oracle = HuggingFaceConsistencyOracle.from_pretrained(
...     "Qwen/Qwen2.5-7B-Instruct")           # doctest: +SKIP
>>> store = FactStore.from_facts(claims)       # doctest: +SKIP
>>> id_oracle = MonotoneOracleCache(
...     make_id_oracle_from_text_oracle(store, oracle))   # doctest: +SKIP
>>> result = qxr_global(store.ids(), id_oracle)           # doctest: +SKIP
"""

from __future__ import annotations

from typing import Any, List, Optional

from .oracle import make_consistency_prompt, parse_consistency_response

__all__ = ["HuggingFaceConsistencyOracle"]


class HuggingFaceConsistencyOracle:
    """Text consistency oracle backed by a local Hugging Face causal LM.

    Returns ``True`` iff the queried claims are judged INCONSISTENT. Greedy
    decoding by default (``do_sample=False``) for deterministic judgments, and a
    single short generation per call. Tracks ``raw_calls``.
    """

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        *,
        max_new_tokens: int = 8,
        temperature: float = 0.0,
        do_sample: bool = False,
        device: Optional[str] = None,
        use_chat_template: bool = True,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.do_sample = do_sample
        self.device = device
        self.use_chat_template = use_chat_template
        self.raw_calls = 0

    # ------------------------------------------------------------------ #
    # Construction
    # ------------------------------------------------------------------ #
    @classmethod
    def from_pretrained(
        cls,
        model_name: str,
        *,
        dtype: Optional[Any] = None,
        device_map: Optional[str] = "auto",
        **kwargs: Any,
    ) -> "HuggingFaceConsistencyOracle":
        """Load a tokenizer and model by name and wrap them.

        Requires the ``hf`` extra. Picks bf16/fp16 on GPU and fp32 on CPU unless
        ``dtype`` is given. Extra keyword args are forwarded to the oracle
        constructor (e.g. ``max_new_tokens``).
        """
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:  # pragma: no cover - environment dependent
            raise ImportError(
                "HuggingFaceConsistencyOracle.from_pretrained requires the 'hf' "
                "extra. Install it with:  pip install \"qxr[hf]\""
            ) from exc

        has_cuda = torch.cuda.is_available()
        if dtype is None:
            dtype = torch.bfloat16 if has_cuda else torch.float32

        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=dtype,
            device_map=device_map if has_cuda else None,
        )

        oracle_kwargs = {
            k: kwargs.pop(k)
            for k in ("max_new_tokens", "temperature", "do_sample",
                      "device", "use_chat_template")
            if k in kwargs
        }
        return cls(model, tokenizer, **oracle_kwargs)

    # ------------------------------------------------------------------ #
    # Generation
    # ------------------------------------------------------------------ #
    def _format_prompt(self, prompt: str) -> str:
        if self.use_chat_template and hasattr(self.tokenizer, "apply_chat_template"):
            try:
                return self.tokenizer.apply_chat_template(
                    [{"role": "user", "content": prompt}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
            except Exception:  # pragma: no cover - template edge cases
                return prompt
        return prompt

    def generate_text(self, prompt: str) -> str:
        """Generate the model's short answer for a prompt."""
        import torch

        self.raw_calls += 1
        formatted = self._format_prompt(prompt)
        inputs = self.tokenizer(formatted, return_tensors="pt")

        if self.device is not None:
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
        else:
            try:
                model_device = next(self.model.parameters()).device
                inputs = {k: v.to(model_device) for k, v in inputs.items()}
            except Exception:  # pragma: no cover
                pass

        gen_kwargs = {
            "max_new_tokens": self.max_new_tokens,
            "do_sample": self.do_sample,
            "pad_token_id": self.tokenizer.eos_token_id,
        }
        if self.do_sample:
            gen_kwargs["temperature"] = self.temperature

        with torch.no_grad():
            output_ids = self.model.generate(**inputs, **gen_kwargs)

        input_len = inputs["input_ids"].shape[-1]
        new_tokens = output_ids[0][input_len:]
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True)

    # ------------------------------------------------------------------ #
    # Oracle interface
    # ------------------------------------------------------------------ #
    def __call__(self, facts: List[str], context: Optional[List[str]] = None) -> bool:
        prompt = make_consistency_prompt(facts=facts, context=context or [])
        return parse_consistency_response(self.generate_text(prompt))
