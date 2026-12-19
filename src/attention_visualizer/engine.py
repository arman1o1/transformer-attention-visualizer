"""Inference engines for Transformer attention extraction and next-token branching."""

from __future__ import annotations

import hashlib
import math
import re
import threading
from dataclasses import dataclass
from typing import Any, Literal, Protocol

from attention_visualizer.attention import build_torch_mha, scaled_dot_product_attention
from attention_visualizer.sampling import apply_sampling_filters, select_top_candidates

DEFAULT_MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
DEFAULT_MAX_TOKENS = 256
ModelType = Literal["qwen", "custom"]


class EngineUnavailableError(RuntimeError):
    """Raised when optional ML dependencies required for live inference are missing."""


_TOKEN_PATTERN = re.compile(r"\s*[^\s.,!?;:()\[\]{}\"'`]+|\s*[.,!?;:()\[\]{}\"'`]")

_DEMO_VOCAB: tuple[str, ...] = (
    " the",
    " and",
    " of",
    " to",
    " in",
    " was",
    " is",
    " that",
    " with",
    " because",
    " river",
    " bank",
    " moss",
    " water",
    " credit",
    " loan",
    " trophy",
    " suitcase",
    " large",
    " small",
    " green",
    " quiet",
    " quickly",
    " today",
    ".",
    ",",
)


@dataclass(frozen=True)
class ModelMetadata:
    """Runtime metadata exposed via ``GET /health``."""

    model_id: str
    device: str
    mode: Literal["transformers", "demo"]
    num_layers: int
    num_heads: int
    head_dim: int
    loaded: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": "ok",
            "model_id": self.model_id,
            "device": self.device,
            "mode": self.mode,
            "num_layers": self.num_layers,
            "num_heads": self.num_heads,
            "head_dim": self.head_dim,
            "loaded": self.loaded,
        }


class AttentionEngine(Protocol):
    """Protocol implemented by both the live Hugging Face engine and the demo engine."""

    def metadata(self) -> ModelMetadata: ...

    def analyze(self, text: str, model_type: ModelType, layer_idx: int) -> dict[str, Any]: ...

    def branch(
        self,
        text: str,
        *,
        temperature: float = 1.0,
        top_k: int = 50,
        top_p: float = 0.9,
        top_n: int = 5,
    ) -> dict[str, Any]: ...


def _hash_vector(seed: str, dim: int) -> list[float]:
    digest = hashlib.sha256(seed.encode("utf-8")).digest()
    values: list[float] = []
    for i in range(dim):
        byte_a = digest[(2 * i) % len(digest)]
        byte_b = digest[(2 * i + 1) % len(digest)]
        val = ((byte_a << 8) | byte_b) / 65535.0 * 2.0 - 1.0
        values.append(val)
    return values


class DemoEngine:
    """Zero-download, deterministic CPU engine for offline previews and automated testing."""

    def __init__(
        self,
        *,
        num_layers: int = 12,
        num_heads: int = 8,
        head_dim: int = 16,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        model_id: str = "demo/synthetic-transformer",
    ) -> None:
        if num_layers < 1 or num_heads < 1 or head_dim < 3 or max_tokens < 1:
            raise ValueError("num_layers >= 1, num_heads >= 1, head_dim >= 3, max_tokens >= 1")
        self._num_layers = num_layers
        self._num_heads = num_heads
        self._head_dim = head_dim
        self._max_tokens = max_tokens
        self._model_id = model_id

    @staticmethod
    def tokenize(text: str) -> list[str]:
        tokens = _TOKEN_PATTERN.findall(text)
        return tokens if tokens else [text]

    def _tokenize_bounded(self, text: str) -> list[str]:
        return self.tokenize(text)[: self._max_tokens]

    def metadata(self) -> ModelMetadata:
        return ModelMetadata(
            model_id=self._model_id,
            device="cpu",
            mode="demo",
            num_layers=self._num_layers,
            num_heads=self._num_heads,
            head_dim=self._head_dim,
            loaded=True,
        )

    def analyze(self, text: str, model_type: ModelType, layer_idx: int) -> dict[str, Any]:
        tokens = self._tokenize_bounded(text)
        clamped_layer = max(0, min(layer_idx, self._num_layers - 1))
        attentions: list[list[list[float]]] = []

        if model_type == "custom":
            for head in range(self._num_heads):
                queries = [
                    _hash_vector(f"custom:q:{head}:{tok}:{i}", self._head_dim)
                    for i, tok in enumerate(tokens)
                ]
                keys = [
                    _hash_vector(f"custom:k:{head}:{tok}:{i}", self._head_dim)
                    for i, tok in enumerate(tokens)
                ]
                values = [
                    _hash_vector(f"custom:v:{head}:{tok}:{i}", self._head_dim)
                    for i, tok in enumerate(tokens)
                ]
                _, weights = scaled_dot_product_attention(queries, keys, values, causal=False)
                attentions.append(weights)
            return {
                "tokens": tokens,
                "model_type": "custom",
                "attentions": attentions,
                "layer_idx": 0,
                "num_heads": len(attentions),
                "head_dim": self._head_dim,
            }

        for head in range(self._num_heads):
            queries = [
                _hash_vector(
                    f"l{clamped_layer}:h{head}:q:{tok.strip().lower()}:{i}", self._head_dim
                )
                for i, tok in enumerate(tokens)
            ]
            keys = [
                _hash_vector(
                    f"l{clamped_layer}:h{head}:k:{tok.strip().lower()}:{i}", self._head_dim
                )
                for i, tok in enumerate(tokens)
            ]
            # Add gentle structural bias so different heads exhibit distinct interpretable patterns
            if head % 3 == 1:
                keys[0][1] += 2.0
            for i in range(len(tokens)):
                if head % 3 == 0 and i > 0:
                    queries[i][0] += 1.5
                    keys[i - 1][0] += 1.5
                elif head % 3 == 1:
                    queries[i][1] += 1.2
                else:
                    queries[i][2] += 1.0 + 0.1 * clamped_layer
                    keys[i][2] += 1.0 + 0.1 * clamped_layer
            values = keys
            _, weights = scaled_dot_product_attention(queries, keys, values, causal=True)
            attentions.append(weights)

        return {
            "tokens": tokens,
            "model_type": "qwen",
            "attentions": attentions,
            "layer_idx": clamped_layer,
            "num_heads": len(attentions),
            "head_dim": self._head_dim,
        }

    def branch(
        self,
        text: str,
        *,
        temperature: float = 1.0,
        top_k: int = 50,
        top_p: float = 0.9,
        top_n: int = 5,
    ) -> dict[str, Any]:
        tokens = self._tokenize_bounded(text)
        context_key = text.strip().lower()
        logits: list[float] = []
        for idx, cand in enumerate(_DEMO_VOCAB):
            vec = _hash_vector(f"branch:{context_key}:{cand}:{idx}", 4)
            base_score = sum(vec) * 1.4 + (1.2 if cand.strip() in context_key else 0.0)
            logits.append(base_score)

        probs = apply_sampling_filters(
            logits,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
        )
        candidates = select_top_candidates(probs, lambda i: _DEMO_VOCAB[i], top_n=top_n)
        return {
            "prompt_tokens": tokens[-10:],
            "candidates": candidates,
        }


class TransformersEngine:
    """Thread-safe lazy loader for Hugging Face CausalLM models and Custom MHA."""

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL_ID,
        *,
        trust_remote_code: bool = False,
        max_tokens: int = DEFAULT_MAX_TOKENS,
    ) -> None:
        if max_tokens < 1:
            raise ValueError("max_tokens must be positive")
        self._model_id = model_id
        self._trust_remote_code = trust_remote_code
        self._max_tokens = max_tokens
        self._lock = threading.Lock()
        self._infer_lock = threading.Lock()
        self._tokenizer: Any = None
        self._model: Any = None
        self._custom_mha: Any = None
        self._device = self._detect_device()

    @staticmethod
    def _detect_device() -> str:
        try:
            import torch

            return "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            return "cpu"

    @staticmethod
    def _resolve_head_dim(cfg: Any, hidden_size: int, num_heads: int) -> int:
        explicit = getattr(cfg, "head_dim", None)
        if explicit is not None:
            return int(explicit)
        return hidden_size // max(1, num_heads)

    def _input_device_and_dtype(self) -> tuple[Any, Any]:
        embed_param = next(self._model.get_input_embeddings().parameters())
        return embed_param.device, embed_param.dtype

    def _ensure_loaded(self) -> None:
        if self._tokenizer is not None and self._custom_mha is not None and self._model is not None:
            return
        with self._lock:
            if (
                self._tokenizer is not None
                and self._custom_mha is not None
                and self._model is not None
            ):
                return
            try:
                import torch
                from transformers import AutoModelForCausalLM, AutoTokenizer
            except ImportError as exc:
                raise EngineUnavailableError(
                    "PyTorch and Transformers are required for live model inference. "
                    'Install with `pip install "transformer-attention-visualizer[ml]"` '
                    "or launch with `--demo` for offline CPU mode."
                ) from exc

            device = "cuda" if torch.cuda.is_available() else "cpu"
            tokenizer = AutoTokenizer.from_pretrained(
                self._model_id,
                trust_remote_code=self._trust_remote_code,
            )
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token

            dtype = torch.float32 if device == "cpu" else torch.float16
            model_kwargs: dict[str, Any] = {
                "trust_remote_code": self._trust_remote_code,
                "attn_implementation": "eager",
                "dtype": dtype,
            }

            try:
                model = AutoModelForCausalLM.from_pretrained(self._model_id, **model_kwargs)
            except TypeError as exc:
                if "dtype" not in str(exc):
                    raise
                model_kwargs.pop("dtype", None)
                model_kwargs["torch_dtype"] = dtype
                model = AutoModelForCausalLM.from_pretrained(self._model_id, **model_kwargs)

            model = model.to(device)
            model.eval()

            embed_param = next(model.get_input_embeddings().parameters())
            embed_dim = int(model.config.hidden_size)
            num_heads = int(model.config.num_attention_heads)
            custom_mha = build_torch_mha(embed_dim=embed_dim, num_heads=num_heads).to(
                device=embed_param.device,
                dtype=embed_param.dtype,
            )
            custom_mha.eval()

            # Publish dependencies before _model so lock-free fast-path readers observe all three.
            self._device = device
            self._tokenizer = tokenizer
            self._custom_mha = custom_mha
            self._model = model

    def metadata(self) -> ModelMetadata:
        model = self._model
        if model is not None:
            cfg = model.config
            num_layers = int(getattr(cfg, "num_hidden_layers", 24))
            num_heads = int(getattr(cfg, "num_attention_heads", 14))
            hidden_size = int(getattr(cfg, "hidden_size", 896))
            head_dim = self._resolve_head_dim(cfg, hidden_size, num_heads)
            loaded = True
        else:
            num_layers = 24
            num_heads = 14
            head_dim = 64
            loaded = False
        return ModelMetadata(
            model_id=self._model_id,
            device=self._device,
            mode="transformers",
            num_layers=num_layers,
            num_heads=num_heads,
            head_dim=head_dim,
            loaded=loaded,
        )

    def analyze(self, text: str, model_type: ModelType, layer_idx: int) -> dict[str, Any]:
        self._ensure_loaded()
        import torch

        with self._infer_lock:
            embed_device, _ = self._input_device_and_dtype()
            inputs = self._tokenizer(
                text,
                return_tensors="pt",
                truncation=True,
                max_length=self._max_tokens,
            ).to(embed_device)
            input_ids = inputs["input_ids"]
            if input_ids.shape[1] == 0:
                raise ValueError("Input produced zero tokens")

            tokens = [self._tokenizer.decode([tid]) for tid in input_ids[0]]
            cfg = self._model.config
            num_layers = int(cfg.num_hidden_layers)
            num_heads = int(cfg.num_attention_heads)
            hidden_size = int(cfg.hidden_size)
            clamped_layer = max(0, min(layer_idx, num_layers - 1))
            head_dim = self._resolve_head_dim(cfg, hidden_size, num_heads)

            if model_type == "custom":
                with torch.inference_mode():
                    embeddings = self._model.get_input_embeddings()(input_ids)
                    _, custom_attns = self._custom_mha(embeddings)
                    attentions_matrix = custom_attns[0].float().cpu().tolist()
                return {
                    "tokens": tokens,
                    "model_type": "custom",
                    "attentions": attentions_matrix,
                    "layer_idx": 0,
                    "num_heads": len(attentions_matrix),
                    "head_dim": head_dim,
                }

            with torch.inference_mode():
                outputs = self._model(**inputs, output_attentions=True, use_cache=False)
                if outputs.attentions is None:
                    raise RuntimeError(
                        "Loaded model did not return attention weights; "
                        "ensure eager attention is supported."
                    )
                selected_attn = outputs.attentions[clamped_layer]
                attentions_matrix = selected_attn[0].float().cpu().tolist()

            return {
                "tokens": tokens,
                "model_type": "qwen",
                "attentions": attentions_matrix,
                "layer_idx": clamped_layer,
                "num_heads": len(attentions_matrix),
                "head_dim": head_dim,
            }

    def branch(
        self,
        text: str,
        *,
        temperature: float = 1.0,
        top_k: int = 50,
        top_p: float = 0.9,
        top_n: int = 5,
    ) -> dict[str, Any]:
        if not math.isfinite(temperature) or temperature <= 0.0:
            raise ValueError("temperature must be a finite positive number")
        if top_k < 0:
            raise ValueError("top_k must be non-negative")
        if not (0.0 < top_p <= 1.0):
            raise ValueError("top_p must be in (0.0, 1.0]")
        if top_n <= 0:
            raise ValueError("top_n must be positive")

        self._ensure_loaded()
        import torch

        with self._infer_lock:
            embed_device, _ = self._input_device_and_dtype()
            inputs = self._tokenizer(
                text,
                return_tensors="pt",
                truncation=True,
                max_length=self._max_tokens,
            ).to(embed_device)
            if inputs["input_ids"].shape[1] == 0:
                raise ValueError("Input produced zero tokens")

            with torch.inference_mode():
                outputs = self._model(**inputs, use_cache=False)
                logits = outputs.logits[0, -1, :].float().clone()

            # Replace NaNs before top-k/softmax so they cannot poison candidate selection.
            logits = torch.where(
                torch.isnan(logits), torch.full_like(logits, float("-inf")), logits
            )
            logits = logits / max(1e-6, temperature)

            pos_inf = torch.isposinf(logits)
            if pos_inf.any():
                probs = pos_inf.float() / pos_inf.float().sum()
            elif not torch.isfinite(logits).any():
                probs = torch.zeros_like(logits)
            else:
                if top_k > 0:
                    k = min(top_k, logits.shape[-1])
                    threshold = torch.topk(logits, k)[0][..., -1, None]
                    logits = logits.masked_fill(logits < threshold, float("-inf"))

                if top_p < 1.0:
                    sorted_logits, sorted_indices = torch.sort(logits, descending=True)
                    cumulative_probs = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1)
                    remove_mask = cumulative_probs > top_p
                    remove_mask[..., 1:] = remove_mask[..., :-1].clone()
                    remove_mask[..., 0] = False
                    logits[sorted_indices[remove_mask]] = float("-inf")

                probs = torch.softmax(logits, dim=-1)

            count = min(top_n, probs.shape[-1])
            top_probs, top_indices = torch.topk(probs, count)

            candidates = [
                {
                    "token": self._tokenizer.decode([int(idx.item())]),
                    "prob": float(prob.item()),
                }
                for idx, prob in zip(top_indices, top_probs, strict=True)
                if math.isfinite(float(prob.item()))
            ]
            prompt_tokens = [self._tokenizer.decode([tid]) for tid in inputs["input_ids"][0]]
            return {
                "prompt_tokens": prompt_tokens[-10:],
                "candidates": candidates,
            }
