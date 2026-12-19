"""Local Llama and converted Qwen3.5 text models, with a shared last-token readout."""
import json
from pathlib import Path

import mlx.core as mx
from mlx_lm import load
from mlx_lm.models.llama import Model
from mlx_lm.models.qwen3_5 import TextModel


def load_local(path):
    path = Path(path).resolve(strict=True)
    spec = json.loads((path / "config.json").read_text())
    if spec["model_type"] == "qwen3_5" and spec.get("source_gguf"):
        from .qwen import load_converted
        return load_converted(path, spec)
    if spec["model_type"] != "llama" or spec.get("sliding_window"):
        raise ValueError("Serve un modello Llama full attention in formato MLX/safetensors")
    model, tokenizer = load(str(path), lazy=True, tokenizer_config={"trust_remote_code": False})
    validate(model)
    model.set_dtype(mx.float16)
    model.eval()
    mx.eval(model.parameters())
    return model, tokenizer


def full_layers(model):
    return [layer for layer in model.layers if not getattr(layer, "is_linear", False)]


def validate(model):
    if type(model) is TextModel:
        if (model.args.num_experts or not full_layers(model)
                or model.args.num_attention_heads % model.args.num_key_value_heads):
            raise ValueError("Qwen3.5 dense richiesto")
        return
    if type(model) is not Model or any(layer.use_sliding for layer in model.layers):
        raise ValueError("Solo mlx_lm.models.llama.Model con attenzione completa")
    if not model.args.max_position_embeddings:
        raise ValueError("Finestra nativa non specificata")
    a = model.layers[0].self_attn
    if a.n_heads % a.n_kv_heads:
        raise ValueError("GQA non valido")


def logits(model, hidden, every=False, *, native=False):
    """Last-token logits, or one row per position with every=True."""
    head = model.model.embed_tokens.as_linear if model.args.tie_word_embeddings else model.lm_head
    scores = head(hidden)[0] if every else head(hidden[:, -1:, :])[0, 0]
    return scores if native else scores.astype(mx.float32)
