"""Local Llama, Qwen3-MoE and converted Qwen3.5 text models, with a shared last-token readout."""
import json
from pathlib import Path

import mlx.core as mx
from mlx_lm import load
from mlx_lm.models.llama import Model
from mlx_lm.models.qwen3_5 import TextModel
from mlx_lm.models.qwen3_moe import Model as Qwen3MoeModel

GIB = 1 << 30


def expert_budget(available=None):
    """RAM for the expert cache of a streamed MoE: half of what stays free
    after 4 GiB for the system and the KV workspace. Never changes outputs."""
    if available is None:
        import psutil
        available = psutil.virtual_memory().available
    return max(0, (available - 4 * GIB) // 2)


def load_local(path, expert_bytes="auto", loops=None):
    """loops: how many times Dory runs its middle layers.
    expert_bytes: RAM cache for streamed MoE experts, "auto", or None to
    keep every expert in memory."""
    path = Path(path).resolve(strict=True)
    spec = json.loads((path / "config.json").read_text())
    if spec["model_type"] == "orion_dory2":
        from . import dory
        return dory.load(path, loops or dory.LOOPS)
    if spec["model_type"] == "qwen3_5" and spec.get("source_gguf"):
        from .qwen import load_converted
        return load_converted(path, spec)
    if spec["model_type"] not in ("llama", "qwen3_moe") or spec.get("sliding_window"):
        raise ValueError("Serve un modello Llama o Qwen3-MoE full attention in formato MLX/safetensors")
    model, tokenizer = load(str(path), lazy=True, tokenizer_config={"trust_remote_code": False})
    validate(model)
    if spec["model_type"] == "qwen3_moe" and expert_bytes is not None:
        # Experts stay in the safetensors on the SSD; see ssd_kv.moe.
        from .moe import stream_experts
        budget = expert_budget() if expert_bytes == "auto" else expert_bytes
        model.expert_store = stream_experts(model, path, budget, cast=mx.float16)
    model.set_dtype(mx.float16)
    model.eval()
    # Tables outside the parameters (Llama 3's rotary frequencies) too: left
    # lazy they belong to this thread, and the server computes on another.
    mx.eval(model.parameters(), [v for m in model.modules() for v in m.values()
                                 if isinstance(v, mx.array)])
    return model, tokenizer


def full_layers(model):
    return [layer for layer in model.layers if not getattr(layer, "is_linear", False)]


def validate(model):
    from .dory import Dory
    if type(model) is Dory:
        return      # checked when it was converted
    if type(model) is TextModel:
        if (model.args.num_experts or not full_layers(model)
                or model.args.num_attention_heads % model.args.num_key_value_heads):
            raise ValueError("Qwen3.5 dense richiesto")
        return
    if type(model) is Qwen3MoeModel:
        pass
    elif type(model) is not Model or any(layer.use_sliding for layer in model.layers):
        raise ValueError("Solo mlx_lm.models.llama.Model o qwen3_moe con attenzione completa")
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


def head_dim(model):
    a = full_layers(model)[0].self_attn
    return (getattr(a, "head_dim", None) or getattr(model.args, "head_dim", None)
            or model.args.hidden_size // model.args.num_attention_heads)
