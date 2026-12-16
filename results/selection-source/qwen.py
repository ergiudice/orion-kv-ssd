"""Experimental, text-only import of the specific Ollama Defiant 9B GGUF."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.qwen3_5 import TextModel, TextModelArgs
from mlx_lm.utils import load_tokenizer
import numpy as np

SOURCE = "7bb1add7edb0caf63fcbb8f07c5a0871e71ced2dffaf7445ada5f4fc9a39ea1b"
ARGS = dict(model_type="qwen3_5", hidden_size=4096, intermediate_size=12288,
            num_hidden_layers=32, num_attention_heads=16, num_key_value_heads=4,
            head_dim=256, vocab_size=248320, max_position_embeddings=262144,
            linear_num_value_heads=32, linear_num_key_heads=16,
            linear_key_head_dim=128, linear_value_head_dim=128,
            full_attention_interval=4, linear_conv_kernel_dim=4,
            rope_parameters=dict(type="default", rope_theta=10000000,
                                 partial_rotary_factor=.25, mrope_section=[11, 11, 10]))
GLOBAL = {"output": "lm_head", "output_norm": "model.norm", "token_embd": "model.embed_tokens"}
LAYER = {
    "attn_norm": "input_layernorm", "post_attention_norm": "post_attention_layernorm",
    "ffn_gate": "mlp.gate_proj", "ffn_down": "mlp.down_proj", "ffn_up": "mlp.up_proj",
    "attn_q": "self_attn.q_proj", "attn_k": "self_attn.k_proj", "attn_v": "self_attn.v_proj",
    "attn_output": "self_attn.o_proj", "attn_q_norm": "self_attn.q_norm",
    "attn_k_norm": "self_attn.k_norm", "attn_qkv": "linear_attn.in_proj_qkv",
    "attn_gate": "linear_attn.in_proj_z", "ssm_a": "linear_attn.A_log",
    "ssm_alpha": "linear_attn.in_proj_a", "ssm_beta": "linear_attn.in_proj_b",
    "ssm_dt": "linear_attn.dt_bias", "ssm_conv1d": "linear_attn.conv1d",
    "ssm_norm": "linear_attn.norm", "ssm_out": "linear_attn.out_proj",
}


def regroup(x, width):
    # GGML tiles 16 key heads twice. MLX expects the two value heads adjacent.
    return x.reshape(2, 16, width, *x.shape[1:]).swapaxes(0, 1).reshape(x.shape)


def restore(key, x):
    if key in ("attn_qkv", "ssm_conv1d"):
        x = np.concatenate((x[:4096], regroup(x[4096:], 128)))
    if key == "ssm_conv1d":
        return x[..., None]
    if key == "attn_gate":
        return regroup(x, 128)
    if key == "ssm_out":
        return regroup(x.T, 128).T
    if key in ("ssm_alpha", "ssm_beta", "ssm_dt", "ssm_a"):
        x = regroup(x, 1)
    if key == "ssm_a":
        return np.log(-x)
    return x


def convert_tensor(t):
    import gguf
    parts = t.name.split(".")
    if parts[0] == "blk":
        key = parts[2]
        prefix = "model.layers." + parts[1] + "." + LAYER[key]
    else:
        key = parts[0]
        prefix = GLOBAL[key]
    if t.tensor_type.name == "F32":
        x = restore(key, t.data)
        if not np.isfinite(x).all():
            raise ValueError(t.name)
        if key not in ("ssm_dt", "ssm_a"):
            prefix += ".weight"
        return {prefix: mx.array(x, dtype=mx.float32 if key == "ssm_a" else mx.float16)}
    # Dequantize in bounded slices, including the large vocabulary matrices.
    chunks = []
    step = 8192 if key == "attn_qkv" else 4096
    for start in range(0, t.data.shape[0], step):
        data = gguf.dequantize(t.data[start:start+step], t.tensor_type)
        x = mx.array(np.ascontiguousarray(restore(key, data), dtype=np.float16))
        chunk = mx.quantize(x, group_size=64, bits=8)
        mx.eval(*chunk)
        chunks.append(chunk)
    return {prefix+"."+name: mx.concatenate(arrays, axis=0)
            for name, arrays in zip(["weight", "scales", "biases"], zip(*chunks))}


def convert(source, dest, tokenizer):
    import gguf
    import tokenizers
    with source.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != SOURCE:
            raise ValueError("Il convertitore supporta solo il preciso GGUF di Defiant verificato")
    reader = gguf.GGUFReader(str(source), "r")
    vocab = reader.fields["tokenizer.ggml.tokens"].contents()
    tk = tokenizers.Tokenizer.from_file(str(tokenizer/"tokenizer.json"))
    if tk.get_vocab_size() != 248070 or any(tk.id_to_token(i) != vocab[i] for i in range(248070)):
        raise ValueError("Tokenizer Qwen3.5 incompatibile")
    if shutil.disk_usage(dest.parent).free < 12*2**30:
        raise BufferError("Spazio insufficiente per la copia dei pesi")
    dest.mkdir(mode=0o700, exist_ok=False)
    for name in ["tokenizer.json", "tokenizer_config.json", "chat_template.jinja"]:
        shutil.copyfile(tokenizer/name, dest/name)
    mx.set_cache_limit(128*2**20)
    weights = {}
    shard = 0
    for i, t in enumerate(reader.tensors):
        weights.update(convert_tensor(t))
        if sum(x.nbytes for x in weights.values()) >= 480*2**20 or i == len(reader.tensors)-1:
            mx.save_safetensors(str(dest/f"weights-{shard:03}.safetensors"), weights)
            print(shard, t.name, flush=True)
            weights.clear()
            shard += 1
    spec = dict(**ARGS, source_gguf=SOURCE, quantization=dict(bits=8, group_size=64))
    (dest/"config.json").write_text(json.dumps(spec, indent=2))


def load_converted(path, spec):
    from .model import validate
    if spec["source_gguf"] != SOURCE:
        raise ValueError("Origine GGUF non riconosciuta")
    model = TextModel(TextModelArgs.from_dict(dict(ARGS)))
    nn.quantize(model, bits=8, group_size=64)
    weights = {}
    for shard in sorted(path.glob("weights-*.safetensors")):
        weights.update(mx.load(str(shard)))
    model.load_weights(list(weights.items()), strict=True)
    model.eval()
    validate(model)
    mx.eval(model.parameters())
    tok = load_tokenizer(path, tokenizer_config_extra={"trust_remote_code": False},
                         eos_token_ids=[248044, 248046])
    return model, tok


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("--dest", default=".models/defiant", type=Path)
    parser.add_argument("--tokenizer", default=".models/qwen-tokenizer", type=Path)
    args = parser.parse_args()
    convert(args.source, args.dest, args.tokenizer)
