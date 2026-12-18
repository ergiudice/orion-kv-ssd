"""One fixed prefix and teacher-forced continuation, in randomized mode order."""
import gc
import hashlib
import importlib.metadata
import json
import platform
import random
import re
import time
from contextlib import ExitStack
from pathlib import Path

import mlx.core as mx
import numpy as np
import psutil
from mlx_lm.models.cache import QuantizedKVCache

from .__main__ import arguments, options
from .adapter import Session
from .model import full_layers, load_local, logits

SEED = 42
MODES = ["fp16", "q8", "q4", "exact"]
process = psutil.Process()


def benchmark_args(args):
    # Allow only experiment settings. Paths and future CLI flags stay local.
    keys = ("ram_mib", "disk_mib", "page", "prefetch", "cached",
            "context", "contexts", "decode", "repeat", "workspace_mib", "ssd_bits",
            "reuse_mib", "lookahead", "fine", "scratch_mib")
    return {key: vars(args)[key] for key in keys if key in vars(args)}


def finish(root):
    (root/"end.json").write_text(json.dumps({"completed": True}, indent=2))


def model_artifact(name):
    # Avoid recording unrelated files in the local model directory.
    return name in {"config.json", "generation_config.json", "tokenizer.json",
                    "tokenizer_config.json", "special_tokens_map.json", "tokenizer.model",
                    "model.safetensors.index.json"} or bool(
        re.fullmatch(r"(?:model|weights)(?:-\d+(?:-of-\d+)?)?\.safetensors", name))


def manifest(model, args):
    root = Path(args.model)
    def digest(path):
        with path.open("rb") as f:
            return hashlib.file_digest(f, "sha256").hexdigest()
    a = full_layers(model)[0].self_attn
    device = mx.device_info()
    return dict(device={k: device[k] for k in ("device_name", "memory_size")},
                python=".".join(platform.python_version_tuple()[:2]),
                versions={p: importlib.metadata.version(p) for p in ("mlx", "mlx-lm", "numpy", "psutil")},
                files={p.name: digest(p) for p in root.iterdir()
                       if model_artifact(p.name) and p.is_file()},
                source={p.name: digest(p) for p in Path("ssd_kv").glob("*.py")},
                layers=len(model.layers), full_layers=len(full_layers(model)),
                heads=model.args.num_attention_heads, kv_heads=model.args.num_key_value_heads, dim=a.head_dim,
                max_context=model.args.max_position_embeddings,
                seed=SEED, args=benchmark_args(args), kv_dtype="float16",
                ssd_bits=getattr(args, "ssd_bits", 16))


def run(model, args, ids, mode, teacher=None):
    gc.collect()
    mx.clear_cache()
    mx.reset_peak_memory()
    rss = [process.memory_info().rss]
    info = dict(mode=mode)
    paged = mode == "exact" or mode.startswith("sparse-")
    fraction = float(mode.split("-")[1])/100 if mode.startswith("sparse-") else 1.0
    with ExitStack() as stack:
        start = time.perf_counter()
        if paged:
            s = stack.enter_context(Session(model, **options(args), fraction=fraction,
                                            context_limit=len(ids)+args.decode+1))
            step = s.step
            store = s.cache.store
        else:
            cache = model.make_cache() if mode == "fp16" else [
                QuantizedKVCache(group_size=64, bits=int(mode[1:])) for _ in model.layers]

            def step(chunk):
                y = logits(model, model.model(mx.array([chunk]), cache=cache))
                mx.eval(y)
                if not mx.all(mx.isfinite(y)).item():
                    raise FloatingPointError("Logits non finiti")
                return y

        for i in range(0, len(ids), args.page):
            y = step(ids[i:i+args.page])
            rss.append(process.memory_info().rss)
        predictions = [mx.argmax(y).item()]
        elapsed = time.perf_counter() - start
        snapshots = [np.array(y)]
        reads = store.read_bytes if paged else 0
        writes = store.written if paged else 0
        times = []
        for j in range(args.decode):
            token = predictions[-1] if teacher is None else teacher[j]
            tick = time.perf_counter()
            y = step([token], decode=True) if paged else step([token])
            predictions.append(mx.argmax(y).item())
            times.append(time.perf_counter()-tick)
            snapshots.append(np.array(y))
            rss.append(process.memory_info().rss)
        if paged:
            info.update(fraction=fraction, index_bytes=s.cache.index_bytes, nocache=store.nocache, hot_allocated=s.cache.hot.nbytes,
                        reserve=s.cache.reserve, slots=s.cache.slots,
                        page_bytes=store.page_bytes, record_bytes=store.record_bytes,
                        decode_read_bytes=store.read_bytes-reads, decode_write_bytes=store.written-writes)
        else:
            info.update(resident_allocated=sum(c.nbytes for c in cache),
                        decode_read_bytes=0, decode_write_bytes=0)
        info.update(ttft_ms=elapsed*1000, prefill_tps=len(ids)/elapsed,
                    decode_tps=len(times)/sum(times), p50_ms=np.median(times)*1000,
                    p95_ms=np.percentile(times, 95)*1000, latency_ms=[t*1000 for t in times],
                    prefill_read_bytes=reads, prefill_write_bytes=writes,
                    mlx_peak=mx.get_peak_memory(), mlx_active=mx.get_active_memory(),
                    mlx_cache=mx.get_cache_memory(), rss_start=rss[0], rss_max_sampled=max(rss),
                    predictions=predictions)
    return info, np.stack(snapshots)


def main():
    parser = arguments()
    parser.add_argument("--context", type=int, default=512)
    parser.add_argument("--decode", type=int, default=4, help="passi dopo il primo logit")
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--output", required=True, help="nuova cartella dei risultati")
    args = parser.parse_args()
    model, tok = load_local(args.model)
    if len(full_layers(model)) != len(model.layers):
        parser.error("Per i modelli ibridi usare ssd_kv.compare")
    if min(args.repeat, args.context, args.decode, args.page) <= 0 or (
            args.context + args.decode + 1 > model.args.max_position_embeddings):
        parser.error("Lunghezza, ripetizioni o finestra non valide")
    root = Path(args.output)
    root.mkdir(parents=True, exist_ok=False)
    env = manifest(model, args)
    text = "The notebook on the wooden desk is blue. The garden has three trees. "
    prefix = tok.encode(text)
    suffix = tok.encode("The capital of France is")
    ids = ((prefix * (1+args.context//len(prefix)))[:max(0,args.context-len(suffix))]+suffix)[-args.context:]
    env["prompt_ids"] = ids
    (root/"manifest.json").write_text(json.dumps(env, indent=2))
    rng = random.Random(SEED)
    ref, target = run(model, args, ids, "fp16")
    teacher = ref["predictions"]
    (root/"reference.json").write_text(json.dumps(dict(**ref, text=tok.decode(teacher)), indent=2))
    with (root/"runs.jsonl").open("x") as f:
        for index in range(args.repeat):
            for mode in rng.sample(MODES, len(MODES)):
                info, scores = run(model, args, ids, mode, teacher)
                errors = np.max(np.abs(scores-target), axis=1)
                agreement = np.mean(np.equal(teacher, info["predictions"]))
                info.update(repeat=index, max_logit_error=float(errors.max()),
                            errors=errors.tolist(), greedy_agreement=float(agreement))
                if mode == "exact":
                    info["within_threshold"] = bool(errors.max() <= .25 and agreement == 1)
                print(json.dumps(info, allow_nan=False), file=f, flush=True)
                print(index, mode, "tok/s", round(info["decode_tps"], 2), "max error",
                      round(info["max_logit_error"], 4), "agreement", agreement, flush=True)
    finish(root)


if __name__ == "__main__":
    main()
