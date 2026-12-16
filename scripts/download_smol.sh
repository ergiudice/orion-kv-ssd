#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
rev=12fd25f77366fa6b3b4b768ec3050bf629380bac
mkdir -p .models/smol
for file in config.json tokenizer.json tokenizer_config.json special_tokens_map.json model.safetensors
do
    path=".models/smol/$file"
    if [ ! -f "$path" ]; then
        curl --fail --location --silent --show-error --retry 2 \
            "https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/resolve/$rev/$file" \
            -o "$path.part"
        mv "$path.part" "$path"
    fi
done
shasum -a 256 -c docs/smol.sha256
