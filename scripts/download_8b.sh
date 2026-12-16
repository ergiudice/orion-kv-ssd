#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
rev=241a666dad6cb93c8ff213d39a7f34a36bf26db4
mkdir -p .models/llama8
for file in config.json tokenizer.json tokenizer_config.json special_tokens_map.json model.safetensors.index.json model.safetensors
do
    path=".models/llama8/$file"
    if [ ! -f "$path" ]; then
        curl --fail --location --silent --show-error --retry 2 -C - \
            "https://huggingface.co/mlx-community/Meta-Llama-3.1-8B-Instruct-4bit/resolve/$rev/$file" \
            -o "$path.part"
        if [ "$file" = model.safetensors ]; then
            echo "08eff50fa4eb1fe499ead69eaeb4c5177ae82f218da0b55e0e31d7a989debb92  $path.part" | shasum -a 256 -c -
        fi
        mv "$path.part" "$path"
    fi
done
