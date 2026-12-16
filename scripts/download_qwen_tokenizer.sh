#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
rev=c202236235762e1c871ad0ccb60c8ee5ba337b9a
mkdir -p .models/qwen-tokenizer
for file in tokenizer.json tokenizer_config.json chat_template.jinja
do
    path=".models/qwen-tokenizer/$file"
    if [ ! -f "$path" ]; then
        curl -fsSL "https://huggingface.co/Qwen/Qwen3.5-9B/resolve/$rev/$file" -o "$path.part"
        mv "$path.part" "$path"
    fi
done
shasum -a 256 -c docs/qwen-tokenizer.sha256
