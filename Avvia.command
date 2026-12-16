#!/bin/zsh
set -eu
cd "${0:A:h}"
if [[ ! -x .venv/bin/python || ! -f .models/smol/model.safetensors ]]; then
    echo "Ambiente o modello mancante. Segui la sezione Installazione del README."
    read -r "?Premi Invio per uscire."
    exit 1
fi
echo "SmolLM2 135M • cache KV su file • budget KV 4 MiB"
echo "Modello dimostrativo, più affidabile in inglese. Ogni richiesta avvia una nuova sessione."
echo "Premi Invio senza testo per la prova automatica o scrivi esci per chiudere."
while read -r "prompt_text?Domanda > "; do
    [[ "$prompt_text" == esci ]] && break
    if [[ -z "$prompt_text" ]]; then
        prompt_text="$(printf 'A blue notebook is on the desk. %.0s' {1..26})What is the capital of France? Give only the city name."
    fi
    printf '%s' "$prompt_text" | .venv/bin/python -m ssd_kv --prefetch --tokens 32 || echo "Richiesta interrotta."
done
