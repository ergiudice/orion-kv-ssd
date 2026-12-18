#!/bin/zsh
set -eu
cd "${0:A:h}"
echo "Cache KV su file · modalità selettiva"
echo "1  Defiant Fable 9B (copia MLX, solo testo)"
echo "2  Llama 3.1 8B Instruct"
echo "3  SmolLM2 135M"
read -r "choice?Modello [1] > "
case "$choice" in
    ""|1) model=defiant; budget=8 ;;
    2) model=llama8; budget=24 ;;
    3) model=smol; budget=4 ;;
    *) echo "Modello non valido."; exit 1 ;;
esac
if [[ ! -x .venv/bin/python || ! -f .models/$model/config.json ]]; then
    echo "Modello o ambiente mancante. Consulta il README."
    read -r "?Premi Invio per uscire."
    exit 1
fi
echo "100 usa tutte le pagine. Le altre opzioni possono alterare la risposta, specialmente su Defiant."
echo "Con pagine da 128 token, usa prompt brevi per questa demo."
read -r "quota?auto, 25, 50 o 100 [100] > "
case "$quota" in
    auto|AUTO) mode=(--adaptive) ;;
    25) mode=(--fraction .25) ;;
    50) mode=(--fraction .50) ;;
    100|"") mode=(--fraction 1) ;;
    *) echo "Percentuale non valida."; exit 1 ;;
esac
echo "Usa Invio per la prova automatica o scrivi esci per chiudere."
echo "Ogni domanda è indipendente. Con un prompt breve le letture possono essere zero."
while read -r "question?Domanda > "; do
    [[ "$question" == esci ]] && break
    limit=96
    if [[ -z "$question" ]]; then
        limit=12
        if [[ "$model" == smol ]]; then
            question="$(printf 'A blue notebook is on the desk. %.0s' {1..68})What is the capital of France? Give only the city name."
        else
            filler="$(printf 'In magazzino ci sono scatole di carta e quaderni. %.0s' {1..28})"
            question="${filler}Il codice della scatola ZETA è 7246. ${filler}Qual è il codice di ZETA? Scrivi solo il numero."
        fi
    fi
    printf '%s' "$question" | .venv/bin/python -m ssd_kv --model ".models/$model" \
        --prefetch --ram-mib "$budget" --disk-mib 512 "${mode[@]}" --tokens "$limit" \
        || echo "Richiesta interrotta."
done
