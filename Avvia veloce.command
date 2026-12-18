#!/bin/zsh
set -eu
cd "${0:A:h}"
echo "Orion KV-SSD • sessione veloce"
echo "1  SmolLM2 135M"
echo "2  Llama 3.1 8B Instruct"
echo "3  Defiant Fable 9B"
read -r "choice?Modello [1] > "
case "$choice" in
    ""|1) model=smol; page=128; budget=4; workspace=32; reuse=6 ;;
    2) model=llama8; page=512; budget=96; workspace=256; reuse=128 ;;
    3) model=defiant; page=512; budget=32; workspace=256; reuse=32 ;;
    *) echo "Modello non valido."; exit 1 ;;
esac
if [[ ! -x .venv/bin/python || ! -f .models/$model/config.json ]]; then
    echo "Modello o ambiente mancante. Consulta il README."
    read -r "?Premi Invio per uscire."
    exit 1
fi
echo "Le pagine recenti restano in FP16. 8 e 4 bit riducono i byte su SSD e possono cambiare la risposta."
read -r "bits?Bit delle pagine su SSD, 16, 8 o 4 [16] > "
case "$bits" in
    "") bits=16 ;;
    16|8|4) ;;
    *) echo "Precisione non valida."; exit 1 ;;
esac
echo "Exact legge tutte le pagine. Auto può alterare la risposta, specialmente su Defiant."
read -r "policy?Letture exact o auto [exact] > "
case "$policy" in
    ""|exact|EXACT) mode=(--fraction 1) ;;
    auto|AUTO) mode=(--adaptive) ;;
    *) echo "Modalità non valida."; exit 1 ;;
esac
echo "Una domanda indipendente per riga. Scrivi esci per liberare il modello."
exec .venv/bin/python -m ssd_kv --model ".models/$model" --page "$page" \
    --ram-mib "$budget" --disk-mib 2304 --workspace-mib "$workspace" --ssd-bits "$bits" \
    --reuse-mib "$reuse" --lookahead "${mode[@]}" --prefetch --stream --interactive --tokens 96
