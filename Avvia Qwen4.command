#!/bin/zsh
set -eu
cd "${0:A:h}"
echo "Orion KV-SSD • Qwen4 35B A3B • solo testo"
echo "1  Completa un testo"
echo "2  Verifica locale con 65.536 token sintetici e fino a 33 token di risposta"
read -r "choice?Modalità [1] > "
read -r "budget?Budget di memoria in GiB (8, 12, 16 o 0 per la baseline) [12] > "
budget=${budget:-12}
case "$budget" in
    0|8|12|16) ;;
    *) echo "Budget non valido."; exit 1 ;;
esac
case "$choice" in
    ""|1)
        read -r "prompt?Testo da completare > "
        printf '%s' "$prompt" | .venv/bin/python -m ssd_kv.qwen4_run --memory-gib "$budget" --tokens 32 ;;
    2)
        echo "La prova richiede diversi minuti. I pesi originali rimangono in sola lettura."
        .venv/bin/python -m ssd_kv.qwen4_run --memory-gib "$budget" --benchmark 65536 --tokens 33 ;;
    *) echo "Modalità non valida."; exit 1 ;;
esac
