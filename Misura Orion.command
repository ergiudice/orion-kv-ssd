#!/bin/zsh
# Misura Orion su questo Mac e prepara un testo da condividere. Non invia nulla.
cd "${0:A:h}" || exit 1
[[ "$ORION_LANG" == en* ]] && en=1
if [[ ! -x .venv/bin/python ]]; then
    [[ -n $en ]] && echo "Open Install Orion.command first." || echo "Apri prima Installa Orion.command."
else
    .venv/bin/python -m ssd_kv.bench "$@"
fi
echo
read -r "?$([[ -n $en ]] && echo 'Press Enter to close.' || echo 'Premi Invio per uscire.')"
