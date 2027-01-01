#!/bin/zsh
# Guided installation, in English. Installa Orion.command is the same in Italian.
export ORION_LANG=en
cd "${0:A:h}" && zsh scripts/install.sh && exec "./Avvia Orion.command"
read -r "?Press Enter to close."
