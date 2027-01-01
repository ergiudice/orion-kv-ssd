#!/bin/zsh
# Installazione guidata. In inglese: Install Orion.command.
export ORION_LANG=it
cd "${0:A:h}" && zsh scripts/install.sh && exec "./Avvia Orion.command"
read -r "?Premi Invio per uscire."
