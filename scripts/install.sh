#!/bin/zsh
# Installa Orion in questa cartella: ambiente Python, prova, modelli. Si può rilanciare: salta ciò che c'è già.
# Installs Orion in this folder. Run it again at any time: it skips what is already there.
set -e
cd "${0:A:h:h}"
d() { [[ "$ORION_LANG" == en* ]] && print -r -- "$2" || print -r -- "$1"; }
stop() { echo; d "$1" "$2"; exit 1; }

echo "Orion KV-SSD"
echo
[[ "$(uname -s)" == Darwin && "$(sysctl -n hw.optional.arm64 2>/dev/null)" == 1 ]] ||
    stop "Serve un Mac con chip Apple (M1 o successivo)." "You need a Mac with an Apple chip (M1 or later)."
memory=$(( $(sysctl -n hw.memsize) >> 30 ))
d "Mac con $memory GB di memoria." "Mac with $memory GB of memory."
(( memory >= 16 )) || d "Con meno di 16 GB Qwen4 non è consigliato: usa i modelli piccoli." \
    "With less than 16 GB Qwen4 is not recommended: use the small models."

(( $+commands[uv] )) || path+=("$HOME/.local/bin" /opt/homebrew/bin)
if (( ! $+commands[uv] )); then
    echo
    d "Serve uv, il programma che prepara Python. È gratuito: https://docs.astral.sh/uv/" \
      "Orion needs uv, the program that prepares Python. It is free: https://docs.astral.sh/uv/"
    read -r "yes?$(d 'Lo installo dal sito ufficiale? [s/N]' 'Install it from its official site? [y/N]') > "
    [[ "$yes" == [sSyY]* ]] || stop "Installa uv e riapri questo file." "Install uv and open this file again."
    curl -LsSf https://astral.sh/uv/install.sh | env UV_NO_MODIFY_PATH=1 sh
    (( $+commands[uv] )) || rehash
    (( $+commands[uv] )) || stop "uv non è stato installato." "uv was not installed."
fi

echo
d "1/3  Preparo Python e le librerie…" "1/3  Preparing Python and the libraries…"
[[ -x .venv/bin/python ]] || uv venv --quiet --python 3.11 .venv
uv pip install --quiet -r requirements.lock

d "2/3  Controllo la GPU…" "2/3  Checking the GPU…"
.venv/bin/python -c 'import mlx.core as mx; assert mx.metal.is_available(); mx.eval(mx.ones(4) + 1)' ||
    stop "La GPU non risponde. Apri questo file dal Finder, non da una connessione remota." \
         "The GPU does not answer. Open this file from the Finder, not from a remote connection."

d "3/3  Modelli" "3/3  Models"
echo
.venv/bin/python scripts/models.py ${ORION_MODELS:+${=ORION_MODELS}}
echo
d "Fatto. Da ora apri «Avvia Orion.command»." "Done. From now on open 'Start Orion.command'."
