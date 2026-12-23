#!/bin/zsh
# Un solo avvio: scegli il modello, poi chat, OpenCode o server.
cd "${0:A:h}"
root=$PWD
fine() { echo; echo "$1"; read -r "?Premi Invio per uscire."; exit 1; }
[[ -x .venv/bin/python ]] || fine "Ambiente mancante. Segui la sezione Installazione del README."

echo "Orion KV-SSD"
echo
names=() labels=()
aggiungi() { names+=("$1"); labels+=("$2"); }
[[ -f .models/defiant/config.json ]] && aggiungi defiant "Defiant 9B, il più rapido con gli agenti"
if [[ -f .models/qwen-tokenizer/tokenizer.json ]] &&
   .venv/bin/python -c "from ssd_kv.qwen4_run import find_local; find_local()" 2>/dev/null; then
    aggiungi qwen4 "Qwen4 35B, risposte migliori, più lento"
fi
[[ -f .models/llama8/config.json ]] && aggiungi llama8 "Llama 3.1 8B, solo chat"
[[ -f .models/qwen3moe/config.json ]] && aggiungi qwen3moe "Qwen3 30B MoE"
if [[ -f .models/glimmer-tokenizer/tokenizer.json ]] &&
   .venv/bin/python -c "from ssd_kv.glimmer_chat import find_local; find_local()" 2>/dev/null; then
    aggiungi glimmer "Muse-Glimmer 1.5 30B, più grande della RAM, molto lento"
fi
[[ -f .models/smol/model.safetensors ]] && aggiungi smol "SmolLM2 135M, solo per provare l'installazione (risponde in inglese)"
(( $#names )) || fine "Nessun modello trovato in .models. Consulta il README."
for i in {1..$#names}; do echo "$i  $labels[$i]"; done
read -r "n?Modello [1] > "
n=${n:-1}
[[ "$n" == <1-> ]] && (( n <= $#names )) || fine "Scelta non valida."
model=$names[$n]

echo
echo "1  Chat qui nel Terminale"
agenti=0; [[ "$model" == (defiant|qwen4|qwen3moe) ]] && agenti=1
if (( agenti )); then
    (( $+commands[opencode] )) || path+=("$HOME/.opencode/bin")
    (( $+commands[opencode] )) && echo "2  OpenCode su una cartella"
fi
echo "3  Server per altre app"
read -r "modo?Cosa vuoi fare [1] > "

case "${modo:-1}" in
1)
    echo
    echo "Scrivi una domanda per riga, 'esci' per chiudere. Orion ricorda la conversazione."
    export TRANSFORMERS_VERBOSITY=error
    if [[ "$model" == glimmer ]]; then chat=(ssd_kv.glimmer_chat); else chat=(ssd_kv.document --model "$model"); fi
    .venv/bin/python -m $chat --tokens 2048 ||
        fine "Orion si è chiuso."
    exit ;;
2)
    (( agenti && $+commands[opencode] )) || fine "OpenCode non è disponibile con questa scelta."
    read -r "dir?Cartella del progetto (trascinala qui) > "
    dir=${(Q)dir%% #}
    [[ -d "$dir" ]] || fine "Cartella non trovata: $dir" ;;
3) ;;
*) fine "Scelta non valida." ;;
esac

# Una porta libera, a partire dalla 8080.
port=$(.venv/bin/python -c '
import socket
for p in range(8080, 8100):
    with socket.socket() as s:
        if s.connect_ex(("127.0.0.1", p)):
            print(p); break') || fine "Nessuna porta libera fra 8080 e 8099."
log=$(mktemp -t orion) || exit 1
.venv/bin/python -m ssd_kv.server --model "$model" --port "$port" --with-parent 2>"$log" &
server=$!
trap 'kill -TERM $server 2>/dev/null; wait $server 2>/dev/null; rm -f "$log"' EXIT
trap 'exit 130' INT TERM  # finestra chiusa: il server segue l'avvio (--with-parent)
echo "Carico il modello…"
until curl -sf "http://127.0.0.1:$port/health" >/dev/null; do
    kill -0 $server 2>/dev/null || { tail -5 "$log"; fine "Il server non è partito."; }
    sleep .5
done
if [[ "$modo" == 2 ]]; then
    # Copiate fuori da qui: OpenCode mostra il percorso al modello, che poi cercava i file dell'utente in questa cartella.
    mkdir -p ~/Library/Caches/Orion && cp "$root/scripts/opencode-orion.md" ~/Library/Caches/Orion/opencode.md ||
        fine "Impossibile scrivere in ~/Library/Caches/Orion."
    export ORION_PORT=$port ORION_MODEL="orion-$model" OPENCODE_CONFIG="$root/scripts/opencode.json"
    # Qwen4 parte senza ragionamento: metà del tempo nella prova su un progetto reale (docs/server.md).
    export ORION_MODE=
    if [[ "$model" == qwen4 ]]; then
        ORION_MODE=-nothink
        echo "Qwen4 parte senza ragionamento. Per i problemi difficili scegli «Qwen4 35B (Orion)» con /models."
    fi
    # Preferenze di questo Mac, fuori da Git: per esempio strumenti MCP da spegnere solo qui (docs/server.md).
    [[ -f "$root/private/opencode.json" ]] && export OPENCODE_CONFIG_CONTENT="$(<"$root/private/opencode.json")"
    cd "$dir" && opencode --standalone
else
    echo
    echo "Pronto. Indirizzo: http://127.0.0.1:$port/v1"
    echo "Modello: orion-$model    Chiave: una qualsiasi"
    echo "Lascia aperta questa finestra. Ctrl-C per chiudere."
    wait $server
fi
