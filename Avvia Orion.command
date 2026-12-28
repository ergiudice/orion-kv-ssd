#!/bin/zsh
# Un solo avvio: scegli il modello, poi chat, OpenCode, Hermes Agent o server.
cd "${0:A:h}"
root=$PWD
fine() { echo; echo "$1"; read -r "?Premi Invio per uscire."; exit 1; }
[[ -x .venv/bin/python ]] || fine "Ambiente mancante. Segui la sezione Installazione del README."

# macOS tratterrebbe fino a 600 MiB già liberati (ssd_kv/budget.py). Solo per Orion, non per gli agenti.
orion() { MallocLargeCache=0 exec .venv/bin/python -m "$@"; }

# gateway.sock non basta: dopo una chiusura forzata il file resta.
hermes_attivo() { hermes gateway status 2>/dev/null | grep -q "Gateway is running"; }

echo "Orion KV-SSD"
echo
app="/Applications/Hermes Agent.app"
model="" modo=""
if [[ "$1" == hermes ]]; then     # Avvia Hermes.command: nessuna domanda, il modello si sceglie nell'app
    (( $+commands[hermes] )) || path+=("$HOME/.local/bin")
    (( $+commands[hermes] )) && [[ -d "$app" ]] || fine "Hermes Agent non è installato. Segui docs/server.md, «Hermes Agent»."
    hermes=1 modo=5
else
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
hermes=0
if [[ "$model" == (defiant|qwen4) ]]; then    # Hermes chiede almeno 64.000 token di contesto
    (( $+commands[hermes] )) || path+=("$HOME/.local/bin")
    (( $+commands[hermes] )) && hermes=1 && echo "4  Hermes Agent su una cartella"
    [[ -d "$app" ]] && (( hermes )) && echo "5  Hermes Agent, app desktop"
fi
read -r "modo?Cosa vuoi fare [1] > "
fi

case "${modo:-1}" in
1)
    echo
    echo "Scrivi una domanda per riga, 'esci' per chiudere. Orion ricorda la conversazione."
    export TRANSFORMERS_VERBOSITY=error
    if [[ "$model" == glimmer ]]; then chat=(ssd_kv.glimmer_chat); else chat=(ssd_kv.document --model "$model"); fi
    ( orion $chat --tokens 2048 ) ||
        fine "Orion si è chiuso."
    exit ;;
2|4)
    if [[ "$modo" == 2 ]]; then
        (( agenti && $+commands[opencode] )) || fine "OpenCode non è disponibile con questa scelta."
    else
        (( hermes )) || fine "Hermes Agent non è disponibile con questa scelta."
    fi
    read -r "dir?Cartella del progetto (trascinala qui) > "
    dir=${(Q)dir%% #}
    [[ -d "$dir" ]] || fine "Cartella non trovata: $dir" ;;
3) ;;
5) (( hermes )) && [[ -d "$app" ]] || fine "L'app di Hermes Agent non è disponibile con questa scelta." ;;
*) fine "Scelta non valida." ;;
esac

# Una porta libera, a partire dalla 8080.
port=$(.venv/bin/python -c '
import socket
for p in range(8080, 8100):
    with socket.socket() as s:
        if s.connect_ex(("127.0.0.1", p)):
            print(p); break') || fine "Nessuna porta libera fra 8080 e 8099."
# L'app legge l'indirizzo dalla propria configurazione, che punta alla 8080.
[[ "$modo" == 5 && "$port" != 8080 ]] && fine "La porta 8080 è occupata: chiudi l'altro Orion e riprova."
log=$(mktemp -t orion) || exit 1
if [[ "$modo" == 5 ]]; then
    # L'app cambia modello da sola: ssd_kv/hub.py li elenca tutti e carica quello scelto, uno alla volta.
    orion ssd_kv.hub --port "$port" --with-parent ${model:+--load "$model"} 2>"$log" &
else
    orion ssd_kv.server --model "$model" --port "$port" --with-parent 2>"$log" &
fi
server=$!
trap 'kill -TERM $server 2>/dev/null; wait $server 2>/dev/null; rm -f "$log"' EXIT
trap 'exit 130' INT TERM  # finestra chiusa: il server segue l'avvio (--with-parent)
[[ -n "$model" ]] && echo "Carico il modello…" || echo "Preparo i modelli…"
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
elif [[ "$modo" == 4 ]]; then
    nome="orion-$model"
    [[ "$model" == qwen4 ]] && nome+=-nothink
    # Il processo di Hermes va avviato da qui: con il Mac sotto carico launchd lo rimanda, e la chat
    # rinuncia dopo un minuto. Si chiude da solo quando resta inattivo.
    hermes gateway run --quiet --idle-exit --sessions-only >/dev/null 2>&1 </dev/null &!
    for i in {1..40}; do hermes_attivo && break; sleep .5; done
    cd "$dir" && hermes chat --provider custom --base-url "http://127.0.0.1:$port/v1" --model "$nome"
elif [[ "$modo" == 5 ]]; then
    nome="orion-$model"
    [[ "$model" == qwen4 ]] && nome+=-nothink
    # Solo se Hermes usa già Orion: un altro fornitore scelto dall'utente resta com'è.
    if grep -qE "^  base_url: *[\"']?http://127\.0\.0\.1:8080/v1" "${HERMES_HOME:-$HOME/.hermes}/config.yaml"; then
        [[ -z "$model" ]] || hermes config set model.default "$nome" >/dev/null
    else
        echo "Hermes non è collegato a Orion: segui docs/server.md, «Hermes Agent»."
    fi
    # Il servizio di Hermes parte da qui, non dall'app. Affidato a launchd può restare in attesa, e
    # chiederebbe a macOS un permesso suo per leggere Scrivania e Documenti: così usa quelli del Terminale.
    # Quello che l'app ha già affidato a launchd, avviato o in attesa, si chiude e si sostituisce.
    for vecchio in ${(f)"$(launchctl list | awk '$3 ~ /^com\.nousresearch\.hermes\.runtime\./ {print $3}')"}; do
        launchctl bootout "gui/$UID/$vecchio" 2>/dev/null
        for i in {1..30}; do launchctl list "$vecchio" >/dev/null 2>&1 || break; sleep .5; done
    done
    if ! hermes_attivo; then
        hermes gateway run --quiet >/dev/null 2>&1 </dev/null &
        servizio=$!
        trap 'kill -TERM $server $servizio 2>/dev/null; wait $server $servizio 2>/dev/null; rm -f "$log"' EXIT
        for i in {1..40}; do hermes_attivo && break; sleep .5; done
    fi
    open "$app"
    echo
    [[ -n "$model" ]] && echo "Hermes parte con $nome."
    echo "Nell'app puoi scegliere qualsiasi modello di Orion: il cambio avviene al messaggio successivo."
    echo "Lascia aperta questa finestra mentre lavori. Ctrl-C per chiudere Orion."
    wait $server
else
    echo
    echo "Pronto. Indirizzo: http://127.0.0.1:$port/v1"
    echo "Modello: orion-$model    Chiave: una qualsiasi"
    echo "Lascia aperta questa finestra. Ctrl-C per chiudere."
    wait $server
fi
