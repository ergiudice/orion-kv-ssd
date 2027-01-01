#!/bin/zsh
# Un solo avvio: scegli il modello, poi chat, OpenCode, Hermes Agent o server.
# In inglese con ORION_LANG=en: Start Orion.command.
cd "${0:A:h}"
root=$PWD
export ORION_LANG=${ORION_LANG:-it}
d() { [[ "$ORION_LANG" == en* ]] && print -r -- "$2" || print -r -- "$1"; }     # italiano, inglese
fine() { echo; d "$1" "$2"; read -r "?$(d 'Premi Invio per uscire.' 'Press Enter to close.')"; exit 1; }
if [[ ! -x .venv/bin/python ]]; then
    d "Orion non è ancora installato su questo Mac." "Orion is not installed on this Mac yet."
    zsh scripts/install.sh || exit 1
fi

# macOS tratterrebbe fino a 600 MiB già liberati (ssd_kv/budget.py). Solo per Orion, non per gli agenti.
orion() { MallocLargeCache=0 exec .venv/bin/python -m "$@"; }

# gateway.sock non basta: dopo una chiusura forzata il file resta.
comando=hermes
hermes_attivo() { "$comando" gateway status 2>/dev/null | grep -q "Gateway is running"; }
json() { [[ -f "$1" ]] && plutil -extract "$2" raw -o - "$1" 2>/dev/null; }

# Il servizio di Hermes parte da qui, non dall'app. Affidato a launchd può restare in attesa, e
# chiederebbe a macOS un permesso suo per leggere Scrivania e Documenti: così usa quelli del Terminale.
servizio_hermes() {
    # Quello che l'app ha già affidato a launchd, avviato o in attesa, si chiude e si sostituisce.
    for vecchio in ${(f)"$(launchctl list | awk '$3 ~ /^com\.nousresearch\.hermes\.runtime\./ {print $3}')"}; do
        launchctl bootout "gui/$UID/$vecchio" 2>/dev/null
        for i in {1..30}; do launchctl list "$vecchio" >/dev/null 2>&1 || break; sleep .5; done
    done
    # L'app si aggiorna da sola: un servizio di un'altra versione lo chiuderebbe lei, restando su «loading».
    if hermes_attivo; then
        sua=$(json "$app/Contents/Resources/agent-payload/manifest.json" ref)
        accesa=$(json "$stato" code_sha)
        if [[ "$comando" == "$suo" && -n "$sua" && "$accesa" != "$sua" ]]; then
            "$comando" gateway stop >/dev/null 2>&1
            for i in {1..20}; do hermes_attivo || break; sleep .5; done
        fi
    fi
    hermes_attivo && return
    "$comando" gateway run --quiet >/dev/null 2>&1 </dev/null &
    servizio=$!
    for i in {1..40}; do hermes_attivo && break; sleep .5; done
}

echo "Orion KV-SSD"
echo
app="/Applications/Hermes Agent.app"
model="" modo=""
if [[ "$1" == hermes ]]; then     # Avvia Hermes.command: nessuna domanda, il modello si sceglie nell'app
    (( $+commands[hermes] )) || path+=("$HOME/.local/bin")
    (( $+commands[hermes] )) && [[ -d "$app" ]] || fine "Hermes Agent non è installato. Segui docs/server.md, «Hermes Agent»." "Hermes Agent is not installed. See docs/en/server.md, \"Hermes Agent\"."
    hermes=1 modo=5
else
names=() labels=()
aggiungi() { names+=("$1"); labels+=("$2"); }
[[ -f .models/defiant/config.json ]] && aggiungi defiant "$(d "Defiant 9B, il più rapido con gli agenti" "Defiant 9B, the fastest with agents")"
if [[ -f .models/qwen-tokenizer/tokenizer.json ]] &&
   .venv/bin/python -c "from ssd_kv.qwen4_run import find_local; find_local()" 2>/dev/null; then
    aggiungi qwen4 "$(d "Qwen4 35B, risposte migliori, più lento" "Qwen4 35B, better answers, slower")"
fi
[[ -f .models/llama8/config.json ]] && aggiungi llama8 "$(d "Llama 3.1 8B, solo chat" "Llama 3.1 8B, chat only")"
[[ -f .models/qwen3moe/config.json ]] && aggiungi qwen3moe "Qwen3 30B MoE"
if [[ -f .models/glimmer-tokenizer/tokenizer.json ]] &&
   .venv/bin/python -c "from ssd_kv.glimmer_chat import find_local; find_local()" 2>/dev/null; then
    aggiungi glimmer "$(d "Muse-Glimmer 1.5 30B, più grande della RAM, molto lento" "Muse-Glimmer 1.5 30B, larger than the RAM, very slow")"
fi
[[ -f .models/smol/model.safetensors ]] && aggiungi smol "$(d "SmolLM2 135M, solo per provare l'installazione (risponde in inglese)" "SmolLM2 135M, only to try the installation")"
if (( ! $#names )); then
    .venv/bin/python scripts/models.py || fine "Nessun modello scaricato." "No model downloaded."
    exec zsh "$root/${0:t}" "$@"
fi
for i in {1..$#names}; do echo "$i  $labels[$i]"; done
read -r "n?$(d Modello Model) [1] > "
n=${n:-1}
[[ "$n" == <1-> ]] && (( n <= $#names )) || fine "Scelta non valida." "Not a valid choice."
model=$names[$n]

echo
d "1  Chat qui nel Terminale" "1  Chat here in the Terminal"
agenti=0; [[ "$model" == (defiant|qwen4|qwen3moe) ]] && agenti=1
if (( agenti )); then
    (( $+commands[opencode] )) || path+=("$HOME/.opencode/bin")
    (( $+commands[opencode] )) && d "2  OpenCode su una cartella" "2  OpenCode on a folder"
fi
d "3  Server per altre app" "3  Server for other apps"
hermes=0
if [[ "$model" == (defiant|qwen4) ]]; then    # Hermes chiede almeno 64.000 token di contesto
    (( $+commands[hermes] )) || path+=("$HOME/.local/bin")
    (( $+commands[hermes] )) && hermes=1 && d "4  Hermes Agent su una cartella" "4  Hermes Agent on a folder"
    [[ -d "$app" ]] && (( hermes )) && d "5  Hermes Agent, app desktop" "5  Hermes Agent, desktop app"
fi
read -r "modo?$(d 'Cosa vuoi fare' 'What do you want to do') [1] > "
fi

case "${modo:-1}" in
1)
    echo
    d "Scrivi una domanda per riga, 'esci' per chiudere. Orion ricorda la conversazione." "Write one question per line, 'exit' to close. Orion remembers the conversation."
    export TRANSFORMERS_VERBOSITY=error
    if [[ "$model" == glimmer ]]; then chat=(ssd_kv.glimmer_chat); else chat=(ssd_kv.document --model "$model"); fi
    ( orion $chat --tokens 2048 ) ||
        fine "Orion si è chiuso." "Orion closed."
    exit ;;
2|4)
    if [[ "$modo" == 2 ]]; then
        (( agenti && $+commands[opencode] )) || fine "OpenCode non è disponibile con questa scelta." "OpenCode is not available with this choice."
    else
        (( hermes )) || fine "Hermes Agent non è disponibile con questa scelta." "Hermes Agent is not available with this choice."
    fi
    read -r "dir?$(d 'Cartella del progetto (trascinala qui)' 'Project folder (drag it here)') > "
    dir=${(Q)dir%% #}
    [[ -d "$dir" ]] || fine "Cartella non trovata: $dir" "Folder not found: $dir" ;;
3) ;;
5) (( hermes )) && [[ -d "$app" ]] || fine "L'app di Hermes Agent non è disponibile con questa scelta." "The Hermes Agent app is not available with this choice." ;;
*) fine "Scelta non valida." "Not a valid choice." ;;
esac

# Una porta libera, a partire dalla 8080.
port=$(.venv/bin/python -c '
import socket
for p in range(8080, 8100):
    with socket.socket() as s:
        if s.connect_ex(("127.0.0.1", p)):
            print(p); break') || fine "Nessuna porta libera fra 8080 e 8099." "No free port between 8080 and 8099."
# L'app legge l'indirizzo dalla propria configurazione, che punta alla 8080.
[[ "$modo" == 5 && "$port" != 8080 ]] && fine "La porta 8080 è occupata: chiudi l'altro Orion e riprova." "Port 8080 is busy: close the other Orion and try again."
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
[[ -n "$model" ]] && d "Carico il modello…" "Loading the model…" || d "Preparo i modelli…" "Preparing the models…"
until curl -sf "http://127.0.0.1:$port/health" >/dev/null; do
    kill -0 $server 2>/dev/null || { tail -5 "$log"; fine "Il server non è partito." "The server did not start."; }
    sleep .5
done
if [[ "$modo" == 2 ]]; then
    # Copiate fuori da qui: OpenCode mostra il percorso al modello, che poi cercava i file dell'utente in questa cartella.
    mkdir -p ~/Library/Caches/Orion && cp "$root/scripts/opencode-orion.md" ~/Library/Caches/Orion/opencode.md ||
        fine "Impossibile scrivere in ~/Library/Caches/Orion." "Cannot write to ~/Library/Caches/Orion."
    export ORION_PORT=$port ORION_MODEL="orion-$model" OPENCODE_CONFIG="$root/scripts/opencode.json"
    # Qwen4 parte senza ragionamento: metà del tempo nella prova su un progetto reale (docs/server.md).
    export ORION_MODE=
    if [[ "$model" == qwen4 ]]; then
        ORION_MODE=-nothink
        d "Qwen4 parte senza ragionamento. Per i problemi difficili scegli «Qwen4 35B (Orion)» con /models." "Qwen4 starts without reasoning. For hard problems choose 'Qwen4 35B (Orion)' with /models."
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
    # L'app ha dentro il suo Hermes, di solito diverso da quello del Terminale: serve la stessa versione.
    suo="$app/Contents/Resources/agent-payload/bin/hermes"
    [[ -x "$suo" ]] && comando="$suo"
    # Solo se Hermes usa già Orion: un altro fornitore scelto dall'utente resta com'è.
    if grep -qE "^  base_url: *[\"']?http://127\.0\.0\.1:8080/v1" "${HERMES_HOME:-$HOME/.hermes}/config.yaml"; then
        [[ -z "$model" ]] || "$comando" config set model.default "$nome" >/dev/null
    else
        d "Hermes non è collegato a Orion: segui docs/server.md, «Hermes Agent»." "Hermes is not connected to Orion: see docs/en/server.md, 'Hermes Agent'."
    fi
    stato="${HERMES_HOME:-$HOME/.hermes}/gateway_state.json" servizio=""
    trap 'kill -TERM $server $servizio 2>/dev/null; wait $server $servizio 2>/dev/null; rm -f "$log"' EXIT
    servizio_hermes
    open "$app"
    echo
    [[ -n "$model" ]] && d "Hermes parte con $nome." "Hermes starts with $nome."
    d "Nell'app puoi scegliere qualsiasi modello di Orion: il cambio avviene al messaggio successivo." "In the app you can choose any Orion model: it changes at the next message."
    d "Lascia aperta questa finestra mentre lavori. Ctrl-C per chiudere Orion." "Keep this window open while you work. Ctrl-C closes Orion."
    # Dopo un aggiornamento l'app riavvia il servizio per conto suo: se dopo mezzo minuto non c'è, lo si rimette.
    assente=0
    while kill -0 $server 2>/dev/null; do
        sleep ${ORION_PAUSA:-10}
        pid=$(json "$stato" pid)
        if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null || ! pgrep -xq "${app:t:r}"; then
            assente=0
        elif (( ++assente >= 3 )); then
            servizio_hermes
            assente=0
        fi
    done
    wait $server
else
    echo
    d "Pronto. Indirizzo: http://127.0.0.1:$port/v1" "Ready. Address: http://127.0.0.1:$port/v1"
    d "Modello: orion-$model    Chiave: una qualsiasi" "Model: orion-$model    Key: anything"
    d "Lascia aperta questa finestra. Ctrl-C per chiudere." "Keep this window open. Ctrl-C to close."
    wait $server
fi
