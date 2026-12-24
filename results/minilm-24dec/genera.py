"""Training examples written by Defiant on this Mac: a past exchange, later messages that need it and
messages on the same subject that do not. A second, separate reading by the same model checks every label."""
import copy, json, random, re, sys, time
from pathlib import Path
import mlx.core as mx
from ssd_kv.model import load_local
from mlx_lm import batch_generate
from mlx_lm.models.cache import make_prompt_cache
from mlx_lm.sample_utils import make_sampler
OUT = Path("results/minilm-24dec/esempi.jsonl")
FIELDS = """orto e balcone|cucina e ricette|ristrutturazione di casa|elettrodomestici|automobile|bicicletta|viaggi in treno|viaggi in aereo|campeggio|salute e farmaci|dentista|sport e allenamento|corsa|yoga|scuola dei figli|università ed esami|tesi di laurea|concorsi pubblici|lingua inglese|musica e strumenti|fotografia|video e montaggio|cinema e serie|lettura|scrittura creativa|poesia|giochi da tavolo|videogiochi|sviluppo di un videogioco|cucito e maglia|falegnameria|elettronica fai da te|stampa e tipografia|arredamento|pulizie|condominio|affitto|mutuo e banca|assicurazioni|tasse e detrazioni|fatture e clienti|contabilità di un negozio|magazzino|spedizioni|fornitori|contratti|preventivi|assunzioni e turni|riunioni di lavoro|presentazioni|email di lavoro|marketing e social|newsletter|sito web di un ristorante|negozio online|SEO|logo e colori|caratteri e impaginazione|traduzioni|avvocato e pratiche|associazione di volontariato|parrocchia|squadra di calcio giovanile|matrimonio|festa di compleanno|regali|animali domestici|veterinario|apicoltura|vigneto|agricoltura|meteo e stazione meteorologica|sensori e domotica|pannelli solari|riscaldamento|impianto elettrico|rete di casa e wifi|telefono|computer lento|backup|stampanti|fogli di calcolo|documenti Word|PDF|database SQL|migrazioni di database|API REST|autenticazione e password|test automatici|integrazione continua|Docker|server Linux|cron e automazioni|Git e rami|revisione del codice|stile del codice Python|JavaScript e TypeScript|React|CSS|app per iPhone|app Android|Rust|Go|Java|C e microcontrollori|Excel e macro|analisi dei dati|grafici|apprendimento automatico|modelli linguistici locali|script bash|registri ed errori|prestazioni di un programma|licenze software|documentazione tecnica|traduzione di interfacce|accessibilità|gestione di progetto|scadenze|ricerca scientifica|statistica|laboratorio di chimica|storia locale|genealogia|museo e mostre|teatro|coro|radio e podcast|giornalino|biblioteca|farmacia|studio medico|officina meccanica|panetteria|bar|albergo|agenzia immobiliare|cantiere edile|architettura|geometria e catasto|sicurezza sul lavoro|privacy e dati personali|pensione|badante e anziani|neonati|dieta e allergie|vino e birra|collezionismo|modellismo|barca e vela|montagna e sci|pesca""".split("|")
KINDS = ["una decisione presa", "un dato preciso (numero, nome, luogo, data o codice)", "una preferenza personale dell'utente", "una regola o convenzione da seguire", "la causa di un problema e come è stato risolto", "un vincolo o un limite", "un cambiamento rispetto a prima", "un'informazione su una persona"]
SHAPES = ["Il PASSATO dice solo quello, in una frase.", "Il PASSATO chiede un'altra cosa, e l'informazione è detta di passaggio alla fine.", "Il PASSATO chiede un'altra cosa, e l'informazione è detta di passaggio all'inizio.", "Il PASSATO è informale e sbrigativo.", "Il PASSATO è di due o tre frasi."]
MAKE = """Scrivi esempi per una memoria tra conversazioni. L'utente ha detto qualcosa in una vecchia chat. Giorni dopo, in una chat nuova, scrive altri messaggi. Alcuni hanno bisogno di quella vecchia informazione, altri no.

Rispondi solo con queste righe, in quest'ordine:
PASSATO: il vecchio messaggio dell'utente, con un'informazione concreta e specifica
RISPOSTA: la risposta breve dell'assistente
DOMANDA: nuovo messaggio che chiede proprio quell'informazione, con parole diverse
COMPITO: nuova richiesta di fare qualcosa, che verrebbe sbagliata senza quell'informazione. Non accenna all'informazione e non dice che esiste
GENERALE: domanda di cultura generale sullo stesso argomento. Si risponde bene senza sapere nulla dell'utente
ALTRO: richiesta pratica sullo stesso argomento, completa così com'è, che l'informazione non cambia
VICINO: un altro vecchio messaggio dell'utente sullo stesso argomento, con un'informazione diversa che non serve né a DOMANDA né a COMPITO

Esempio
PASSATO: Mi controlli la grammatica di questo invito? Comunque la cena la facciamo da Gino, siamo in 14.
RISPOSTA: Ho corretto due virgole. Segnato: cena da Gino, 14 persone.
DOMANDA: In quanti eravamo per la cena?
COMPITO: Scrivi il messaggio per prenotare il ristorante.
GENERALE: Qual è la differenza tra trattoria e osteria?
ALTRO: Calcola la mancia del 10% su 230 euro.
VICINO: Al ristorante cinese in centro non ci torniamo più, servizio pessimo.

Esempio
PASSATO: Nel modulo ordini le eccezioni le registriamo e basta, non le rilanciamo mai.
RISPOSTA: Va bene, solo registrazione nel modulo ordini.
DOMANDA: Cosa facciamo quando salta un'eccezione negli ordini?
COMPITO: Aggiungi al modulo ordini la funzione che annulla un ordine.
GENERALE: Che differenza c'è tra errore ed eccezione?
ALTRO: Sposta gli import in cima al file.
VICINO: Il modulo clienti lo ha scritto Dario e va documentato.

"""
CHECK = """Leggi un vecchio scambio tra un utente e il suo assistente, poi cinque messaggi che l'utente scrive giorni dopo in una chat nuova. Per ciascuno rispondi sì se il vecchio scambio contiene un'informazione che serve per rispondere bene, che l'assistente altrimenti non saprebbe. Rispondi no se si risponde altrettanto bene senza.
Rispondi solo con cinque parole nel formato: 1 sì 2 no 3 no 4 sì 5 no

"""
KEYS = ("PASSATO", "RISPOSTA", "DOMANDA", "COMPITO", "GENERALE", "ALTRO", "VICINO")

class Runner:
    """The common part of a prompt is read once and copied to every row."""
    def __init__(self, model, tok, common):
        wrap = tok.apply_chat_template([dict(role="user", content=common+"@@")], add_generation_prompt=True, enable_thinking=False, tokenize=False)
        self.m, self.t = model, tok; self.head, self.tail = wrap.split("@@")
        ids = tok.encode(self.head, add_special_tokens=False); self.cache = make_prompt_cache(model)
        model(mx.array([ids]), cache=self.cache); mx.eval([c.state for c in self.cache])
    def __call__(self, texts, limit, temp):
        P = [self.t.encode(x+self.tail, add_special_tokens=False) for x in texts]
        return batch_generate(self.m, self.t, P, prompt_caches=[copy.deepcopy(self.cache) for _ in P], max_tokens=limit, sampler=make_sampler(temp=temp, top_p=.95), completion_batch_size=len(P), prefill_batch_size=8).texts

def parse(x):
    f = {k: v.strip() for k, v in re.findall(r"^\**(%s)\**:\**\s*(.+)$" % "|".join(KEYS), x, re.M)}
    return f if len(f) == 7 and all(4 <= len(v) <= 500 for v in f.values()) else None

if __name__ == "__main__":
    total, size = int(sys.argv[1]), 32; have = sum(1 for _ in open(OUT)) if OUT.exists() else 0
    rnd = random.Random(1000+have); mx.random.seed(1000+have); m, t = load_local(".models/defiant"); make, check = Runner(m, t, MAKE), Runner(m, t, CHECK)
    start, made = time.time(), 0
    while have < total:
        jobs = [(rnd.choice(FIELDS), rnd.choice(KINDS), rnd.choice(SHAPES), rnd.random() < .1) for _ in range(size)]
        got = make([f"Ora un esempio nuovo.\nArgomento: {f}\nInformazione: {k}\n{s}" + ("\nScrivi il contenuto delle righe in inglese." if e else "") for f, k, s, e in jobs], 330, .9)
        good = [(j, p) for j, x in zip(jobs, got) if (p := parse(x))]
        order = [rnd.sample(range(5), 5) for _ in good]; ask = []
        for (_, p), o in zip(good, order):
            five = [p["DOMANDA"], p["COMPITO"], p["GENERALE"], p["ALTRO"], None]; five[4] = None
            other = rnd.choice(good)[1]["DOMANDA"]; five[4] = other; p["ESTRANEA"] = other
            ask.append(f"Vecchio scambio\nUtente: {p['PASSATO']}\nAssistente: {p['RISPOSTA']}\n\nMessaggi nuovi\n" + "\n".join(f"{n+1}. {five[i]}" for n, i in enumerate(o)))
        said = check(ask, 24, 0.0)
        with open(OUT, "a") as f:
            for (j, p), o, x in zip(good, order, said):
                v = re.findall(r"([1-5])\W*(s[iì]|no)\b", x.lower())
                if len(v) != 5: continue
                label = [None]*5
                for n, a in v: label[o[int(n)-1]] = int(a != "no")
                f.write(json.dumps(dict(tema=j[0], tipo=j[1], inglese=j[3], **p, giudizio=label), ensure_ascii=False)+"\n"); have += 1; made += 1
        print(have, "validi", len(good), "su", size, round((time.time()-start)/max(1, made), 2), "s per esempio", flush=True); mx.clear_cache()
