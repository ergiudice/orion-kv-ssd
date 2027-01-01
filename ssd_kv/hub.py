"""One address for every model: lists them all, loads the one a request names.

An app such as Hermes asks /v1/models what it can offer and names a model in
each request. ssd_kv.server holds one model for its whole life. This program
stands in front: it starts the server of the model asked for, passes requests
through byte by byte, and stops that server before starting another, so only
one model is ever in memory. The process that ends gives back everything it
held, which unloading inside one process would not.

It never imports MLX and never reads prompts beyond the model's name.
"""
import argparse
import json
import os
import select
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from . import dialects

# Models that can drive an agent: tool calls and at least 64,000 tokens of
# context, which Hermes requires. Llama has no tool calls here, Qwen3 MoE stops
# at 40,960 tokens and Glimmer at 32,768. Name -> context told to the client.
AGENTS = {"qwen4": 1 << 20, "defiant": 262144, "dory": 262144}
OFF = "-nothink"            # same model, no reasoning (ssd_kv/server.py)
PATHS = dict(chat=b"chat/completions", messages=b"messages", responses=b"responses")
# What an answer that ends with a tool call has near its end, in each format.
TOOLS = b'"finish_reason": "tool_calls"', b'"stop_reason": "tool_use"'


class Unavailable(Exception):
    pass


def installed(root="."):
    """The models of AGENTS present on this Mac, in order."""
    models = Path(root) / ".models"
    found = []
    if (models / "qwen-tokenizer/tokenizer.json").is_file():
        # In a process of its own: finding the GGUF imports MLX.
        probe = subprocess.run([sys.executable, "-c", "from ssd_kv.qwen4_run import find_local; find_local()"],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, cwd=root)
        if probe.returncode == 0:
            found.append("qwen4")
    found += [m for m in ("defiant", "dory") if (models / m / "config.json").is_file()]
    return found


def server_command(model, port):
    return [sys.executable, "-m", "ssd_kv.server", "--model", model, "--port", str(port), "--with-parent"]


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Hub:
    """At most one server alive. Requests for its model go straight through:
    the server already queues them (Turns). A request for another model waits
    until the current one is quiet, because an agent between two steps comes
    back at once and changing model costs several seconds each way."""
    IDLE = 3.0          # after a final answer
    TOOL = 60.0         # after a tool call: the agent is running it
    LONGEST = 240.0     # then the change happens at the next free moment
    START = 300.0       # a model that takes longer than this is not coming
    STOP = 60.0         # the server saves its conversations before it ends

    def __init__(self, models, command=server_command, unload=1800.0, log=None):
        self.models, self.command, self.unload, self.log = list(models), command, unload, log
        self.ready = threading.Condition()
        self.model = self.process = self.port = None
        self.active, self.quiet, self.used = 0, 0.0, time.monotonic()
        self.changing, self.closed = False, False
        self.waiting = []       # [ticket, model, deadline], for a model not loaded

    def names(self):
        return [name for m in self.models for name in (f"orion-{m}", f"orion-{m}{OFF}")]

    def resolve(self, name):
        name = str(name or "")
        model = name.removeprefix("orion-").removesuffix(OFF)
        return model if name in self.names() else None

    def _alive(self):
        return self.process is not None and self.process.poll() is None

    def enter(self, model, gone=lambda: False):
        """The port that serves `model`, loading it if needed; None if the
        client left. Every port returned needs a leave()."""
        ticket = [object(), model, time.monotonic() + self.LONGEST]
        with self.ready:
            self.waiting.append(ticket)
            try:
                while True:
                    if self.closed:
                        raise Unavailable("Orion si sta chiudendo")
                    now = time.monotonic()
                    others = [t for t in self.waiting if t[1] != self.model]
                    if not self.changing:
                        if self._alive() and self.model == model:
                            # Someone waiting for another model for too long goes first.
                            if not any(now >= t[2] for t in others):
                                self.active += 1
                                return self.port
                        elif not self.active and (not self._alive() or others and others[0] is ticket
                                                  and (now >= self.quiet or now >= ticket[2])):
                            self.changing = True
                            break
                    self.ready.wait(0.25)
                    if gone():
                        return None
            finally:
                self.waiting.remove(ticket)
        try:
            self._stop()
            self._start(model)
        except BaseException:
            self._stop()
            with self.ready:
                self.changing = False
                self.ready.notify_all()
            raise
        with self.ready:
            self.changing, self.used = False, time.monotonic()
            self.active += 1
            self.ready.notify_all()
            return self.port

    def leave(self, tool=False):
        with self.ready:
            self.active -= 1
            self.used = time.monotonic()
            self.quiet = self.used + (self.TOOL if tool else self.IDLE)
            self.ready.notify_all()

    def _start(self, model):
        port = free_port()
        # macOS would keep up to 600 MiB of freed memory (ssd_kv/budget.py).
        self.process = subprocess.Popen(self.command(model, port), stdin=subprocess.DEVNULL,
                                        stdout=subprocess.DEVNULL, stderr=self.log or subprocess.DEVNULL,
                                        env=dict(os.environ, MallocLargeCache="0"))
        deadline = time.monotonic() + self.START
        while time.monotonic() < deadline and not self.closed:
            if self.process.poll() is not None:
                break
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2):
                    self.model, self.port = model, port
                    return
            except OSError:
                time.sleep(0.2)
        raise Unavailable(f"Il modello {model} non è partito")

    def _stop(self):
        process, self.process, self.model, self.port = self.process, None, None, None
        if process is None:
            return
        if process.poll() is None:
            process.terminate()
        try:
            process.wait(self.STOP)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()

    def rest(self):
        """Frees the memory of a model nobody has used for `unload` seconds.
        Its conversations are on disk: the next request finds them again."""
        with self.ready:
            if (not self.unload or self.changing or self.active or self.waiting or self.process is None
                    or time.monotonic() - self.used < self.unload):
                return False
            self.changing = True
        try:
            self._stop()
        finally:
            with self.ready:
                self.changing = False
                self.ready.notify_all()
        return True

    def close(self):
        with self.ready:
            self.closed = True
            self.ready.notify_all()
            while self.changing:
                self.ready.wait(0.25)
        self._stop()


def make_handler(hub):
    class Handler(BaseHTTPRequestHandler):
        server_version = "Orion"

        def log_message(self, *args):
            pass  # never log prompts, paths or clients

        def _json(self, status, payload):
            data = json.dumps(payload, ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        dialect = "chat"

        def _error(self, status, message, code):
            try:
                self._json(status, dialects.failure(self.dialect, status, message, code))
            except (BrokenPipeError, ConnectionResetError):
                pass

        def _gone(self):
            try:
                return bool(select.select([self.connection], [], [], 0)[0]
                            and not self.connection.recv(1, socket.MSG_PEEK))
            except OSError:
                return True

        def do_HEAD(self):      # Claude Code opens its connection with one
            self.send_response(200)
            self.end_headers()

        def do_GET(self):
            path = self.path.rstrip("/")
            if path in ("/v1/models", "/models"):
                self._json(200, dict(object="list", data=[
                    dict(id=n, object="model", created=0, owned_by="orion",
                         context_length=AGENTS.get(hub.resolve(n), 65536)) for n in hub.names()]))
            elif path in ("/v1/health", "/health"):
                self._json(200, dict(status="ok", model=hub.model))
            else:
                self._error(404, "Percorso sconosciuto", "not_found")

        def do_POST(self):
            dialect = dialects.route(self.path)
            self.dialect = dialect or "chat"
            if dialect is None:
                return self._error(404, "Percorso sconosciuto", "not_found")
            try:
                data = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                name = json.loads(data)["model"]
            except (ValueError, KeyError, TypeError):
                return self._error(400, "Corpo JSON non valido o senza modello", "invalid_request_error")
            model = hub.resolve(name)
            if model is None and dialect == "messages":
                # Claude Code asks a small Claude for titles and summaries: here
                # the model in memory answers, without changing it.
                model = hub.model or hub.models[0]
            if model is None:
                return self._error(404, "Modello sconosciuto. Disponibili: " + ", ".join(hub.names()),
                                   "model_not_found")
            try:
                port = hub.enter(model, self._gone)
            except (Unavailable, OSError) as exc:
                return self._error(503, str(exc), "model_unavailable")
            if port is None:
                return
            tail = b""
            try:
                tail = self._relay(port, data)
            finally:
                hub.leave(any(mark in tail for mark in TOOLS))

        def _relay(self, port, data):
            """Both ways at the level of bytes: the answer reaches the client as
            the server wrote it, and a client that leaves is noticed at once,
            so the server stops working for it."""
            tail, started = b"", False
            try:
                with socket.create_connection(("127.0.0.1", port), timeout=10) as up:
                    up.settimeout(None)
                    up.sendall(b"POST /v1/%s HTTP/1.0\r\nHost: 127.0.0.1\r\n" % PATHS[self.dialect] +
                               b"Content-Type: application/json\r\nContent-Length: %d\r\n\r\n" % len(data) + data)
                    while True:
                        readable = select.select([up, self.connection], [], [], 5)[0]
                        if self.connection in readable and self._gone():
                            break
                        if up in readable:
                            piece = up.recv(65536)
                            if not piece:
                                break
                            started = True
                            self.wfile.write(piece)
                            self.wfile.flush()
                            tail = (tail + piece)[-4096:]
                        elif self.connection in readable:
                            time.sleep(0.05)    # unexpected bytes from the client: do not spin
            except OSError:
                pass
            if not started and not self._gone():
                self._error(502, "Il modello si è chiuso. Riprova.", "server_error")
            return tail

    return Handler


def main():
    parser = argparse.ArgumentParser(description="Orion: un indirizzo solo per tutti i modelli adatti agli agenti")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--load", help="modello da caricare subito, senza aspettare la prima richiesta")
    parser.add_argument("--unload-minutes", type=float, default=30,
                        help="libera la memoria dopo questi minuti senza richieste, 0 = mai")
    parser.add_argument("--with-parent", action="store_true",
                        help="chiudi quando termina il processo che lo ha avviato")
    args = parser.parse_args()
    models = installed()
    if not models:
        parser.error("Nessun modello adatto agli agenti in .models")
    if args.load and args.load not in models:
        parser.error(f"Modello non disponibile: {args.load}")
    hub = Hub(models, unload=args.unload_minutes * 60, log=sys.stderr)
    # Only this Mac: the servers behind have no key.
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(hub))
    server.daemon_threads = True
    print(json.dumps(dict(models=hub.names(), url=f"http://127.0.0.1:{args.port}/v1")), file=sys.stderr, flush=True)

    def stop(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)

    def watch(parent=os.getppid()):
        while not args.with_parent or os.getppid() == parent:
            time.sleep(1)
            hub.rest()
        os.kill(os.getpid(), signal.SIGTERM)
    threading.Thread(target=watch, daemon=True).start()

    def preload():
        try:
            if hub.enter(args.load) is not None:
                hub.leave()
        except (Unavailable, OSError) as exc:
            print(exc, file=sys.stderr, flush=True)
    if args.load:
        threading.Thread(target=preload, daemon=True).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        hub.close()


if __name__ == "__main__":
    main()
