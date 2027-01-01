"""One address, many models: listing, switching, waiting for an agent, giving memory back.
The servers behind are small stand-ins: no model, no GPU."""
import json
import sys
import threading
import time
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import pytest

from ssd_kv.hub import Hub, Unavailable, make_handler

FAKE = r'''
import json, os, sys, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
model, port = sys.argv[1], int(sys.argv[2])
if model == "broken":
    sys.exit(1)
class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_GET(self):
        self.send_response(200); self.end_headers(); self.wfile.write(b"{}")
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.send_response(200); self.send_header("Content-Type", "text/event-stream"); self.end_headers()
        for i in range(body.get("pieces", 1)):
            self.wfile.write(b"data: " + json.dumps(dict(model=model, path=self.path, name=body["model"], pid=os.getpid(), i=i)).encode() + b"\n\n")
            self.wfile.flush(); time.sleep(body.get("pause", 0))
        self.wfile.write(b"data: " + json.dumps(dict(finish_reason=body.get("finish", "stop"))).encode() + b"\n\n")
        open(sys.argv[3], "a").write(model + " done\n")
ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()
'''


@pytest.fixture
def hub(tmp_path):
    script, log = tmp_path / "fake.py", tmp_path / "log"
    script.write_text(FAKE)
    log.touch()
    h = Hub(["qwen4", "defiant", "broken"],
            command=lambda m, p: [sys.executable, "-I", str(script), m, str(p), str(log)])
    h.IDLE = 0.0
    h.done = lambda: log.read_text().split("\n")[:-1]
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(h))
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    h.url = f"http://127.0.0.1:{server.server_port}/v1"
    yield h
    server.shutdown()
    server.server_close()
    h.close()


def ask(hub, model, **body):
    data = json.dumps(dict(body, model=model)).encode()
    with urllib.request.urlopen(urllib.request.Request(hub.url + "/chat/completions", data), timeout=30) as r:
        return [json.loads(line[6:]) for line in r.read().decode().split("\n\n") if line]


def test_lists_every_model_without_loading_any(hub):
    with urllib.request.urlopen(hub.url + "/models") as r:
        data = json.load(r)["data"]
    assert [d["id"] for d in data][:4] == ["orion-qwen4", "orion-qwen4-nothink", "orion-defiant", "orion-defiant-nothink"]
    assert all(d["context_length"] >= 64000 for d in data)
    assert hub.process is None


def test_same_model_stays_loaded_and_another_replaces_it(hub):
    first = ask(hub, "orion-qwen4")[0]
    again = ask(hub, "orion-qwen4-nothink")[0]
    assert again["pid"] == first["pid"] and again["name"] == "orion-qwen4-nothink"
    old = hub.process
    other = ask(hub, "orion-defiant")[0]
    assert other["model"] == "defiant" and other["pid"] != first["pid"]
    assert old.poll() is not None       # gone before the new one took its place


def test_unknown_model_and_one_that_does_not_start(hub):
    with pytest.raises(urllib.error.HTTPError) as e:
        ask(hub, "gpt")
    assert e.value.code == 404
    with pytest.raises(urllib.error.HTTPError) as e:
        ask(hub, "orion-broken")
    assert e.value.code == 503
    assert ask(hub, "orion-qwen4")[0]["model"] == "qwen4"   # the hub still works


def test_the_formats_of_claude_code_and_codex_pass_through(hub):
    def post(path, model):
        data = json.dumps(dict(model=model)).encode()
        with urllib.request.urlopen(urllib.request.Request(hub.url + path, data), timeout=30) as r:
            return json.loads(r.read().decode().split("\n\n")[0][6:])
    assert post("/responses", "orion-defiant")["path"] == "/v1/responses"
    # Claude Code asks a small Claude for titles: the model in memory answers.
    got = post("/messages?beta=true", "claude-haiku-4-5")
    assert got["path"] == "/v1/messages" and got["model"] == "defiant"
    with pytest.raises(urllib.error.HTTPError) as e:
        post("/responses", "gpt")
    assert e.value.code == 404


def test_an_answer_is_never_cut_by_a_change(hub):
    out = {}
    slow = threading.Thread(target=lambda: out.update(a=ask(hub, "orion-qwen4", pieces=10, pause=0.1)))
    slow.start()
    while not hub.active:
        time.sleep(0.01)
    assert ask(hub, "orion-defiant")[0]["model"] == "defiant"
    slow.join()
    assert [d.get("i") for d in out["a"]] == list(range(10)) + [None]


def test_an_agent_between_two_steps_keeps_its_model_up_to_a_limit(hub):
    ask(hub, "orion-qwen4", finish="tool_calls")
    pid = hub.process.pid
    out = {}
    other = threading.Thread(target=lambda: out.update(b=ask(hub, "orion-defiant")))
    other.start()
    time.sleep(0.6)
    assert ask(hub, "orion-qwen4", finish="tool_calls")[0]["pid"] == pid   # the agent's next step passes
    assert "b" not in out
    with hub.ready:
        hub.waiting[0][2] = 0       # as if it had waited LONGEST
    other.join(20)
    assert out["b"][0]["model"] == "defiant"


def test_a_client_that_leaves_frees_the_turn(hub):
    import socket
    ask(hub, "orion-qwen4")
    body = json.dumps(dict(model="orion-qwen4", pieces=100, pause=0.1)).encode()
    s = socket.create_connection(("127.0.0.1", int(hub.url.split(":")[2].split("/")[0])))
    s.sendall(b"POST /v1/chat/completions HTTP/1.0\r\nContent-Length: %d\r\n\r\n" % len(body) + body)
    s.recv(100)
    assert hub.active == 1
    s.close()
    limit = time.monotonic() + 3
    while hub.active and time.monotonic() < limit:
        time.sleep(0.05)
    assert hub.active == 0


def test_memory_comes_back_after_a_pause(hub):
    ask(hub, "orion-qwen4")
    assert not hub.rest()               # just used
    old, hub.unload = hub.process, 0.01
    time.sleep(0.05)
    assert hub.rest() and old.poll() is not None and hub.process is None
    assert ask(hub, "orion-qwen4")[0]["model"] == "qwen4"


def test_a_dead_server_is_started_again(hub):
    pid = ask(hub, "orion-qwen4")[0]["pid"]
    hub.process.kill()
    hub.process.wait()
    assert ask(hub, "orion-qwen4")[0]["pid"] != pid


def test_closing_refuses_new_requests(hub):
    hub.close()
    with pytest.raises(Unavailable):
        hub.enter("qwen4")
