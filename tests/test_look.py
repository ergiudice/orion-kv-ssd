"""The page checker, on a page with one of each fault and on a clean one."""
import subprocess
import sys

import pytest

from ssd_kv import look

chrome = next((p for p in look.CHROMES if look.os.access(p, look.os.X_OK)), None)
pytestmark = pytest.mark.skipif(not chrome, reason="Chrome non installato")
HEAD = '<!DOCTYPE html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>T</title>'


def see(folder, body, css, script=""):
    (folder / "s.css").write_text(css)
    (folder / "index.html").write_text(f'{HEAD}<link rel="stylesheet" href="s.css">{body}<script>{script}</script>')
    done = subprocess.run([sys.executable, "-I", look.__file__, str(folder)], capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr
    return done.stdout


def test_every_fault_is_named_once(tmp_path):
    text = see(tmp_path, """<header><a href="#a">Go</a></header><main><p class="pale">Pale words</p>
<p class="tag">by some.name</p><div class="card"><p class="big">8 GB</p></div><p>Read this.</p><p class="b"><a class="btn" href="#a">Start</a></p>
<h2 id="a">Title</h2><div class="wide">wide</div><p style="height:2000px">end</p></main>""",
               """body{margin:0;background:#fff;color:#111}header{position:sticky;top:0;height:150px;background:#eee}p{margin:0}
.pale{color:#bbb}.tag{text-transform:uppercase}.big{color:#a00}.card p{color:#333}.wide{width:700px}
.btn{display:block;width:90px;background:#111;color:#fff;padding:14px}
@media(prefers-color-scheme:dark){body{background:#111;color:#eee}.card p{color:#ccc}}""", "missing()")
    for kind in ("HARD TO READ", "NAME IN CAPITALS", "STYLE LOST", "NO SPACE BETWEEN", "PAGE WIDER", "BAR TOO HIGH",
                 "TITLE UNDER THE BAR", "ERROR IN THE SCRIPT"):
        assert text.count(kind) == 1, (kind, text)
    assert '".big" sets color: ' in text and '".card p"' in text      # from a file its sheets are closed to the page
    wide = next(line for line in text.splitlines() if "700px on 390px" in line)
    assert "phone" in wide and "computer" not in wide


def test_a_clean_page_has_nothing_to_fix(tmp_path):
    text = see(tmp_path, '<main><h1>Title</h1><p>Some words to read.</p><a class="go" href="#x">Start here</a><div class="g">' + "<i></i>" * 30 + "</div></main>",
               "body{background:#fff;color:#111}.go{display:inline-block;padding:14px 20px;background:#111;color:#fff}.g{margin-top:20px}i{display:inline-block;width:9px;height:9px;background:#333}")
    assert "nothing to fix" in text.splitlines()[0]
    assert "and 29 more like it" in text


def test_what_is_not_a_page_is_said(tmp_path):
    done = subprocess.run([sys.executable, "-I", look.__file__, str(tmp_path / "no.html")], capture_output=True, text=True)
    assert done.returncode and "There is no file" in done.stderr
