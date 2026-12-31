"""What a web page looks like, in words, for a model that cannot see images.

    python3 ssd_kv/look.py PAGE_OR_URL [--full]

Opens the page in a hidden Chrome, on a computer and on a phone, light and
dark, and reports what an eye would notice: text hard to read, things that
touch, overlap or stick out, styles written and then lost to another rule,
broken or stretched pictures, errors in the console. Then an outline of what
is where. Standard library only, no network of its own, a profile thrown away
at the end. It measures: whether the page is beautiful it cannot tell.

Written after Qwen4 made a site it could not see and spent twenty minutes
looking for the text of the page inside a PDF (results/sito-31dec/)."""
import json
import os
import re
import select
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

VIEWS = (("computer light", 1280, 900, "light"), ("computer dark", 1280, 900, "dark"),
         ("phone light", 390, 844, "light"), ("phone dark", 390, 844, "dark"))
CHROMES = ("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
           "/Applications/Chromium.app/Contents/MacOS/Chromium",
           "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
           "/Applications/Brave Browser.app/Contents/MacOS/Brave Browser")

SCRIPT = r"""(() => {
// Not innerWidth: on a phone it grows with a page that is too wide.
const WIDTH = SIZE[0], HEIGHT = SIZE[1], phone = WIDTH < 600, found = [], say = (kind, text) => found.push([kind, text]);
const cut = (s, n = 48) => (s = s.replace(/\s+/g, " ").trim()).length > n ? s.slice(0, n) + "…" : s;
const name = e => { const c = [...e.classList].slice(0, 2).map(x => "." + x).join("");
  return "<" + e.localName + (e.id ? "#" + e.id : "") + c + ">" };
const label = e => { const t = cut(e.innerText || e.getAttribute("aria-label") || "", 36); return name(e) + (t ? ` "${t}"` : "") };
const shown = e => { const r = e.getBoundingClientRect(), s = getComputedStyle(e);
  return r.width > 1 && r.height > 1 && s.visibility !== "hidden" && +s.opacity > .05 && r.right > 0 && r.bottom + scrollY > 0 };
const pen = Object.assign(document.createElement("canvas"), {width: 1, height: 1}).getContext("2d", {willReadFrequently: true});
const rgba = c => { pen.clearRect(0, 0, 1, 1); pen.fillStyle = "#000"; pen.fillStyle = c; pen.fillRect(0, 0, 1, 1);
  const d = pen.getImageData(0, 0, 1, 1).data; return [d[0], d[1], d[2], d[3] / 255] };
const over = (a, b) => [0, 1, 2].map(i => a[i] * a[3] + b[i] * (1 - a[3])).concat(1);
const light = c => { const [r, g, b] = c.map(v => (v /= 255) <= .03928 ? v / 12.92 : ((v + .055) / 1.055) ** 2.4); return .2126 * r + .7152 * g + .0722 * b };
const ratio = (a, b) => { a = light(a); b = light(b); return (Math.max(a, b) + .05) / (Math.min(a, b) + .05) };
const hex = c => "#" + c.slice(0, 3).map(v => Math.round(v).toString(16).padStart(2, "0")).join("");
const base = rgba(getComputedStyle(document.documentElement).colorScheme.includes("dark") && matchMedia("(prefers-color-scheme: dark)").matches ? "#121212" : "#fff");
const behind = e => { const layers = []; for (let n = e; n; n = n.parentElement) { const s = getComputedStyle(n);
    if (s.backgroundImage !== "none" && /url|gradient/.test(s.backgroundImage) && n !== document.body) return null;
    const c = rgba(s.backgroundColor); if (c[3] > 0) layers.push(c); if (c[3] === 1) break }
  return layers.reverse().reduce((under, c) => over(c, under), base) };
const all = [...document.body.querySelectorAll("*")].filter(e => !["SCRIPT", "STYLE", "TEMPLATE", "NOSCRIPT"].includes(e.tagName) && shown(e));
const texts = all.filter(e => [...e.childNodes].some(n => n.nodeType === 3 && n.data.trim()));
const words = e => { const r = document.createRange(); r.selectNodeContents(e); return r.getBoundingClientRect() };

for (const e of texts) {
  const s = getComputedStyle(e), svg = e instanceof SVGElement, bg = behind(svg ? e.ownerSVGElement.parentElement : e), size = parseFloat(s.fontSize);
  if (bg) { const big = size >= 24 || size >= 18.6 && +s.fontWeight >= 700, r = ratio(over(rgba(svg ? s.fill : s.color), bg), bg);
    if (r < (big ? 3 : 4.5)) say("hard to read", `${label(e)}: ${hex(over(rgba(svg ? s.fill : s.color), bg))} on ${hex(bg)}, contrast ${r.toFixed(1)}, needs ${big ? 3 : 4.5}`) }
  if (!svg && size < 12) say("tiny text", `${label(e)}: ${size}px`);
  if (s.textTransform === "uppercase" && /[a-z0-9]+\.[a-z]{2,}/.test(e.textContent)) say("name in capitals", `${name(e)} shows "${cut(e.textContent)}" in capitals: a name or address in it loses its own spelling`);
  if (!svg && e.scrollWidth > e.clientWidth + 2 && ["hidden", "clip"].includes(s.overflowX)) say("text cut off", label(e));
}
if (document.documentElement.scrollWidth > WIDTH + 1) {
  const wide = all.filter(e => e.getBoundingClientRect().right > WIDTH + 1).slice(-3).map(label).join(", ");
  say("page wider than the screen", `${document.documentElement.scrollWidth}px on ${WIDTH}px: ${wide}`) }
const leaves = texts.filter(e => !(e instanceof SVGElement) && !texts.some(o => o !== e && e.contains(o))).slice(0, 400).map(e => [e, words(e)]);
const fixed = e => { for (let n = e; n && n !== document.body; n = n.parentElement) if (/fixed|sticky|absolute/.test(getComputedStyle(n).position)) return true };
for (let i = 0; i < leaves.length; i++) for (let j = i + 1; j < leaves.length; j++) {
  const [a, p] = leaves[i], [b, q] = leaves[j]; if (fixed(a) || fixed(b)) continue;
  const w = Math.min(p.right, q.right) - Math.max(p.left, q.left), h = Math.min(p.bottom, q.bottom) - Math.max(p.top, q.top);
  if (w > 6 && h > 6) say("text over text", `${label(a)} and ${label(b)}`) }
const boxed = e => { const s = getComputedStyle(e); return rgba(s.backgroundColor)[3] > 0 || parseFloat(s.borderTopWidth) > 0 };
const small = e => e.getBoundingClientRect().height < 90;
for (const e of all) { if (e instanceof SVGElement) continue;
  const next = e.nextElementSibling; if (!next || !all.includes(next) || !e.innerText?.trim() || !next.innerText?.trim()) continue;
  const lone = n => boxed(n) ? n : n.children.length && [...n.children].every(c => boxed(c) && small(c)) ? n.children[0] : null;
  if ([e, next].some(n => n.matches("header,nav,main,section,footer,aside"))) continue;
  const a = lone(e), b = lone(next); if (!!a === !!b || !(small(a || b))) continue;
  const p = a || words(e), q = b || words(next), r = p.getBoundingClientRect ? p.getBoundingClientRect() : p, t = q.getBoundingClientRect ? q.getBoundingClientRect() : q;
  const gap = t.top - r.bottom; if (gap > -2 && gap < 7 && Math.min(r.right, t.right) - Math.max(r.left, t.left) > 8)
    say("no space between", `${label(e)} and ${label(next)}: ${Math.max(0, Math.round(gap))}px`) }
for (const e of all.filter(e => e.matches("a[href],button,input,select,summary,[role=button]"))) {
  const r = e.getBoundingClientRect(), inline = e.parentElement.matches("p,li,span,td") && e.parentElement.innerText.trim().length > e.innerText.trim().length + 3;
  if (phone && !inline && r.height < 40) say("hard to touch", `${label(e)}: ${Math.round(r.height)}px high, 44 is comfortable`);
  if (!(e.innerText || e.value || e.getAttribute("aria-label") || e.title || e.querySelector("img[alt]:not([alt=''])") || e.labels?.length)) say("no name", `${name(e)} says nothing to a screen reader`) }
const bar = all.find(e => /fixed|sticky/.test(getComputedStyle(e).position) && e.getBoundingClientRect().top < 5 && e.getBoundingClientRect().width > WIDTH * .8);
if (bar) { const h = bar.getBoundingClientRect().height; if (h > HEIGHT * .13) say("bar too high", `${name(bar)} stays on screen and takes ${Math.round(h)}px of ${HEIGHT}`);
  const pad = parseFloat(getComputedStyle(document.documentElement).scrollPaddingTop) || 0;
  const hidden = [...new Set([...document.querySelectorAll('a[href^="#"]')].map(a => a.hash.length > 1 && document.getElementById(decodeURIComponent(a.hash.slice(1)))))].filter(t => { if (!t || bar.contains(t) || !t.offsetHeight) return;
    const head = t.matches("h1,h2,h3") ? t : t.querySelector("h1,h2,h3") || t; return head.getBoundingClientRect().top - t.getBoundingClientRect().top + pad + (parseFloat(getComputedStyle(t).scrollMarginTop) || 0) < h && t.getBoundingClientRect().top + scrollY > h });
  if (hidden.length) say("title under the bar", `links to ${hidden.map(t => "#" + t.id).join(", ")} stop with the title hidden behind ${name(bar)}`) }
for (const i of all.filter(e => e.localName === "img")) { if (i.complete && !i.naturalWidth && !/svg/.test(i.currentSrc)) say("broken picture", i.getAttribute("src"));
  else if (i.naturalWidth && getComputedStyle(i).objectFit === "fill") { const k = i.width / i.height / (i.naturalWidth / i.naturalHeight); if (Math.abs(k - 1) > .04) say("stretched picture", `${i.getAttribute("src")}: ${Math.round((k - 1) * 100)}% too wide`) }
  if (!i.hasAttribute("alt")) say("no description", `<img src="${i.getAttribute("src")}"> has no alt`) }

// A class asks for something and a rule for a bare tag wins: nearly always a mistake.
const rules = []; const walk = list => { for (const r of list) { if (r.selectorText && r.style) for (const s of r.selectorText.split(/,(?![^(]*\))/)) rules.push([s.trim(), r.style]); else if (r.cssRules && (!r.media || matchMedia(r.media.mediaText).matches)) walk(r.cssRules) } };
// A page opened from the disk may not read its own style sheets: they come from outside.
for (const s of document.styleSheets) try { walk(s.cssRules) } catch { const text = SHEETS[s.href]; if (text) try { const c = new CSSStyleSheet(); c.replaceSync(text); walk(c.cssRules) } catch {} }
const weight = s => { s = s.replace(/::[\w-]+/g, " e"); const n = r => (s.match(r) || []).length; return n(/#[\w-]+/g) * 1e4 + n(/\.[\w-]+|\[|:(?!:)[\w-]+/g) * 100 + n(/(^|[\s>+~])[a-z][\w-]*/g) };
const last = s => s.split(/[\s>+~]+/).pop(), told = new Set();
for (const [s, style] of rules) { if (!/^\.[\w-]+$/.test(s)) continue; let e; try { e = document.querySelector(s) } catch {} if (!e) continue;
  for (const [o, other] of rules) { if (o === s || !/^[a-z][a-z0-9]*$/.test(last(o)) || weight(o) <= weight(s)) continue; try { if (!e.matches(o)) continue } catch { continue }
    const lost = ["color", "background-color", "font-size", "font-weight", "margin-top", "margin-bottom", "text-align"].filter(k => { const a = style.getPropertyValue(k), b = other.getPropertyValue(k); return a && b && a !== b });
    const key = s + o; if (lost.length && !told.has(key)) { told.add(key); say("style lost", `"${s}" sets ${lost.map(k => k + ": " + style.getPropertyValue(k)).join("; ")}, but "${o}" is more specific and wins on ${label(e)}`) } } }

const outline = [], put = (e, depth) => { const r = e.getBoundingClientRect(), s = getComputedStyle(e);
  const kids = [...e.children].filter(c => all.includes(c)), row = kids.length > 1 && kids.filter(c => Math.abs(c.getBoundingClientRect().top - kids[0].getBoundingClientRect().top) < 8).length;
  let t = `${"  ".repeat(depth)}${name(e)} y ${Math.round(r.top + scrollY)}, ${Math.round(r.width)}×${Math.round(r.height)}`;
  if (row > 1) t += `, ${row} side by side`; const c = rgba(s.backgroundColor); if (c[3] > 0) t += `, background ${hex(c)}`;
  if (texts.includes(e)) t += `, ${parseFloat(s.fontSize)}px ${s.fontWeight} ${hex(rgba(s.color))} "${cut(e.innerText || e.textContent, 60)}"`;
  outline.push(t); if (!(e instanceof SVGElement)) for (const k of kids) if (!(texts.includes(e) && getComputedStyle(k).display === "inline")) put(k, depth + 1) };
for (const e of document.body.children) if (all.includes(e)) put(e, 0);
const fonts = {}, colors = {}; for (const e of texts) { const s = getComputedStyle(e), n = e.textContent.trim().length; fonts[s.fontSize] = (fonts[s.fontSize] || 0) + n; const c = hex(rgba(s.color)); colors[c] = (colors[c] || 0) + n }
const top = o => Object.entries(o).sort((a, b) => b[1] - a[1]).slice(0, 8).map(x => x[0]).join(", ");
const cards = all.filter(e => boxed(e) && parseFloat(getComputedStyle(e).borderTopLeftRadius) >= 6 && !small(e)).length;
// What makes a page look like all the others. Not faults: a question to ask.
const common = [], title = document.querySelector("h1"), tops = title && title.getBoundingClientRect().top;
if (title && texts.some(e => { const q = e.getBoundingClientRect(); return boxed(e) && parseFloat(getComputedStyle(e).borderTopLeftRadius) >= q.height / 2 && q.bottom <= tops && q.bottom > tops - 80 })) common.push("a pill-shaped label above the main title");
const rows = new Set(); for (const e of all) { const k = [...e.children].filter(c => all.includes(c) && boxed(c) && !small(c)); if (k.length > 2 && k.every(c => Math.abs(c.getBoundingClientRect().top - k[0].getBoundingClientRect().top) < 8) && new Set(k.map(c => Math.round(c.getBoundingClientRect().width))).size === 1) rows.add(e) }
if (rows.size) common.push(`${rows.size} row${rows.size > 1 ? "s" : ""} of equal cards: ${[...rows].map(e => name(e.parentElement) + " " + name(e)).slice(0, 4).join(", ")}`);
if (all.some(e => /radial-gradient|linear-gradient/.test(getComputedStyle(e).backgroundImage) && e.getBoundingClientRect().height > 300)) common.push("a large faded gradient as decoration");
const drawn = all.filter(e => e.matches("img,svg,canvas,video,figure") && e.getBoundingClientRect().width > 240 && e.getBoundingClientRect().height > 120);
if (!drawn.length) common.push("no picture or drawing larger than a logo: nothing shows the idea, the words must do it all");
return JSON.stringify({found, common, outline, height: document.documentElement.scrollHeight, title: document.title, fonts: top(fonts), colors: top(colors), cards, pictures: all.filter(e => e.matches("img,svg,canvas,video") && !e.parentElement.closest("svg")).length, background: hex(behind(document.body) || base)});
})()"""


class Chrome:
    """Chrome through its own pipe (file descriptors 3 and 4): no port, no library."""

    def __init__(self, path):
        self.folder = tempfile.mkdtemp(prefix="orion-look-")
        read, self.write = os.pipe()
        self.read, write = os.pipe()
        # The child wants them as 3 and 4, wherever they are now.
        shell = f'exec "$0" "$@" 3<&{read} 4>&{write}'
        self.process = subprocess.Popen(
            ["/bin/sh", "-c", shell, path, "--headless=new", "--remote-debugging-pipe", "--no-first-run", "--hide-scrollbars",
             "--disable-background-networking", "--disable-sync", "--mute-audio", f"--user-data-dir={self.folder}", "about:blank"],
            pass_fds=(read, write), stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        os.close(read), os.close(write)
        self.count, self.rest, self.events = 0, b"", []

    def next(self, until):
        while b"\0" not in self.rest:
            left = until - time.monotonic()
            if left <= 0 or not select.select([self.read], [], [], left)[0]:
                raise TimeoutError("Chrome did not answer in time")
            data = os.read(self.read, 1 << 16)
            if not data:
                raise RuntimeError("Chrome closed")
            self.rest += data
        message, self.rest = self.rest.split(b"\0", 1)
        return json.loads(message)

    def call(self, method, session=None, seconds=20, **params):
        self.count += 1
        os.write(self.write, json.dumps(dict(id=self.count, method=method, params=params,
                                             **({"sessionId": session} if session else {}))).encode() + b"\0")
        until = time.monotonic() + seconds
        while True:
            m = self.next(until)
            if m.get("id") == self.count:
                if "error" in m:
                    raise RuntimeError(m["error"].get("message", method))
                return m["result"]
            self.events.append(m)

    def close(self):
        self.process.terminate()
        try:
            self.process.wait(5)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()
        os.close(self.read), os.close(self.write)
        shutil.rmtree(self.folder, ignore_errors=True)


def look(chrome, url, width, height, scheme):
    target = chrome.call("Target.createTarget", url="about:blank")["targetId"]
    s = chrome.call("Target.attachToTarget", targetId=target, flatten=True)["sessionId"]
    for domain in ("Page", "Runtime", "Log", "Network", "DOM", "CSS"):
        chrome.call(domain + ".enable", s)
    chrome.call("Emulation.setDeviceMetricsOverride", s, width=width, height=height, deviceScaleFactor=1, mobile=width < 600)
    chrome.call("Emulation.setEmulatedMedia", s, features=[dict(name="prefers-color-scheme", value=scheme),
                                                          dict(name="prefers-reduced-motion", value="reduce")])
    chrome.events.clear()
    error = chrome.call("Page.navigate", s, url=url).get("errorText")
    if error:
        raise RuntimeError(f"{url}: {error}")
    until = time.monotonic() + 15
    while not any(e.get("method") == "Page.loadEventFired" for e in chrome.events):
        try:
            chrome.events.append(chrome.next(until))
        except TimeoutError:
            break                       # look at what there is
    chrome.call("Runtime.evaluate", s, awaitPromise=True, expression=(
        "Promise.race([document.fonts.ready, new Promise(r => setTimeout(r, 2000))]).then(() => new Promise(r => setTimeout(r, 400)))"))
    sheets = {}
    for h in [e["params"]["header"] for e in chrome.events if e.get("method") == "CSS.styleSheetAdded"]:
        if h.get("sourceURL"):
            sheets[h["sourceURL"]] = chrome.call("CSS.getStyleSheetText", s, styleSheetId=h["styleSheetId"])["text"]
    answer = chrome.call("Runtime.evaluate", s, returnByValue=True, expression=SCRIPT.replace(
        "(() => {", f"(() => {{ const SIZE = [{width}, {height}], SHEETS = {json.dumps(sheets)};", 1))
    if "exceptionDetails" in answer:
        raise RuntimeError(json.dumps(answer["exceptionDetails"])[:600])
    page = json.loads(answer["result"]["value"])
    for e in chrome.events:
        p = e.get("params", {})
        if e.get("method") == "Runtime.exceptionThrown":
            d = p["exceptionDetails"]
            page["found"].append(["error in the script", (d.get("exception", {}).get("description") or d.get("text", ""))[:300]])
        elif e.get("method") == "Log.entryAdded" and p["entry"]["level"] == "error" and "favicon.ico" not in p["entry"].get("url", ""):
            page["found"].append(["error in the console", f'{p["entry"]["text"]} {p["entry"].get("url", "")}'[:300]])
    chrome.call("Target.closeTarget", targetId=target)
    return page


def report(pages, full=False):
    out, seen = [], {}
    for view, page in pages.items():
        for kind, text in page["found"]:
            seen.setdefault((kind, text), []).append(view)
    first = next(iter(pages.values()))
    kinds = {}
    for (kind, text), views in seen.items():
        kinds.setdefault(kind, []).append((text, "" if len(views) == len(pages) else " [" + ", ".join(dict.fromkeys(views)) + "]"))
    out.append(f'"{first["title"]}": ' + (f"{len(seen)} things to fix" if seen else "nothing to fix among the things measured"))
    for kind, items in kinds.items():
        out.append(f"\n{kind.upper()} ({len(items)})")
        out += [f"- {text}{where}" for text, where in items[:8]]
        if len(items) > 8:
            out.append(f"- and {len(items) - 8} more of the same kind")
    if len(first["common"]) > 1:
        out.append("\nLOOKS LIKE MANY OTHER PAGES (not faults: is each of these the best choice for this subject?)")
        out += [f"- {text}" for text in first["common"]]
    out.append("\nHOW IT LOOKS")
    for view, p in pages.items():
        out.append(f"- {view}: {p['height']}px long, background {p['background']}, text colors {p['colors']}")
    out.append(f"- text sizes: {first['fonts']}. Boxes with rounded corners: {first['cards']}. Pictures and drawings: {first['pictures']}")
    lines, plain = [], None
    for line in first["outline"]:       # thirty equal boxes are one line
        same = re.sub(r"\.[\w-]+|\d+|#\w+", "", line)
        if same == plain and '"' not in line:
            again += 1
            continue
        if plain and again:
            lines[-1] += f", and {again} more like it"
        lines.append(line)
        plain, again = same, 0
    if plain and again:
        lines[-1] += f", and {again} more like it"
    keep = len(lines) if full else 70
    out.append("\nWHERE THINGS ARE (computer)")
    out += lines[:keep] + ([f"… {len(lines) - keep} more lines with --full"] if len(lines) > keep else [])
    out.append("\nThis measures the page. It cannot say whether the page is beautiful or original: "
               "tell the user that you have not seen it.")
    return "\n".join(out)


def main(args):
    pages = [a for a in args if not a.startswith("--")]
    if len(pages) != 1 or set(args) - set(pages) - {"--full"}:
        sys.exit("Use: python3 look.py PAGE.html | http://… [--full]")
    url = pages[0]
    if "://" not in url:
        path = Path(url).expanduser().resolve()
        if path.is_dir():
            path /= "index.html"
        if not path.is_file():
            sys.exit(f"There is no file {path}")
        url = path.as_uri()
    path = next((p for p in (os.environ.get("ORION_CHROME"), *CHROMES) if p and os.access(p, os.X_OK)), None) or \
        next(filter(None, map(shutil.which, ("google-chrome", "chromium"))), None)
    if not path:
        sys.exit("Chrome, Chromium, Edge or Brave is needed to look at a page")
    chrome = Chrome(path)
    try:
        print(report({view: look(chrome, url, *size) for view, *size in VIEWS}, "--full" in args))
    except (RuntimeError, TimeoutError, OSError) as error:
        sys.exit(f"The page could not be examined: {error}")
    finally:
        chrome.close()


if __name__ == "__main__":
    main(sys.argv[1:])
