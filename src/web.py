"""A minimal responsive browser interface, served only on loopback."""
from __future__ import annotations

from html import escape
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

from src.answer import Answer, Assistant, MAX_QUESTION

EXAMPLES = (
    "A job missed its schedule. How can I verify whether the Snowflake task is suspended?",
    "Why does a SELECT from my stream leave its offset unchanged?",
    "How can I validate a staged CSV without loading it?",
    "What is the difference between provisioning and overload queue times?",
)

STYLES = """
:root { color-scheme: light; --navy:#102a43; --ink:#17324a; --muted:#52697d; --accent:#006d84;
 --line:#d6e3ee; --wash:#edf7fa; --surface:#fff; font-family:system-ui,-apple-system,sans-serif; }
* { box-sizing:border-box; }
body { margin:0; background:linear-gradient(155deg,#ddf3f8 0,#f6f9fc 35%,#f6f9fc 100%); color:var(--ink); }
main { max-width:1080px; margin:auto; padding:3.5rem 1.25rem; }
header { padding:0 0 2rem; }
h1 { font-size:clamp(1.9rem,4.6vw,3.25rem); line-height:1.08; color:var(--navy); margin:0 0 .75rem;
 letter-spacing:-.045em; }
h2 { font-size:1.10rem; line-height:1.3; margin:0 0 .85rem; }
p { margin:.4rem 0 .85rem; color:var(--muted); line-height:1.52; }
.workspace { display:grid; grid-template-columns:minmax(0,1fr) minmax(235px,285px); gap:1rem; align-items:start; }
.panel { border-radius:1rem; border:1px solid var(--line); padding:1.35rem; background:var(--surface);
 box-shadow:0 8px 26px #1b4e6720; }
label { display:block; font-weight:650; margin-bottom:.45rem; }
textarea,select,button { font:inherit; }
textarea { width:100%; resize:vertical; padding:.8rem; border:1px solid #a7bed2; border-radius:.55rem; color:var(--ink);
 background:#fbfdff; min-height:7rem; }
select { color:var(--ink); padding:.55rem; border:1px solid #a7bed2; border-radius:.55rem; background:white; }
.control { display:flex; justify-content:space-between; align-items:end; gap:1rem; margin-top:1rem; flex-wrap:wrap; }
button { cursor:pointer; padding:.64rem .95rem; font-weight:700; border:0; border-radius:.55rem; color:white; background:#075e72; }
button:hover { background:#034655; }
button:focus-visible,a:focus-visible,textarea:focus-visible,select:focus-visible,summary:focus-visible {
 outline:3px solid #0a7d99; outline-offset:3px; }
.answers { margin-top:1rem; }
.answer-box { background:var(--wash); border:1px solid var(--line); border-left:4px solid var(--accent);
 border-radius:.65rem; padding:1rem; overflow-wrap:anywhere; }
.answer-box:empty { display:none; }
.entry { color:var(--ink); margin:.5rem 0 1rem; }
.entry:last-child { margin-bottom:0; }
a { color:#005e75; text-underline-offset:2px; }
.sources { padding-left:1.25rem; line-height:1.45; }
.sources li { margin:.35rem 0; }
.examples { padding:0; margin:0; list-style:none; }
.examples li+li { border-top:1px solid var(--line); }
.examples button { background:transparent; color:var(--accent); padding:.65rem 0; font-weight:550; text-align:left; width:100%; }
.examples button:hover { color:#003b4b; text-decoration:underline; }
small { color:var(--muted); overflow-wrap:anywhere; }
summary { color:var(--accent); cursor:pointer; font-weight:600; }
details { margin-top:1rem; }
blockquote { padding-left:.7rem; margin:.7rem 0; border-left:2px solid var(--line); color:var(--muted); }
@media (max-width:760px) { main { padding-top:2rem; } .workspace { grid-template-columns:1fr; } }
"""


def render_answer(result: Answer | None, error: str = "") -> str:
    if error:
        return f'<section class="answers answer-box" role="alert">{escape(error)}</section>'
    if result is None:
        return ""
    points = "".join(
        f'<p class="entry">{escape(point.text)} <a href="#source-{escape(point.source)}">[{i}]</a></p>'
        for point in result.points
        for i, source in enumerate(result.sources, 1)
        if point.source == source.id
    )
    sources = "".join(
        f'<li id="source-{escape(source.id)}"><a href="{escape(source.url)}" rel="noreferrer">'
        f'{escape(source.title)}</a></li>'
        for source in result.sources
    )
    sources = f'<h2 style="margin-top:1rem">Sources</h2><ol class="sources">{sources}</ol>' if sources else ""
    candidates = "".join(
        f'<li>{escape(hit.chunk.title)} <small>(BM25 {hit.keyword:.2f}'
        f'{f", cosine {hit.dense:.3f}" if result.retrieval == "hybrid" else ""})</small></li>'
        for hit in result.candidates
    )
    details = f'<details><summary>Retrieval details</summary><ol class="sources">{candidates}</ol></details>' if candidates else ""
    model = f" · {escape(result.model)}" if result.model else ""
    return f"""
    <section class="answers" aria-label="Answer">
      <h2>{"Answer" if result.status == "answered" else "More evidence needed"}</h2>
      <div class="answer-box"><p>{escape(result.message)}</p>{points}</div>
      {sources}
      <small>{escape(result.orchestration)} · {escape(result.mode.replace("_", " "))}{model}
        · {result.elapsed_ms:.1f} ms</small>
      {details}
    </section>"""


def page(assistant: Assistant, question: str = "", method: str = "hybrid",
         result: Answer | None = None, error: str = "") -> bytes:
    choices = "".join(
        f'<option value="{value}"{" selected" if value == method else ""}>{label}</option>'
        for value, label in (("hybrid", "Hybrid"), ("keyword", "Keyword baseline"))
    )
    examples = "".join(
        f'<li><form method="post" action="/"><input type="hidden" name="method" value="{escape(method)}">'
        f'<button name="question" value="{escape(example)}">{escape(example)}</button></form></li>'
        for example in EXAMPLES
    )
    date = str(assistant.index.metadata["reviewed_on"])
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Snowflake DataOps Knowledge Assistant</title><style>{STYLES}</style></head>
<body><main><header><h1>Snowflake DataOps<br>Knowledge Assistant</h1>
<p>Ask about task runs, streams, file loads, or warehouse performance.</p></header>
<div class="workspace"><div class="panel">
<form method="post" action="/">
<label for="question">Troubleshooting question</label>
<textarea id="question" name="question" placeholder="What are you investigating?" maxlength="{MAX_QUESTION}" required>{escape(question)}</textarea>
<div class="control"><div><label for="method">Retrieval</label><select id="method" name="method">{choices}</select></div>
<button type="submit">Find guidance</button></div></form>
{render_answer(result, error)}
</div><aside class="panel"><h2>Try a question</h2><ul class="examples">{examples}</ul>
<small>Corpus reviewed {escape(date)}. Sources are public Snowflake documentation.</small></aside></div>
</main></body></html>""".encode()


def serve(assistant: Assistant, port: int) -> None:
    class Handler(BaseHTTPRequestHandler):
        def handle(self) -> None:
            self.connection.settimeout(10)
            super().handle()

        def accept_request(self) -> bool:
            host = self.headers.get("Host", "")
            allowed = {f"127.0.0.1:{self.server.server_port}", f"localhost:{self.server.server_port}"}
            if host not in allowed:
                self.send_error(400, "Invalid Host")
                return False
            if self.headers.get("Origin", f"http://{host}") != f"http://{host}":
                self.send_error(403)
                return False
            if urlsplit(self.path).path != "/":
                self.send_error(404)
                return False
            return True

        def respond(self, body: bytes, status: int = 200) -> None:
            self.send_response(status)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", "default-src 'none'; style-src 'unsafe-inline'; form-action 'self'; base-uri 'none'; frame-ancestors 'none'")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.accept_request():
                self.respond(page(assistant))

        def do_POST(self) -> None:
            if not self.accept_request():
                return
            if self.headers.get_content_type() != "application/x-www-form-urlencoded":
                self.send_error(415)
                return
            try:
                length = int(self.headers.get("Content-Length", ""))
                if not 1 <= length <= 13_000:
                    raise ValueError("Invalid request size.")
                fields = parse_qs(self.rfile.read(length).decode(), max_num_fields=8)
                question = fields.get("question", [""])[0]
                method = fields.get("method", ["hybrid"])[0]
                result = assistant.answer(question, method)
            except ValueError as error:
                self.respond(page(assistant, error=str(error)), 400)
            else:
                self.respond(page(assistant, question, method, result))

        def log_message(self, *_args) -> None:
            return

    if not 0 <= port <= 65535:
        raise ValueError("Port must be 0–65535.")
    with ThreadingHTTPServer(("127.0.0.1", port), Handler) as httpd:
        print(f"Open http://127.0.0.1:{httpd.server_port}/", flush=True)
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            pass
