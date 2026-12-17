"""
Zero-dependency Interactive Live Web Demo for Egyptian Arabizi -> Egyptian Arabic Transliteration.
Cairo University - Faculty of Engineering (Fall 2026 NLP Project, Super Awesome Team 13).

Usage:
    python demo/app.py
    python demo/app.py --port 7860 --model models/v27_full100_p7.pt
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict

sys.path.insert(0, str(Path(__file__).resolve().parent))
from inference import ArabiziTransliterator

HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Arabizi -> Egyptian Arabic | Super Awesome Team (13)</title>
<style>
  :root {
    --bg: #0b1020;
    --card: #131a2e;
    --card-2: #19223b;
    --border: #273356;
    --text: #e8eefc;
    --muted: #93a3c8;
    --accent: #4f8cff;
    --accent-2: #22d3ee;
    --good: #34d399;
    --shadow: 0 18px 50px rgba(0, 0, 0, 0.35);
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: 'Segoe UI', system-ui, -apple-system, sans-serif;
    background: radial-gradient(1200px 600px at 10% -10%, rgba(79,140,255,0.18), transparent),
                radial-gradient(900px 500px at 95% 0%, rgba(34,211,238,0.12), transparent),
                var(--bg);
    color: var(--text);
    min-height: 100vh;
  }
  .wrap { max-width: 1080px; margin: 0 auto; padding: 28px 20px 56px; }
  header {
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;
    gap: 14px; margin-bottom: 24px; padding-bottom: 18px; border-bottom: 1px solid var(--border);
  }
  .brand h1 {
    margin: 0; font-size: 1.55rem; letter-spacing: -0.02em;
    background: linear-gradient(90deg, #ffffff, #93c5fd, #67e8f9);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
  }
  .brand p { margin: 4px 0 0; color: var(--muted); font-size: 0.9rem; }
  .pill-row { display: flex; flex-wrap: wrap; gap: 8px; }
  .pill {
    background: var(--card-2); border: 1px solid var(--border); border-radius: 999px;
    padding: 6px 12px; font-size: 0.78rem; color: #cbd5f5; display: inline-flex; align-items: center; gap: 6px;
  }
  .dot { width: 8px; height: 8px; border-radius: 50%; background: var(--good); display: inline-block; }

  .samples {
    display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 18px; align-items: center;
  }
  .samples span { color: var(--muted); font-size: 0.84rem; margin-right: 4px; }
  .sample-btn {
    background: var(--card); border: 1px solid var(--border); color: var(--text);
    border-radius: 10px; padding: 7px 12px; font-size: 0.83rem; cursor: pointer;
    transition: all 0.15s ease;
  }
  .sample-btn:hover { border-color: var(--accent); background: var(--card-2); transform: translateY(-1px); }

  .grid { display: grid; grid-template-columns: 1fr 1fr; gap: 18px; }
  @media (max-width: 820px) { .grid { grid-template-columns: 1fr; } }

  .panel {
    background: var(--card); border: 1px solid var(--border); border-radius: 16px;
    padding: 18px; box-shadow: var(--shadow); display: flex; flex-direction: column; gap: 12px;
  }
  .panel-head { display: flex; justify-content: space-between; align-items: center; }
  .panel-title { font-size: 0.85rem; font-weight: 600; text-transform: uppercase; letter-spacing: 0.06em; color: var(--muted); }
  textarea {
    width: 100%; min-height: 200px; resize: vertical;
    background: #0c1224; color: var(--text); border: 1px solid var(--border); border-radius: 12px;
    padding: 14px 16px; font-size: 1.05rem; line-height: 1.6; outline: none; font-family: inherit;
  }
  textarea:focus { border-color: var(--accent); box-shadow: 0 0 0 3px rgba(79,140,255,0.18); }

  .output-box {
    min-height: 200px; background: #0c1224; border: 1px solid var(--border); border-radius: 12px;
    padding: 16px 18px; direction: rtl; text-align: right;
    font-family: 'Segoe UI', Tahoma, Arial, sans-serif; font-size: 1.35rem; line-height: 1.95;
    white-space: pre-wrap; word-break: break-word; color: #f8fafc;
  }
  .output-box.empty { color: #526288; font-size: 1rem; direction: ltr; text-align: left; }

  .controls {
    display: flex; flex-wrap: wrap; gap: 12px; align-items: center; justify-content: space-between;
    margin-top: 4px;
  }
  .opts { display: flex; flex-wrap: wrap; gap: 14px; align-items: center; font-size: 0.85rem; color: var(--muted); }
  .opts label { display: inline-flex; align-items: center; gap: 6px; cursor: pointer; }
  select {
    background: #0c1224; color: var(--text); border: 1px solid var(--border);
    border-radius: 8px; padding: 5px 8px; font-size: 0.85rem;
  }
  .btn-primary {
    background: linear-gradient(135deg, var(--accent), #2563eb); color: white; border: none;
    border-radius: 11px; padding: 11px 22px; font-size: 0.95rem; font-weight: 600; cursor: pointer;
    box-shadow: 0 8px 20px rgba(37, 99, 235, 0.35); transition: all 0.15s ease;
  }
  .btn-primary:hover { filter: brightness(1.08); transform: translateY(-1px); }
  .btn-primary:disabled { opacity: 0.6; cursor: wait; }
  .btn-ghost {
    background: transparent; border: 1px solid var(--border); color: var(--muted);
    border-radius: 8px; padding: 5px 10px; font-size: 0.78rem; cursor: pointer;
  }
  .btn-ghost:hover { color: var(--text); border-color: var(--accent); }

  .meta-bar { display: flex; gap: 14px; flex-wrap: wrap; font-size: 0.8rem; color: var(--muted); }
  .cands {
    margin-top: 18px; background: var(--card); border: 1px solid var(--border);
    border-radius: 16px; padding: 16px 18px;
  }
  .cands h3 { margin: 0 0 10px; font-size: 0.88rem; text-transform: uppercase; letter-spacing: 0.06em; color: var(--muted); }
  table { width: 100%; border-collapse: collapse; font-size: 0.9rem; }
  th, td { padding: 8px 10px; border-bottom: 1px solid #1f2a47; }
  th { text-align: left; color: var(--muted); font-weight: 600; font-size: 0.78rem; text-transform: uppercase; }
  td.ar { direction: rtl; text-align: right; font-size: 1.08rem; font-family: 'Segoe UI', Tahoma, Arial, sans-serif; }
  .badge { background: rgba(52,211,153,0.14); color: var(--good); border: 1px solid rgba(52,211,153,0.35); border-radius: 6px; padding: 2px 7px; font-size: 0.74rem; }
  footer { margin-top: 26px; text-align: center; color: #64748b; font-size: 0.8rem; }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div class="brand">
      <h1>Egyptian Arabizi &rarr; Arabic Transliterator</h1>
      <p>Cairo University NLP Project (Fall 2026) &bull; Super Awesome Team (13) &bull; 100% From-Scratch Conformer + Neural LM</p>
    </div>
    <div class="pill-row" id="model-pills">
      <span class="pill"><span class="dot"></span> Loading model info...</span>
    </div>
  </header>

  <div class="samples">
    <span>Try examples:</span>
    <button class="sample-btn" data-text="ana 3ayz aroo7 el gam3a">ana 3ayz aroo7 el gam3a</button>
    <button class="sample-btn" data-text="enta 3amel eh?">enta 3amel eh?</button>
    <button class="sample-btn" data-text="ana mesh fahm el mawdoo3">ana mesh fahm el mawdoo3</button>
    <button class="sample-btn" data-text="momken tesa3edny?">momken tesa3edny?</button>
    <button class="sample-btn" data-text="E7na shaghaleen 3ala mashroo3 NLP fel gam3a w weselna le 2.122% CER! Ya rab negeeb a7san daraga.">Full Paragraph + Digits</button>
    <button class="sample-btn" data-text="El 7okooma el masreya a3lanet en nesbet el nemow weslet 5.4% fe 2026 ma3 tatweer khadamat el AI.">Formal MSA + Acronyms</button>
  </div>

  <div class="grid">
    <div class="panel">
      <div class="panel-head">
        <span class="panel-title">Arabizi / Franco-Arabic Input</span>
        <button class="btn-ghost" id="clear-btn">Clear</button>
      </div>
      <textarea id="input-text" placeholder="Type or paste Egyptian Arabizi here (e.g., ana 3ayz aroo7 el gam3a)...">ana 3ayz aroo7 el gam3a</textarea>
      <div class="controls">
        <div class="opts">
          <label>Beam
            <select id="beam-width">
              <option value="1">Greedy (k=1)</option>
              <option value="4" selected>Beam k=4</option>
              <option value="6">Beam k=6</option>
            </select>
          </label>
          <label><input type="checkbox" id="use-lm" checked /> Neural LM Rerank (PPL 49.4)</label>
          <label><input type="checkbox" id="use-indic" checked /> Arabic Digits (٠-٩ / ٪)</label>
        </div>
        <button class="btn-primary" id="run-btn">Transliterate &rarr;</button>
      </div>
    </div>

    <div class="panel">
      <div class="panel-head">
        <span class="panel-title">Egyptian Arabic Output (RTL)</span>
        <button class="btn-ghost" id="copy-btn">Copy Arabic</button>
      </div>
      <div class="output-box empty" id="output-box">Press "Transliterate" or Ctrl+Enter to translate...</div>
      <div class="meta-bar" id="meta-bar">
        <span>Latency: &mdash;</span>
        <span>Chunks: &mdash;</span>
      </div>
    </div>
  </div>

  <div class="cands" id="cands-card" style="display:none;">
    <h3>Top-k Beam Candidates &amp; Paragraph-Aware Neural LM Reranking</h3>
    <table>
      <thead><tr><th>Rank</th><th>Combined</th><th>Seq2Seq Beam</th><th>LM NLL</th><th style="text-align:right;">Arabic Hypothesis</th></tr></thead>
      <tbody id="cands-body"></tbody>
    </table>
  </div>

  <footer>
    Zero external data &bull; Zero pretrained weights &bull; Trained strictly on competition dataset.csv (542,947 pairs)
  </footer>
</div>

<script>
const inputEl = document.getElementById('input-text');
const outputEl = document.getElementById('output-box');
const metaEl = document.getElementById('meta-bar');
const runBtn = document.getElementById('run-btn');
const candsCard = document.getElementById('cands-card');
const candsBody = document.getElementById('cands-body');

async function loadInfo() {
  try {
    const r = await fetch('/api/info');
    const d = await r.json();
    const pills = [
      `<span class="pill"><span class="dot"></span> ${d.model_file} (${d.params_m}M)</span>`,
      `<span class="pill">CaseDoc214: ${d.casedoc_conditioning ? 'ON' : 'OFF'}</span>`,
      `<span class="pill">LM Reranker: ${d.lm_reranker_loaded ? 'PPL 49.39' : 'OFF'}</span>`,
      `<span class="pill">Device: ${d.device.toUpperCase()}</span>`
    ];
    document.getElementById('model-pills').innerHTML = pills.join('');
  } catch (e) {}
}

async function runTransliterate() {
  const text = inputEl.value.trim();
  if (!text) return;
  runBtn.disabled = true;
  runBtn.textContent = 'Transliterating...';
  try {
    const r = await fetch('/api/transliterate', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({
        text,
        beam_width: parseInt(document.getElementById('beam-width').value, 10),
        use_lm_rerank: document.getElementById('use-lm').checked,
        use_indic: document.getElementById('use-indic').checked
      })
    });
    const d = await r.json();
    if (d.error) throw new Error(d.error);
    outputEl.classList.remove('empty');
    outputEl.textContent = d.output || '';
    metaEl.innerHTML = `<span>Latency: <b>${d.latency_ms} ms</b></span><span>Chunks: <b>${d.chunks}</b></span><span>Characters: <b>${(d.output || '').length}</b></span>`;
    if (d.candidates && d.candidates.length > 0) {
      candsCard.style.display = 'block';
      candsBody.innerHTML = d.candidates.map((c, i) => `
        <tr>
          <td>${i === 0 ? '<span class="badge">#1 Selected</span>' : '#' + (i + 1)}</td>
          <td>${c.combined_score}</td>
          <td>${c.beam_score}</td>
          <td>${c.lm_nll !== null ? c.lm_nll : '&mdash;'}</td>
          <td class="ar">${c.text.replace(/</g, '&lt;')}</td>
        </tr>
      `).join('');
    } else {
      candsCard.style.display = 'none';
    }
  } catch (err) {
    outputEl.classList.add('empty');
    outputEl.textContent = 'Error: ' + err.message;
  } finally {
    runBtn.disabled = false;
    runBtn.textContent = 'Transliterate \u2192';
  }
}

document.querySelectorAll('.sample-btn').forEach(btn => {
  btn.addEventListener('click', () => {
    inputEl.value = btn.dataset.text;
    runTransliterate();
  });
});
document.getElementById('clear-btn').addEventListener('click', () => {
  inputEl.value = '';
  outputEl.classList.add('empty');
  outputEl.textContent = 'Cleared.';
  candsCard.style.display = 'none';
});
document.getElementById('copy-btn').addEventListener('click', async () => {
  if (!outputEl.classList.contains('empty')) {
    await navigator.clipboard.writeText(outputEl.textContent);
    const btn = document.getElementById('copy-btn');
    btn.textContent = 'Copied!';
    setTimeout(() => btn.textContent = 'Copy Arabic', 1200);
  }
});
runBtn.addEventListener('click', runTransliterate);
inputEl.addEventListener('keydown', (e) => {
  if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') runTransliterate();
});

loadInfo().then(runTransliterate);
</script>
</body>
</html>
"""


def make_handler(engine: ArabiziTransliterator):
    class DemoHandler(BaseHTTPRequestHandler):
        def _send_json(self, payload: Dict[str, Any], code: int = 200) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path in ("/", "/index.html"):
                raw = HTML_PAGE.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
            elif self.path == "/api/info":
                self._send_json(engine.info())
            else:
                self.send_error(404)

        def do_POST(self) -> None:
            if self.path != "/api/transliterate":
                self.send_error(404)
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                res = engine.transliterate(
                    text=str(body.get("text", "")),
                    beam_width=int(body.get("beam_width", 4)),
                    use_lm_rerank=bool(body.get("use_lm_rerank", True)),
                    use_indic=bool(body.get("use_indic", True)),
                )
                self._send_json(res)
            except Exception as exc:
                self._send_json({"error": str(exc)}, code=500)

        def log_message(self, format: str, *args: Any) -> None:
            return

    return DemoHandler


def main() -> None:
    parser = argparse.ArgumentParser(description="Egyptian Arabizi -> Arabic Live Demo Server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--model", default=None, help="Path to .pt checkpoint (defaults to best available)")
    parser.add_argument("--lm", default=None, help="Path to Phase-2 Causal LM .pt checkpoint")
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()

    print("Loading Arabizi -> Egyptian Arabic Conformer model...", flush=True)
    engine = ArabiziTransliterator(model_path=args.model, lm_path=args.lm)
    print("Ready:", json.dumps(engine.info(), ensure_ascii=False), flush=True)

    url = f"http://{args.host}:{args.port}"
    server = ThreadingHTTPServer((args.host, args.port), make_handler(engine))
    print(f"Live Demo running at {url}  (Press Ctrl+C to stop)", flush=True)
    if not args.no_browser:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down demo server.")
        server.server_close()


if __name__ == "__main__":
    main()
