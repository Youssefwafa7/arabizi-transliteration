"""
Optional Gradio / Hugging Face Spaces wrapper for the Egyptian Arabizi -> Arabic Live Demo.
Usage:
    pip install gradio torch sentencepiece numpy
    python demo/gradio_app.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gradio as gr
from inference import ArabiziTransliterator

ENGINE = ArabiziTransliterator()


def run_demo(text: str, beam_width: int, use_lm: bool, use_indic: bool):
    res = ENGINE.transliterate(text, beam_width=int(beam_width), use_lm_rerank=use_lm, use_indic=use_indic)
    rows = [[i + 1, c["combined_score"], c["beam_score"], c["lm_nll"], c["text"]] for i, c in enumerate(res["candidates"])]
    meta = f"Model: {ENGINE.model_path.name} ({ENGINE.params_m:.1f}M) | Latency: {res['latency_ms']} ms | Chunks: {res['chunks']}"
    return res["output"], meta, rows


with gr.Blocks(title="Egyptian Arabizi -> Arabic | Super Awesome Team (13)") as demo:
    gr.Markdown("# Egyptian Arabizi -> Egyptian Arabic Transliterator\nCairo University Fall 2026 NLP Project — **Super Awesome Team (13)** (100% from-scratch Conformer + Neural LM)")
    with gr.Row():
        inp = gr.Textbox(label="Arabizi Input", lines=4, value="ana 3ayz aroo7 el gam3a")
        out = gr.Textbox(label="Egyptian Arabic Output (RTL)", lines=4, rtl=True)
    with gr.Row():
        beam = gr.Slider(1, 6, value=4, step=1, label="Beam Width")
        use_lm = gr.Checkbox(value=True, label="Neural LM Reranking (PPL 49.39)")
        use_indic = gr.Checkbox(value=True, label="Eastern-Arabic Digits (٠-٩ / ٪)")
        btn = gr.Button("Transliterate", variant="primary")
    meta = gr.Markdown()
    table = gr.Dataframe(headers=["Rank", "Combined", "Beam Score", "LM NLL", "Candidate"], label="Top-k Beam Candidates")
    gr.Examples(
        examples=[
            ["ana 3ayz aroo7 el gam3a", 4, True, True],
            ["enta 3amel eh?", 4, True, True],
            ["ana mesh fahm el mawdoo3", 4, True, True],
            ["momken tesa3edny?", 4, True, True],
            ["E7na shaghaleen 3ala mashroo3 NLP fel gam3a w weselna le 2.122% CER! Ya rab negeeb a7san daraga.", 4, True, True],
        ],
        inputs=[inp, beam, use_lm, use_indic],
    )
    btn.click(run_demo, [inp, beam, use_lm, use_indic], [out, meta, table])

if __name__ == "__main__":
    demo.launch()
