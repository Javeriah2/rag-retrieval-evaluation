"""Gradio demo: ask a question and see the answer, its evidence, the routing choice and timing."""

import html
import urllib.error

import gradio as gr

from rag.config import load_config
from rag.pipeline import METHODS, Pipeline
from rag.schema import Chunk
from ui import CSS, HEADER, THEME

NAMES = {"bm25": "BM25 (matching words)", "dense": "Dense (similar meaning)", "hybrid": "Hybrid"}
EXAMPLES = [
    "who wrote the declaration of independence",
    "when was the first star wars movie released",
    "what is the best pizza place in Greenwich",
]


def show_evidence(chunks: list[Chunk], cited: list[int]) -> str:
    # Passages are escaped, so any HTML inside them is shown as plain text.
    cards = []
    for i, chunk in enumerate(chunks, start=1):
        is_cited = i in cited
        cards.append(
            f'<div class="card{" cited" if is_cited else ""}"><header>'
            f'<span class="num">[{i}]</span>'
            f'<span class="title">{html.escape(chunk.title)}</span>'
            f"{'<span class="tag">cited</span>' if is_cited else ''}"
            f"</header><p>{html.escape(chunk.text)}</p></div>"
        )
    return "".join(cards)


def build_app(pipeline: Pipeline) -> gr.Blocks:
    def answer(question: str, method: str):
        question = question.strip()
        if not question:
            raise gr.Error("Type a question first.")
        try:
            response = pipeline.ask(question, method)
        except urllib.error.URLError as error:
            raise gr.Error("Could not get an answer from Ollama. Is it running?") from error

        found, reply = response.retrieved, response.answer
        text = reply.text
        if reply.invalid:
            text += f"\n\nWarning: cites passages that do not exist: {reply.invalid}"
        chosen_by = "Router chose" if method == "router" else "You chose"
        timing = f"Search {found.seconds:.2f} s, answer {response.generation_seconds:.1f} s"
        return (
            text,
            f"{chosen_by}: {NAMES[found.method]}",
            timing,
            show_evidence(found.chunks, reply.cited),
        )

    with gr.Blocks(title="RAG Retrieval Console") as app:
        gr.HTML(HEADER)
        question = gr.Textbox(
            label="$ query", placeholder="ask something, then press Enter", max_length=300
        )
        method = gr.Radio(list(METHODS), value="router", label="--search-method")
        button = gr.Button("run query ⏎", variant="primary")
        gr.Examples(EXAMPLES, inputs=question, label="try one")
        reply = gr.Textbox(label="stdout · answer", lines=3)
        with gr.Row():
            route = gr.Textbox(label="route")
            timing = gr.Textbox(label="latency")
        gr.Markdown("### // retrieved evidence")
        evidence = gr.HTML()

        outputs = [reply, route, timing, evidence]
        button.click(answer, [question, method], outputs, api_name="ask")
        question.submit(answer, [question, method], outputs, api_name=False)
    return app


if __name__ == "__main__":
    build_app(Pipeline.load(load_config())).launch(theme=THEME, css=CSS)
