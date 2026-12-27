"""Gradio demo: ask a question and see the answer, its evidence, the routing choice and timing."""

import html
import urllib.error

import gradio as gr

from rag.config import load_config
from rag.pipeline import METHODS, Pipeline
from rag.schema import Chunk

NAMES = {"bm25": "BM25 (matching words)", "dense": "Dense (similar meaning)", "hybrid": "Hybrid"}
EXAMPLES = [
    "who wrote the declaration of independence",
    "when was the first star wars movie released",
    "what is the best pizza place in Greenwich",
]


def show_evidence(chunks: list[Chunk], cited: list[int]) -> str:
    # Passages are escaped, so any HTML inside them is shown as plain text.
    blocks = []
    for i, chunk in enumerate(chunks, start=1):
        label = " (cited)" if i in cited else ""
        blocks.append(
            f"<p><b>[{i}] {html.escape(chunk.title)}{label}</b><br>{html.escape(chunk.text)}</p>"
        )
    return "".join(blocks)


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

    with gr.Blocks(title="RAG retrieval demo") as app:
        gr.Markdown(
            "# RAG retrieval demo\n"
            "Answers questions from 15,000 Wikipedia passages, using a local Qwen model."
        )
        question = gr.Textbox(label="Question", max_length=300)
        method = gr.Radio(list(METHODS), value="router", label="Search method")
        button = gr.Button("Ask", variant="primary")
        reply = gr.Textbox(label="Answer", lines=3)
        with gr.Row():
            route = gr.Textbox(label="Search used")
            timing = gr.Textbox(label="Time taken")
        gr.Markdown("### Evidence")
        evidence = gr.HTML()
        gr.Examples(EXAMPLES, inputs=question)

        outputs = [reply, route, timing, evidence]
        button.click(answer, [question, method], outputs, api_name="ask")
        question.submit(answer, [question, method], outputs, api_name=False)
    return app


if __name__ == "__main__":
    build_app(Pipeline.load(load_config())).launch()
