"""Look of the demo: a dark, terminal-style theme. No search or answer logic here."""

import gradio as gr

HEADER = """
<div id="hero">
  <div class="dots"><i></i><i></i><i></i><span>rag://retrieval-console</span></div>
  <h1><span class="prompt">&gt;</span> RAG Retrieval Console<span class="cursor">_</span></h1>
  <p>Ask a question. A router picks the search method, a local Qwen model answers from what
  it finds, and you see the evidence.</p>
  <pre>query ─▶ [ BM25 | dense ] ─▶ router ─▶ top-5 passages ─▶ qwen ─▶ cited answer</pre>
  <div class="chips">
    <span>corpus <b>15,000 passages</b></span>
    <span>encoder <b>MiniLM-L6</b></span>
    <span>router nDCG@10 <b>0.880</b></span>
    <span>inference <b>100% local</b></span>
  </div>
</div>
"""

CSS = """
:root, .dark {
  --bg: #0a0e14; --panel: #111722; --line: #223044; --text: #d6e2f0; --dim: #7d8da3;
  --green: #3ddc97; --cyan: #5ccfe6;
  --body-background-fill: var(--bg); --body-text-color: var(--text);
  --body-text-color-subdued: var(--dim); --block-background-fill: var(--panel);
  --block-border-color: var(--line); --block-label-background-fill: var(--panel);
  --block-label-text-color: var(--cyan); --block-title-text-color: var(--cyan);
  --input-background-fill: #0d131c; --input-border-color: var(--line);
  --input-placeholder-color: var(--dim); --border-color-primary: var(--line);
  --background-fill-primary: var(--panel); --background-fill-secondary: var(--bg);
  --checkbox-background-color: #0d131c; --checkbox-label-background-fill: #0d131c;
  --checkbox-label-background-fill-hover: #172131;
  --checkbox-label-background-fill-selected: #123528; --checkbox-label-text-color: var(--text);
  --checkbox-label-text-color-selected: var(--green);
  --checkbox-background-color-selected: var(--green);
  --button-primary-background-fill: var(--green);
  --button-primary-background-fill-hover: #62e8ae; --button-primary-text-color: #06120c;
  --button-secondary-background-fill: #172131; --button-secondary-text-color: var(--text);
  --table-even-background-fill: var(--panel); --table-odd-background-fill: var(--bg);
}
body, .gradio-container { background: var(--bg) !important; }
.gradio-container { max-width: 960px !important; margin: 0 auto !important; }
#hero { border: 1px solid var(--line); border-radius: 10px; background: var(--panel);
  padding: 0 22px 18px; }
#hero .dots { display: flex; gap: 6px; align-items: center; margin: 0 -22px 14px;
  padding: 9px 14px; border-bottom: 1px solid var(--line); color: var(--dim); font-size: 12px; }
#hero .dots i { width: 10px; height: 10px; border-radius: 50%; background: #ff5f57; }
#hero .dots i:nth-child(2) { background: #febc2e; }
#hero .dots i:nth-child(3) { background: #28c840; }
#hero .dots span { margin-left: 8px; }
#hero h1 { margin: 0 0 6px; font-size: 26px; color: var(--text); }
#hero .prompt, #hero .cursor { color: var(--green); }
#hero .cursor { animation: blink 1.1s steps(1) infinite; }
@keyframes blink { 50% { opacity: 0; } }
@media (prefers-reduced-motion: reduce) { #hero .cursor { animation: none; } }
#hero p { color: var(--dim); margin: 0 0 12px; }
#hero pre { background: #0d131c; color: var(--cyan); border: 1px solid var(--line);
  border-radius: 6px; padding: 10px 12px; overflow-x: auto; font-size: 12px; }
.chips { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 12px; }
.chips span { border: 1px solid var(--line); border-radius: 999px; padding: 3px 11px;
  font-size: 12px; color: var(--dim); }
.chips b { color: var(--green); font-weight: 600; }
.card { border: 1px solid var(--line); border-left: 3px solid var(--line); border-radius: 8px;
  background: var(--panel); padding: 12px 14px; margin-bottom: 10px; }
.card.cited { border-left-color: var(--green); }
.card header { display: flex; gap: 10px; align-items: baseline; margin-bottom: 6px; }
.card .num { color: var(--cyan); }
.card .title { font-weight: 700; color: var(--text); flex: 1; }
.card .tag { font-size: 11px; color: var(--green); border: 1px solid var(--green);
  border-radius: 999px; padding: 0 8px; }
.card p { color: var(--dim); margin: 0; font-size: 13px; line-height: 1.6; max-height: 7.5em;
  overflow-y: auto; }
footer { display: none !important; }
"""

THEME = gr.themes.Base(
    primary_hue="emerald",
    font=[gr.themes.GoogleFont("JetBrains Mono"), "Consolas", "monospace"],
    font_mono=[gr.themes.GoogleFont("JetBrains Mono"), "Consolas", "monospace"],
)
