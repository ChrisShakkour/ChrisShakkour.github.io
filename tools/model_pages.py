"""Write llms/<model>.html: diagram, sizes, features (imported by build_llms.py).

The header and footer are copied from llms/index.html so every page stays alike.
"""
import hashlib
import re
from pathlib import Path

from arch_cards import make, mask_figure, models, pipeline
from code_models import SPECS, build
from diffusion_models import SPECS as DIFFUSION
from block_models import SPECS as BLOCK
from layer_maps import figures as layer_figures
import head_figures
import compare
from dense_models import SPECS as DENSE
from moe_models import SPECS as MOE
from ssm_models import SPECS as SSM

LLMS = Path(__file__).resolve().parent.parent / "llms"

# The text of each model page, laid out like the site's project write-ups.
PAGE = {
    "qwen3-8b": dict(
        kind="Autoregressive", pillar="ar", developer="Alibaba", size="8B, dense",
        links=[("paper", "https://arxiv.org/abs/2505.09388"), ("code", "https://github.com/QwenLM/Qwen3"),
               ("weights", "https://huggingface.co/Qwen/Qwen3-8B")],
        abstract="Qwen3 is Alibaba's open-weight model family, with dense models from 0.6B to 32B parameters "
                 "that can answer with or without a thinking phase. This page describes the 8B model. It is "
                 "autoregressive: it predicts one token from the tokens so far, appends it and repeats, caching "
                 "the keys and values of earlier tokens so that each step only computes the new one.",
        features=[
            ("Grouped-query attention", "32 query heads share 8 key and value heads, which makes the KV cache "
                                        "four times smaller than with 32."),
            ("QK-Norm", "RMSNorm is applied to each head's queries and keys to keep attention scores stable."),
            ("SwiGLU feed-forward", "A gated layer widens each token from 4,096 to 12,288 and projects it back."),
            ("Pre-normalisation", "All 36 layers normalise before each sub-layer, and the linear layers have "
                                  "no bias terms."),
        ],
        caption="Qwen3-8B, read from the bottom up. The middle block repeats 36 times, and the window magnifies its attention step. L is the number of tokens "
                "in the sequence. Matrix sizes are written input &times; output, from the model's configuration and code.",
        params={
            "Model": [
                ("Released", "April 2025"), ("License", "Apache 2.0"), ("Total parameters", "8,190,735,360"),
                ("Weight precision", "BF16"), ("Languages", "100+"),
            ],
            "Context and tokens": [
                ("Context length", "32,768 tokens natively, 131,072 with YaRN"),
                ("max_position_embeddings in config", "40,960"), ("Vocabulary", "151,936"),
                ("Tokenizer", "Qwen2Tokenizer"), ("End-of-turn token", "&lt;|im_end|&gt; (ID 151645)"),
                ("Padding token", "&lt;|endoftext|&gt; (ID 151643)"),
            ],
            "Network": [
                ("Layers", "36"), ("Embedding dimension (hidden size)", "4,096"),
                ("Embedding matrix", "151,936 &times; 4,096"), ("Query heads", "32"), ("Key and value heads", "8"),
                ("Head width", "128"), ("Feed-forward inner width", "12,288"), ("Activation", "SiLU, gated (SwiGLU)"),
                ("Normalisation", "RMSNorm, &epsilon; = 1e-6"), ("Position encoding", "RoPE, &theta; = 1,000,000"),
                ("Attention bias", "none"), ("Sliding window", "not used"), ("Tied embeddings", "no"),
            ],
            "Where the weights are": [
                ("Token embedding", "622,329,856"), ("Output layer", "622,329,856"),
                ("Attention, per layer", "41,943,296"), ("Feed-forward, per layer", "150,994,944"),
                ("One layer, with its norms", "192,946,432"), ("All 36 layers", "6,946,071,552"),
            ],
            "Default sampling": [("Temperature", "0.6"), ("Top-k", "20"), ("Top-p", "0.95")],
        }),
    "llada-8b": dict(
        kind="Diffusion", pillar="diffusion", developer="GSAI-ML", size="8B, dense",
        links=[("paper", "https://arxiv.org/abs/2502.09992"), ("code", "https://github.com/ML-GSAI/LLaDA"),
               ("base weights", "https://huggingface.co/GSAI-ML/LLaDA-8B-Base"),
               ("instruct weights", "https://huggingface.co/GSAI-ML/LLaDA-8B-Instruct")],
        abstract="LLaDA is a diffusion language model trained from scratch. It starts from a sequence in which the "
                 "answer is all [MASK] tokens and fills them in over several denoising steps, predicting every "
                 "position at once and keeping the predictions it is most confident about. Its layers look much "
                 "like those of an autoregressive model, but attention runs in both directions.",
        features=[
            ("Bidirectional attention", "There is no causal mask, so every position sees every other position."),
            ("Masked diffusion", "Training hides a random share of the tokens and asks the model to recover them. "
                                 "Generation repeats this, unmasking more tokens at each step."),
            ("In-place predictions", "Each output row predicts the token at its own position, not the next one."),
            ("Full multi-head attention", "32 key and value heads serve 32 query heads, so the key and value "
                                          "matrices are as wide as the query matrix."),
        ],
        caption="LLaDA-8B, read from the bottom up. The middle block repeats 32 times, and the window magnifies its "
                "attention step. L is the number of tokens in the sequence. Matrix sizes are written "
                "input &times; output, from the model's configuration and code.",
        params={
            "Model": [
                ("Released", "February 2025"), ("License", "MIT"), ("Total parameters", "8,015,581,184"),
                ("Weight precision", "BF16"), ("Pretraining", "2.3 trillion tokens, from scratch"),
                ("Instruction tuning", "4.5 million pairs"),
            ],
            "Context and tokens": [
                ("Maximum sequence length", "4,096"), ("Vocabulary", "126,464"), ("Mask token", "[MASK] (ID 126,336)"),
                ("End-of-text and padding token", "&lt;|endoftext|&gt; (ID 126,081)"),
            ],
            "Network": [
                ("Layers", "32"), ("Embedding dimension (hidden size)", "4,096"),
                ("Embedding matrix", "126,464 &times; 4,096"), ("Query heads", "32"), ("Key and value heads", "32"),
                ("Head width", "128"), ("Feed-forward inner width", "12,288"), ("Activation", "SiLU, gated (SwiGLU)"),
                ("Normalisation", "RMSNorm, &epsilon; = 1e-5"), ("Position encoding", "RoPE, &theta; = 500,000"),
                ("Bias terms", "none"), ("Tied embeddings", "no"),
            ],
            "Where the weights are": [
                ("Token embedding", "517,996,544"), ("Output layer", "517,996,544"),
                ("Attention, per layer", "67,108,864"), ("Feed-forward, per layer", "150,994,944"),
                ("One layer, with its norms", "218,112,000"), ("All 32 layers", "6,979,584,000"),
            ],
            "Default generation, official script": [
                ("Denoising steps", "128"), ("Generated length", "128 tokens"), ("Block length", "128"),
                ("Temperature", "0"), ("Classifier-free guidance", "0"), ("Remasking", "low confidence"),
            ],
        }),
}

for _key, _spec in SPECS.items():
    models[_key], PAGE[_key] = build(_spec)
for _key, _spec in {**DIFFUSION, **BLOCK, **DENSE, **MOE, **SSM}.items():
    models[_key], PAGE[_key] = _spec["build"]()


def stamp(html):
    """Version the LLM assets by content, so browsers fetch the new copy after an update."""
    for ref, path in (("../assets/css/llms.css", LLMS.parent / "assets" / "css" / "llms.css"),
                      ("../assets/js/llms.js", LLMS.parent / "assets" / "js" / "llms.js"),
                      ("data.js", LLMS / "data.js")):
        v = hashlib.sha1(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()[:8]
        html = re.sub(rf'"{re.escape(ref)}(\?v=\w+)?"', f'"{ref}?v={v}"', html)
    return html


def write_page(key):
    m = models[key]
    m["id"] = key
    shell = (LLMS / "index.html").read_text(encoding="utf-8")
    head = shell[:shell.index('  <main id="main"')]
    # a changed stylesheet gets a new address, so a cached old one is never paired with new markup
    head = stamp(head)
    foot = shell[shell.index('  <footer class="site-footer"'):]
    head = head.replace("<title>LLMs ·", f"<title>{m['name']} ·")
    head = re.sub(r'(<meta name="description" content=")[^"]*',
                  rf"\g<1>{m['name']}: architecture diagram, matrix sizes and key features.", head)
    foot = re.sub(r'\s*<script src="(data\.js|\.\./assets/js/llms\.js)(\?v=\w+)?" defer></script>', "", foot)

    page = PAGE[key]
    links = "".join(f'<li><a href="{url}" target="_blank" rel="noopener">{label}</a></li>'
                    for label, url in page["links"])
    features = "\n".join(f"          <li><strong>{h}.</strong> {text}</li>" for h, text in page["features"])
    sizes = "\n".join(f"          <dt>{'Embedding · ' if title[0].isdigit() and '→' not in title else ''}{title}</dt>"
                      + "".join(f"<dd>{s}</dd>" for s in subs)
                      for _, _, title, *subs in reversed(m["notes"]))
    image = ""
    if m.get("image"):
        sizes = "\n".join(f"          <dt>{head}</dt>" + "".join(f"<dd>{s}</dd>" for s in lines)
                          for _, _, _, head, *lines in m["image"]) + "\n" + sizes
        image = (f'''
        <figure class="wide">
          <div class="frame ll-diagram">{pipeline(key, m["image"], m["name"] + " image path")}</div>
          <figcaption>{page["image_caption"]}</figcaption>
        </figure>''')
    if m.get("mask"):
        own_mask = key != "diffusiongemma-26b"    # its two grids come with the layer map
        sizes += "\n" + "\n".join(f"          <dt>{head}</dt>" + "".join(f"<dd>{s}</dd>" for s in lines)
                                  for head, *lines in m["mask"]["notes"])
        image += '' if not own_mask else f'''
        <figure class="wide">
          <div class="frame ll-diagram">{mask_figure(m["mask"], m["name"] + " attention mask and decoding")}</div>
          <figcaption>{page["mask_caption"]}</figcaption>
        </figure>'''
    maps, map_words = layer_figures(key, m["name"], page["pillar"], m)
    counts, count_words = head_figures.figures(key, m["name"], page["pillar"], m.get("facts") or head_figures.BY_HAND[key])
    image = maps + counts + image
    sizes += "\n" + map_words + "\n" + count_words
    params = "\n".join(
        f'        <table class="ll-params">\n          <caption>{group}</caption>\n          <tbody>\n'
        + "".join(f'            <tr><th scope="row">{k}</th><td>{v}</td></tr>\n' for k, v in rows)
        + "          </tbody>\n        </table>"
        for group, rows in page["params"].items())
    # the site's figure frame replaces the diagram's own background panel
    svg = re.sub(r'<rect x="6" y="8" width="1520"[^>]*/>', "", make(m), count=1)
    main = f'''  <main id="main" class="measure">
    <article>
      <header class="front ll-front">
        <a class="back" href="index.html#{page["pillar"]}">← LLMs</a>
        <p class="kicker">{page["kind"]} model</p>
        <h1 id="title">{m["name"]}</h1>
        <dl class="article-meta">
          <dt>Developer</dt><dd>{page["developer"]}</dd>
          <dt>Size</dt><dd>{page["size"]}</dd>
        </dl>
        <ul class="links">{links}</ul>
        <div class="abstract">
          <p><span class="abstract-label">Overview</span> {page["abstract"]}</p>
        </div>
      </header>

      <section class="section" aria-labelledby="s-arch">
        <h2 id="s-arch">Architecture</h2>
        <figure class="wide ll-zoomfig">
          <div class="frame ll-diagram">{svg}</div>
          <figcaption>{page["caption"]}</figcaption>
        </figure>{image}
        <dl class="ll-sizes">
{sizes}
        </dl>
      </section>
{compare.section(key, m["name"], PAGE)}
      <section class="section" aria-labelledby="s-features">
        <h2 id="s-features">Features</h2>
        <ol class="ll-features">
{features}
        </ol>
      </section>

      <section class="section" aria-labelledby="s-params">
        <h2 id="s-params">Parameters</h2>
{params}
      </section>
    </article>
  </main>

'''
    (LLMS / f"{key}.html").write_text(head + main + foot, encoding="utf-8", newline="\n")
