"""Write llms/<model>.html: diagram, sizes, features (imported by build_llms.py).

The header and footer are copied from llms/index.html so every page stays alike.
"""
import re
from pathlib import Path

from arch_cards import make, models

LLMS = Path(__file__).resolve().parent.parent / "llms"

# The plain-language introduction on each model page.
ABOUT = {
    "qwen3-8b": [
        "Qwen3 is Alibaba's open-weight model family. Its dense models come in 0.6B, 1.7B, 4B, 8B, 14B and "
        "32B sizes and can answer with or without a thinking phase. This page covers the 8B model.",
        "It is autoregressive: it reads the tokens so far, predicts the next one, appends it and repeats. "
        "The keys and values of earlier tokens are cached, so each step only computes the new token.",
    ],
}


def write_page(key):
    m = models[key]
    m["id"] = key
    shell = (LLMS / "index.html").read_text(encoding="utf-8")
    head = shell[:shell.index('  <main id="main"')]
    foot = shell[shell.index('  <footer class="site-footer"'):]
    head = head.replace("<title>LLMs ·", f"<title>{m['name']} ·")
    head = re.sub(r'(<meta name="description" content=")[^"]*',
                  rf"\g<1>{m['name']}: architecture diagram, matrix sizes and key features.", head)
    foot = re.sub(r'\s*<script src="(data\.js|\.\./assets/js/llms\.js)" defer></script>', "", foot)

    points = "\n".join(f'          <li style="border-color:{c}"><strong>{h}:</strong> {a} {b}</li>'
                       for c, h, a, b in m["points"])
    sizes = "\n".join(f"        <dt>{'Embedding · ' if y > 900 else ''}{title}</dt>" + "".join(f"<dd>{s}</dd>" for s in subs)
                      for y, _, title, *subs in reversed(m["notes"]))
    why = re.sub(r"<(/?)tspan[^>]*>", r"<\1strong>", " ".join(m["why"]))
    about = "\n".join(f"      <p>{p}</p>" for p in ABOUT[key])
    pillar = "ar"
    meta = re.sub(r"arXiv:([\d.]+)", r'<a href="https://arxiv.org/abs/\1">\g<0></a>', m["meta"])
    main = f'''  <main id="main" class="ll">
    <p class="ll-back"><a href="index.html#{pillar}">← All models</a></p>
    <article class="ll-card">
      <div class="ll-diagram">{make(m)}</div>
      <div class="ll-info">
        <p class="ll-kicker">{m["kicker"]}</p>
        <h1>{m["name"]}</h1>
        <p class="ll-meta">{meta}</p>
        <div class="ll-about">
{about}
        </div>
        <ol>
{points}
        </ol>
        <p class="ll-why"><b>Why study it:</b> {why}</p>
        <dl class="ll-sizes">
{sizes}
        </dl>
      </div>
    </article>
  </main>

'''
    (LLMS / f"{key}.html").write_text(head + main + foot, encoding="utf-8", newline="\n")
