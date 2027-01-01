"""The "Compared with" table on diffusion pages that started from an autoregressive model.

Shapes, dates and licenses are read from both pages' parameter tables, so the two columns cannot drift
from the pages. Only how each model attends and generates is written here.
"""

# Llama-2 has no page of its own; DiffuLLaMA keeps every shape of the 7B model.
LLAMA2 = {"Model": [("Released", "July 2023"), ("License", "Llama 2 Community License"),
                    ("Total parameters", "6,738,415,616")],
          "Network": [("max_position_embeddings in config", "4,096"), ("Vocabulary", "32,000"), ("Layers", "32"),
                      ("Embedding dimension (hidden size)", "4,096"), ("Query heads", "32"),
                      ("Key and value heads", "32"), ("Head width", "128"), ("Feed-forward inner width", "11,008"),
                      ("Position encoding", "RoPE, &theta; = 10,000"), ("Bias terms", "none")]}

# how the autoregressive model works, unless an entry says otherwise
BASE = ("One new token per pass", "Itself and earlier tokens", "The next token", "Cached, and added to")

SHIFTED = "The next token, as in the base"
OWN = "Its own token"
REBUILT = "Rebuilt at every step"
FINISHED = "Cached for finished blocks"


def _full(steps=""):
    return (f"Masks filled over {steps}denoising steps", "Every token, both ways", SHIFTED, REBUILT)


def _block(size, predicts=OWN):
    return (f"Blocks of {size}, filled from masks", "Its whole block and every earlier one", predicts, FINISHED)


def _entry(base, name, how):
    return dict(base=base, name=name, how=how)


COMPARE = {
    "diffucoder-7b": _entry("qwen2-5-coder-7b", "Qwen2.5-Coder-7B", _full("512 ")),
    "dream-7b": _entry("qwen2-5-7b", "Qwen2.5-7B", _full("512 ")),
    "dream-coder-7b": _entry("qwen2-5-coder-7b", "Qwen2.5-Coder-7B", _full()),
    "diffullama-7b": _entry(None, "Llama-2-7B", _full("64 ")),
    "rnd1-base": _entry("qwen3-30b", "Qwen3-30B-A3B", _full("256 ")),
    "dimple-7b": _entry("qwen2-5-7b", "Qwen2.5-7B", _full("512 ")),
    "sdar-8b": _entry("qwen3-8b", "Qwen3-8B", _block(4)),
    "sdar-30b": _entry("qwen3-30b", "Qwen3-30B-A3B", _block(4)),
    "trado-8b": _entry("qwen3-8b", "Qwen3-8B", _block(4)),
    "stable-diffcoder-8b": _entry("seed-coder-8b", "Seed-Coder-8B", _block(4)),
    "fast-dllm-v2-7b": _entry("qwen2-5-7b", "Qwen2.5-7B", _block(32, SHIFTED)),
    "llada2-mini": _entry("ling-mini-2", "Ling-mini-2.0", _block(32)[:3] + ("Can be cached for finished blocks",)),
    "wedlm-8b": _entry("qwen3-8b", "Qwen3-8B", (
        "Masks filled inside a sliding window", "Earlier tokens, after filled ones are moved first",
        OWN, "Cached for settled tokens")),
    "diffusiongemma-26b": _entry("gemma-4-26b", "Gemma 4 26B-A4B", (
        "A canvas of 256 random tokens, refined", "Prompt: as in the base. Canvas: prompt and whole canvas",
        OWN, "Prompt cached, canvas rebuilt")),
}

HOW = ("Generates", "A token attends to", "Each row predicts", "Keys and values")

# row label -> the names it has in the pages' parameter tables
SHAPES = (
    ("Parameters", ("Total parameters",)),
    ("Layers", ("Layers",)),
    ("Hidden size", ("Embedding dimension (hidden size)", "Hidden size")),
    ("Vocabulary", ("Vocabulary",)),
    ("Query heads", ("Query heads",)),
    ("Key and value heads", ("Key and value heads",)),
    ("Head width", ("Head width",)),
    ("Feed-forward width", ("Feed-forward inner width",)),
    ("Experts per layer", ("Experts per layer",)),
    ("Experts per token", ("Experts used per token",)),
    ("Expert width", ("Expert inner width",)),
    ("Position encoding", ("Position encoding",)),
    ("Projection biases", ("Bias terms", "Attention bias")),
)
OTHER = (
    ("Context in config", ("max_position_embeddings in config", "max_position_embeddings in the Dream backbone",
                           "Maximum sequence length", "Context length")),
    ("Mask token", ("Mask token",)),
    ("Released", ("Released", "On Hugging Face since")),
    ("License", ("License",)),
)


def _params(page):
    found = {}
    for rows in page.values():
        for k, v in rows:
            found.setdefault(k, v)    # the language model comes first; an image encoder repeats some names
    return found


def _find(params, names):
    return next((params[n] for n in names if n in params), None)


def _adjust(key, mine, base):
    """The few pages whose tables word the same fact differently."""
    if key == "diffusiongemma-26b":
        mine["Total parameters"] = "25,823,781,228"    # with its image encoder, as the base is counted
        mine["Experts per layer"], mine["Experts used per token"] = "128", "8"
        mine["Expert inner width"] = base["Expert inner width"]
        mine["Key and value heads"] = base["Key and value heads"] = "8 in sliding layers, 2 in full"
        mine["Query heads"] = base["Query heads"]
        mine["Context length"] = base["Context length"] = "262,144"
        mine["Vocabulary"] = base["Vocabulary"]
    if key in ("llada2-mini", "stable-diffcoder-8b"):
        base.setdefault("max_position_embeddings in config", base["Context length"].split(";")[0])


NOTES = {
    "dimple-7b": "The language model has the base's 7,615,616,512 parameters; the rest is the image encoder and "
                 "its projector.",
    "diffusiongemma-26b": "Both totals include the image encoder. The extra 17.8M is the self-conditioning "
                          "network.",
    "trado-8b": 'TraDo is reached through <a href="sdar-8b.html">SDAR-8B</a>, which was converted from Qwen3-8B.',
    "dimple-7b-via": 'Dimple is reached through <a href="dream-7b.html">Dream-7B</a>.',
}


def section(key, name, pages):
    """The section's HTML, or "" for a page with no autoregressive starting point."""
    c = COMPARE.get(key)
    if not c:
        return ""
    base = _params(pages[c["base"]]["params"] if c["base"] else LLAMA2)
    mine = _params(pages[key]["params"])
    _adjust(key, mine, base)
    base_cell = f'<a href="{c["base"]}.html">{c["name"]}</a>' if c["base"] else c["name"]

    rows = [(label, b, m) for label, b, m in zip(HOW, BASE, c["how"])]
    same = []
    for label, names in SHAPES:
        b, m = _find(base, names), _find(mine, names)
        if b is None or m is None:
            continue
        if b == m:
            same.append((label, m))
        else:
            rows.append((label, b, m))
    for label, names in OTHER:
        b, m = _find(base, names), _find(mine, names)
        if label == "Mask token":
            b = "none"
        if b is None or m is None or b == m:
            continue
        rows.append((label, b, m))

    body = "".join(f'            <tr><th scope="row">{label}</th><td>{b}</td><td>{m}</td></tr>\n'
                   for label, b, m in rows)
    alike = " &middot; ".join(f"{label.lower()} {value}" for label, value in same)
    note = " ".join(NOTES[k] for k in (key, key + "-via") if k in NOTES)
    return f'''
      <section class="section" aria-labelledby="s-cmp">
        <h2 id="s-cmp">Compared with {c["name"]}</h2>
        <div class="ll-scroll">
        <table class="ll-compare">
          <thead><tr><td></td><th scope="col">{base_cell}<span>autoregressive</span></th><th scope="col">{name}<span>diffusion</span></th></tr></thead>
          <tbody>
{body}          </tbody>
        </table>
        </div>
        <p class="ll-same"><strong>Same in both:</strong> {alike}.{" " + note if note else ""}</p>
      </section>
'''
