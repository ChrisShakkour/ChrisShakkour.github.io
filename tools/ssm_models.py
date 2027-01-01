"""The state-space, linear-RNN and hybrid models.

Their layers are not the transformer's, so the layer and the window that opens it are drawn here. Sizes are from
each model's config, modeling code and weight-file headers, and every total is checked at build time.
"""
from arch_cards import BLUE, BOX, GREY
from code_models import code, n, paper, weights
import head_figures

NAVY = "#1e2a3b"


def _pen(o, marker):
    def t(x, y, s, size=16, w=400, fill=NAVY, a="middle", mono=False):
        c = ' class="m"' if mono else ""
        o.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{w}" fill="{fill}" text-anchor="{a}"{c}>{s}</text>')

    def rect(x, y, w, h, fill, stroke, r=10, sw=2):
        o.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>')

    def path(d, col="#334155", head=True, dash=None, cls=""):
        end = f' marker-end="url(#{marker}-{"b" if col == BLUE else "a"})"' if head else ""
        ds = f' stroke-dasharray="{dash}"' if dash else ""
        o.append(f'<path d="{d}" fill="none" stroke="{col}" stroke-width="2.2"{ds}{end}{cls}/>')

    def box(cx, y, w, h, k, title, sub=None, fs=16):
        rect(cx - w / 2, y, w, h, *BOX[k])
        if sub:
            t(cx, y + h / 2 - 3, title, fs, 700)
            t(cx, y + h / 2 + 17, sub, 12.5, 600, "#1e40af", mono=True)
        else:
            t(cx, y + h / 2 + 6, title, fs, 700)

    return t, rect, path, box


def _markers(marker):
    mk = lambda i, c: (f'<marker id="{marker}-{i}" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" '
                       f'orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="{c}"/></marker>')
    return f'<defs>{mk("a", "#334155")}{mk("b", BLUE)}</defs>'


def window(marker, spec):
    """The mixer, opened up and read from the bottom up: a main lane of steps, and a gate beside it.

    spec: title, source (the first box), steps (bottom to top, each (colour, title, sub)), gate (label of the side
    lane, which leaves the first box and multiplies in after the step numbered `join`), loop (the step that keeps
    state) and foot.
    """
    if spec.get("draw"):
        return spec["draw"](marker)
    o = []
    t, rect, path, box = _pen(o, marker)
    steps, join, loop = spec["steps"], spec["join"], spec["loop"]
    bypass = spec.get("bypass")    # a value that leaves the first box and skips the steps below `into`
    carry = spec.get("carry")    # the output of step carry[0], also read by the later steps carry[1]
    narrow = bypass or carry
    main, side, w, h, gap = (228, 56, 260, 52, 22) if narrow else (262, 62, 300, 52, 22)
    levels = []
    rows = len(steps) + 1    # one extra row for the product with the gate
    height = 66 + (len(steps) + 1) * (h + gap) + 30 + 56
    top = 396
    rect(2, top, 436, height, "#eef2f7", BOX["attn"][1], 18, 3)
    t(220, top + 30, spec["title"], 17, 700)
    base = top + height - 56 - h    # the first box
    box(220, base, 380, h, *spec["source"])
    path(f"M220,{base + h + 28} L220,{base + h + 2}")
    y, prev_top, times_y = base, base, None
    for i, (colour, title, sub) in enumerate(steps):
        y = prev_top - gap - h
        box(main, y, w, h, colour, title, sub, 14.5)
        path(f"M{main},{prev_top} L{main},{y + h + 2}")
        levels.append(y + h / 2)
        if carry and i == carry[1][-1]:
            start = levels[carry[0]]
            path(f"M{main + w / 2},{start} L398,{start} L398,{levels[i]}", head=False)
            for k in carry[1]:
                path(f"M398,{levels[k]} L{main + w / 2 + 2},{levels[k]}")
            t(411, (start + levels[carry[1][0]]) / 2 + 5, "x", 16, 700, "#7a5c0a")
        if bypass and i == bypass["into"]:
            mid = y + h / 2
            path(f"M398,{base} L398,{mid} L{main + w / 2 + 2},{mid}")
            tall = len(bypass["lines"]) * 18 + 12
            rect(362, mid + 22, 72, tall, *BOX["norm"], r=8)
            for k, line in enumerate(bypass["lines"]):
                t(398, mid + 41 + k * 18, line, 12.5, 700, "#7a5c0a")
        if i == loop:
            if narrow:    # the right side is taken by the other lane, so the loop sits on the left
                path(f"M{main - w / 2},{y + h - 12} Q{main - w / 2 - 22},{y + h / 2} {main - w / 2},{y + 14}", BLUE)
            else:
                path(f"M{main + w / 2},{y + 14} Q{main + w / 2 + 22},{y + h / 2} {main + w / 2},{y + h - 12}", BLUE)
        prev_top = y
        if i == join:
            times_y = prev_top - gap - 14
            o.append(f'<circle cx="{main}" cy="{times_y}" r="14" fill="#fff2cc" stroke="#c9a94e" stroke-width="2.2"/>')
            t(main, times_y + 7, "×", 22, 700)
            path(f"M{main},{prev_top} L{main},{times_y + 16}")
            prev_top = times_y - 14
    path(f"M{side},{base} L{side},{times_y} L{main - 16},{times_y}")
    rect(side - 38, times_y + 26, 76, len(spec["gate"]) * 18 + 12, *BOX["norm"], r=8)
    for i, line in enumerate(spec["gate"]):
        t(side, times_y + 45 + i * 18, line, 12.5, 700, "#7a5c0a")
    path(f"M{main},{prev_top} L{main},{top + 48}")
    t(220, top + height - 10, spec["foot"], 13, 600)
    return (f'<svg class="arch ll-win" viewBox="0 {top} 440 {height}" role="img" aria-label="{spec["title"]}">'
            f'{_markers(marker)}{"".join(o)}</svg>'), height


def draw(key, name, count, sub, layers, win, soft_note, lin_note, emb_note, emb="Input Embedding", lin="Linear (LM Head)",
         pre_emb=None, scale=None):
    """The whole drawing. layers: sublayers from the bottom, each (colour, title, sub, note title, note lines);
    the first one is the one the window opens."""
    o, cx = [], 534
    t, rect, path, box = _pen(o, key)

    def note(y, half, title, lines):
        path(f"M{cx + half + 8},{y} L788,{y}", "#cbd5e1", False, "7 6")
        t(800, y - 4, title, 17, 700, a="start")
        for i, s in enumerate(lines):
            t(800, y + 19 + i * 20, s, 14.5, 400, GREY, "start")

    def plus(y):
        o.append(f'<circle cx="{cx}" cy="{y}" r="14" fill="#fff2cc" stroke="#c9a94e" stroke-width="2.2"/>')
        t(cx, y + 8, "+", 22, 700)

    tall = 190 if len(layers) == 1 else 178    # per sublayer: the sum, the box, the norm
    g0, g1 = 250, 250 + 26 + tall * len(layers) + 14
    emb_top = g1 + 34 + (52 if pre_emb else 0)
    total = emb_top + 160
    rect(304, g0, 460, g1 - g0, "#eef2f7", "#94a3b8", 30)
    box(cx, 30, 330, 52, "soft", "Softmax (AR Decode)", fs=17)
    box(cx, 108, 330, 52, "lin", lin, fs=17)
    box(cx, 186, 240, 40, "norm", "Final RMSNorm" if "LayerNorm" not in soft_note[-1] else "Final LayerNorm")
    path(f"M{cx},108 L{cx},83")
    path(f"M{cx},186 L{cx},161")
    norm_name = "LayerNorm" if "LayerNorm" in soft_note[-1] else "Pre-RMSNorm"
    y, anchors = g0 + 26, []
    blocks = []
    for layer in reversed(layers):    # laid out from the top down
        blocks.append((y, layer))
        y += tall
    path(f"M{cx},{g0 + 40} L{cx},{228}")
    prev = None
    for y, (colour, title, subtitle, head, lines) in blocks:
        plus(y + 14)
        box(cx, y + 48, 340, 66, colour, title, subtitle, 17)
        box(cx, y + 134, 200, 30, "norm", norm_name, fs=14)
        path(f"M{cx},{y + 48} L{cx},{y + 30}")
        path(f"M{cx},{y + 134} L{cx},{y + 116}")
        tap = y + tall - 2
        path(f"M{cx},{tap} L{cx},{y + 166}")
        path(f"M{cx},{tap} L348,{tap} Q334,{tap} 334,{tap - 14} L334,{y + 28} Q334,{y + 14} 348,{y + 14} L{cx - 16},{y + 14}", BLUE)
        if scale:
            t(cx + 22, y + 20, scale, 13, 700, BLUE, "start")
        if prev is not None:
            path(f"M{cx},{y} L{cx},{prev}", head=False)
        prev = y + tall - 2
        anchors.append((y + 70, head, lines))
    path(f"M{cx},{emb_top - (52 if pre_emb else 0)} L{cx},{prev}", head=False)
    if pre_emb:
        box(cx, g1 + 16, 200, 30, "norm", pre_emb, fs=14)
        path(f"M{cx},{emb_top} L{cx},{g1 + 48}")
    box(cx, emb_top, 390, 66, "emb", emb, None, 17)
    path(f"M{cx},{emb_top + 120} L{cx},{emb_top + 67}")
    t(cx, emb_top + 148, "Inputs (Token IDs)", 18, 700)
    note(56, 165, *("Output Probabilities", soft_note[:1]))
    note(134, 165, lin_note[0], lin_note[1:])
    for y, head, lines in anchors:
        note(y, 170, head, lines)
    note(emb_top + 33, 195, emb_note[0], emb_note[1:])
    t(250, anchors[-1][0] - 70, count, 36, 700, BLUE)
    t(250, anchors[-1][0] - 42, sub, 13, 700, GREY, mono=True)

    side, height = window(key + "-w", win)
    ay = anchors[-1][0] - 22    # top of the box the window opens
    top = max(8, min(ay - height // 3, total - height - 8))
    rect(cx - 170, ay, 340, 66, "none", BOX["attn"][1], 12, 5)
    for y0, y1 in ((ay, top + 4), (ay + 66, top + height - 4)):
        path(f"M{cx - 170},{y0} L204,{y1}", BOX["attn"][1], False, "10 8", ' opacity="0.9"')
        o[-1] = f'<g class="ll-leader">{o[-1]}</g>'
    main = (f'<svg class="arch ll-main" viewBox="204 8 896 {total - 8}" role="img" aria-label="{name} decoder layer">'
            f'{_markers(key)}{"".join(o)}</svg>')
    side = side.replace("<svg ", f'<svg style="--at:{(top - 8) / 1336 * 100:.2f}%" ', 1)
    return f'<div class="ll-zoom">{side}{main}</div>'


def time_mix(marker):
    """RWKV-7's time-mix. Unlike the Mamba windows it has four branches off the first step."""
    o = []
    t, rect, path, box = _pen(o, marker)
    top, height = 376, 640
    rect(2, top, 436, height, "#eef2f7", BOX["attn"][1], 18, 3)
    t(220, top + 30, "Inside time-mix", 17, 700)
    g, wa, kv, r = 52, 160, 280, 390    # the four lanes
    base = 912    # the blend, at the bottom
    box(220, base, 396, 54, "lin", "Blend with the previous token", "a separate learned mix for each branch", 14.5)
    path(f"M220,{base + 80} L220,{base + 56}")
    for x, w, colour, title, sub in ((g, 78, "norm", "gate g", "rank 480"), (wa, 112, "norm", "w, a", "rank 128"),
                                     (kv, 106, "lin", "k, v", "Linear"), (r, 78, "lin", "r", "Linear")):
        box(x, 832, w, 52, colour, title, sub, 14.5)
        path(f"M{x},{base} L{x},886")
    box(kv, 756, 130, 52, "norm", "v + first v", "blocks 2–32", 14)
    path(f"M{kv},832 L{kv},810")
    box(220, 668, 250, 60, "attn", "State S ← S·diag(w) − … + vᵀk̃", "64 heads × 64 × 64, kept", 13.5)
    path(f"M{wa},832 L{wa},730")
    path(f"M{kv},756 L{kv},730")
    path(f"M95,684 Q73,698 95,712", BLUE)
    box(220, 598, 250, 48, "attn", "Read o = S·r", None, 14.5)
    path(f"M220,668 L220,648")
    path(f"M{r},832 L{r},622 L347,622")
    box(220, 526, 250, 50, "norm", "Group norm + bonus", "bonus from r, k̃ and v", 14.5)
    path("M220,598 L220,578")
    o.append('<circle cx="220" cy="492" r="14" fill="#fff2cc" stroke="#c9a94e" stroke-width="2.2"/>')
    t(220, 499, "×", 22, 700)
    path("M220,526 L220,508")
    path(f"M{g},832 L{g},492 L204,492")
    box(220, 428, 250, 40, "lin", "Linear W_o · 4,096 → 4,096", None, 14)
    path("M220,478 L220,470")
    t(220, top + height - 10, "“…” removes what the new key overwrites", 13, 600)
    return (f'<svg class="arch ll-win" viewBox="0 {top} 440 {height}" role="img" aria-label="Inside time-mix">'
            f'{_markers(marker)}{"".join(o)}</svg>'), height


# ---------------------------------------------------------------------------
def mamba1(d, inner, state, dt_rank, norms):
    """The window of a Mamba-1 mixer."""
    return dict(
        title="Inside the Mamba block",
        source=("lin", "Linear in_proj, split in two", f"{n(d)} → 2 × {n(inner)}"),
        steps=[("ff", "Causal conv, width 4, then SiLU", f"gives x, {n(inner)} channels"),
               ("lin", "Linear x_proj → Δ, B, C", f"{n(inner)} → {dt_rank} + {state} + {state}"),
               ("norm", norms, f"Δ then {dt_rank} → {n(inner)}, softplus"),
               ("attn", "State h ← e^(ΔA)·h + Δ·B·x", f"h: {n(inner)} × {state}, kept"),
               ("attn", "Output y = C·h + D·x", f"{n(inner)} channels"),
               ("lin", "Linear out_proj", f"{n(inner)} → {n(d)}")],
        gate=["SiLU", "gate"], join=4, loop=3, carry=(0, (3, 4)),
        foot="B and C are shared by all channels; Δ and A are per channel")


def mamba2(d, gate, mixed, heads, dt, state_shape, norm_title, norm_sub, out_in, foot):
    """The window of a Mamba-2 mixer."""
    return dict(
        title="Inside the Mamba-2 block",
        source=("lin", "Linear in_proj, split in three", f"{n(d)} → {n(gate)} + {n(mixed)} + {dt}"),
        steps=[("ff", "Causal conv, width 4, then SiLU", f"{n(mixed)} channels → x, B, C"),
               ("attn", "State S ← e^(ΔA)·S + Δ·x⊗B", f"{state_shape}, kept"),
               ("attn", "Output y = S·C + D·x", f"{n(out_in)} channels"),
               ("norm", norm_title, norm_sub),
               ("lin", "Linear out_proj", f"{n(out_in)} → {n(d)}")],
        gate=["SiLU", "gate"], join=2, loop=1, foot=foot, bypass=dict(into=1, lines=["softplus", "of Δ + bias"]))


def state(fixed, per_token, rows, note=None):
    return dict(fixed=fixed, per_token=per_token, rows=rows, note=note)


def build(key, a):
    facts = head_figures.facts(a["total"], a["heads"], a["parts"])
    facts["state"] = a["state"]
    model = dict(name=a["name"], svg=draw(key, a["name"], **a["drawing"]), facts=facts,
                 notes=[(0, 0, title, *lines) for title, lines in a["notes"]])
    page = dict(
        kind="Autoregressive", pillar="ar", developer=a["developer"], size=a["size"], links=a["links"],
        abstract=a["abstract"], features=a["features"],
        params={"Model": [("Released", a["released"]), ("License", a["license"]), ("Total parameters", n(a["total"])),
                          ("Weight precision", "BF16")] + a.get("training", []),
                "Context and tokens": a["context"] + a["tokens"], "Network": a["network"],
                "Where the weights are": a["where"], **a.get("extra", {})},
        caption=a["caption"])
    return model, page


def falcon():
    d, inner, layers, vocab = 4096, 8192, 64, 65024
    mixer = d * 2 * inner + inner * 4 + inner + inner * 288 + 256 * inner + inner + inner * 16 + inner + inner * d
    emb, norms = vocab * d, layers * d + d
    win = mamba1(d, inner, 16, 256, "RMSNorm on Δ, on B and on C")
    return build("falcon-mamba-7b", dict(
        name="Falcon Mamba 7B", developer="Technology Innovation Institute", size="7.3B, dense", released="August 2024",
        license="TII Falcon Mamba 7B License 1.0", total=7_272_665_088, heads=[],
        parts=[("Embedding", emb, "soft"), ("Mamba mixers", layers * mixer, "lin"), ("Output head", emb, "emb"),
               ("Norms", norms, "norm")],
        state=state(layers * (inner * 16 + inner * 4) * 2, 0,
                    [f"64 layers, each: an {n(inner)} × 16 state and the last inputs of the convolution"]),
        drawing=dict(
            count="64×", sub="Mamba", win=win,
            layers=[("ff", "Mamba Mixer", "4,096 → 8,192 → 4,096", "Mamba (selective SSM)",
                     ["in_proj 4,096 × 16,384", "conv 8,192 × 4, plus bias", "x_proj 8,192 × 288", "dt_proj 256 × 8,192", "A 8,192 × 16, D 8,192",
                      "out_proj 8,192 × 4,096"])],
            soft_note=["[L × 65,024]", "RMSNorm"], lin_note=["4,096 → 65,024 logits", "W 4,096 × 65,024"],
            emb_note=["65,024 × 4,096", "output [L × 4,096]"]),
        notes=[("Output", ["[L × 65,024], next token from the last row"]),
               ("Mamba block, 64 times", ["x + Mamba(RMSNorm(x)); there is no attention and no feed-forward",
                                          "in_proj 4,096 × 16,384 · x_proj 8,192 × 288 · out_proj 8,192 × 4,096"]),
               ("Inside Mamba", ["causal convolution of width 4, then a state of 16 numbers per channel",
                                 "the gate multiplies the output before out_proj"])],
        links=[paper("2410.05355"), ("code", "https://github.com/huggingface/transformers/tree/main/src/transformers/models/falcon_mamba"),
               weights("tiiuae/falcon-mamba-7b")],
        abstract="Falcon Mamba 7B is a language model with no attention at all: 64 Mamba layers. What it remembers "
                 "is a state of fixed size, so generating does not need more memory as the text grows.",
        features=[
            ("No attention", "Every layer is a Mamba state-space block; there is no key-value cache."),
            ("Fixed memory while decoding", "About 20 MiB of state per sequence at any length, if stored in BF16. Reading a long prompt in parallel still needs more."),
            ("Extra norms", "Δ, B and C are normalised inside each block, which the authors added to keep training stable."),
            ("Large pretraining", "About 5.8 trillion tokens, mostly web text."),
        ],
        training=[("Pretraining", "about 5.8 trillion tokens")],
        context=[("Context length", "no fixed limit"), ("Longest training sequences", "8,192")],
        tokens=[("Vocabulary", "65,024"), ("End-of-text token", "&lt;|endoftext|&gt; (ID 11)")],
        network=[("Layers", "64, all Mamba"), ("Embedding dimension (hidden size)", "4,096"), ("Inner width", "8,192"),
                 ("State per channel", "16"), ("Convolution width", "4"), ("Rank of Δ", "256"),
                 ("Normalisation", "RMSNorm, &epsilon; = 1e-5"), ("Position encoding", "none"), ("Tied embeddings", "no")],
        where=[("Token embedding", n(emb)), ("Output layer", n(emb)), ("Mamba mixer, per layer", n(mixer)),
               ("Layer norm, per layer", n(d)), ("All 64 layers", n(layers * (mixer + d)))],
        caption="Falcon Mamba 7B, read from the bottom up. The middle block repeats 64 times, and the window opens its "
                "Mamba mixer. L is the number of tokens. Matrix sizes are written input &times; output."))


def nemotron():
    d, vocab = 4096, 131072
    mamba = d * 18560 + 10240 * 4 + 10240 + 8192 + 8192 * d + 3 * 128
    attn = 2 * d * d + 2 * d * 1024
    mlp = 2 * d * 21504
    emb = vocab * d
    win = mamba2(d, 8192, 10240, 128, 128, "S: 128 heads × 64 × 128", "RMSNorm in 8 groups", "after the gate", 8192,
                 "16 heads share each B and C")
    return build("nemotron-h-8b", dict(
        name="Nemotron-H 8B", developer="NVIDIA", size="8.1B, dense", released="April 2025",
        license="NVIDIA Internal Scientific Research and Development Model License", total=8_100_852_736,
        heads=[head_figures.kind(32, 8, 128, 4, "4 attention layers")],
        parts=[("Embedding", emb, "soft"), ("Attention", 4 * attn, "attn"), ("Mamba-2 mixers", 24 * mamba, "lin"),
               ("Feed-forward", 24 * mlp, "ff"), ("Output head", emb, "emb"), ("Norms", 52 * d + d, "norm")],
        state=state(24 * (8192 * 128 + 10240 * 4) * 2, 4 * 2 * 8 * 128 * 2,
                    ["24 Mamba-2 layers, each: a 128 × 64 × 128 state and the convolution's last inputs",
                     "4 attention layers: keys and values for every token so far"],
                    "This checkpoint's context is 8,192 tokens."),
        drawing=dict(
            count="52×", sub="layers", win=win,
            layers=[("ff", "Mamba-2, Attention or MLP", "one of the three per layer", "Three kinds of layer",
                     ["24 Mamba-2: 4,096 → 8,192 → 4,096", "24 MLP: 4,096 × 21,504, ReLU²,", "then 21,504 × 4,096",
                      "4 attention: 32Q / 8KV, causal,", "no position encoding"])],
            soft_note=["[L × 131,072]", "RMSNorm"], lin_note=["4,096 → 131,072 logits", "W 4,096 × 131,072"],
            emb_note=["131,072 × 4,096", "output [L × 4,096]"]),
        notes=[("Output", ["[L × 131,072], next token from the last row"]),
               ("Each of the 52 layers", ["x + Mixer(RMSNorm(x)), where the mixer is one of three",
                                          "24 Mamba-2, 24 feed-forward (ReLU squared), 4 attention"]),
               ("Attention layers", ["W_Q, W_O 4,096 × 4,096 · W_K, W_V 4,096 × 1,024",
                                     "Q [32 × L × 128] · K, V [8 × L × 128]"])],
        links=[paper("2504.03624"), ("code", "https://github.com/huggingface/transformers/tree/main/src/transformers/models/nemotron_h"),
               weights("nvidia/Nemotron-H-8B-Base-8K")],
        abstract="Nemotron-H replaces most of a transformer's attention layers with Mamba-2 blocks. The 8B base model "
                 "has 52 layers, of which only 4 still use attention.",
        features=[
            ("Four attention layers", "Layers 8, 19, 30 and 41 of 52; the rest alternate between Mamba-2 and feed-forward."),
            ("No position encoding", "Neither the attention layers nor the Mamba layers use one."),
            ("Squared ReLU", "The feed-forward layers widen to 21,504 and use ReLU squared with no gate."),
            ("A 9B sibling", "Nemotron-Nano-9B-v2 is a separately trained, pruned reasoning model with 56 layers and a 128K context."),
        ],
        training=[("Pretraining", "15 trillion tokens")],
        context=[("Context length", "8,192"), ("Data cutoff", "September 2024")],
        tokens=[("Vocabulary", "131,072"), ("Beginning-of-sequence token", "&lt;s&gt; (ID 1)"), ("End-of-sequence tokens", "IDs 2 and 11")],
        network=[("Layers", "52: 24 Mamba-2, 24 feed-forward, 4 attention"), ("Embedding dimension (hidden size)", "4,096"),
                 ("Mamba heads, head width", "128, 64"), ("State per head", "64 × 128"), ("Convolution width", "4"),
                 ("Attention: query and key-value heads", "32 and 8, width 128"), ("Feed-forward inner width", "21,504"),
                 ("Normalisation", "RMSNorm, &epsilon; = 1e-5"), ("Position encoding", "none"), ("Tied embeddings", "no")],
        where=[("Token embedding", n(emb)), ("Output layer", n(emb)), ("Mamba-2 mixer, per layer", n(mamba)),
               ("Feed-forward, per layer", n(mlp)), ("Attention, per layer", n(attn)), ("Layer norm, per layer", n(d))],
        caption="Nemotron-H 8B, read from the bottom up. Each of the 52 layers holds one of three mixers; the window "
                "opens the Mamba-2 one. Matrix sizes are written input &times; output."))


def granite():
    d, vocab = 1536, 100352
    mamba = d * 6448 + 3328 * 4 + 3328 + 3 * 48 + 3072 + 3072 * d
    attn = 2 * d * d + 2 * d * 512
    experts = 64 * (1024 * d + d * 512)
    router, shared = 64 * d, 2048 * d + d * 1024
    emb = vocab * d
    win = mamba2(d, 3072, 3328, 48, 48, "S: 48 heads × 64 × 128", "RMSNorm", "3,072 wide, after the gate", 3072,
                 "all 48 heads share one B and one C")
    return build("granite-4-h-tiny", dict(
        name="Granite 4.0 H-Tiny", developer="IBM", size="6.9B, about 1.5B active", released="October 2025",
        license="Apache 2.0", total=6_939_037_248, heads=[head_figures.kind(12, 4, 128, 4, "4 attention layers")],
        parts=[("Embedding, shared with output", emb, "soft"), ("Attention", 4 * attn, "attn"),
               ("Mamba-2 mixers", 36 * mamba, "lin"), ("Experts, routers and shared", 40 * (experts + router + shared), "ff"),
               ("Norms", 40 * 2 * d + d, "norm")],
        state=state(36 * (48 * 64 * 128 + 3328 * 4) * 2, 4 * 2 * 4 * 128 * 2,
                    ["36 Mamba-2 layers, each: a 48 × 64 × 128 state and the convolution's last inputs",
                     "4 attention layers: keys and values for every token so far"]),
        drawing=dict(
            count="40×", sub="layers", win=win, scale="× 0.22", emb="Input Embedding × 12",
            lin="Linear (tied), logits ÷ 6",
            layers=[("ff", "Mamba-2 or Attention", "36 Mamba-2 · 4 attention", "Mixer",
                     ["Mamba-2 in 36 layers", "attention in layers 6, 16, 26, 36:", "12Q / 4KV, causal,",
                      "no position encoding"]),
                    ("ff", "MoE (Top-6 / 64) + shared", "1,536 → 512 → 1,536 per expert", "Experts, every layer",
                     ["expert: 1,536 × 1,024, 512 × 1,536", "router 1,536 × 64",
                      "shared: 1,536 × 2,048,", "1,024 × 1,536"])],
            soft_note=["[L × 100,352]", "RMSNorm"], lin_note=["1,536 → 100,352 logits", "tied to the embedding"],
            emb_note=["100,352 × 1,536", "output [L × 1,536]"]),
        notes=[("Output", ["[L × 100,352], next token from the last row; logits divided by 6"]),
               ("Each of the 40 layers", ["x + 0.22 · Mixer(RMSNorm(x)), then x + 0.22 · (MoE + shared)(RMSNorm(x))",
                                          "36 mixers are Mamba-2; layers 6, 16, 26 and 36 are attention"]),
               ("Attention layers", ["W_Q, W_O 1,536 × 1,536 · W_K, W_V 1,536 × 512",
                                     "Q [12 × L × 128] · K, V [4 × L × 128] · scores scaled by 1/128"])],
        links=[("announcement", "https://www.ibm.com/new/announcements/ibm-granite-4-0-hyper-efficient-high-performance-hybrid-models"),
               code("ibm-granite/granite-4.0-language-models"), weights("ibm-granite/granite-4.0-h-tiny")],
        abstract="Granite 4.0 H-Tiny is IBM's small hybrid model: nine Mamba-2 layers for every attention layer, each "
                 "followed by a mixture of experts. The 3.x Granite models and several later ones are ordinary "
                 "transformers; this page draws the hybrid.",
        features=[
            ("Nine to one", "36 Mamba-2 layers and 4 attention layers."),
            ("Experts everywhere", "Every layer routes each token to 6 of 64 experts, plus a shared one."),
            ("Fixed scaling factors", "The embedding is multiplied by 12, each residual branch by 0.22, and the logits are divided by 6."),
            ("No position encoding", "Order comes from the Mamba layers and the causal mask."),
        ],
        training=[("Pretraining, per the base model card", "about 23 trillion tokens")],
        context=[("Context length", "131,072")],
        tokens=[("Vocabulary", "100,352"), ("End-of-text token", "&lt;|end_of_text|&gt; (ID 100257)")],
        network=[("Layers", "40: 36 Mamba-2, 4 attention"), ("Active parameters, IBM's figure", "1B; counted from the shapes, about 1.5B"), ("Embedding dimension (hidden size)", "1,536"),
                 ("Mamba heads, head width", "48, 64"), ("State per head", "64 × 128"), ("Convolution width", "4"),
                 ("Attention: query and key-value heads", "12 and 4, width 128"), ("Experts per layer, used", "64, 6"),
                 ("Expert inner width", "512"), ("Shared expert width", "1,024"),
                 ("Normalisation", "RMSNorm, &epsilon; = 1e-5"), ("Position encoding", "none"), ("Tied embeddings", "yes")],
        where=[("Embedding, shared with output", n(emb)), ("Mamba-2 mixer, per layer", n(mamba)),
               ("Attention, per layer", n(attn)), ("64 experts, per layer", n(experts)),
               ("Router, per layer", n(router)), ("Shared expert, per layer", n(shared)), ("Two layer norms, per layer", n(2 * d))],
        caption="Granite 4.0 H-Tiny, read from the bottom up. The middle block repeats 40 times; the window opens its "
                "Mamba-2 mixer. Matrix sizes are written input &times; output."))


def rwkv():
    d, vocab, layers = 4096, 65536, 32
    emb = vocab * d
    per_time_mix, channel_mix = 73_973_760, 2 * d * 16384 + d
    norms = layers * 4 * d + 2 * d + 2 * d + layers * 2 * d    # the last term is GroupNorm
    win = dict(draw=time_mix)
    return build("rwkv-7-7b", dict(
        name="RWKV-7 “Goose” 7.2B", developer="RWKV project", size="7.2B, dense", released="July 2025 (first 7.2B); this file, December 2026",
        license="Apache 2.0", total=7_199_932_416, heads=[],
        parts=[("Embedding", emb, "soft"), ("Time-mix", layers * per_time_mix, "lin"), ("Channel-mix", layers * channel_mix, "ff"),
               ("Output head", emb, "emb"), ("Norms", norms, "norm")],
        state=state(layers * (64 * 64 * 64 + 2 * d) * 2, 0,
                    ["32 layers, each: 64 matrices of 64 × 64, and two previous inputs of 4,096"],
                    "At 16 bits per value; the official demo keeps the matrices at 32 bits, about twice this."),
        drawing=dict(
            count="32×", sub="RWKV", win=win, pre_emb="LayerNorm", lin="Linear (Output Head)",
            layers=[("ff", "Time-Mix", "64 heads × 64", "Time-mix (takes attention's place)",
                     ["W_r, W_k, W_v, W_o 4,096 × 4,096", "decay and rate nets, rank 128", "value gate rank 96, gate rank 480",
                      "a 64 × 64 state per head"]),
                    ("ff", "Channel-Mix", "4,096 → 16,384 → 4,096", "Channel-mix",
                     ["first blends with the", "previous token, then", "W_k 4,096 × 16,384,", "ReLU², W_v 16,384 × 4,096"])],
            soft_note=["[L × 65,536]", "LayerNorm"], lin_note=["4,096 → 65,536 logits", "W 4,096 × 65,536"],
            emb_note=["65,536 × 4,096", "then one LayerNorm"]),
        notes=[("Output", ["[L × 65,536], next token from the last row"]),
               ("Each of the 32 blocks", ["x + TimeMix(LayerNorm(x)), then x + ChannelMix(LayerNorm(x))",
                                          "the value vector of block 1 is mixed into the values of the 31 above"]),
               ("Channel-mix", ["a blend with the previous token, then W_k 4,096 × 16,384, ReLU squared, W_v 16,384 × 4,096"])],
        links=[paper("2503.14456"), code("BlinkDL/RWKV-LM"), weights("BlinkDL/rwkv7-g1")],
        abstract="RWKV-7 is a recurrent network that trains like a transformer. In place of attention, each layer keeps "
                 "small matrices that every new token updates, so its memory does not grow with the text. This page "
                 "draws the 7.2B release.",
        features=[
            ("A matrix state", "Each of 64 heads keeps a 64 × 64 matrix that decays, forgets and writes at every token."),
            ("Fixed memory", "The state is the same size after 10 tokens or a million; there is no key-value cache."),
            ("Values passed upwards", "The first block's value vector is blended into every later block."),
            ("Many sizes", "0.1B, 0.4B, 1.5B, 2.9B, 7.2B and 13.3B are published."),
        ],
        context=[("Context length", "no fixed limit"), ("Training context, from this file's name", "65,536")],
        tokens=[("Vocabulary", "65,536"), ("End-of-document token", "ID 0")],
        network=[("Layers", "32"), ("Embedding dimension (hidden size)", "4,096"), ("Heads, head width", "64, 64"),
                 ("State per head", "64 × 64"), ("Channel-mix inner width", "16,384"), ("Activation", "ReLU, squared"),
                 ("Normalisation", "LayerNorm and GroupNorm"), ("Position encoding", "none"), ("Tied embeddings", "no")],
        where=[("Token embedding", n(emb)), ("Output layer", n(emb)), ("Time-mix, per layer", n(per_time_mix)),
               ("Channel-mix, per layer", n(channel_mix)), ("All norms", n(norms))],
        caption="RWKV-7, read from the bottom up. The middle block repeats 32 times, and the window opens its time-mix. "
                "Matrix sizes are written input &times; output."))


def jamba():
    d, vocab = 4096, 65536
    mixer = d * 16384 + 8192 * 4 + 8192 + 8192 * 288 + 256 * 8192 + 8192 + 8192 * 16 + 8192 + 256 + 16 + 16 + 8192 * d
    attn = 2 * d * d + 2 * d * 1024
    ffn, router = 3 * d * 14336, 16 * d
    emb = vocab * d
    experts = 16 * (16 * ffn + router)
    win = mamba1(d, 8192, 16, 256, "RMSNorm on Δ, on B and on C")
    return build("jamba-1-5-mini", dict(
        name="Jamba 1.5 Mini", developer="AI21", size="51.6B, about 12B active", released="August 2024",
        license="Jamba Open Model License", total=51_570_323_328,
        heads=[head_figures.kind(32, 8, 128, 4, "4 attention layers")],
        parts=[("Embedding", emb, "soft"), ("Attention", 4 * attn, "attn"), ("Mamba mixers", 28 * mixer, "lin"),
               ("Experts, routers and feed-forward", 16 * ffn + experts, "ff"), ("Output head", emb, "emb"),
               ("Norms", 64 * d + d, "norm")],
        state=state(28 * (8192 * 16 + 8192 * 4) * 2, 4 * 2 * 8 * 128 * 2,
                    ["28 Mamba layers, each: an 8,192 × 16 state and the convolution's last inputs",
                     "4 attention layers: keys and values for every token so far"]),
        drawing=dict(
            count="32×", sub="layers", win=win,
            layers=[("ff", "Mamba or Attention", "28 Mamba · 4 attention", "Mixer",
                     ["Mamba in 28 layers", "attention in layers 5, 13, 21, 29:", "32Q / 8KV, causal,", "no position encoding"]),
                    ("ff", "Feed-Forward or MoE", "4,096 → 14,336 → 4,096", "Every second layer is MoE",
                     ["odd layers: one SwiGLU", "even layers: top 2 of 16 experts", "W_gate, W_up 4,096 × 14,336",
                      "router 4,096 × 16"])],
            soft_note=["[L × 65,536]", "RMSNorm"], lin_note=["4,096 → 65,536 logits", "W 4,096 × 65,536"],
            emb_note=["65,536 × 4,096", "output [L × 4,096]"]),
        notes=[("Output", ["[L × 65,536], next token from the last row"]),
               ("Each of the 32 layers", ["x + Mixer(RMSNorm(x)), then x + FeedForward(RMSNorm(x))",
                                          "layers 5, 13, 21 and 29 use attention, the other 28 Mamba",
                                          "layers 2, 4, 6 … 32 have 16 experts, of which 2 are used"]),
               ("Attention layers", ["W_Q, W_O 4,096 × 4,096 · W_K, W_V 4,096 × 1,024",
                                     "Q [32 × L × 128] · K, V [8 × L × 128]"])],
        links=[paper("2408.12570"), ("code", "https://github.com/huggingface/transformers/tree/main/src/transformers/models/jamba"),
               weights("ai21labs/AI21-Jamba-Mini-1.5")],
        abstract="Jamba 1.5 Mini combines three ideas in one network: mostly Mamba layers, an attention layer in every "
                 "eight, and a mixture of experts in every second layer. It reads up to 256K tokens.",
        features=[
            ("Seven to one", "28 Mamba layers and 4 attention layers, so only the 4 keep a growing cache."),
            ("Experts in half the layers", "16 layers route each token to 2 of 16 experts; about 12B of 52B weights work on a token."),
            ("Long context", "262,144 tokens, with a 4 GiB key-value cache at BF16."),
            ("No position encoding", "The Mamba layers carry the order."),
        ],
        context=[("Context length", "262,144"), ("Knowledge cutoff", "March 2024")],
        tokens=[("Vocabulary", "65,536"), ("Beginning-of-sequence token", "ID 1"), ("End-of-sequence tokens", "IDs 2 and 518")],
        network=[("Layers", "32: 28 Mamba, 4 attention"), ("Embedding dimension (hidden size)", "4,096"),
                 ("Mamba inner width", "8,192"), ("State per channel", "16"), ("Convolution width", "4"),
                 ("Attention: query and key-value heads", "32 and 8, width 128"), ("Feed-forward inner width", "14,336"),
                 ("Experts, used per token", "16, 2, in 16 layers"), ("Normalisation", "RMSNorm, &epsilon; = 1e-6"),
                 ("Position encoding", "none"), ("Tied embeddings", "no")],
        where=[("Token embedding", n(emb)), ("Output layer", n(emb)), ("Mamba mixer, per layer", n(mixer)),
               ("Attention, per layer", n(attn)), ("Feed-forward, per layer", n(ffn)),
               ("16 experts and router, per MoE layer", n(16 * ffn + router)), ("Two layer norms, per layer", n(2 * d))],
        extra={"Model card example sampling": [("Temperature", "0.4"), ("Top-p", "0.95")]},
        caption="Jamba 1.5 Mini, read from the bottom up. The middle block repeats 32 times; the window opens its Mamba "
                "mixer. Matrix sizes are written input &times; output."))


SPECS = {
    "nemotron-h-8b": dict(row=("ar", "Nemotron-H"), build=nemotron),
    "granite-4-h-tiny": dict(row=("ar", "Granite 3.x / 4.0"), build=granite),
    "falcon-mamba-7b": dict(row=("ar", "Falcon-Mamba-7B"), build=falcon),
    "rwkv-7-7b": dict(row=("ar", "RWKV-7 \"Goose\""), build=rwkv),
    "jamba-1-5-mini": dict(row=("ar", "Jamba-1.5-Mini"), build=jamba),
}
