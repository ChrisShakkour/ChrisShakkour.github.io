"""For every model page: a map with one square per layer, and a grid of which tokens see which. Where some
layers have a window and others do not, the two grids stand side by side.
"""
from arch_cards import BOX, GREY

NAVY = "#1e2a3b"
BASE, ODD, OFF = BOX["ff"], BOX["attn"], ("#eef0f3", "#94a3b8")    # the usual layer, the other one, unseen


def text(x, y, s, size=15, w=400, fill=NAVY, a="middle", extra=""):
    return f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{w}" fill="{fill}" text-anchor="{a}"{extra}>{s}</text>'


def square(x, y, side, colours, r=5, shade=1):
    faded = f' fill-opacity="{shade:.2f}"' if shade < 1 else ""
    return (f'<rect x="{x}" y="{y}" width="{side}" height="{side}" rx="{r}" fill="{colours[0]}" stroke="{colours[1]}" '
            f'stroke-width="1.4"{faded}/>')


def svg(height, parts, label):
    return f'<svg class="arch ll-img" viewBox="0 0 860 {height}" role="img" aria-label="{label}">{"".join(parts)}</svg>'


def _kinds_map(spec, name):
    """Like layer_map, for layers of several kinds: spec["kinds"] is [(label, colour)], spec["kind"](i) picks one."""
    layers, per = spec["layers"], spec["group"]
    side, step, gap = 30, 32, 18
    across = min(spec.get("across") or max(1, 870 // (per * step + gap)), (layers + per - 1) // per)
    x0 = (860 - across * per * step - (across - 1) * gap) // 2
    o = [text(430, 24, spec["title"], 18, 700)]
    for i in range(layers):
        g = i // per
        x = x0 + (g % across) * (per * step + gap) + (i % per) * step
        y = 44 + (g // across) * 40
        o.append(square(x, y, side, BOX[spec["kinds"][spec["kind"](i)][1]]))
        o.append(text(x + side / 2, y + 20, i + 1, 12.5))
    y = 44 + ((layers - 1) // per // across + 1) * 40 + 22
    for k, (label, colour) in enumerate(spec["kinds"]):
        count = sum(1 for i in range(layers) if spec["kind"](i) == k)
        o.append(square(270, y - 15, 20, BOX[colour]))
        o.append(text(300, y, f"{count} {label}", 15, a="start"))
        y += 28
    for line in spec.get("notes", []):
        o.append(text(430, y + 6, line, 14.5, 400, GREY))
        y += 22
    return svg(y, o, f"{name}: which layers differ")


def layer_map(spec, name):
    if "kinds" in spec:
        return _kinds_map(spec, name)
    layers, group, other = spec["layers"], spec["group"], spec["other"]
    side, step, gap = 30, 32, 18
    across = max(1, 870 // (group * step + gap))
    across = min(across, (layers + group - 1) // group)
    width = across * group * step + (across - 1) * gap
    x0 = (860 - width) // 2
    o = [text(430, 24, spec["title"], 18, 700)]
    for i in range(layers):
        g = i // group
        x = x0 + (g % across) * (group * step + gap) + (i % group) * step
        y = 44 + (g // across) * 40
        o.append(square(x, y, side, ODD if other(i) else BASE))
        o.append(text(x + side / 2, y + 20, i + 1, 12.5, 700 if other(i) else 400))
    y = 44 + ((layers - 1) // group // across + 1) * 40 + 22
    odd = sum(1 for i in range(layers) if other(i))
    keys = [(120, BASE, layers - odd, spec["base"]), (470, ODD, odd, spec["odd"])] if odd else [
        (430 - 4 * len(spec["base"]) - 30, BASE, layers, spec["base"])]
    for x, colours, count, label in keys:
        o.append(square(x, y - 15, 20, colours))
        o.append(text(x + 30, y, f"{count} {label}", 15, a="start"))
    for i, line in enumerate(spec.get("notes", [])):
        o.append(text(430, y + 34 + i * 22, line, 14.5, 400, GREY))
    return svg(y + 22 + 22 * len(spec.get("notes", [])), o, f"{name}: which layers differ")


def mask_grids(spec, name):
    """One or two grids, twelve tokens a side. A window is drawn four squares wide."""
    cell, o = 26, []
    panels = ([(274, spec["title"], spec["sees"], spec["under"], spec.get("edges", ()))] if "sees" in spec else
              [(66, spec["local_title"], spec["local"], spec["window"], spec.get("edges", ())),
               (482, spec["global_title"], spec["full"], spec["reach"], spec.get("full_edges", spec.get("edges", ())))])
    for x0, title, sees, under, edges in panels:
        o.append(text(x0 + 6 * cell, 24, title, 18, 700))
        for r in range(12):
            for c in range(12):
                seen = sees(r, c)
                o.append(square(x0 + c * cell, 46 + r * cell, cell - 3, ODD if seen else OFF, 4, float(seen) if seen else 1))
        for e in edges:
            for d in (f"M{x0 + e * cell - 1.5},42 L{x0 + e * cell - 1.5},{46 + 12 * cell}",
                      f"M{x0 - 4},{46 + e * cell - 1.5} L{x0 + 12 * cell},{46 + e * cell - 1.5}"):
                o.append(f'<path d="{d}" fill="none" stroke="#334155" stroke-width="1.6"/>')
        o.append(text(x0 + 6 * cell, 46 + 12 * cell + 22, "the tokens it sees (column)", 14, 400, GREY))
        o.append(text(x0 + 6 * cell, 46 + 12 * cell + 45, under, 14, 600))
        mid = 46 + 6 * cell
        o.append(text(x0 - 14, mid, "each token (row)", 14, 400, GREY, extra=f' transform="rotate(-90 {x0 - 14} {mid})"'))
    return svg(46 + 12 * cell + 60, o, f"{name}: which tokens see which")


# ---------------------------------------------------------------------------
def every(n):
    return lambda i: (i + 1) % n == 0


def causal(r, c):
    return c <= r


def windowed(r, c):
    return 0 <= r - c < 4


def cache(layers, odd, window, context, local_bytes, global_bytes):
    """Keys and values held for one sequence at full context, with and without the windows."""
    gib = 2 ** 30
    used = ((layers - odd) * window * local_bytes + odd * context * global_bytes) / gib
    without = ((layers - odd) * context * local_bytes + odd * context * global_bytes) / gib
    size = lambda x: f"{x:.1f}".removesuffix(".0")
    return f"Key–value cache at {context:,} tokens, BF16: {size(used)} GiB; without the windows, {size(without)} GiB."


def pair(window, **k):
    return dict(dict(local_title="Local layer", global_title="Global layer", local=windowed, full=causal,
                     window=f"4 squares stand for {window} tokens", reach="every earlier token"), **k)


def local_global(title, layers, n, window, **k):
    return dict(title=title, layers=layers, group=n, other=every(n), base=f"local: the last {window} tokens",
                odd="global: every earlier token", **k)


def first_dense(layers):
    return dict(title=f"The {layers} layers, first to last", layers=layers, group=10, other=lambda i: i == 0,
                base="with routed experts", odd="ordinary feed-forward (the first)",
                notes=["Attention is the same in every layer."])


ALIKE = "Same matrix sizes in every layer; the two kinds differ in reach and in rotary settings."
TEXT_ONLY = "The grids show text. Both kinds of layer are causal."

# page -> (layer map, mask pair or None, caption under the pair)
MAPS = {
    "gemma-3-12b": (
        local_global("The 48 layers, first to last", 48, 6, "1,024",
                     notes=[ALIKE, cache(48, 8, 1024, 131072, 8192, 8192)]),
        pair("1,024"), TEXT_ONLY),
    "gemma-4-31b": (
        local_global("The 60 layers, first to last", 60, 6, "1,024",
                     notes=["The two kinds also differ in key-value head count and head width (see the drawing).",
                            cache(60, 10, 1024, 262144, 16384, 8192)]),
        pair("1,024"), TEXT_ONLY),
    "olmo-3-7b": (
        local_global("The 32 layers, first to last", 32, 4, "4,096",
                     notes=[ALIKE, cache(32, 8, 4096, 65536, 16384, 16384)]),
        pair("4,096"), "Both kinds of layer are causal."),
    "exaone-4-32b": (
        local_global("The 64 layers, first to last", 64, 4, "4,096",
                     notes=["Local layers also rotate their queries and keys; global layers do not.",
                            cache(64, 16, 4096, 131072, 4096, 4096)]),
        pair("4,096"), "Both kinds of layer are causal."),
    "diffusiongemma-26b": (
        dict(title="The 30 layers, first to last", layers=30, group=6, other=every(6),
             base="windowed: about 1,024 prompt tokens", odd="full: the whole prompt",
             notes=["Both kinds see the whole canvas."]),
        pair("about 1,024", local_title="Sliding-window layer", global_title="Full layer", edges=(8,),
             local=lambda r, c: windowed(r, c) if r < 8 else c >= 4, full=lambda r, c: c <= r if r < 8 else True,
             reach="the whole prompt"),
        "Squares 1–8 are the prompt and 9–12 the canvas. Prompt text is read causally, in the encoder, and the tokens "
        "of one image see each other. Canvas tokens see the whole prompt, or in sliding layers about its last 1,024 "
        "tokens, and all of the canvas."),
    "smollm3-3b": (
        dict(title="The 36 layers, first to last", layers=36, group=4, other=every(4),
             base="with rotary position encoding", odd="with no position encoding",
             notes=["Every layer attends to all earlier tokens."]), None, None),
    "deepseek-coder-v2-lite": (first_dense(27), None, None),
    "llada2-mini": (first_dense(20), None, None),
    "llada2-flash": (first_dense(32), None, None),
}


MAPS["gemma-4-26b"] = (
    local_global("The 30 layers, first to last", 30, 6, "1,024",
                 notes=["The two kinds also differ in key-value head count and head width (see the drawing).",
                        cache(30, 5, 1024, 262144, 8192, 4096)]),
    pair("1,024"), TEXT_ONLY)
for _size, _layers in (("20b", 24), ("120b", 36)):
    MAPS[f"gpt-oss-{_size}"] = (
        local_global(f"The {_layers} layers, first to last", _layers, 2, "128",
                     notes=["Same matrix sizes in every layer; the two kinds differ only in reach.",
                            cache(_layers, _layers // 2, 128, 131072, 2048, 2048)]),
        pair("128"), "Both kinds of layer are causal.")
MAPS["llama-4-scout"] = (
    dict(title="The 48 layers, first to last", layers=48, group=4, other=every(4),
         base="chunked, with rotary positions", odd="full, with no position encoding",
         notes=["Key–value cache at 1,048,576 tokens, BF16: 49.1 GiB if chunked layers keep one chunk; 192 GiB if all keep everything."]),
    pair("8,192", local_title="Chunked layer", global_title="Full layer", edges=(4, 8), full_edges=(),
         local=lambda r, c: r // 4 == c // 4 and c <= r),
    "Both kinds of layer are causal. A chunked layer starts afresh at each boundary, so it is not a sliding window.")



def fading(r, c):
    """Reached through a state: every earlier token, less and less. The rate drawn is only an illustration."""
    return max(0.2, 0.82 ** (r - c)) if c <= r else False


def _hybrid_grids():
    return dict(local_title="Mamba layer", global_title="Attention layer", full=causal, window="fading: through a fixed-size state",
                local=fading, reach="every earlier token, directly")


def _state_grid(title):
    return dict(title=title, sees=fading, under="every earlier token, through the state")


SHADE = "The shading is an illustration: how much an earlier token still counts depends on the input."
MAPS["falcon-mamba-7b"] = (dict(title="The 64 layers, first to last", layers=64, group=8, across=2, kind=lambda i: 0,
                                kinds=[("Mamba layers", "lin")]), _state_grid("Every layer: Mamba"), SHADE)
MAPS["rwkv-7-7b"] = (dict(title="The 32 layers, first to last", layers=32, group=8, across=2, kind=lambda i: 0,
                          kinds=[("layers, each time-mix then channel-mix", "lin")]),
                     _state_grid("Every layer: a matrix state"), SHADE)
MAPS["nemotron-h-8b"] = (
    dict(title="The 52 layers, first to last", layers=52, group=11,
         kind=lambda i: 2 if i in (7, 18, 29, 40) else 0 if i in (0, 2, 4, 6, 9, 11, 13, 15, 17, 20, 22, 24, 26, 28,
                                                                 31, 33, 35, 37, 39, 42, 44, 46, 48, 50) else 1,
         kinds=[("Mamba-2 layers", "lin"), ("feed-forward layers", "ff"), ("attention layers", "attn")]),
    _hybrid_grids(), SHADE)
MAPS["granite-4-h-tiny"] = (
    dict(title="The 40 layers, first to last", layers=40, group=10, kind=lambda i: 1 if i % 10 == 5 else 0,
         kinds=[("Mamba-2 layers", "lin"), ("attention layers", "attn")],
         notes=["Every layer is followed by its experts."]),
    _hybrid_grids(), SHADE)
MAPS["jamba-1-5-mini"] = (
    dict(title="The 32 layers, first to last", layers=32, group=8, across=2,
         kind=lambda i: 2 if i % 8 == 4 else 1 if i % 2 else 0,
         kinds=[("Mamba layers with a dense feed-forward", "lin"), ("Mamba layers with experts", "ff"),
                ("attention layers with a dense feed-forward", "attn")]),
    _hybrid_grids(), SHADE)

MAPS["e2d2-owt"] = (dict(title="The 12 layers: encoder, then decoder", layers=12, group=10, other=lambda i: i >= 10,
                         base="encoder layers, run once per block", odd="decoder layers, run at every step"), None, None)
MAPS["mistral-7b"] = MAPS["starcoder2-15b"] = (None, dict(
    title="Every layer: a sliding window", sees=windowed, under="4 squares stand for 4,096 tokens"),
    "Every layer is causal and looks only at the last 4,096 tokens.")

# LaViDa's script reads the image and prompt once, into a cache, before any answer token exists
MAPS["lavida-llada"] = (None, dict(
    title="With the prefix cache", sees=lambda r, c: r >= 8 or c < 8, edges=(8,),
    under="squares 1–8 image and prompt, 9–12 answer"),
    "There is no causal mask. With the prefix cache, which predict.py turns on, the image and prompt are read once "
    "and do not see the answer; the answer sees everything. Without the cache, every token sees every token.")

CAUSAL = (dict(title="Every layer: causal attention", sees=causal, under="each token sees itself and all earlier ones"),
          "Attention in every layer is causal: no token sees a later one.")
BOTH = (dict(title="Every layer: bidirectional attention", sees=lambda r, c: True, under="every token sees every token"),
        "There is no causal mask. An autoregressive model would hide the upper half of this grid.")


def uniform(layers, pillar, model):
    """The map for a model whose layers are all alike, apart from a possible dense first one."""
    words = " ".join(str(x) for note in model["notes"] for x in note)
    if "layer 1 is dense" in words:
        return first_dense(layers)
    base = {"ar": "layers, all alike, with causal attention", "diffusion": "layers, all alike, attending both ways",
            "block": "layers, all alike, with block-causal attention"}[pillar]
    return dict(title=f"The {layers} layers, first to last", layers=layers, group=10, other=lambda i: False, base=base)


def figures(key, name, pillar, model):
    """(figure HTML, the same content as a definition list for screen readers).

    Every page gets a layer map. Pages without a mask figure of their own also get the attention grid.
    """
    spec, masks, caption = MAPS.get(key, (None, None, None))
    spec = spec or uniform(int(model["n"].rstrip("×")), pillar, model)
    if key not in MAPS and pillar != "block":
        masks, caption = CAUSAL if pillar == "ar" else BOTH
    if key == "wedlm-8b":    # a block model on an ordinary causal mask, with the tokens reordered
        spec = dict(spec, base="layers, all alike, with causal attention",
                    notes=["Tokens are reordered before the mask is applied (see the mask figure)."])
    if key == "mistral-7b" or key == "starcoder2-15b":
        spec = dict(spec, base="layers, all windowed to the last 4,096 tokens")
    frame = lambda body, words: f'''
        <figure class="wide">
          <div class="frame ll-diagram">{body}</div>
          <figcaption>{words}</figcaption>
        </figure>'''
    html = frame(layer_map(spec, name), "One square per layer, in the order a token passes through them.")
    if masks:
        html += frame(mask_grids(masks, name), caption)
    if "kinds" in spec:
        words = [f"{label}: layers " + ", ".join(str(i + 1) for i in range(spec["layers"]) if spec["kind"](i) == k)
                 for k, (label, _) in enumerate(spec["kinds"])] + spec.get("notes", [])
        return html, f'          <dt>{spec["title"]}</dt>' + "".join(f"<dd>{w}</dd>" for w in words)
    odd = ", ".join(str(i + 1) for i in range(spec["layers"]) if spec["other"](i))
    words = ([f'{spec["odd"]}: layer{"s" if "," in odd else ""} {odd}', f'all other layers: {spec["base"]}'] if odd else
             [f'{spec["layers"]} {spec["base"]}']) + spec.get("notes", [])
    return html, f'          <dt>{spec["title"]}</dt>' + "".join(f"<dd>{w}</dd>" for w in words)
