"""For every model page: the attention heads, and a bar showing where the weights are.

Each builder leaves its numbers in model["facts"], made by facts(). The parts have to add up to the model's total.
"""
from arch_cards import BOX, GREY
from layer_maps import square, svg, text

WIRE = "#94a3b8"


def facts(total, heads, parts, note=None):
    """heads: kinds of attention layer. parts: (label, weights, BOX colour); empty ones are left out."""
    parts = [p for p in parts if p[1]]
    found = sum(p[1] for p in parts)
    assert found == total, f"weights by part add to {found:,}, not {total:,}"
    return dict(total=total, heads=heads, parts=parts, note=note)


def kind(qh, kvh, width, layers, label=None, latent=None):
    """latent = (compressed, rotary) for latent attention."""
    return dict(qh=qh, kvh=kvh, width=width, layers=layers, label=label, latent=latent)


def usual(total, heads, emb, attn, ff, norms, out=0, extra=None, ff_label="Feed-forward"):
    return facts(total, heads, [("Embedding" if out else "Embedding, shared with output", emb, "soft"),
                                ("Attention", attn, "attn"), (ff_label, ff, "ff"), ("Output head", out, "lin"),
                                ("Norms", norms, "norm")] + ([(extra[0], extra[1], "x")] if extra else []))


def extend(f, label, weights):
    """The same model with something bolted on: an image encoder, adapters."""
    return facts(f["total"] + weights, f["heads"], f["parts"] + [(label, weights, "x")], f["note"])


# Qwen3-8B and LLaDA-8B are described by hand in arch_cards.py, so their numbers are here.
def _dense(layers, kvh, vocab, qk_norm, total):
    d = 4096
    emb = vocab * d
    attn = layers * (2 * d * d + 2 * d * kvh * 128 + (2 * 128 if qk_norm else 0))
    return usual(total, [kind(32, kvh, 128, layers)], emb, attn, layers * 3 * d * 12288, layers * 2 * d + d, emb)


BY_HAND = {"qwen3-8b": _dense(36, 8, 151936, True, 8_190_735_360),
           "llada-8b": _dense(32, 32, 126464, False, 8_015_581_184)}


# ---------------------------------------------------------------------------
def _cache(kinds):
    """Bytes of keys and values for 1,000 tokens, at BF16."""
    return sum(k["layers"] * 1000 * 2 * (sum(k["latent"]) if k["latent"] else 2 * k["kvh"] * k["width"])
               for k in kinds)


def _mib(n):
    return f"{n / 2 ** 20:,.0f} MiB"


def _words(f):
    """The sentences under the head drawing."""
    kinds, out = f["heads"], []
    k = kinds[0]
    if len(kinds) == 1:
        per = k["qh"] // k["kvh"]
        if k["latent"]:
            expanded = k["layers"] * 1000 * 2 * k["qh"] * (k["latent"][1] + 2 * k["width"])
            return [f"Latent attention lets keys and values be kept as one vector, {k['latent'][0]} + {k['latent'][1]} wide.",
                    f"Kept that way, 1,000 tokens take {_mib(_cache(kinds))} at BF16.",
                    f"The released modeling code caches them expanded: {_mib(expanded)}."]
        elif per > 1:
            out.append(f"Each key and value head serves {per} query heads.")
        else:
            out.append("Every query head has its own key and value head.")
    if f["note"]:
        out.append(f["note"])
        return out
    line = f"Keys and values for 1,000 tokens, BF16: {_mib(_cache(kinds))}"
    if len(kinds) == 1 and not k["latent"] and k["qh"] > k["kvh"]:
        line += f"; with {k['qh']} key and value heads, {_mib(_cache([dict(k, kvh=k['qh'])]))}"
    out.append(line + ".")
    if f.get("after"):
        out.append(f["after"])
    return out


def _title(k):
    if k["latent"]:
        return f"{k['qh']} query heads, one compressed key–value vector"
    head = f"{k['qh']} query heads, {k['kvh']} key and value heads"
    return f"{k['label']}: {head}" if k["label"] else head


def heads_figure(f, name):
    o, top = [], 0
    for k in f["heads"]:
        qh, groups = k["qh"], 1 if k["latent"] else k["kvh"]
        per = qh // groups
        gap = 2 if per == 1 else 10 if groups > 4 else 20
        step = min(24, (836 - (groups - 1) * gap) / qh)
        side = step - 2
        x0 = (860 - (qh * step - 2 + (groups - 1) * gap)) / 2
        o.append(text(430, top + 24, _title(k), 18, 700))
        for g in range(groups):
            x = x0 + g * (per * step + gap)
            w = per * step - 2
            o.append(f'<rect x="{x:.1f}" y="{top + 44}" width="{w:.1f}" height="30" rx="5" fill="{BOX["attn"][0]}" '
                     f'stroke="{BOX["attn"][1]}" stroke-width="1.4"/>')
            label = f"{k['latent'][0]} + {k['latent'][1]} wide" if k["latent"] else g + 1
            if w >= 16:
                o.append(text(f"{x + w / 2:.1f}", top + 64, label, 12.5, 700))
            for i in range(per):
                left = x + i * step
                o.append(f'<path d="M{x + w / 2:.1f},{top + 74} L{left + side / 2:.1f},{top + 96}" stroke="{WIRE}" '
                         'stroke-width="1.1" fill="none"/>')
                o.append(square(round(left, 1), top + 96, round(side, 1), BOX["ff"], 4 if side > 14 else 2))
        top += 96 + side + 22
        kv = "compressed keys and values" if k["latent"] else f"key and value head ({k['width']} wide)"
        o.append(square(248, top - 7, 20, BOX["attn"], 4))
        o.append(text(278, top + 8, kv, 15, a="start"))
        o.append(square(538, top - 7, 20, BOX["ff"], 4))
        o.append(text(568, top + 8, "query head", 15, a="start"))
        top += 34
    for line in _words(f):
        o.append(text(430, top + 8, line, 14.5, 400, GREY))
        top += 22
    return svg(top + 6, o, f"{name}: attention heads")


LENGTHS = (1_000, 8_000, 100_000)    # the same three on every page, so pages can be compared


def _size(n):
    if n >= 2 ** 30:
        return f"{n / 2 ** 30:.1f} GiB"
    return f"{n / 2 ** 20:,.0f} MiB" if n >= 10 * 2 ** 20 else f"{n / 2 ** 20:.1f} MiB"


def _state_words(s):
    held = [f"{_size(s['fixed'] + s['per_token'] * L)} after {L:,} tokens" for L in LENGTHS]
    return s["rows"] + ["Held for one sequence, BF16: " + ", ".join(held) + "."] + ([s["note"]] if s["note"] else [])


def state_figure(s, name):
    """For models that keep a state: what stays between tokens, and how it grows."""
    o = [text(430, 24, "What is kept between tokens", 18, 700)]
    y = 56
    for i, row in enumerate(s["rows"]):
        o.append(square(62, y - 14, 18, BOX["lin" if i == 0 else "attn"], 4))
        o.append(text(90, y, row, 14.5, a="start"))
        y += 26
    most = s["fixed"] + s["per_token"] * LENGTHS[-1]
    y += 12
    for L in LENGTHS:
        o.append(text(160, y + 19, f"{L:,} tokens", 14.5, 600, a="end"))
        x = 176.0
        for colour, value in (("lin", s["fixed"]), ("attn", s["per_token"] * L)):
            w = 540 * value / most
            if value:
                w = max(w, 3)
                fill, stroke = BOX[colour]
                o.append(f'<rect x="{x:.1f}" y="{y}" width="{w:.1f}" height="28" rx="4" fill="{fill}" stroke="{stroke}" '
                         'stroke-width="1.4"/>')
                x += w
        o.append(text(f"{x + 10:.1f}", y + 19, _size(s["fixed"] + s["per_token"] * L), 14.5, 700, a="start"))
        y += 40
    if s["note"]:
        o.append(text(430, y + 14, s["note"], 14, 400, GREY))
        y += 24
    return svg(y + 8, o, f"{name}: what is kept between tokens")


def _short(n):
    return f"{n / 1e9:.2f}B" if n >= 1e8 else f"{n / 1e6:.1f}M" if n >= 1e6 else f"{n / 1e3:.0f}k"


def _share(n, total):
    return f"{100 * n / total:.1f}%" if n / total >= 0.001 else "under 0.1%"


def bar_figure(f, name):
    total = f["total"]
    size = f"{total / 1e9:.2f} billion" if total >= 1e9 else f"{total / 1e6:.0f} million"
    o = [text(430, 24, f"Where the {size} weights are{f.get('scope', '')}", 18, 700)]
    x = 30.0
    for label, n, colour in f["parts"]:
        w = 800 * n / total
        if w >= 3:
            fill, stroke = BOX[colour]
            o.append(f'<rect x="{x + 1:.1f}" y="44" width="{w - 2:.1f}" height="44" rx="4" fill="{fill}" '
                     f'stroke="{stroke}" stroke-width="1.4"/>')
            if w > 56:
                o.append(text(f"{x + w / 2:.1f}", 71, f"{100 * n / total:.0f}%", 14, 700))
        x += w
    y = 122
    for i, (label, n, colour) in enumerate(f["parts"]):
        o.append(square(190, y + i * 28 - 14, 18, BOX[colour], 4))
        o.append(text(218, y + i * 28, label, 15, a="start"))
        o.append(text(590, y + i * 28, _short(n), 15, 700, a="end"))
        o.append(text(675, y + i * 28, _share(n, total), 14, 400, GREY, a="end"))
    return svg(y + len(f["parts"]) * 28, o, f"{name}: where the weights are")


def figures(key, name, pillar, f):
    """(figure HTML, the same content as definition lists for screen readers)."""
    if key == "lavida-llada":
        f = dict(f, after="The prefix cache keeps those of the image and prompt; the rest are rebuilt at every step.")
    elif pillar == "diffusion":
        f = dict(f, after="With no causal mask, they are rebuilt at every denoising step.")
    frame = lambda body, words: f'''
        <figure class="wide">
          <div class="frame ll-diagram">{body}</div>
          <figcaption>{words}</figcaption>
        </figure>'''
    html, words = "", ""
    if f["heads"]:
        html += frame(heads_figure(f, name), "One square per query head, joined to the keys and values it reads.")
        words += "          <dt>Attention heads</dt>" + "".join(
            f"<dd>{w}</dd>" for w in [_title(k) for k in f["heads"]] + _words(f))
    if f.get("state"):
        html += frame(state_figure(f["state"], name), "Memory held for one sequence while text is generated.")
        words += ("\n" if words else "") + "          <dt>Kept between tokens</dt>" + "".join(
            f"<dd>{w}</dd>" for w in _state_words(f["state"]))
    html += frame(bar_figure(f, name), "Weights by part, counted from the matrix shapes.")
    words += f"\n          <dt>Where the weights are{f.get('scope', '')}</dt>" + "".join(
        f"<dd>{label}: {_short(n)}, {_share(n, f['total'])}</dd>" for label, n, _ in f["parts"])
    return html, words
