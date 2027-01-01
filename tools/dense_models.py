"""The dense autoregressive models.

Sizes are from each model's config, modeling code and weight-file headers, and every total is checked at build
time. Models with the usual pre-norm layer use the shared builder; the others draw their layer here.
"""
import head_figures
from arch_cards import BLUE, BOX, GREY, window
from code_models import build as transformer, code, n, paper, see, weights

NAVY = "#1e2a3b"
END_TURN = [("End-of-turn token", "&lt;|im_end|&gt; (ID 151645)"), ("Padding token", "&lt;|endoftext|&gt; (ID 151643)")]
LLAMA_ROPE = ", with Llama 3 frequency scaling (wavelengths over 8,192 positions stretched 8&times;, shorter ones less or not at all)"


def standard(a):
    def go():
        model, page = transformer(a)
        model["window"].update(a.get("window_extra", {}))
        if a.get("rope_skips"):    # some layers use no rotary embedding
            model["rope"] = "RoPE*"
            model["notes"] = [(x[0], x[1], "* " + x[2], a["rope_skips"]) if x[0] == 751 else x for x in model["notes"]]
        return model, page
    return go


# ---------------------------------------------------------------------------
# A decoder layer drawn as a stack, for norms after the sublayers and for two layer types.
def stack(m, a, attn_label, attn_sub, ff_label, ff_sub, notes, pre, post, rope, panel=None, scalar=False,
          soft="Softmax (AR Decode)", lin="Linear (LM Head)", emb="Input Embedding", emb_sub=None):
    o, cx = [], 534

    def t(x, y, s, size=16, w=400, fill=NAVY, a="middle", mono=False):
        c = ' class="m"' if mono else ""
        o.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{w}" fill="{fill}" text-anchor="{a}"{c}>{s}</text>')

    def rect(x, y, w, h, fill, stroke, r=10, sw=2):
        o.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>')

    def box(y, w, h, k, title, sub=None, fs=16, x=cx):
        rect(x - w / 2, y, w, h, *BOX[k])
        if sub:
            t(x, y + h / 2 - 3, title, fs, 700)
            t(x, y + h / 2 + 18, sub, 12.5, 600, "#1e40af", mono=True)
        else:
            t(x, y + h / 2 + 6, title, fs, 700)

    def path(d, col="#334155", head=True, dash=None, cls=""):
        end = f' marker-end="url(#{m["id"]}-{"b" if col == BLUE else "a"})"' if head else ""
        ds = f' stroke-dasharray="{dash}"' if dash else ""
        o.append(f'<path d="{d}" fill="none" stroke="{col}" stroke-width="2.2"{ds}{end}{cls}/>')

    def plus(y):
        o.append(f'<circle cx="{cx}" cy="{y}" r="14" fill="#fff2cc" stroke="#c9a94e" stroke-width="2.2"/>')
        t(cx, y + 8, "+", 22, 700)

    # positions, from the top down
    at = {}
    cur = 264

    def place(name, h, gap=20):
        nonlocal cur
        at[name] = (cur, cur + h)
        cur += h + gap

    if scalar:
        place("scalar", 28)
    place("plus2", 28)
    if post:
        place("post2", 30)
    place("ff", 62)
    if pre:
        place("pre2", 30)
    tap2 = cur - 4
    cur += 10
    place("plus1", 28)
    if post:
        place("post1", 30)
    place("attn", 70, 0)
    split = cur + 62
    cur = split + 14
    if pre:
        place("pre1", 30, 0)
    tap1 = cur + 14
    bottom = cur + 30
    emb_top = bottom + 30
    height = emb_top + 160

    # the straight line up the middle, one arrow into each element
    order = [k for k in ("plus1", "post1") if k in at][::-1]
    chain = [(emb_top, emb_top + 66)]
    if pre:
        chain.append(at["pre1"])
    path(f"M{cx},{emb_top} L{cx},{at['pre1'][1] + 1 if pre else split}", head=pre)
    if pre:
        path(f"M{cx},{at['pre1'][0]} L{cx},{split}", head=False)
    path(f"M{cx},{at['attn'][0]} L{cx},{at['post1' if post else 'plus1'][1] + 1}")
    if post:
        path(f"M{cx},{at['post1'][0]} L{cx},{at['plus1'][1] + 1}")
    path(f"M{cx},{at['plus1'][0]} L{cx},{at['pre2' if pre else 'ff'][1] + 1}")
    if pre:
        path(f"M{cx},{at['pre2'][0]} L{cx},{at['ff'][1] + 1}")
    path(f"M{cx},{at['ff'][0]} L{cx},{at['post2' if post else 'plus2'][1] + 1}")
    if post:
        path(f"M{cx},{at['post2'][0]} L{cx},{at['plus2'][1] + 1}")
    if scalar:
        path(f"M{cx},{at['plus2'][0]} L{cx},{at['scalar'][1] + 1}")

    g0 = 250
    o.insert(0, f'<rect x="304" y="{g0}" width="460" height="{bottom - g0}" rx="30" fill="#eef2f7" stroke="#94a3b8" stroke-width="2"/>')
    path(f"M{cx},{at['scalar' if scalar else 'plus2'][0]} L{cx},227")

    box(30, 330, 52, "soft", soft, fs=17)
    box(108, 330, 52, "lin", lin, fs=17)
    box(186, 240, 40, "norm", "Final RMSNorm")
    path(f"M{cx},108 L{cx},83")
    path(f"M{cx},186 L{cx},161")

    if scalar:
        box(at["scalar"][0], 220, 28, "x", "× layer scalar", fs=14)
    for k in ("plus1", "plus2"):
        plus(at[k][0] + 14)
    for k, label in (("post2", "RMSNorm"), ("pre2", "Pre-RMSNorm"), ("post1", "RMSNorm"), ("pre1", "Pre-RMSNorm")):
        if k in at:
            box(at[k][0], 200, 30, "norm", label, fs=14)
    box(at["ff"][0], 320, 62, "ff", ff_label, ff_sub, 16)

    ay = at["attn"][0]
    box(ay, 330, 70, "attn", attn_label, attn_sub, 17)
    path(f"M{cx - 130},{split} L{cx + 130},{split}", head=False)
    for x, l, dx in ((cx - 130, "Q", -24), (cx, "K", 22), (cx + 130, "V", 22)):
        path(f"M{x},{split} L{x},{ay + 71}")
        t(x + dx, split - 8, l, 17, 700)
    rect(cx - 112, ay + 84, 90, 26, *BOX["norm"], r=8)
    t(cx - 67, ay + 102, rope, 12.5, 700, "#7a5c0a")

    # residual wires
    for tap, plus_at in ((tap1, "plus1"), (tap2, "plus2")):
        y = at[plus_at][0] + 14
        path(f"M{cx},{tap} L{334 + 14},{tap} Q334,{tap} 334,{tap - 14} L334,{y + 14} Q334,{y} 348,{y} L{cx - 16},{y}", BLUE)

    t(250, ay - 70, m["n"], 36, 700, BLUE)
    t(250, ay - 42, m["nsub"], 13, 700, GREY, mono=True)
    box(emb_top, 390, 66, "emb", emb, emb_sub, 17)
    path(f"M{cx},{emb_top + 120} L{cx},{emb_top + 67}")
    t(cx, emb_top + 148, m.get("input", "Inputs (Token IDs)"), 18, 700)

    anchor = {"soft": (56, 165), "lin": (134, 165), "ff": (at["ff"][0] + 31, 160), "attn": (ay + 12, 165),
              "rope": (ay + 112, 165), "emb": (emb_top + 33, 195)}
    for key, title, *lines in notes:
        y, half = anchor[key]
        path(f"M{cx + half + 8},{y} L788,{y}", "#cbd5e1", False, "7 6")
        t(800, y - 4, title, 17, 700, a="start")
        for i, s in enumerate(lines):
            t(800, y + 19 + i * 20, s, 14.5, 400, GREY, "start")

    # the window, level with the attention block it opens
    top = max(8, ay - 250)
    rect(cx - 165, ay, 330, 70, "none", BOX["attn"][1], 12, 5)
    for y0, y1 in ((ay, top + 4), (ay + 70, top + 510)):
        path(f"M{cx - 165},{y0} L204,{y1}", BOX["attn"][1], False, "10 8", ' opacity="0.9"')
        o[-1] = f'<g class="ll-leader">{o[-1]}</g>'

    mk = lambda i, c: (f'<marker id="{m["id"]}-{i}" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" '
                       f'orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="{c}"/></marker>')
    main = (f'<svg class="arch ll-main" viewBox="204 8 896 {height - 8}" role="img" aria-label="{m["name"]} decoder layer">'
            f'<defs>{mk("a", "#334155")}{mk("b", BLUE)}</defs>{"".join(o)}</svg>')
    side = panel or window(m["id"], **m["window"])
    side = side.replace("<svg ", f'<svg style="--at:{(top - 8) / 1336 * 100:.2f}%" ', 1)
    return f'<div class="ll-zoom">{side}{main}</div>'


def stacked(a, **k):
    """build() for the text and tables, with the layer drawn by stack()."""
    def go():
        model, page = transformer(a)
        model["id"] = k.pop("id")
        model["window"].update(a.get("window_extra", {}))
        notes = k["notes"]
        model["svg"] = stack(model, a, **k)
        # the same notes, for readers who cannot see the drawing
        order = ("soft", "lin", "ff", "attn", "rope", "emb")
        model["notes"] = [(0, 0, title, *lines) for key, title, *lines in
                          sorted(notes, key=lambda x: -order.index(x[0]))][::-1]
        page["params"]["Network"] = [(x, y) for x, y in page["params"]["Network"] if x != "Sliding window"] + a["network"]
        return model, page
    return go


def cards(groups, footer, label):
    """A panel of text cards, in place of the zoom window, for two unlike attention layers."""
    o = []
    for y, title, lines in zip((400, 662), *zip(*groups)):
        o.append(f'<rect x="2" y="{y}" width="436" height="244" rx="18" fill="#eef2f7" stroke="{BOX["attn"][1]}" stroke-width="3"/>')
        o.append(f'<text x="220" y="{y + 34}" font-size="18" font-weight="700" fill="{NAVY}" text-anchor="middle">{title}</text>')
        for i, s in enumerate(lines):
            w, col = (700, NAVY) if s.startswith("W_") else (400, GREY)
            o.append(f'<text x="220" y="{y + 68 + i * 29}" font-size="15.5" font-weight="{w}" fill="{col}" text-anchor="middle">{s}</text>')
    o.append(f'<text x="220" y="936" font-size="14" font-weight="600" fill="{NAVY}" text-anchor="middle">{footer}</text>')
    return f'<svg class="arch ll-win" viewBox="0 396 440 548" role="img" aria-label="{label}">{"".join(o)}</svg>'


# ---------------------------------------------------------------------------
QWEN_DEFAULTS = {"Default sampling": [("Temperature", "0.7"), ("Top-p", "0.8"), ("Top-k", "20"), ("Repetition penalty", "1.05")]}

SPECS = {
    "qwen2-5-7b": dict(row=("ar", "Qwen2.5"), build=standard(dict(
        name="Qwen2.5-7B", developer="Alibaba", size="7.6B, dense", released="September 2024", license="Apache 2.0",
        d=3584, layers=28, qh=28, kvh=4, head=128, ffn=18944, vocab=152064, theta=1_000_000, bias="qkv", eps="1e-6",
        total=7_615_616_512,
        links=[paper("2412.15115"), code("QwenLM/Qwen3"), weights("Qwen/Qwen2.5-7B-Instruct")],
        abstract="Qwen2.5 is Alibaba's 2024 family of language models, from 0.5B to 72B parameters. This page draws the "
                 "7B model. The code model " + see("qwen2-5-coder-7b", "Qwen2.5-Coder-7B") + " and the diffusion model "
                 + see("dream-7b", "Dream-7B") + " start from it.",
        features=[
            ("Very few key heads", "28 query heads share 4 key and value heads, which makes the KV cache seven times smaller than with 28."),
            ("Biases on Q, K and V", "The query, key and value projections have bias terms; the output projection does not."),
            ("More data", "The family was pretrained on up to 18 trillion tokens; Qwen2 used 7 trillion."),
            ("Long context", "Up to 131,072 tokens, with YaRN added to the released configuration."),
        ],
        training=[("Pretraining, the family", "up to 18 trillion tokens")],
        context=[("Context length", "up to 131,072 with YaRN"), ("max_position_embeddings in config", "32,768")],
        tokens=END_TURN, extra=QWEN_DEFAULTS))),

    "qwen2-5-72b": dict(row=("ar", "Qwen2.5-72B"), build=standard(dict(
        name="Qwen2.5-72B", developer="Alibaba", size="72.7B, dense", released="September 2024",
        license="Qwen License", d=8192, layers=80, qh=64, kvh=8, head=128, ffn=29568, vocab=152064, theta=1_000_000,
        bias="qkv", eps="1e-6", total=72_706_203_648,
        links=[paper("2412.15115"), code("QwenLM/Qwen3"), weights("Qwen/Qwen2.5-72B-Instruct")],
        abstract="The largest open-weight model of the Qwen2.5 family. It has the same layer design as "
                 + see("qwen2-5-7b", "Qwen2.5-7B") + ", more than twice as wide and with 80 layers. Unlike the 7B, it "
                 "is released under the Qwen License, not Apache 2.0.",
        features=[
            ("Grouped-query attention", "64 query heads share 8 key and value heads."),
            ("Deep and wide", "80 layers of width 8,192."),
            ("Biases on Q, K and V", "The query, key and value projections have bias terms; the output projection does not."),
            ("More data", "The family was pretrained on up to 18 trillion tokens; Qwen2 used 7 trillion."),
        ],
        training=[("Pretraining, the family", "up to 18 trillion tokens")],
        context=[("Context length", "up to 131,072 with YaRN"), ("max_position_embeddings in config", "32,768")],
        tokens=END_TURN, extra=QWEN_DEFAULTS))),

    "llama-3-1-8b": dict(row=("ar", "Llama 3 / 3.1 / 3.2"), build=standard(dict(
        name="Llama 3.1 8B", developer="Meta", size="8B, dense", released="July 2024",
        license="Llama 3.1 Community License", d=4096, layers=32, qh=32, kvh=8, head=128, ffn=14336, vocab=128256,
        theta=500_000, eps="1e-5", rope_note=LLAMA_ROPE, total=8_030_261_248,
        links=[paper("2407.21783"), code("meta-llama/llama-models"), weights("meta-llama/Llama-3.1-8B-Instruct")],
        abstract="Llama 3.1 is Meta's July 2024 update of Llama 3, with a context of 128K tokens. This page draws the "
                 "8B model, a plain decoder-only transformer that many other models start from. The family's later "
                 "1B and 3B models (3.2) tie the output layer to the embedding; the 8B does not.",
        features=[
            ("Grouped-query attention", "32 query heads share 8 key and value heads."),
            ("Long context", "Low rotary frequencies are slowed up to 8 times, and further pretraining on long inputs took the context from 8K to 128K."),
            ("Large pretraining", "About 15 trillion tokens of public data."),
            ("Tool use", "The instruct model was tuned to call functions."),
        ],
        training=[("Pretraining", "about 15 trillion tokens")],
        context=[("Context length", "131,072"), ("Knowledge cutoff", "December 2023")],
        tokens=[("Beginning-of-text token", "ID 128,000"), ("End-of-turn token", "&lt;|eot_id|&gt; (ID 128009)")],
        extra={"Default sampling": [("Temperature", "0.6"), ("Top-p", "0.9")]}))),

    "llama-3-3-70b": dict(row=("ar", "Llama 3.3-70B"), build=standard(dict(
        name="Llama 3.3 70B", developer="Meta", size="70.6B, dense", released="December 2024",
        license="Llama 3.3 Community License", d=8192, layers=80, qh=64, kvh=8, head=128, ffn=28672, vocab=128256,
        theta=500_000, eps="1e-5", rope_note=LLAMA_ROPE, total=70_553_706_496,
        links=[("model card", "https://github.com/meta-llama/llama-models/blob/main/models/llama3_3/MODEL_CARD.md"),
               ("Llama 3 paper", "https://arxiv.org/abs/2407.21783"), code("meta-llama/llama-models"),
               weights("meta-llama/Llama-3.3-70B-Instruct")],
        abstract="Llama 3.3 is an instruction-tuned 70B model released on its own. It has the same shape as Llama 3.1 "
                 "70B, which its model card names as the base, with new post-training. The smaller "
                 + see("llama-3-1-8b", "Llama 3.1 8B") + " shares the layer design.",
        features=[
            ("Better tuning, same shape", "Meta reports MATH rising from 68.0 to 77.0 and HumanEval from 80.5 to 88.4 over Llama 3.1 70B Instruct."),
            ("Grouped-query attention", "64 query heads share 8 key and value heads."),
            ("Long context", "131,072 tokens."),
            ("Synthetic tuning data", "Over 25 million synthetic examples in fine-tuning."),
        ],
        training=[("Pretraining", "about 15 trillion tokens")],
        context=[("Context length", "131,072"), ("Knowledge cutoff", "December 2023")],
        tokens=[("Beginning-of-text token", "ID 128,000"), ("End-of-turn token", "&lt;|eot_id|&gt; (ID 128009)")],
        extra={"Default sampling": [("Temperature", "0.6"), ("Top-p", "0.9")]}))),

    "deepseek-r1-distill-32b": dict(row=("ar", "DeepSeek-R1-Distill"), build=standard(dict(
        name="DeepSeek-R1-Distill-Qwen-32B", developer="DeepSeek", size="32.8B, dense", released="January 2025",
        license="MIT; base is Apache 2.0", d=5120, layers=64, qh=40, kvh=8, head=128, ffn=27648, vocab=152064,
        theta=1_000_000, bias="qkv", eps="1e-5", total=32_763_876_352,
        links=[paper("2501.12948"), code("deepseek-ai/DeepSeek-R1"), weights("deepseek-ai/DeepSeek-R1-Distill-Qwen-32B")],
        abstract="The R1 distilled models are ordinary open models fine-tuned on reasoning written by DeepSeek-R1. The "
                 "32B one starts from Qwen2.5-32B Base. The network is unchanged; the weights, tokenizer and generation "
                 "settings differ.",
        features=[
            ("Distillation without RL", "Supervised fine-tuning on about 800,000 samples, roughly 600,000 of them reasoning."),
            ("Visible reasoning", "The model writes its chain of thought between &lt;think&gt; tags before answering."),
            ("Strong for its size", "DeepSeek reports 72.6% on AIME 2024 and 94.3 on MATH-500."),
            ("Other sizes", "1.5B, 7B, 14B and 32B start from Qwen models; 8B and 70B from Llama models."),
        ],
        training=[("Distillation data", "about 800,000 samples")],
        context=[("max_position_embeddings in config", "131,072"), ("Length used in distillation", "up to 32,768")],
        tokens=[("Beginning-of-sentence token", "ID 151,646"), ("End-of-sentence token", "ID 151,643")],
        extra={"Default sampling": [("Temperature", "0.6"), ("Top-p", "0.95")]}))),

    "phi-4-14b": dict(row=("ar", "Phi-4 / Phi-4-mini"), build=standard(dict(
        name="Phi-4", developer="Microsoft", size="14.7B, dense", released="December 2024", license="MIT",
        d=5120, layers=40, qh=40, kvh=10, head=128, ffn=17920, vocab=100352, theta=250_000, eps="1e-5",
        total=14_659_507_200,
        window_extra=dict(fused="5,120 × 7,680"),
        ff_note=["W_gate, W_up 5,120 × 17,920", "(stored as one matrix)", "W_down 17,920 × 5,120"],
        links=[paper("2412.08905"), code("microsoft/PhiCookBook"), weights("microsoft/phi-4")],
        abstract="Phi-4 is Microsoft's 14B model built around data quality, with a large share of synthetic text. Its "
                 "smaller sibling Phi-4-mini (3.8B) differs in more than size: it ties the output layer to the "
                 "embedding and rotates only three quarters of each head.",
        features=[
            ("Synthetic data", "40% of the pretraining mixture is synthetic and another 15% is synthetic rewrites of web pages; part of the code is synthetic too."),
            ("Fused projections", "Q, K and V are one stored matrix, and so are the two inputs of the feed-forward."),
            ("Grouped-query attention", "40 query heads share 10 key and value heads."),
            ("Extended context", "Pretrained at 4K, then extended to 16K with a larger rotary base."),
        ],
        training=[("Pretraining", "about 10 trillion tokens")],
        context=[("Context length", "16,384"), ("Data cutoff", "June 2024")],
        tokens=[("End-of-turn token", "&lt;|im_end|&gt; (ID 100265)"), ("End-of-text token", "ID 100257")]))),

    "mistral-7b": dict(row=("ar", "Mistral 7B & Small 3.1/3.2"), build=standard(dict(
        name="Mistral 7B", developer="Mistral", size="7.2B, dense", released="September 2023", license="Apache 2.0",
        d=4096, layers=32, qh=32, kvh=8, head=128, ffn=14336, vocab=32000, theta=10_000, eps="1e-5", window=4096,
        total=7_241_732_096,
        links=[paper("2310.06825"), code("mistralai/mistral-inference"), weights("mistralai/Mistral-7B-v0.1")],
        abstract="Mistral 7B combined grouped-query attention with a sliding window. This page draws the first release, "
                 "v0.1. Versions 0.2 and 0.3 drop the window and raise the rotary base to 1,000,000; 0.3 also enlarges "
                 "the vocabulary to 32,768. The 24B Mistral Small shapes are on the " + see("devstral-24b", "Devstral") + " page.",
        features=[
            ("Sliding window", "Each layer looks at the last 4,096 tokens; stacked layers reach further."),
            ("Rolling cache", "The key-value cache never grows past the window."),
            ("Grouped-query attention", "32 query heads share 8 key and value heads."),
            ("Small for its results", "In the authors' table it beats Llama 2 13B on every benchmark but one."),
        ],
        context=[("Length in the paper", "8,192"), ("max_position_embeddings in config", "32,768")],
        tokens=[("Beginning-of-sentence token", "&lt;s&gt; (ID 1)"), ("End-of-sentence token", "&lt;/s&gt; (ID 2)")]))),

    "smollm3-3b": dict(row=("ar", "SmolLM2 / SmolLM3"), build=standard(dict(
        name="SmolLM3-3B", developer="Hugging Face", size="3.1B, dense", released="July 2025", license="Apache 2.0",
        d=2048, layers=36, qh=16, kvh=4, head=128, ffn=11008, vocab=128256, theta=5_000_000, eps="1e-6", tied=True,
        total=3_075_098_624, rope_note=", in 27 of the 36 layers", rope_skips="not in layers 4, 8, …, 36",
        window_extra=dict(rope="RoPE*", heads="* RoPE in 27 of the 36 layers"),
        links=[("blog", "https://huggingface.co/blog/smollm3"), code("huggingface/smollm"),
               weights("HuggingFaceTB/SmolLM3-3B")],
        abstract="SmolLM3 is a small, fully documented model from Hugging Face, with its data mixtures and training "
                 "configurations published. Every fourth layer uses no position encoding at all.",
        features=[
            ("Position encoding in 3 layers of 4", "Layers 4, 8 and so on up to 36 use no rotary embedding."),
            ("One embedding table", "The output layer reuses the embedding matrix."),
            ("Two modes", "It can answer with or without written reasoning."),
            ("Long context", "Trained to 64K tokens, and 128K with YaRN switched on."),
        ],
        training=[("Pretraining", "11.2 trillion tokens")],
        context=[("Context length", "65,536; 128K with YaRN")],
        tokens=[("Beginning-of-text token", "ID 128,000"), ("End-of-turn token", "&lt;|im_end|&gt; (ID 128012)")],
        extra={"Default sampling": [("Temperature", "0.6"), ("Top-p", "0.95")]}))),
}


# ---------------------------------------------------------------------------
def olmo3():
    a = dict(
        name="Olmo 3 7B", developer="Ai2", size="7.3B, dense", released="November 2025", license="Apache 2.0",
        d=4096, layers=32, qh=32, kvh=32, head=128, ffn=11008, vocab=100278, theta=500_000, eps="1e-6", qk_whole=True,
        total=7_298_011_136,
        rope_note="; YaRN &times;8 on the 8 full layers",
        window_extra=dict(qk_norm=True, heads="QK-Norm over all 32 heads at once"),
        links=[paper("2512.13961"), code("allenai/OLMo-core"), weights("allenai/Olmo-3-7B-Instruct")],
        abstract="Olmo 3 is Ai2's fully open model: weights, data, code and intermediate checkpoints are published. It "
                 "keeps the OLMo 2 layer, which normalises after attention and after the feed-forward instead of "
                 "before them, and adds a sliding window.",
        features=[
            ("Norm after, not before", "Each sublayer reads the unnormalised residual stream; its output is normalised before being added."),
            ("Mostly windowed", "24 layers look at the last 4,096 tokens; every fourth looks at everything."),
            ("Long context", "65,536 tokens, using YaRN on the full-attention layers only."),
            ("OLMo 2 before it", "OLMo 2 has the same layer without the window, in 1B, 7B, 13B and 32B."),
        ],
        training=[("Pretraining", "up to 5.9 trillion tokens")],
        context=[("Context length", "65,536")],
        tokens=[("End-of-turn token", "&lt;|im_end|&gt; (ID 100265)"), ("End-of-text token", "ID 100257")],
        extra={"Default sampling": [("Temperature", "0.6"), ("Top-p", "0.95")]},
        network=[("Window, layers 1–3 of every 4", "4,096"), ("Window, every 4th layer", "none")])
    return stacked(
        a, id="olmo-3-7b", pre=False, post=True, rope="RoPE", attn_label="Causal MHA (32Q / 32KV)",
        attn_sub="window 4,096 · full every 4th", ff_label="SwiGLU Feed-Forward", ff_sub="4,096 → 11,008 → 4,096",
        notes=[("soft", "Output Probabilities", "[L × 100,278]"),
               ("lin", "4,096 → 100,278 logits", "W 4,096 × 100,278"),
               ("ff", "SwiGLU Feed-Forward", "W_gate, W_up 4,096 × 11,008", "W_down 11,008 × 4,096"),
               ("attn", "Multi-Head Attention", "W_Q, W_K, W_V, W_O", "4,096 × 4,096", "24 windowed, 8 full layers"),
               ("rope", "RoPE on Q & K (θ = 500k)", "full layers add YaRN ×8"),
               ("emb", "100,278 × 4,096", "output [L × 4,096]")])()


def exaone():
    a = dict(
        name="EXAONE 4.0 32B", developer="LG AI Research", size="32B, dense", released="July 2025",
        license="EXAONE AI Model License 1.2, non-commercial", d=5120, layers=64, qh=40, kvh=8, head=128, ffn=27392,
        vocab=102400, theta=1_000_000, eps="1e-5", qk_norm=True, total=32_003_216_384,
        rope_note=", in the windowed layers only, with Llama 3 style scaling (factor 16)",
        window_extra=dict(rope="RoPE*", heads="* RoPE in the windowed layers only"),
        links=[paper("2507.11407"), code("LG-AI-EXAONE/EXAONE-4.0"), weights("LGAI-EXAONE/EXAONE-4.0-32B")],
        abstract="EXAONE 4.0 is LG's model that answers both with and without written reasoning. The 32B mixes windowed "
                 "layers, which know token positions, with full-attention layers that use no position encoding.",
        features=[
            ("Three windowed, one full", "48 layers look at the last 4,096 tokens and 16 look at everything."),
            ("No positions in full layers", "Only the windowed layers rotate their queries and keys."),
            ("Norm after, not before", "Attention and feed-forward outputs are normalised before being added."),
            ("A different small model", "The 1.2B has full attention in every layer and ties its output to the embedding."),
        ],
        training=[("Pretraining", "14 trillion tokens")],
        context=[("Context length", "131,072")],
        tokens=[("End-of-turn token", "[|endofturn|] (ID 361)"), ("Padding token", "ID 0")],
        extra={"Model card sampling, reasoning mode": [("Temperature", "0.6"), ("Top-p", "0.95")]},
        network=[("Window, layers 1–3 of every 4", "4,096"), ("Window, every 4th layer", "none")])
    return stacked(
        a, id="exaone-4-32b", pre=False, post=True, rope="RoPE*", attn_label="Causal GQA (40Q / 8KV)",
        attn_sub="window 4,096 · full every 4th", ff_label="SwiGLU Feed-Forward", ff_sub="5,120 → 27,392 → 5,120",
        notes=[("soft", "Output Probabilities", "[L × 102,400]"),
               ("lin", "5,120 → 102,400 logits", "W 5,120 × 102,400"),
               ("ff", "SwiGLU Feed-Forward", "W_gate, W_up 5,120 × 27,392", "W_down 27,392 × 5,120"),
               ("attn", "Grouped-Query Attention", "W_Q, W_O 5,120 × 5,120", "W_K, W_V 5,120 × 1,024", "48 windowed, 16 full layers"),
               ("rope", "* RoPE on Q & K (θ = 1M)", "windowed layers only"),
               ("emb", "102,400 × 5,120", "output [L × 5,120]")])()


def glm4():
    a = dict(
        name="GLM-4-9B-0414", developer="Z.ai (Zhipu AI)", size="9.4B, dense", released="April 2025", license="MIT",
        d=4096, layers=40, qh=32, kvh=2, head=128, ffn=13696, vocab=151552, theta=10_000, eps="1e-5", bias="qkv",
        norms=4 * 4096, total=9_400_279_040,
        rope_note=", on 64 of each head's 128 dimensions",
        window_extra=dict(rope="½ RoPE"),
        links=[paper("2406.12793"), code("zai-org/GLM-4"), weights("zai-org/GLM-4-9B-0414")],
        abstract="The April 2025 update of GLM-4-9B. It adds a second normalisation around each sublayer and keeps just "
                 "two key and value heads. The paper linked here describes the original 2024 GLM-4.",
        features=[
            ("Two key heads", "32 query heads share 2 key and value heads, so K and V are a sixteenth as wide as Q."),
            ("Four norms per layer", "One before and one after each of attention and the feed-forward."),
            ("Half-rotated heads", "Position is encoded in 64 of each head's 128 dimensions."),
            ("A 32B sibling", "61 layers of width 6,144, with 48 query heads and no bias terms."),
        ],
        context=[("Context length", "32,768; 128K with YaRN")],
        tokens=[("End-of-text token", "&lt;|endoftext|&gt; (ID 151329)"), ("User turn token", "&lt;|user|&gt; (ID 151336)")],
        network=[])
    return stacked(
        a, id="glm-4-9b", pre=True, post=True, rope="½ RoPE", attn_label="Causal GQA (32Q / 2KV)",
        attn_sub=None, ff_label="SwiGLU Feed-Forward", ff_sub="4,096 → 13,696 → 4,096",
        notes=[("soft", "Output Probabilities", "[L × 151,552]"),
               ("lin", "4,096 → 151,552 logits", "W 4,096 × 151,552"),
               ("ff", "SwiGLU Feed-Forward", "W_gate, W_up 4,096 × 13,696", "(stored as one matrix)", "W_down 13,696 × 4,096"),
               ("attn", "Grouped-Query Attention", "W_Q, W_O 4,096 × 4,096", "W_K, W_V 4,096 × 256", "bias on Q, K, V"),
               ("rope", "RoPE on half of Q & K", "64 of 128 dims (θ = 10k)"),
               ("emb", "151,552 × 4,096", "output [L × 4,096]")])()


def gemma3():
    a = dict(
        name="Gemma 3 12B", developer="Google DeepMind", size="12.2B with the image encoder", released="March 2025",
        license="Gemma Terms of Use", d=3840, layers=48, qh=16, kvh=8, head=256, ffn=15360, vocab=262208,
        theta=1_000_000, eps="1e-6", qk_norm=True, tied=True, norms=4 * 3840, extra_weights=421_290_864,
        total=12_187_325_040, activation="GELU, gated (GeGLU)",
        rope_note=" in global layers, scaled &times;8; &theta; = 10,000 in local layers",
        window_extra=dict(scores="softmax(QKᵀ / √256) V"),
        links=[paper("2503.19786"), code("google-deepmind/gemma"), weights("google/gemma-3-12b-it")],
        abstract="Gemma 3 is Google's open model with image input. Its layers mostly attend to a short window, with a "
                 "full-attention layer every sixth. This page draws the 12B instruct model.",
        features=[
            ("Five local, one global", "40 layers look at the last 1,024 tokens and 8 look at everything."),
            ("Wide heads", "16 query heads of width 256 make queries 4,096 wide in a 3,840-wide model."),
            ("Images as 256 tokens", "A SigLIP encoder reads 896 × 896 pixels, and its output is pooled to 256 tokens."),
            ("One embedding table", "The output layer reuses the embedding matrix, whose outputs are scaled by √3,840."),
        ],
        training=[("Pretraining", "12 trillion tokens")],
        context=[("Context length", "131,072"), ("Knowledge cutoff", "August 2024")],
        tokens=[("Beginning-of-sequence token", "ID 2"), ("End-of-turn token", "&lt;end_of_turn&gt; (ID 106)")],
        extra={"Default sampling": [("Top-k", "64"), ("Top-p", "0.95")]},
        network=[("Local layers", "40, window 1,024"), ("Global layers", "8, every 6th"), ("Image encoder and projection", "421,290,864")])
    build = stacked(
        a, id="gemma-3-12b", pre=True, post=True, rope="RoPE", attn_label="Causal GQA (16Q / 8KV)",
        attn_sub="window 1,024 · global every 6th", ff_label="GeGLU Feed-Forward", ff_sub="3,840 → 15,360 → 3,840",
        emb="Embedding × √3840",
        notes=[("soft", "Output Probabilities", "[L × 262,208]"),
               ("lin", "3,840 → 262,208 logits", "tied to the embedding"),
               ("ff", "GeGLU Feed-Forward", "W_gate, W_up 3,840 × 15,360", "W_down 15,360 × 3,840"),
               ("attn", "Grouped-Query Attention", "W_Q 3,840 × 4,096", "W_K, W_V 3,840 × 2,048", "W_O 4,096 × 3,840"),
               ("rope", "RoPE on Q & K", "θ = 10k local, 1M global"),
               ("emb", "262,208 × 3,840", "output [L × 3,840]")])

    model, page = build()
    model["image"] = [
        ("x", "Image", "896 × 896 pixels", "Patches", "14 × 14 pixels each,", "4,096 patches"),
        ("attn", "SigLIP: 27 Layers", "width 1,152 · 16 heads", "Full attention", "over all patches"),
        ("norm", "4 × 4 Average Pool", "4,096 → 256 tokens", "Fewer tokens", "one per 4 × 4 patches"),
        ("norm", "RMSNorm", "width 1,152", "Normalise", "before projecting"),
        ("emb", "Projection", "1,152 → 3,840", "Into the text model", "replaces 256 placeholder", "tokens")]
    page["image_caption"] = ("The image path, read from the bottom up. Its 256 outputs take placeholder positions among the text "
                             "tokens. The tokens of one image see each other in both directions; otherwise attention is causal.")
    return model, page


def gemma4():
    d = 5376
    local = d * 8192 + 2 * d * 4096 + 8192 * d + 2 * 256
    glob = d * 16384 + d * 2048 + 16384 * d + 2 * 512
    rest = 3 * d * 21504 + 4 * d + 1
    a = dict(
        name="Gemma 4 31B", developer="Google DeepMind", size="31.3B with the image encoder", released="April 2026",
        license="Apache 2.0", d=d, layers=60, qh=32, kvh=16, head=256, ffn=21504, vocab=262144, theta=10_000,
        eps="1e-6", qk_norm=True, tied=True, blocks=50 * (local + rest) + 10 * (glob + rest),
        extra_weights=575_743_536, total=31_273_088_876, activation="GELU, gated (GeGLU)",
        rope_note=" in local layers; &theta; = 1,000,000 on a quarter of dimensions in global layers",
        links=[paper("2607.02770"), code("google-deepmind/gemma"), weights("google/gemma-4-31B-it")],
        abstract="Gemma 4 31B is the dense flagship of Google's Gemma 4 family, with image input. It alternates two "
                 "quite different attention layers: local ones with narrow heads, and global ones with wide heads "
                 "whose keys are also used as values. " + see("diffusiongemma-26b", "DiffusionGemma") + " is a "
                 "block diffusion relative.",
        features=[
            ("Two kinds of layer", "50 local layers look at the last 1,024 tokens; 10 global layers look at everything."),
            ("Keys reused as values", "Global layers have no value matrix. With the partial rotary embedding, the report says this cuts their cache by up to 37.5%; the cache sizes on this page do not include that saving."),
            ("No 1/√d", "Queries and keys are normalised per head, and the scores are not rescaled."),
            ("Long context", "262,144 tokens."),
        ],
        context=[("Context length", "262,144"), ("Knowledge cutoff", "January 2025")],
        tokens=[("Beginning-of-sequence token", "ID 2"), ("End-of-turn token", "ID 106")],
        extra={"Default sampling": [("Temperature", "1.0"), ("Top-k", "64"), ("Top-p", "0.95")]},
        network=[])
    panel = cards(
        [("50 local layers", ["32 query heads, 16 key-value, width 256", "W_Q 5,376 × 8,192",
                              "W_K, W_V 5,376 × 4,096", "W_O 8,192 × 5,376", "RoPE θ = 10k on all dims",
                              "window of 1,024 tokens"]),
         ("10 global layers, every 6th", ["32 query heads, 4 key-value, width 512", "W_Q 5,376 × 16,384",
                                          "W_K 5,376 × 2,048 (also V)", "W_O 16,384 × 5,376",
                                          "RoPE θ = 1M on a quarter of dims", "sees every earlier token"])],
        "Q, K: QK-Norm · V: plain RMSNorm · no 1/√d · no bias", "The two attention layer types")
    build = stacked(
        a, id="gemma-4-31b", pre=True, post=True, scalar=True, rope="RoPE", panel=panel,
        attn_label="Causal GQA (32 query heads)", attn_sub="local, or global every 6th",
        ff_label="GeGLU Feed-Forward", ff_sub="5,376 → 21,504 → 5,376", emb="Embedding × √5376",
        lin="Linear (tied) · 30·tanh(x/30)",
        notes=[("soft", "Output Probabilities", "[L × 262,144]"),
               ("lin", "5,376 → 262,144 logits", "tied, then soft-capped"),
               ("ff", "GeGLU Feed-Forward", "W_gate, W_up 5,376 × 21,504", "W_down 21,504 × 5,376"),
               ("attn", "Two layer types", "see the window"),
               ("emb", "262,144 × 5,376", "output [L × 5,376]")])

    model, page = build()
    model["facts"] = head_figures.usual(
        a["total"], [head_figures.kind(32, 16, 256, 50, "50 local layers"),
                     head_figures.kind(32, 4, 512, 10, "10 global layers")],
        262144 * d, 50 * local + 10 * glob, 60 * 3 * d * 21504, 60 * (4 * d + 1) + d,
        extra=("Image encoder and projection", a["extra_weights"]))
    drop = {"Query heads", "Key and value heads", "Head width", "Attention inner width"}
    page["params"]["Network"] = [(k, v) for k, v in page["params"]["Network"] if k not in drop] + [
        ("Query heads", "32"), ("Local layers", "50: 16 key-value heads of width 256, window 1,024"),
        ("Global layers", "10: 4 key-value heads of width 512, no window")]
    page["params"]["Where the weights are"] = [
        ("Embedding, shared with output", n(262144 * d)), ("Attention, local layer", n(local)),
        ("Attention, global layer", n(glob)), ("Feed-forward, per layer", n(3 * d * 21504)),
        ("All 60 layers", n(a["blocks"])), ("Image encoder and projection", n(a["extra_weights"]))]
    model["image"] = [
        ("x", "Image", "16 × 16 pixel patches", "Patches", "each mapped to 1,152"),
        ("attn", "Vision Encoder: 27 Layers", "width 1,152 · 16 heads", "Full attention", "over all patches"),
        ("norm", "3 × 3 Average Pool", "up to 280 by default", "Fewer tokens", "budgets of 70 to 1,120"),
        ("emb", "Projection", "1,152 → 5,376", "Into the text model", "replaces placeholder", "tokens")]
    page["image_caption"] = ("The image path, read from the bottom up. Its outputs take placeholder positions among the text "
                             "tokens. In local layers the tokens of one image see each other in both directions, within the window; otherwise "
                             "attention is causal.")
    return model, page


SPECS.update({
    "olmo-3-7b": dict(row=("ar", "OLMo 2 / OLMo 3"), build=olmo3),
    "exaone-4-32b": dict(row=("ar", "EXAONE 4.0"), build=exaone),
    "glm-4-9b": dict(row=("ar", "GLM-4"), build=glm4),
    "gemma-3-12b": dict(row=("ar", "Gemma 3"), build=gemma3),
    "gemma-4-31b": dict(row=("ar", "Gemma 4"), build=gemma4),
})
