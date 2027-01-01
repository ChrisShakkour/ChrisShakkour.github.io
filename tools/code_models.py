"""The code models: AR code models, and the diffusion models adapted from an AR one.

Sizes are from each model's config.json and modeling code on Hugging Face. Every weight count is computed
from them, and must add up to the total published with the weights.
"""
import head_figures

HF = "https://huggingface.co/"


def n(x):
    return f"{x:,}"


def paper(i):
    return ("paper", "https://arxiv.org/abs/" + i)


def code(repo):
    return ("code", "https://github.com/" + repo)


def weights(repo, label="weights"):
    return (label, HF + repo)


def see(slug, name):
    return f'<a href="{slug}.html">{name}</a>'


def shared_count(moe):
    return moe.get("n_shared") or moe["shared"] // moe["inner"]


def count(a):
    """Weights by part, for one transformer described by `a`."""
    d, qh, kvh, h = a["d"], a["qh"], a["kvh"], a["head"]
    emb = a["vocab"] * d
    moe, mla = a.get("moe"), a.get("mla")
    if mla:
        attn = (d * qh * (mla["nope"] + mla["rope"]) + d * (mla["rank"] + mla["rope"]) + mla["rank"]
                + mla["rank"] * qh * (mla["nope"] + mla["v"]) + qh * mla["v"] * d)
    else:
        q, kv = qh * h, kvh * h
        attn = d * q + 2 * d * kv + q * d
        if a.get("bias") == "qkv":
            attn += q + 2 * kv
        elif a.get("bias") == "all":
            attn += q + 2 * kv + d
        if a.get("qk_norm"):
            attn += 2 * h
        if a.get("qk_whole"):    # one norm over all heads at once
            attn += q + kv
    if a.get("sinks"):    # one learned extra score per query head
        attn += qh
    norms = a.get("norms") or (4 * d if a.get("layernorm") else 2 * d)
    dense = 3 * d * a["ffn"] if a.get("gated", True) else 2 * d * a["ffn"] + a["ffn"] + d
    if moe:
        sparse = d * moe["experts"] + moe["experts"] * 3 * d * moe["inner"] + 3 * d * moe.get("shared", 0)
        if moe.get("bias"):    # on each expert and on the router
            sparse += moe["experts"] * (2 * moe["inner"] + d) + moe["experts"]
    else:
        sparse = dense
    first = moe.get("dense_layers", 0) if moe else 0
    blocks = first * (attn + dense + norms) + (a["layers"] - first) * (attn + sparse + norms)
    blocks = a.get("blocks") or blocks    # given when the layers are not all alike
    total = ((1 if a.get("tied") else 2) * emb + blocks + (2 * d if a.get("layernorm") else d)
             + a.get("extra_weights", 0))    # an image encoder, say
    return dict(emb=emb, attn=attn, dense=dense, sparse=sparse, norms=norms, blocks=blocks, total=total)


def build(a):
    """(diagram description, page text) for one model."""
    c = count(a)
    assert c["total"] == a["total"], f'{a["name"]}: computed {c["total"]:,}, published {a["total"]:,}'
    d, qh, kvh, h, vocab, layers = a["d"], a["qh"], a["kvh"], a["head"], a["vocab"], a["layers"]
    moe, mla, diff = a.get("moe"), a.get("mla"), a.get("diffusion")
    shift = bool(diff) and diff.get("shift", True)
    norm = "LayerNorm" if a.get("layernorm") else "RMSNorm"
    q, kv = qh * h, kvh * h
    theta = a["theta"]
    theta_short = (f"{theta // 10**9}B" if theta >= 10**9 else f"{theta // 10**6}M" if theta >= 10**6
                   else f"{theta // 1000}k")
    gated = a.get("gated", True)
    dense_name = "SwiGLU Feed-Forward" if gated else "GELU Feed-Forward"

    # ----- diagram ----------------------------------------------------------
    if moe:
        ff = f'MoE (Top-{moe["top"]} / {moe["experts"]})' + (f' + {shared_count(moe)} shared' if moe.get("shared") else "")
        ff_sub = f'{n(d)} → {n(moe["inner"])} → {n(d)} per expert'
        ff_note = [f'per expert: W_gate, W_up {n(d)} × {n(moe["inner"])}', f'W_down {n(moe["inner"])} × {n(d)}',
                   f'router {n(d)} × {moe["experts"]}']
        if moe.get("shared"):
            ff_note.append(f'shared: {n(d)} × {n(moe["shared"])} and back')
        if moe.get("dense_layers"):
            ff_note.append(f'layer 1 is dense, {n(a["ffn"])} wide')
        ff_title = "Mixture of Experts"
    else:
        ff, ff_sub = dense_name, f'{n(d)} → {n(a["ffn"])} → {n(d)}'
        ff_title = dense_name
        ff_note = ([f'W_gate, W_up {n(d)} × {n(a["ffn"])}', f'W_down {n(a["ffn"])} × {n(d)}'] if gated else
                   [f'W_up {n(d)} × {n(a["ffn"])}', f'W_down {n(a["ffn"])} × {n(d)}', "with bias terms"])

    direction = a.get("direction") or ("Bidirectional" if diff else "Causal")
    if mla:
        attn_label = f"Latent Attention (MLA, {qh}H)"
        attn_title = "Multi-head Latent Attention"
        rank, key = mla["rank"], mla["nope"] + mla["rope"]
        attn_note = [f'W_Q {n(d)} × {n(qh * key)} · W_O {n(qh * mla["v"])} × {n(d)}',
                     f'latent down {n(d)} × {rank + mla["rope"]} (= {rank} + {mla["rope"]})',
                     f'latent up {rank} × {n(qh * (mla["nope"] + mla["v"]))}']
        window = dict(q=f"{n(d)} × {n(qh * key)}", out=f'{n(qh * mla["v"])} × {n(d)}', kv="", qk_norm=False,
                      scores=f"softmax(QKᵀ / √{key}) V",
                      mla=(f"{n(d)} × {rank + mla['rope']}", f'{rank} × {n(qh * (mla["nope"] + mla["v"]))}'),
                      heads=f"{qh} heads · the 64-wide rotary K is shared by all",
                      dims=f"L × {n(d)} in and out")
    else:
        kind = "GQA" if kvh < qh else "MHA"
        attn_label = (f"{direction} {kind} ({qh}Q / {kvh}KV{' · QK-Norm' if a.get('qk_norm') and not diff else ''})")
        attn_title = "Grouped-Query Attention" if kvh < qh else "Multi-Head Attention"
        attn_note = [f"W_Q {n(d)} × {n(q)} · W_K, W_V {n(d)} × {n(kv)}", f"W_O {n(q)} × {n(d)}",
                     f"Q [{qh} × L × {h}] · K,V [{kvh} × L × {h}]"]
        if a.get("window"):
            attn_label = f"Windowed {kind} ({qh}Q / {kvh}KV)"
        window = dict(q=f"{n(d)} × {n(q)}", kv=f"{n(d)} × {n(kv)}", out=f"{n(q)} × {n(d)}",
                      qk_norm=a.get("qk_norm", False), scores=f"softmax(QKᵀ / √{h}) V",
                      heads=f"{qh} query heads · {kvh} key and value heads",
                      dims=f"L × {n(d)} in and out · {qh} × {h} = {n(q)} inside")

    if a.get("attn_extra"):   # replaces the two tensor-shape lines
        attn_note = attn_note[:-2] + a["attn_extra"]
    window.update(a.get("window_extra", {}))
    ff_note = a.get("ff_note") or ff_note
    soft = "Softmax (Denoising Step)" if diff else "Softmax (AR Decode)"
    out_note = a.get("out_note") or ([f'[L × {n(vocab)}] · every position, over T steps'] if diff else
                [f"[L × {n(vocab)}] · next token from the last row"])
    lm_note = [f"W {n(d)} × {n(vocab)}"] + (["row n − 1 predicts token n" if shift else "row n predicts token n"] if diff else [])
    if a.get("tied"):
        lm_note.append("shared with the embedding")
    emb_note = [f"output [L × {n(d)}]"] + ([f'[MASK] ID {n(diff["mask"])}'] if diff else [])
    out = 0 if a.get("tied") else c["emb"]
    attn_all = layers * c["attn"]
    norm_all = layers * c["norms"] + (2 * d if a.get("layernorm") else d)
    first = moe.get("dense_layers", 0) if moe else 0
    ff_all = first * c["dense"] + (layers - first) * c["sparse"]
    if mla:    # the norm on the compressed vector counts as a norm
        attn_all, norm_all = attn_all - layers * mla["rank"], norm_all + layers * mla["rank"]
    model_facts = None
    if not a.get("blocks"):    # where the layers differ, the model brings its own
        model_facts = head_figures.usual(
            a["total"], [head_figures.kind(qh, kvh, h, layers, latent=(mla["rank"], mla["rope"]) if mla else None)],
            c["emb"], attn_all, ff_all, norm_all, out,
            ("Image encoder and projection", a["extra_weights"]) if a.get("extra_weights") else None,
            "Feed-forward and experts" if first else "Experts, router and shared" if moe and moe.get("shared")
            else "Experts and router" if moe else "Feed-forward")

    model = dict(
        facts=model_facts,
        name=a["name"], zoom=True, norm=norm, soft=soft, rope="RoPE", attn=attn_label,
        lin=("Linear (LM Head · shifted)" if shift else "Linear (LM Head · in-place)") if diff else "Linear (LM Head)", window=window, ff=ff, ff_sub=ff_sub,
        n=f"{layers}×", nsub="MoE" if moe else "Dense", emb="Input Embedding",
        input=a.get("input") or ("Inputs (Prompt + [MASK] tokens)" if diff else "Inputs (Token IDs)"),
        notes=[(89, 742, "Output Probabilities", *out_note),
               (177, 752, f"{n(d)} → {n(vocab)} logits", *lm_note),
               (421, 752, ff_title, *ff_note),
               (652, 762, attn_title, *attn_note),
               (751, 766, "RoPE on half of Q &amp; K", f"64 of {h} dims (θ = {theta_short})") if a.get("half_rope") else
               ((751, 766, "RoPE on part of Q &amp; K", f"{mla['rope']} of {mla['nope'] + mla['rope']} dims (θ = {theta_short})")
                if mla else (751, 766, f"RoPE on Q &amp; K (θ = {theta_short})")),
               (922, 749, f"{n(vocab)} × {n(d)}", *emb_note)])

    # ----- page text --------------------------------------------------------
    network = [("Layers", str(layers)), ("Embedding dimension (hidden size)", n(d)),
               ("Embedding matrix", f"{n(vocab)} &times; {n(d)}"), ("Query heads", str(qh)),
               ("Key and value heads", str(kvh))]
    if mla:
        network += [("Query and key width per head", f'{mla["nope"] + mla["rope"]} ({mla["nope"]} plain, {mla["rope"]} rotary)'),
                    ("Value width per head", str(mla["v"])), ("Compressed key-value width", str(mla["rank"]))]
    else:
        network += [("Head width", str(h)), ("Attention inner width", f"{qh} &times; {h} = {n(q)}")]
    if moe:
        network += [("Experts per layer", str(moe["experts"])), ("Experts used per token", str(moe["top"])),
                    ("Expert inner width", n(moe["inner"]))]
        if moe.get("shared"):
            network.append(("Shared experts", f'{shared_count(moe)}, {n(moe["shared"] // shared_count(moe))} wide'))
        if moe.get("dense_layers"):
            network.append(("Dense feed-forward, first layer only", n(a["ffn"])))
    else:
        network.append(("Feed-forward inner width", n(a["ffn"])))
    network += [("Activation", a.get("activation", "SiLU, gated (SwiGLU)")),
                ("Normalisation", f'{norm}, &epsilon; = {a["eps"]}'),
                ("Position encoding", f"RoPE, &theta; = {n(theta)}" + a.get("rope_note", "")),
                ("Bias terms", {"qkv": "on the Q, K and V projections", "all": "on attention and feed-forward"}
                               .get(a.get("bias"), "none")),
                ("Sliding window", n(a["window"]) if a.get("window") else "not used"), ("Tied embeddings", "yes" if a.get("tied") else "no")]

    where = [("Token embedding", n(c["emb"])), ("Output layer", "shared with the embedding" if a.get("tied") else n(c["emb"])), ("Attention, per layer", n(c["attn"]))]
    if moe:
        where.append(("Router and experts, per layer", n(c["sparse"])))
        where.append(("Layer norms, per layer", n(c["norms"])))
        where.append(("Router and experts used per token, per layer",
                      n(d * moe["experts"] + (moe["top"] * 3 * d * moe["inner"]) + 3 * d * moe.get("shared", 0)
                        + (moe["top"] * (2 * moe["inner"] + d) + moe["experts"] if moe.get("bias") else 0))))
        if moe.get("dense_layers"):
            where.append(("Dense feed-forward, first layer", n(c["dense"])))
    else:
        where.append(("Feed-forward, per layer", n(c["dense"])))
        where.append(("One layer, with its norms", n(c["attn"] + c["dense"] + c["norms"])))
    where.append((f"All {layers} layers", n(c["blocks"])))

    params = {"Model": [("On Hugging Face since", a["released"]), ("License", a["license"]),
                        ("Total parameters", n(a["total"])), ("Weight precision", a.get("precision", "BF16"))] + a.get("training", []),
              "Context and tokens": a["context"] + [("Vocabulary", n(vocab))] + a["tokens"],
              "Network": network, "Where the weights are": where}
    params.update(a.get("extra", {}))

    what = "diffusion" if diff else "autoregressive"
    window_text = "the window magnifies its attention step"
    page = dict(
        kind="Diffusion" if diff else "Autoregressive", pillar="diffusion" if diff else "ar",
        developer=a["developer"], size=a["size"], links=a["links"], abstract=a["abstract"],
        features=a["features"], params=params,
        caption=f'{a["name"]}, read from the bottom up. The middle block repeats {layers} times, and {window_text}. '
                f"L is the number of tokens in the sequence. Matrix sizes are written input &times; output, from the model's configuration and code."
                + (" The dense first layer is not drawn separately." if moe and moe.get("dense_layers") else ""))
    return model, page


# ---------------------------------------------------------------------------
QWEN25 = dict(d=3584, layers=28, qh=28, kvh=4, head=128, ffn=18944, vocab=152064, theta=1_000_000, bias="qkv",
              eps="1e-6", total=7_615_616_512)
QWEN3_MOE = dict(d=2048, layers=48, qh=32, kvh=4, head=128, ffn=6144, vocab=151936, qk_norm=True, eps="1e-6",
                 moe=dict(experts=128, top=8, inner=768), total=30_532_122_624)

QWEN_TOKENS = [("End-of-turn token", "&lt;|im_end|&gt; (ID 151645)"), ("Padding token", "&lt;|endoftext|&gt; (ID 151643)")]
DREAM_TOKENS = [("Mask token", "ID 151,666"), ("End-of-text token", "&lt;|endoftext|&gt; (ID 151643)")]

SPECS = {
    # ---- autoregressive code models ----------------------------------------
    "qwen2-5-coder-7b": dict(QWEN25, row=("ar", "Qwen2.5-Coder"), name="Qwen2.5-Coder-7B", developer="Alibaba",
        size="7B, dense", released="September 2024", license="Apache 2.0",
        links=[paper("2409.12186"), code("QwenLM/Qwen2.5-Coder"), weights("Qwen/Qwen2.5-Coder-7B-Instruct")],
        abstract="Qwen2.5-Coder is Alibaba's code model family, from 0.5B to 32B parameters. It takes the Qwen2.5 "
                 "architecture and continues pretraining it on code. This page describes the 7B model, which is "
                 "autoregressive: it predicts one token at a time. " + see("diffucoder-7b", "DiffuCoder-7B") + " and "
                 + see("dream-coder-7b", "Dream-Coder-7B") + " turn it into diffusion models.",
        features=[
            ("Grouped-query attention", "28 query heads share 4 key and value heads, which makes the KV cache seven times smaller than with 28."),
            ("Biases on Q, K and V", "The query, key and value projections have bias terms; the output projection does not."),
            ("Fill-in-the-middle", "It can complete the gap between code before and after the cursor, not only continue a file."),
            ("Continued pretraining", "Over 5.5 trillion more tokens of code, text about code and synthetic data."),
        ],
        training=[("Code pretraining", "over 5.5 trillion tokens")],
        context=[("Context length", "up to 131,072"), ("max_position_embeddings in config", "32,768")],
        tokens=QWEN_TOKENS,
        extra={"Default sampling": [("Temperature", "0.7"), ("Top-p", "0.8"), ("Top-k", "20"), ("Repetition penalty", "1.1")]}),

    "qwen3-coder-30b": dict(QWEN3_MOE, row=("ar", "Qwen3-Coder"), name="Qwen3-Coder-30B-A3B", developer="Alibaba",
        size="30.5B, 3.3B active", released="July 2025", license="Apache 2.0", theta=10_000_000,
        links=[paper("2505.09388"), code("QwenLM/Qwen3-Coder"), weights("Qwen/Qwen3-Coder-30B-A3B-Instruct")],
        abstract="Qwen3-Coder is Alibaba's code model for agentic programming, where the model calls tools and works "
                 "across a repository. The 30B version is a sparse mixture of experts: each token uses only 3.3B of "
                 "its 30.5B weights. It is autoregressive and predicts one token at a time.",
        features=[
            ("Sparse mixture of experts", "In every layer a router picks 8 of 128 expert feed-forwards for each token."),
            ("Very few key heads", "32 query heads share 4 key and value heads, which keeps the KV cache small over long inputs."),
            ("Long context", "262,144 tokens natively, extendable to about a million with YaRN."),
            ("Tool use", "Trained for function calling and agent loops. It has no thinking mode."),
        ],
        context=[("Context length", "262,144 natively, 1M with YaRN")], tokens=QWEN_TOKENS,
        extra={"Default sampling": [("Temperature", "0.7"), ("Top-p", "0.8"), ("Top-k", "20"), ("Repetition penalty", "1.05")]}),

    "seed-coder-8b": dict(row=("ar", "Seed-Coder-8B"), name="Seed-Coder-8B", developer="ByteDance Seed",
        size="8B, dense", released="April 2025", license="MIT",
        d=4096, layers=32, qh=32, kvh=8, head=128, ffn=14336, vocab=155136, theta=500_000, eps="1e-6",
        total=8_250_462_208,
        links=[paper("2506.03524"), code("ByteDance-Seed/Seed-Coder"), weights("ByteDance-Seed/Seed-Coder-8B-Instruct")],
        abstract="Seed-Coder is ByteDance's 8B code model, released as base, instruct and reasoning variants. Its "
                 "distinguishing choice is the data: language models, rather than hand-written rules, score and "
                 "filter the pretraining code. It is autoregressive and predicts one token at a time.",
        features=[
            ("Model-curated data", "LLMs score and filter the code used for pretraining."),
            ("Grouped-query attention", "32 query heads share 8 key and value heads, with no bias terms."),
            ("Three variants", "The instruct model adds supervised tuning and preference optimisation; the reasoning model adds reinforcement learning on long chains of thought."),
            ("Fill-in-the-middle", "It supports completing a gap inside a file."),
        ],
        context=[("Context length", "32,768")],
        tokens=[("End-of-sentence token", "&lt;[end▁of▁sentence]&gt; (ID 2)"), ("Beginning-of-sentence token", "ID 0")]),

    "devstral-24b": dict(row=("ar", "Devstral / Codestral"), name="Devstral Small 24B", developer="Mistral",
        size="24B, dense", released="May 2025", license="Apache 2.0",
        d=5120, layers=40, qh=32, kvh=8, head=128, ffn=32768, vocab=131072, theta=1_000_000_000, eps="1e-5",
        total=23_572_403_200,
        links=[code("mistralai/mistral-inference"), weights("mistralai/Devstral-Small-2505", "Devstral weights"),
               weights("mistralai/Codestral-22B-v0.1", "Codestral weights")],
        abstract="Devstral is a coding-agent model from Mistral and All Hands AI, finetuned from Mistral Small 3.1 "
                 "with the vision encoder removed. This page draws Devstral Small 1.0 and lists the sizes of its "
                 "sibling Codestral 22B. Both are autoregressive.",
        features=[
            ("Agentic coding", "Trained to explore a codebase with tools, edit several files and drive software engineering agents."),
            ("Wide heads", "32 query heads of width 128 give a 4,096-wide attention inside a 5,120-wide model."),
            ("Wide feed-forward", "Each layer widens to 32,768, more than six times the model width."),
            ("Codestral beside it", "Codestral 22B is the earlier completion model, with fill-in-the-middle over 80+ languages."),
        ],
        context=[("Context length", "131,072")],
        tokens=[("Tokenizer", "Tekken"), ("End-of-sentence token", "ID 2")],
        extra={"Codestral 22B, for comparison": [
            ("Total parameters", "22,247,282,688"), ("Layers", "56"), ("Embedding dimension", "6,144"),
            ("Query and key-value heads", "48 and 8"), ("Feed-forward inner width", "16,384"),
            ("Vocabulary", "32,768"), ("Context length", "32,768"), ("License", "Mistral Non-Production (MNPL-0.1)")]}),

    "starcoder2-15b": dict(row=("ar", "StarCoder 2"), name="StarCoder2-15B", developer="BigCode",
        size="16B, dense", released="February 2024", license="BigCode OpenRAIL-M",
        d=6144, layers=40, qh=48, kvh=4, head=128, ffn=24576, vocab=49152, theta=100_000, eps="1e-5",
        layernorm=True, gated=False, activation="GELU, not gated", bias="all", window=4096, precision="F32",
        total=15_957_889_024,
        links=[paper("2402.19173"), code("bigcode-project/starcoder2"), weights("bigcode/starcoder2-15b")],
        abstract="StarCoder2 is the BigCode project's open code model, trained on The Stack v2, a public source "
                 "code dataset. The 15B model, whose weights count to 16 billion, is a base model for completion "
                 "rather than instructions. It is autoregressive and predicts one token at a time.",
        features=[
            ("Sliding-window attention", "Each token attends to at most the previous 4,096 tokens."),
            ("Very grouped attention", "48 query heads share only 4 key and value heads."),
            ("An older block style", "LayerNorm, a plain two-matrix GELU feed-forward and bias terms, where newer models use RMSNorm and SwiGLU."),
            ("Open data", "Trained with fill-in-the-middle on code in over 600 programming languages."),
        ],
        training=[("Pretraining", "over 4 trillion tokens")],
        context=[("Context length", "16,384")],
        tokens=[("End-of-text token", "&lt;|endoftext|&gt; (ID 0)")]),

    "deepseek-coder-v2-lite": dict(row=("ar", "DeepSeek-Coder-V2-Lite"), name="DeepSeek-Coder-V2-Lite",
        developer="DeepSeek", size="16B, 2.4B active", released="June 2024", license="DeepSeek Model License",
        d=2048, layers=27, qh=16, kvh=16, head=128, ffn=10944, vocab=102400, theta=10_000, eps="1e-6",
        window_extra=dict(scores="softmax(1.59 · QKᵀ / √192) V"),
        rope_note=", with YaRN", mla=dict(rank=512, rope=64, nope=128, v=128),
        moe=dict(experts=64, top=6, inner=1408, shared=2816, dense_layers=1), total=15_706_484_224,
        links=[paper("2406.11931"), code("deepseek-ai/DeepSeek-Coder-V2"), weights("deepseek-ai/DeepSeek-Coder-V2-Lite-Instruct")],
        abstract="DeepSeek-Coder-V2 continues the pretraining of DeepSeek-V2 on six trillion more tokens to specialise "
                 "it in code. The Lite model combines two ideas that shrink the work per token: latent attention, "
                 "which compresses the key-value cache, and a sparse mixture of experts. It is autoregressive.",
        features=[
            ("Multi-head latent attention", "Keys and values are squeezed into a 512-wide latent and expanded when attention runs, so an engine needs to cache only the latent."),
            ("Fine-grained experts", "A router picks 6 of 64 experts for each token, and 2 shared experts always run."),
            ("Split rotary dimensions", "Position is encoded in 64 of each head's 192 query and key dimensions."),
            ("Dense first layer", "The first of the 27 layers has an ordinary feed-forward; the other 26 use experts."),
        ],
        training=[("Continued pretraining", "6 trillion tokens")],
        context=[("Context length", "131,072 (model card)"), ("max_position_embeddings in config", "163,840")],
        tokens=[("End-of-sentence token", "&lt;｜end▁of▁sentence｜&gt; (ID 100001)")],
        extra={"Default sampling": [("Temperature", "0.3"), ("Top-p", "0.95")]}),

    # ---- diffusion models adapted from AR ----------------------------------
    "dream-7b": dict(QWEN25, row=("diffusion", "Dream-7B"), name="Dream-7B", developer="HKU and Huawei Noah's Ark Lab",
        size="7.6B, dense", released="April 2025", license="Apache 2.0", diffusion=dict(mask=151666),
        links=[paper("2508.15487"), code("DreamLM/Dream"), weights("Dream-org/Dream-v0-Instruct-7B")],
        abstract="Dream 7B is a diffusion language model built from an autoregressive starting point. It uses the "
                 "Qwen2.5-7B configuration and weights, then trains them to fill in [MASK] tokens at any position, "
                 "so that generation refines the whole sequence in parallel instead of writing left to right.",
        features=[
            ("What changed from Qwen2.5", "The causal mask is gone: every position attends to every other. The weight shapes are the same."),
            ("Shifted outputs", "It keeps the autoregressive habit of predicting the next position: row n − 1 fills token n."),
            ("Context-adaptive noise", "During training, each token's noise level is rescheduled according to its context."),
            ("Flexible order", "It can generate in any order, infill, and trade quality for speed with the number of steps."),
        ],
        context=[("max_position_embeddings in config", "131,072")], tokens=DREAM_TOKENS,
        extra={"Default generation": [("Denoising steps", "512"), ("Temperature", "0")]}),

    "dream-coder-7b": dict(QWEN25, row=("diffusion", "Dream-Coder-7B"), name="Dream-Coder-7B",
        developer="HKU and Huawei Noah's Ark Lab", size="7.6B, dense", released="July 2025", license="Apache 2.0",
        diffusion=dict(mask=151666),
        links=[paper("2509.01142"), code("DreamLM/Dream-Coder"), weights("Dream-org/Dream-Coder-v0-Instruct-7B")],
        abstract="Dream-Coder 7B is a diffusion model for code, adapted from the autoregressive "
                 + see("qwen2-5-coder-7b", "Qwen2.5-Coder-7B") + ". It chooses its own generation order: an outline "
                 "first for complex algorithms, left to right for simple completions.",
        features=[
            ("What changed from Qwen2.5-Coder", "Attention runs in both directions; the weight shapes are the same."),
            ("Emergent order", "Sketch-first, left-to-right or interleaved decoding, depending on the task."),
            ("Post-training", "Supervised fine-tuning, then reinforcement learning with rewards that can be checked by running tests."),
            ("Shifted outputs", "As in Dream-7B, row n − 1 fills token n."),
        ],
        training=[("Reported score", "21.4% pass@1 on LiveCodeBench (2410–2505)")],
        context=[("max_position_embeddings in config", "32,768")], tokens=DREAM_TOKENS),

    "diffucoder-7b": dict(QWEN25, row=("diffusion", "DiffuCoder-7B"), name="DiffuCoder-7B", developer="Apple",
        size="7.6B, dense", released="July 2025", license="Apple research license (AMLR)",
        diffusion=dict(mask=151666),
        links=[paper("2506.20639"), code("apple/ml-diffucoder"), weights("apple/DiffuCoder-7B-Instruct")],
        abstract="DiffuCoder is Apple's diffusion model for code. It starts from the autoregressive "
                 + see("qwen2-5-coder-7b", "Qwen2.5-Coder-7B") + ", continues pretraining it to fill in masked "
                 "tokens in both directions, and then tunes it with a reinforcement learning method made for "
                 "diffusion models.",
        features=[
            ("What changed from Qwen2.5-Coder", "No causal mask, and the model adds nothing to the weight shapes: it is the same network, retrained."),
            ("Coupled-GRPO", "Reinforcement learning that scores pairs of completions with complementary masks."),
            ("Order it can choose", "The model decides how left-to-right its generation should be."),
            ("Dream's machinery", "It reuses the architecture and generation code of " + see("dream-7b", "Dream-7B") + "."),
        ],
        training=[("Code pretraining", "130 billion tokens")],
        context=[("max_position_embeddings in config", "131,072")], tokens=DREAM_TOKENS,
        extra={"Default generation": [("Denoising steps", "512"), ("Temperature", "0")]}),

    "rnd1-base": dict(QWEN3_MOE, row=("diffusion", "RND1-Base-0910"), name="RND1-Base-30B",
        developer="Radical Numerics", size="30.5B, 3.3B active", released="October 2025", license="Apache 2.0",
        theta=1_000_000, diffusion=dict(mask=151669),
        links=[code("RadicalNumerics/RND1"), weights("radicalnumerics/RND1-Base-0910"),
               ("report", "https://www.radicalnumerics.ai/assets/rnd1_report.pdf")],
        abstract="RND1 is an experimental diffusion model converted from the autoregressive Qwen3-30B-A3B, a sparse "
                 "mixture of experts, by continuing its pretraining for 500 billion tokens. It is a base model "
                 "without instruction tuning. Its layers have the same shapes as "
                 + see("qwen3-coder-30b", "Qwen3-Coder-30B-A3B") + ", which shares that backbone.",
        features=[
            ("Converted mixture of experts", "A router picks 8 of 128 experts per token, now with attention running in both directions."),
            ("Shifted outputs", "Row n − 1 fills token n, as in the autoregressive model it came from."),
            ("Entropy-guided unmasking", "At each step the least certain positions stay masked and the rest are filled in."),
            ("Base model", "No post-training, so greedy decoding can repeat itself."),
        ],
        training=[("Diffusion conversion", "500 billion tokens")],
        context=[("max_position_embeddings in config", "40,960")],
        tokens=[("Mask token", "ID 151,669"), ("End-of-turn token", "&lt;|im_end|&gt; (ID 151645)")],
        extra={"Default generation": [("Denoising steps", "256"), ("Generated length", "256 tokens"), ("Temperature", "0")]}),
}
