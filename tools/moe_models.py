"""The sparse mixture-of-experts autoregressive models.

Sizes are from each model's config, modeling code and weight-file headers, and every total is checked at build
time. gpt-oss expert matrices are stored in 4 bits; their counts here are the weights they expand to.
"""
import head_figures
from code_models import QWEN3_MOE, build as transformer, code, count, n, paper, see, weights

QWEN3_TOKENS = [("End-of-turn token", "&lt;|im_end|&gt; (ID 151645)"), ("Padding token", "&lt;|endoftext|&gt; (ID 151643)")]


def standard(a):
    return lambda: transformer(a)


def network(page, **change):
    """Replace or add rows of the Network table; a value of None drops the row."""
    rows = dict(page["params"]["Network"])
    for key, value in change.items():
        key = key.replace("_", " ")
        if value is None:
            rows.pop(key, None)
        else:
            rows[key] = value
    page["params"]["Network"] = list(rows.items())


def ling():
    a = dict(
        name="Ling-mini-2.0", developer="inclusionAI (Ant Group)", size="16.3B, 1.4B active", released="September 2025",
        license="MIT", d=2048, layers=20, qh=16, kvh=4, head=128, ffn=5120, vocab=157184, theta=600_000, eps="1e-6",
        qk_norm=True, half_rope=True, moe=dict(experts=256, top=8, inner=512, shared=512, n_shared=1, dense_layers=1),
        total=16_255_638_528,
        ff_note=["per expert: 2,048 × 512 (two)", "and 512 × 2,048", "router 2,048 × 256, 8 groups",
                 "shared: 2,048 × 512 and back", "layer 1 is dense, 5,120 wide"],
        attn_extra=["Q [16 × L × 128] · K,V [4 × L × 128]"],
        window_extra=dict(fused="2,048 × 3,072", rope="½ RoPE"),
        links=[paper("2510.22115"), code("inclusionAI/Ling-V2"), weights("inclusionAI/Ling-mini-2.0")],
        abstract="Ling-mini-2.0 is a small sparse mixture of experts from Ant Group: 16.3B weights, of which about 1.4B "
                 "work on any one token. The diffusion model " + see("llada2-mini", "LLaDA 2.0-mini")
                 + " was converted from its base model and keeps the same tensor shapes.",
        features=[
            ("Grouped expert routing", "A sigmoid router scores 256 experts in 8 groups, keeps the best 4 groups, then picks 8 experts."),
            ("Shared expert", "One small expert always runs beside the routed ones, and the routed sum is scaled by 2.5."),
            ("Half-RoPE and QK-Norm", "Only 64 of each head's 128 query and key dimensions are rotated, after normalising them."),
            ("Dense first layer", "The first of the 20 layers has an ordinary feed-forward."),
        ],
        training=[("Pretraining", "20 trillion tokens")],
        context=[("Context length", "32,768; 128K with YaRN")],
        tokens=[("Beginning-of-sequence token", "ID 156,891"), ("End-of-turn token", "&lt;|role_end|&gt; (ID 156895)")])
    model, page = transformer(a)
    network(page, Bias_terms="none in linear layers; each router has a 256-value expert bias")
    return model, page


def gpt_oss(key, size, layers, experts, total, extra_feature):
    name = f"gpt-oss-{size}"
    cache = {24: "3 GiB; without the windows, 6 GiB", 36: "4.5 GiB; without the windows, 9 GiB"}[layers]
    a = dict(
        name=name, developer="OpenAI", size={24: "20.9B, 3.6B active", 36: "116.8B, 5.1B active"}[layers],
        released="August 2025", license="Apache 2.0, with a short usage policy",
        d=2880, layers=layers, qh=64, kvh=8, head=64, ffn=2880, vocab=201088, theta=150_000, eps="1e-5", bias="all",
        sinks=True, moe=dict(experts=experts, top=4, inner=2880, bias=True), total=total,
        precision="4-bit (MXFP4) experts, BF16 elsewhere", activation="SwiGLU variant, clamped",
        rope_note=", with YaRN &times;32",
        ff_note=["per expert: 2,880 → 5,760, then", "5,760 split as gate and up,", "2,880 → 2,880 back · biases",
                 f"router 2,880 × {experts}"],
        window_extra=dict(scores="softmax(QKᵀ / √64, sink) V", dims="L × 2,880 in and out · 64 × 64 = 4,096 inside"),
        links=[paper("2508.10925"), code("openai/gpt-oss"), weights(f"openai/{name}")],
        abstract=f"{name} is one of the two gpt-oss open-weight reasoning models from OpenAI, a sparse mixture of experts. Its layers "
                 "alternate between a short window of 128 tokens and full attention, and every attention head can "
                 "choose to attend to nothing. " + (
                     "The larger one is " + see("gpt-oss-120b", "gpt-oss-120b") + "." if layers == 24 else
                     "The smaller one is " + see("gpt-oss-20b", "gpt-oss-20b") + "."),
        features=[
            ("Alternating attention", "Layers 1, 3, 5 and so on see the last 128 tokens; the others see everything."),
            ("A sink on each head", "A learned extra score joins the softmax and is then dropped, so a head can put its attention nowhere."),
            ("4-bit experts", f"The expert matrices ship in the MXFP4 format: the checkpoint is {extra_feature}."),
            ("Adjustable reasoning", "Low, medium or high effort is chosen in the prompt; the weights stay the same."),
        ],
        context=[("Context length", "131,072"), ("Knowledge cutoff", "June 2024")],
        tokens=[("End-of-turn token", "&lt;|return|&gt; (ID 200002)"), ("Padding token", "ID 199999")],
        extra={"Default reasoning": [("Effort in the chat template", "medium")]})

    def go():
        model, page = transformer(a)
        model["attn"] = "Causal GQA (64Q / 8KV)"
        network(page, Sliding_window=None, Window_layers=f"{layers // 2}: the last 128 tokens",
                Full_layers=f"{layers // 2}: every earlier token",
                Bias_terms="on attention, router and experts")
        model["facts"]["note"] = f"Keys and values at 131,072 tokens, BF16: {cache}."
        return model, page
    return go


def scout():
    text, vision = 107_769_861_120, 871_932_416
    a = dict(
        name="Llama 4 Scout", developer="Meta", size="108.6B with the image encoder, about 17B active",
        released="April 2025", license="Llama 4 Community License",
        d=5120, layers=48, qh=40, kvh=8, head=128, ffn=16384, vocab=202048, theta=500_000, eps="1e-5",
        moe=dict(experts=16, top=1, inner=8192, shared=8192, n_shared=1), extra_weights=vision,
        total=text + vision,
        rope_note=" in 36 layers, wavelengths over 8,192 stretched 16&times;; none in every 4th layer",
        ff_note=["per expert: 5,120 × 16,384", "(gate and up), 8,192 × 5,120", "router 5,120 × 16, top 1",
                 "sigmoid score scales its input", "shared: 5,120 × 8,192 and back"],
        window_extra=dict(qk_norm=True, norm_after=True, rope="RoPE*", heads="QK-Norm has no weights · * neither in every 4th layer"),
        links=[("model card", "https://github.com/meta-llama/llama-models/blob/main/models/llama4/MODEL_CARD.md"),
               ("announcement", "https://ai.meta.com/blog/llama-4-multimodal-intelligence/"),
               code("meta-llama/llama-models"), weights("meta-llama/Llama-4-Scout-17B-16E-Instruct")],
        abstract="Llama 4 Scout is Meta's natively multimodal mixture of experts. Most layers attend only within blocks "
                 "of 8,192 tokens and know token positions; every fourth layer attends to everything earlier and uses "
                 "no position encoding.",
        features=[
            ("Interleaved attention", "36 layers attend within their own 8,192-token chunk; 12 have no rotary embedding and see all earlier tokens."),
            ("One routed expert", "Each token uses 1 of 16 experts and a shared one, about 17B of the weights."),
            ("Temperature on long inputs", "In the full layers the scores are scaled up as the position grows past 8,192."),
            ("Very long context", "Advertised at 10 million tokens; the announcement says it was trained at 256K."),
        ],
        training=[("Pretraining", "about 40 trillion tokens of text and images")],
        context=[("Context length", "10,485,760"), ("Knowledge cutoff", "August 2024")],
        tokens=[("Beginning-of-text token", "ID 200,000"), ("End-of-turn token", "&lt;|eot|&gt; (ID 200008)")],
        extra={"Default sampling": [("Temperature", "0.6"), ("Top-p", "0.9")]})

    def go():
        model, page = transformer(a)
        model["attn"], model["rope"] = "Causal GQA (40Q / 8KV)", "RoPE*"
        model["input"] = "Inputs (Token IDs and image patches)"
        network(page, Sliding_window=None, Chunked_layers="36: own block of 8,192 tokens, with RoPE",
                Full_layers="12, every 4th: all earlier tokens, no RoPE or QK-Norm",
                Bias_terms="none in the text model; the image encoder has them")
        model["image"] = [
            ("x", "Image Tiles", "336 × 336 each", "Up to 16 tiles", "plus a thumbnail", "if more than one"),
            ("attn", "Vision Encoder: 34 Layers", "width 1,408 · 16 heads", "Full attention", "over one tile"),
            ("norm", "Pixel Shuffle", "576 → 144 tokens", "Joins 2 × 2", "neighbouring patches"),
            ("lin", "Adapter", "5,632 → 4,096 → 4,096", "Two layers, GELU"),
            ("emb", "Projection", "4,096 → 5,120", "Into the text model", "replaces patch", "placeholder tokens")]
        page["image_caption"] = ("The image path, read from the bottom up. Its outputs take placeholder positions among "
                                 "the text tokens, under the same attention masks.")
        page["params"]["Image path"] = [("Image encoder", "34 layers, width 1,408, 16 heads"), ("Tile", "336 &times; 336, patches of 14"),
                                        ("Tokens per tile", "144")]
        page["params"]["All the weights"] = [("Language model", n(text)), ("Image encoder and projection", n(vision))]
        return model, page
    return go


def gemma4_moe():
    from block_models import gemma_layer
    d = 2816
    sliding = d * 4096 + 2 * d * 2048 + 4096 * d + 2 * 256
    full = d * 8192 + d * 1024 + 8192 * d + 2 * 512
    shared, experts = 3 * d * 2112, 128 * 3 * d * 704
    router, norms = d * 128 + d + 128, 7 * d
    emb, vision = 262144 * d, 572_794_416
    attn = 25 * sliding + 5 * full
    ff = 30 * (shared + experts + router)
    norm_all = 30 * norms + d + 30    # with one layer scalar per layer
    total = emb + attn + ff + norm_all + vision
    assert total == 25_805_936_206, f"Gemma 4 26B: computed {total:,}"
    facts = head_figures.usual(
        total, [head_figures.kind(16, 8, 256, 25, "25 sliding layers"), head_figures.kind(16, 2, 512, 5, "5 full layers")],
        emb, attn, ff, norm_all, extra=("Image encoder and projection", vision), ff_label="Experts, router and shared")
    model = dict(
        name="Gemma 4 26B-A4B", svg=gemma_layer(causal=True), facts=facts,
        notes=[(922, 0, "262,144 × 2,816", "tied to the output"),
               (652, 0, "Sliding layers (25)", "W_Q 2,816 × 4,096 · W_K, W_V 2,816 × 2,048 · W_O 4,096 × 2,816"),
               (651, 0, "Full layers (5)", "W_Q 2,816 × 8,192 · W_K 2,816 × 1,024 · W_O 8,192 × 2,816"),
               (421, 0, "Feed-forwards", "shared 2,816 × 2,112 and back · expert 2,816 × 704 and back")],
        image=[("x", "Image", "16 × 16 pixel patches", "Patches", "each mapped to 1,152"),
               ("attn", "Vision Encoder: 27 Layers", "width 1,152 · 16 heads", "Full attention", "over all patches"),
               ("norm", "3 × 3 Average Pool", "up to 280 by default", "Fewer tokens", "budgets of 70 to 1,120"),
               ("emb", "Projection", "1,152 → 2,816", "Into the text model", "replaces placeholder", "tokens")])
    params = {
        "Model": [("Released", "April 2026"), ("License", "Apache 2.0"), ("Total parameters", n(total)),
                  ("Used per token, about", "3.82B"), ("Weight precision", "BF16")],
        "Context and tokens": [("Context length", "262,144"), ("Knowledge cutoff", "January 2025"), ("Vocabulary", "262,144"),
                               ("Beginning-of-sequence token", "ID 2"), ("End-of-turn token", "ID 106")],
        "Network": [("Layers", "30: 25 sliding and 5 full"), ("Embedding dimension (hidden size)", "2,816"), ("Query heads", "16"),
                    ("Local layers", "25: 8 key-value heads of width 256, window 1,024"),
                    ("Global layers", "5: 2 key-value heads of width 512, no window"),
                    ("Experts per layer", "128"), ("Experts used per token", "8"), ("Expert inner width", "704"),
                    ("Shared expert width", "2,112"), ("Activation", "gated GELU (GeGLU)"), ("Bias terms", "none"),
                    ("Normalisation", "RMSNorm before and after each sublayer"), ("Tied embeddings", "yes")],
        "Where the weights are": [("Embedding, shared with output", n(emb)), ("Attention, sliding layer", n(sliding)),
                                  ("Attention, full layer", n(full)), ("Shared feed-forward, per layer", n(shared)),
                                  ("128 experts, per layer", n(experts)), ("Router, per layer", n(router)),
                                  ("Image encoder and projection", n(vision))],
        "Default sampling": [("Temperature", "1.0"), ("Top-k", "64"), ("Top-p", "0.95")]}
    page = dict(
        kind="Autoregressive", pillar="ar", developer="Google DeepMind",
        size="25.8B with the image encoder, 3.8B active",
        links=[paper("2607.02770"), code("google-deepmind/gemma"), weights("google/gemma-4-26B-A4B-it")],
        abstract="Gemma 4 26B-A4B is the mixture-of-experts member of Google's Gemma 4 family, with image input. Each "
                 "layer runs a shared feed-forward beside 8 of 128 routed experts. "
                 + see("diffusiongemma-26b", "DiffusionGemma") + " is built on the same network, and "
                 + see("gemma-4-31b", "Gemma 4 31B") + " is the dense flagship.",
        features=[
            ("Two feed-forwards", "A shared one and 8 routed experts run side by side and are added."),
            ("Two kinds of layer", "25 layers look at the last 1,024 tokens; every sixth looks at everything."),
            ("Keys reused as values", "Global layers have no value matrix. With the partial rotary embedding, the report says this cuts their cache by up to 37.5%; the cache sizes on this page do not include that saving."),
            ("Images by token budget", "A picture becomes up to 70 to 1,120 tokens, depending on the budget chosen; up to 280 by default."),
        ],
        params=params,
        caption="One decoder layer of Gemma 4 26B-A4B, read from the bottom up; it repeats 30 times. The window lists the "
                "two kinds of attention layer. Matrix sizes are written input &times; output.",
        image_caption="The image path, read from the bottom up. Its outputs take placeholder positions among the text "
                      "tokens. In sliding layers the tokens of one image see each other in both directions, within the "
                      "window; otherwise attention is causal.")
    return model, page


SPECS = {
    "qwen3-30b": dict(row=("ar", "Qwen3-30B-A3B"), build=standard(dict(
        QWEN3_MOE, name="Qwen3-30B-A3B", developer="Alibaba", size="30.5B, 3.3B active", released="April 2025",
        license="Apache 2.0", theta=1_000_000,
        links=[paper("2505.09388"), code("QwenLM/Qwen3"), weights("Qwen/Qwen3-30B-A3B")],
        abstract="The sparse member of the Qwen3 family at this size: 30.5B weights, of which about 3.3B work on any "
                 "one token. This page describes the April 2025 release. " + see("qwen3-coder-30b", "Qwen3-Coder-30B")
                 + " and the block diffusion model " + see("sdar-30b", "SDAR-30B") + " have the same shapes.",
        features=[
            ("Sparse experts", "A router picks 8 of 128 experts per token in all 48 layers; there is no shared expert."),
            ("Thinking on demand", "One model answers with or without written reasoning."),
            ("Very few key heads", "32 query heads share 4 key and value heads, with QK-Norm and no bias."),
            ("Distilled", "Post-training distils from the larger Qwen3 models."),
        ],
        training=[("Pretraining, all of Qwen3", "36 trillion tokens")],
        context=[("Context length", "32,768; 131,072 with YaRN"), ("max_position_embeddings in config", "40,960")],
        tokens=QWEN3_TOKENS,
        extra={"Default sampling": [("Temperature", "0.6"), ("Top-p", "0.95"), ("Top-k", "20")]}))),

    "gemma-4-26b": dict(row=("ar", "Gemma 4 (26B-A4B)"), build=gemma4_moe),

    "gpt-oss-20b": dict(row=("ar", "gpt-oss-20b"), build=gpt_oss("gpt-oss-20b", "20b", 24, 32, 20_914_757_184, "13.8 GB")),

    "ling-mini-2": dict(row=("ar", "Ling-mini-2.0"), build=ling),

    "deepseek-v2-lite": dict(row=("ar", "DeepSeek-V2-Lite"), build=standard(dict(
        name="DeepSeek-V2-Lite", developer="DeepSeek", size="15.7B, 2.4B active", released="May 2024",
        license="DeepSeek Model License", d=2048, layers=27, qh=16, kvh=16, head=128, ffn=10944, vocab=102400,
        theta=10_000, eps="1e-6", rope_note=", with YaRN", mla=dict(rank=512, rope=64, nope=128, v=128),
        moe=dict(experts=64, top=6, inner=1408, shared=2816, dense_layers=1), total=15_706_484_224,
        window_extra=dict(scores="softmax(1.59 · QKᵀ / √192) V"),
        links=[paper("2405.04434"), code("deepseek-ai/DeepSeek-V2"), weights("deepseek-ai/DeepSeek-V2-Lite-Chat")],
        abstract="The small model of the DeepSeek-V2 paper. It pairs latent attention, which lets an engine keep a much "
                 "smaller key-value cache, with many small experts. "
                 + see("deepseek-coder-v2-lite", "DeepSeek-Coder-V2-Lite") + " has the same shapes.",
        features=[
            ("Multi-head latent attention", "Keys and values are squeezed into a 512-wide latent, plus a 64-wide rotary key, and expanded when attention runs."),
            ("Fine-grained experts", "A router picks 6 of 64 experts per token, and 2 shared experts always run."),
            ("Dense first layer", "The first of the 27 layers has an ordinary feed-forward; the other 26 use experts."),
            ("Queries kept whole", "Unlike the full DeepSeek-V2, the Lite model does not compress its queries."),
        ],
        training=[("Pretraining", "5.7 trillion tokens")],
        context=[("Context length", "32K (model card)"), ("max_position_embeddings in config", "163,840")],
        tokens=[("Beginning-of-sentence token", "ID 100000"), ("End-of-sentence token", "ID 100001")],
        extra={"Default sampling": [("Temperature", "0.3"), ("Top-p", "0.95")]}))),

    "gpt-oss-120b": dict(row=("ar", "gpt-oss-120b"), build=gpt_oss("gpt-oss-120b", "120b", 36, 128, 116_829_156_672, "65.2 GB")),

    "llama-4-scout": dict(row=("ar", "Llama 4 Scout"), build=scout()),

    "mixtral-8x7b": dict(row=("ar", "Mixtral-8x7B"), build=standard(dict(
        name="Mixtral-8x7B", developer="Mistral", size="46.7B, 12.9B active", released="December 2023",
        license="Apache 2.0", d=4096, layers=32, qh=32, kvh=8, head=128, ffn=14336, vocab=32000, theta=1_000_000,
        eps="1e-5", moe=dict(experts=8, top=2, inner=14336), total=46_702_792_704,
        ff_note=["per expert, W_gate and W_up:", "4,096 × 14,336, then W_down", "14,336 × 4,096", "router 4,096 × 8"],
        links=[paper("2401.04088"), code("mistralai/mistral-inference"), weights("mistralai/Mixtral-8x7B-v0.1")],
        abstract="Mixtral is the model that made sparse mixtures of experts common among open models. It is "
                 + see("mistral-7b", "Mistral 7B") + "'s design with 8 full-sized feed-forwards in every layer, of "
                 "which each token uses 2, and without the sliding window.",
        features=[
            ("Two of eight", "Each token uses 2 full-width experts per layer: 12.9B of 46.7B weights."),
            ("Full attention", "Unlike Mistral 7B, every layer sees the whole 32K context."),
            ("Grouped-query attention", "32 query heads share 8 key and value heads."),
            ("Strong for its time", "The authors report it matching or beating Llama 2 70B on most benchmarks."),
        ],
        context=[("Context length", "32,768")],
        tokens=[("Beginning-of-sentence token", "&lt;s&gt; (ID 1)"), ("End-of-sentence token", "&lt;/s&gt; (ID 2)")]))),
}
