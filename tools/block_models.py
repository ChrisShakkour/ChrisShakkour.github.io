"""The block diffusion models.

Sizes come from each model's config, modeling code and weight-file headers; where a paper and the release
disagree, the pages follow the release. Weight totals are checked at build time.
"""
import head_figures
from arch_cards import BLUE, BOX, GREY
from code_models import QWEN25, QWEN3_MOE, build as transformer, code, n, paper, see, weights
from diffusion_models import LLADA, dit


def blocks(size, notes, title="Block-causal mask"):
    """Twelve squares drawn as three blocks of four: whole own block, and all earlier blocks."""
    per = size // 4
    return dict(title=title, sees=lambda r, c: c // 4 <= r // 4, notes=notes,
                square=f"4 squares = one block of {size} tokens" if per > 1 else "one square = one token; blocks of 4")


def block_page(model, page, mask, mask_caption):
    model["mask"] = mask
    page.update(kind="Block diffusion", pillar="block", mask_caption=mask_caption)
    return model, page


def active(model, rows):
    """With finished blocks cached, only `rows` tokens pass through the layers; K and V still span L."""
    model["window"]["dims"] = model["window"]["dims"].replace("L × ", f"{rows} × ", 1)
    model["notes"] = [tuple(x.replace("output [L × ", f"output [{rows} × ") if isinstance(x, str) else x for x in note)
                      for note in model["notes"]]


def standard(a):
    """A block diffusion model on an ordinary transformer backbone."""
    def go():
        B = a["block"]
        spec = dict(a, direction="Block-causal", input=a.get("input") or "Inputs (prefix + a block of [MASK])",
                    out_note=a.get("out_note") or [f"[{B} × {n(a['vocab'])}]", f"the active block of {B}"])
        spec.setdefault("attn_extra", [f"Q [{a['qh']} × {B} × {a['head']}] · K,V [{a['kvh']} × L × {a['head']}]"])
        model, page = transformer(spec)
        model["input"] = spec["input"]
        if a.get("cached", True):
            active(model, B)
        if "total_row" in a:
            page["params"]["Model"] = [("Total parameters", a["total_row"]) if k == "Total parameters" else (k, v)
                                       for k, v in page["params"]["Model"]]
        return block_page(model, page, blocks(B, a["loop"]), a.get("mask_caption") or
                          "Tokens see their whole block, in both directions, and every earlier block. Finished blocks "
                          "never change, so their keys and values can be cached as in an autoregressive model.")
    return go


def loop(size, *extra):
    return [("Inside a block", "full attention, both directions"),
            ("Across blocks", "causal: earlier blocks only"),
            ("Decoding", f"fill a block of {size} with [MASK]", "unmask the confident positions",
             "repeat, then move to the next block")] + list(extra)


# ---------------------------------------------------------------------------
def bd3lm():
    model, page = dit(dict(
        name="BD3-LM", developer="Kuleshov Group, Cornell", size="170M", d=768, heads=12, layers=12, score=False,
        total=169_627_218, released="February 2025", license="Apache 2.0",
        links=[paper("2503.09573"), code("kuleshov-group/bd3lms"), weights("kuleshov-group/bd3lm-owt-block_size16")],
        abstract="BD3-LM introduced block discrete diffusion: a language model that writes blocks from left to right and runs "
                 "diffusion inside each block. It moves between autoregressive decoding, at a block of one token, and "
                 "full diffusion. This page describes the release with blocks of 16, trained on OpenWebText.",
        features=[
            ("Blocks in order", "Each block is denoised given the finished ones, whose keys and values are cached."),
            ("No length limit from the canvas", "When the cache fills, it slides forward by one block."),
            ("Noise input switched off", "As in MDLM, σ is set to zero, so the conditioning layers give constant values."),
            ("Clipped noise", "Block fine-tuning draws mask ratios from a narrowed range, 0.30 to 0.80 for blocks of 16."),
        ],
        training=[("Training data", "OpenWebText, block size 1,024 and then 16")],
        generation=[("Block size", "16"), ("Steps, in the released scripts", "5,000, one token per step in practice"),
                    ("Nucleus p", "0.9")]))
    page["params"]["Generation, as in the released scripts"] = page["params"].pop("Default generation")
    model["attn"] = "Block-causal MHA (12 heads)"
    active(model, 16)
    model["notes"] = [tuple(x.replace("Q, K, V [12 × L × 64]", "Q [12 × 16 × 64] · K,V [12 × L × 64]")
                            if isinstance(x, str) else x for x in note) for note in model["notes"]]
    model["notes"] = [tuple(x.replace("[L × 50,258]", "[16 × 50,258]") if isinstance(x, str) else x for x in note)
                      for note in model["notes"]]
    model["input"] = "Inputs (prefix + a block of [MASK])"
    page["caption"] = page["caption"].replace("24 times", "12 times")
    steps = loop(16)
    steps[2] = ("Decoding", "fill a block of 16 with [MASK]", "unmask one random position per step",
                "cache the block, then move on")
    return block_page(model, page, blocks(16, steps),
                      "Tokens see their whole block and every earlier block.")


# ---------------------------------------------------------------------------
def e2d2():
    a = dict(name="E2D2", developer="Kuleshov Group, Cornell", size="180M", released="October 2025",
             license="Apache 2.0", d=768, layers=2, qh=16, kvh=8, head=128, ffn=3072, vocab=50258,
             theta=1_000_000, eps="1e-6", qk_norm=True, diffusion=dict(mask=50257, shift=False),
             direction="Encoder-decoder", precision="F32",
             out_note=["[4 × 50,258]", "the current block"],
             attn_extra=["Q [16 × 4 × 128], block only", "K,V [8 × (P+4) × 128], h and block"],
             window_extra=dict(inputs=("block", "h ; block"), dims="K, V read h and the block · Q: block only"),
             context=[("Training length", "1,024")],
             tokens=[("Mask token", "ID 50,257"), ("Tokenizer", "GPT-2")],
             links=[paper("2510.22852"), code("kuleshov-group/e2d2"), weights("kuleshov-group/e2d2-owt")],
             abstract="E2D2 splits a block diffusion model in two. A larger encoder reads the finished text once per "
                      "block; a small decoder runs the many denoising steps on the block being written. This page "
                      "describes the general text model, trained from scratch on OpenWebText.",
             features=[
                 ("Cheap denoising", "Only the 2 decoder layers run at every step; the 10 encoder layers run once per block."),
                 ("One fused attention", "The decoder's keys and values come from the encoder output and the noisy block together."),
                 ("Wider inside attention", "16 heads of width 128 make queries 2,048 wide in a 768-wide model."),
                 ("One embedding", "A single table embeds the inputs of both halves and produces the output."),
             ],
             training=[("Training data", "OpenWebText, 524 billion tokens")])
    emb, layer = 50258 * 768, 768 * 2048 + 2 * 768 * 1024 + 2048 * 768 + 256 + 3 * 768 * 3072 + 2 * 768
    total = emb + 12 * layer + 2 * 768
    assert total == 180_178_944, total
    a["total"] = 2 * emb + 2 * layer + 768    # the decoder half, which build() checks
    model, page = transformer(a)
    model["facts"] = head_figures.usual(
        total, [head_figures.kind(16, 8, 128, 12)], emb,
        12 * (768 * 2048 + 2 * 768 * 1024 + 2048 * 768 + 256), 12 * 3 * 768 * 3072, 12 * 2 * 768 + 2 * 768)
    model["facts"]["note"] = "In the decoder, the keys and values cover the encoder output and the current block."
    model.update(attn="Attention over [h ; noisy block]", input="Noisy block (with [MASK])", join="h (encoder)",
                 n="2×", nsub="Decoder")
    model["notes"] = [x for x in model["notes"] if x[0] != 922] + [
        (922, 749, "50,258 × 768", "shared with the output", "[MASK] ID 50,257")]
    model["image"] = [
        ("x", "Finished Blocks", "clean tokens", "The text so far", "block size 4"),
        ("emb", "Shared Embedding", "50,258 × 768", "Same table as above", "and as the output table"),
        ("attn", "10 × Encoder Layer", "block-causal GQA · SwiGLU", "A Qwen3-style layer", "Q 768 × 2,048 · K, V 768 × 1,024",
         "O 2,048 × 768", "FFN 768 → 3,072 → 768"),
        ("norm", "Final RMSNorm", "h", "Sent to the decoder", "re-used before every", "decoder layer, unchanged")]
    page["image_caption"] = "The encoder, read from the bottom up. Its output h joins the decoder's keys and values."
    page["params"]["Model"] = [("Total parameters", n(total)) if k == "Total parameters" else (k, v)
                               for k, v in page["params"]["Model"]]
    page["params"]["Network"] = [("Encoder and decoder layers", "10 and 2")] + [
        (k, "yes, one table" if k == "Tied embeddings" else v) for k, v in page["params"]["Network"][1:]]
    page["params"]["Where the weights are"] = [
        ("Shared embedding and output", n(emb)), ("Each layer, encoder or decoder", n(layer)),
        ("10 encoder layers and norm", n(10 * layer + 768)), ("2 decoder layers and norm", n(2 * layer + 768)),
        ("Parameter count in the paper", "170M")]
    page["params"]["Default generation"] = [("Block size", "4"), ("Denoising steps per block", "4"), ("Sampling", "greedy")]
    page["caption"] = ("E2D2's decoder, read from the bottom up; its block repeats twice. The window shows the attention "
                       "projections: W_Q reads the noisy block only, while W_K and W_V read the encoder output h and "
                       "the block. Matrix sizes are written input &times; output.")
    return block_page(model, page, blocks(4, [
        ("What a noisy token sees", "earlier blocks: as encoder output h", "its own block: as noisy tokens"),
        ("Encoder", "block-causal over finished text;", "a prompt is read both ways"),
        ("Decoding", "4 [MASK] tokens, decoder only", "one unmasked per step", "then the encoder reads the block")],
        "Who sees what"), "Earlier blocks reach the decoder through the encoder; the current block reaches it as noise.")


# ---------------------------------------------------------------------------
LORA = 32 * (4096 + 4096) * 4 * 32    # rank 32 on four matrices in each of 32 layers


def d2f():
    model, page = standard(dict(
        LLADA, name="D2F on LLaDA-8B", developer="Shanghai Jiao Tong University and others",
        size="8B plus 34M of adapters", released="August 2025", license="Apache 2.0 adapters; base is MIT", block=32, cached=False,
        total_row=n(8_015_581_184 + LORA),
        links=[paper("2508.09192"), code("SJTU-DENG-Lab/Discrete-Diffusion-Forcing"),
               weights("SJTU-DENG-Lab/D2F_LLaDA_Instruct_8B_Lora", "adapter weights")],
        abstract="Discrete Diffusion Forcing turns a full diffusion model into a block diffusion one with small LoRA "
                 "adapters. The base network is frozen. With a block-causal mask, several blocks can be denoised at "
                 "once in a pipeline. This page draws the adapter for " + see("llada-8b", "LLaDA-8B") + "-Instruct; "
                 "adapters for Dream and DiffuCoder are also released.",
        features=[
            ("Adapters only", "Rank-32 LoRA on the four attention matrices of every layer; nothing else is trained."),
            ("Pipelined blocks", "A new block can start before the one ahead of it has finished, in the same forward pass."),
            ("Distilled from itself", "The student with the block mask learns to match the base model without it."),
            ("Exact caching", "Finished blocks are cached; unfinished ones are recomputed."),
        ],
        attn_extra=["LoRA on all four: 4,096 → 32 → 4,096"], out_note=["[L × 126,464]", "every open block of 32"],
        input="Inputs (prompt + open blocks)", precision="BF16 base, FP16 adapter",
        window_extra=dict(heads="each matrix: + LoRA, 4,096 → 32 → 4,096"),
        training=[("Training data", "8,978 reasoning problems with answers")],
        context=[("Maximum sequence length", "4,096")], tokens=[("Mask token", "ID 126,336")],
        loop=[("Inside a block", "full attention, both directions"), ("Across blocks", "causal: earlier blocks only"),
              ("Pipeline", "start a block when the last is", "10% filled; make it fully active",
               "once the one before is 50% filled"),
              ("Each step", "one pass over all open blocks", "accept tokens above 0.9 confidence;",
               "a fully active block takes at least one")],
        extra={"The adapter": [("Rank and alpha", "32 and 32"), ("Targets", "q_proj, k_proj, v_proj, attn_out"),
                               ("Adapter parameters", n(LORA))],
               "Default generation, demo": [("Block length", "32"), ("Confidence", "0.9"),
                                             ("Completion threshold", "0.5; the paper uses 0.95"), ("Temperature", "0")]}))()
    page["caption"] = page["caption"].replace("number of tokens in the sequence", "number of tokens not yet cached")
    model["facts"] = head_figures.extend(model["facts"], "LoRA adapters", LORA)
    return model, page


# ---------------------------------------------------------------------------
SDAR = dict(d=4096, layers=36, qh=32, kvh=8, head=128, ffn=12288, vocab=151936, theta=1_000_000, eps="1e-6",
            qk_norm=True, diffusion=dict(mask=151669, shift=False), total=8_190_735_360, block=4,
            context=[("max_position_embeddings in config", "32,768")],
            tokens=[("Mask token", "ID 151,669"), ("End-of-text token", "ID 151643")])


def flash_like(moe_note):
    """Fused QKV and RoPE on half of each head, as in BailingMoeV2."""
    return dict(half_rope=True, ff_note=moe_note)


def llada2(a):
    d, q, kv = a["d"], a["qh"] * 128, a["kvh"] * 128
    a = dict(a, window_extra=dict(fused=f"{n(d)} × {n(q + 2 * kv)}", rope="½ RoPE"), cached=False,
             out_note=[f"[L × {n(a['vocab'])}]", "only the block of 32 is read"],
             attn_extra=[f"Q [{a['qh']} × L × 128] · K,V [{a['kvh']} × L × 128]"],
             mask_caption="Tokens see their whole block, in both directions, and every earlier block. Finished blocks "
                          "never change, so an inference engine can cache their keys and values.")
    build = standard(a)

    def go():
        model, page = build()
        model["nsub"] = "layers"
        page["params"]["Network"] = [(k, "none in linear layers; each router has a 256-value expert bias" if k == "Bias terms" else v)
                                     for k, v in page["params"]["Network"]]
        return model, page
    return go


BAILING_FEATURES = [
    ("Grouped expert routing", "A sigmoid router scores 256 experts in 8 groups, keeps the best 4 groups, then picks 8 experts."),
    ("Shared expert", "One small expert always runs beside the routed ones, and the routed sum is scaled by 2.5."),
    ("Half-RoPE and QK-Norm", "Only 64 of each head's 128 query and key dimensions are rotated, after normalising them."),
]

SPECS = {
    "bd3-lm": dict(row=("block", "BD3-LM"), build=bd3lm),
    "e2d2-owt": dict(row=("block", "E2D2"), build=e2d2),
    "d2f-llada": dict(row=("block", "D2F (Discrete Diffusion Forcing)"), build=d2f),

    "stable-diffcoder-8b": dict(row=("block", "Stable-DiffCoder-8B"), build=standard(dict(
        name="Stable-DiffCoder-8B", developer="ByteDance Seed and Huazhong University of Science and Technology", size="8B, dense",
        released="January 2026", license="MIT", d=4096, layers=32, qh=32, kvh=8, head=128, ffn=14336, vocab=155136,
        theta=500_000, eps="1e-6", diffusion=dict(mask=5, shift=False), total=8_250_462_208, block=4,
        links=[paper("2601.15892"), code("ByteDance-Seed/Stable-DiffCoder"),
               weights("ByteDance-Seed/Stable-DiffCoder-8B-Instruct")],
        abstract="Stable-DiffCoder is a block diffusion code model built on " + see("seed-coder-8b", "Seed-Coder-8B")
                 + ". Its weights have the same shapes; it continues pretraining a Seed-Coder checkpoint taken "
                 "before annealing, with blocks of 4 tokens, predicting each masked token in place.",
        features=[
            ("Same network as Seed-Coder", "Identical tensor shapes; the mask and training objective change."),
            ("Small blocks", "Attention is two-way only within 4 tokens."),
            ("Noise schedule for stability", "A warm-up raises the corruption level slowly, and every chosen block masks at least one token."),
            ("Cached prefix", "Each step runs only the current block against cached keys and values."),
        ],
        training=[("Block pretraining", "1.3 trillion tokens")],
        context=[("max_position_embeddings in config", "8,192")], tokens=[("Mask token", "&lt;[MASK_TOKEN]&gt; (ID 5)")],
        loop=loop(4),
        extra={"Default generation, code": [("Block length", "4"), ("Steps in total", "128"), ("Confidence threshold", "0.95"),
                                            ("Temperature", "0")]}))),

    "sdar-8b": dict(row=("block", "SDAR (Dense)"), build=standard(dict(
        SDAR, name="SDAR-8B", developer="JetLM and Shanghai AI Laboratory", size="8B, dense", released="August 2025",
        license="Apache 2.0",
        links=[paper("2510.06303"), code("JetAstra/SDAR"), weights("JetLM/SDAR-8B-Chat")],
        abstract="SDAR converts an autoregressive model into a block diffusion one with a short extra training run. "
                 "This is the 8B chat model, made from " + see("qwen3-8b", "Qwen3-8B") + " Base: the same weight shapes, "
                 "with blocks of 4 tokens that are denoised in place.",
        features=[
            ("Same network as Qwen3", "No new weights; a spare embedding row serves as the mask token."),
            ("Cheap conversion", "50 billion tokens of continued pretraining, then 4 billion of instruction tuning."),
            ("Dynamic unmasking", "Each pass commits every position above a confidence threshold, and at least a quota."),
            ("Other block sizes", "Releases with blocks of 8, 16, 32 and 64 are also published."),
        ],
        training=[("Conversion", "50 billion tokens, plus 4 billion instruction tokens")], loop=loop(4),
        extra={"Default generation, script": [("Block length", "4"), ("Denoising steps", "4"),
                                              ("Confidence threshold", "0.85"), ("Temperature", "1.0")]}))),

    "trado-8b": dict(row=("block", "TraDo"), build=standard(dict(
        SDAR, name="TraDo-8B", developer="Gen-Verse and others", size="8B, dense", released="September 2025",
        license="MIT",
        links=[paper("2509.06949"), code("Gen-Verse/dLLM-RL"), weights("Gen-Verse/TraDo-8B-Instruct")],
        abstract="TraDo is " + see("sdar-8b", "SDAR-8B") + " after reinforcement learning. The network is the same; "
                 "the training method, TraceRL, rewards the model along the order in which it actually unmasks tokens.",
        features=[
            ("Same architecture as SDAR", "Identical tensor shapes and block size."),
            ("TraceRL", "A PPO-style objective over the model's own decoding trajectory."),
            ("No separate tuning stage", "The 8B instruct model is trained with TraceRL alone, without a value network."),
            ("Reported gains", "MATH500 rises from 74.3 to 78.5 over SDAR-8B-Chat with static decoding."),
        ],
        training=[("Reinforcement learning data", "8,000 maths and 6,000 coding problems")], loop=loop(4),
        extra={"README example generation": [("Block length", "4"), ("Denoising steps", "4"),
                                              ("Confidence threshold", "0.9"), ("Temperature", "1.0")]}))),

    "fast-dllm-v2-7b": dict(row=("block", "Fast-dLLM v2"), build=standard(dict(
        QWEN25, name="Fast-dLLM v2 7B", developer="NVIDIA and others", size="7.6B, dense", released="September 2025",
        license="Apache 2.0", diffusion=dict(mask=151665), block=32,
        links=[paper("2509.26328"), code("NVlabs/Fast-dLLM"), weights("Efficient-Large-Model/Fast_dLLM_v2_7B")],
        abstract="Fast-dLLM v2 adapts Qwen2.5-7B-Instruct to block diffusion with about a billion tokens of "
                 "fine-tuning. It adds no weights. Decoding uses blocks of 32 tokens, solved in sub-blocks of 8, "
                 "with cached finished blocks and an optional cache for the current one.",
        features=[
            ("Two levels of blocks", "A block of 32 is filled 8 tokens at a time, left to right."),
            ("Two caches", "Finished blocks are cached; an optional second cache holds the block being written."),
            ("Complementary masking", "Each training sample is used with a mask and with its opposite."),
            ("Shifted outputs", "It keeps the next-token habit of the base: row n − 1 fills token n."),
        ],
        training=[("Fine-tuning", "about 1.3 billion tokens")],
        context=[("Block and sub-block", "32 and 8")], tokens=[("Mask token", "ID 151,665"), ("End-of-turn token", "ID 151645")],
        loop=[("Inside a block of 32", "full attention, both directions"), ("Across blocks", "causal: earlier blocks only"),
              ("Sub-blocks of 8", "solved left to right, later masked", "ones still visible"),
              ("Each pass", "commit the most confident token,", "and others above the threshold")],
        extra={"Default generation, model card": [("Confidence threshold", "0.9"), ("Temperature", "greedy")]}))),

    "llada2-mini": dict(row=("block", "LLaDA 2.0-mini / 2.1-mini"), build=llada2(dict(
        name="LLaDA 2.0-mini", developer="inclusionAI", size="16.3B, 1.4B active", released="November 2025",
        license="Apache 2.0", d=2048, layers=20, qh=16, kvh=4, head=128, ffn=5120, vocab=157184, theta=600_000,
        eps="1e-6", qk_norm=True, moe=dict(experts=256, top=8, inner=512, shared=512, n_shared=1, dense_layers=1),
        diffusion=dict(mask=156895, shift=False), total=16_255_638_528, block=32,
        **flash_like(["per expert: 2,048 × 512 (two)", "and 512 × 2,048", "router 2,048 × 256, 8 groups",
                      "shared: 2,048 × 512 and back", "layer 1 is dense, 5,120 wide"]),
        links=[paper("2512.15745"), code("inclusionAI/LLaDA2.X"), weights("inclusionAI/LLaDA2.0-mini")],
        abstract="LLaDA 2.0-mini turns Ling-mini-2.0, a sparse mixture-of-experts model, into a diffusion model. The "
                 "tensor shapes are unchanged. Training passes through full-sequence diffusion and returns to blocks of "
                 "32. LLaDA 2.1-mini keeps the architecture and can also rewrite tokens it has already placed.",
        features=BAILING_FEATURES + [("Warm-up, stable, decay", "The training block grows from 1 to 4,096 tokens and then shrinks to 32.")],
        training=[("Training, per the model card", "about 20 trillion tokens")],
        context=[("Maximum sequence length", "32,768")],
        tokens=[("Mask token", "&lt;|mask|&gt; (ID 156,895)"), ("End-of-text token", "ID 156,892")],
        loop=loop(32),
        extra={"Default generation, code": [("Block length", "32"), ("Steps per block", "32"), ("Confidence threshold", "0.95")]}))),

    "sdar-30b": dict(row=("block", "SDAR-30B-A3B"), build=standard(dict(
        QWEN3_MOE, name="SDAR-30B-A3B", developer="JetLM and Shanghai AI Laboratory", size="30.5B, 3.3B active",
        released="August 2025", license="Apache 2.0", theta=1_000_000, diffusion=dict(mask=151669, shift=False), block=4,
        links=[paper("2510.06303"), code("JetAstra/SDAR"), weights("JetLM/SDAR-30B-A3B-Chat")],
        abstract="The sparse version of SDAR starts from Qwen3-30B-A3B Base. It keeps every weight shape of that "
                 "mixture-of-experts network and trains it to denoise blocks of 4 tokens. The code model "
                 + see("qwen3-coder-30b", "Qwen3-Coder-30B") + " and the diffusion model " + see("rnd1-base", "RND1")
                 + " share the same shapes.",
        features=[
            ("Sparse experts", "8 of 128 experts are used per token in each of 48 layers."),
            ("Wider inside attention", "32 query heads of width 128 make queries 4,096 wide in a 2,048-wide model."),
            ("In-place predictions", "Row n predicts token n."),
            ("Cheap conversion", "50 billion tokens of continued pretraining, then 4 billion of instruction tuning."),
        ],
        training=[("Conversion", "50 billion tokens, plus 4 billion instruction tokens")],
        context=[("max_position_embeddings in config", "32,768")],
        tokens=[("Mask token", "ID 151,669"), ("End-of-text token", "ID 151643")], loop=loop(4),
        extra={"Default generation, script": [("Block length", "4"), ("Denoising steps", "4"),
                                              ("Confidence threshold", "0.85"), ("Temperature", "1.0")]}))),

    "llada2-flash": dict(row=("block", "LLaDA 2.0-flash"), build=llada2(dict(
        name="LLaDA 2.0-flash", developer="inclusionAI", size="103B, 6.1B active", released="November 2025",
        license="Apache 2.0", d=4096, layers=32, qh=32, kvh=4, head=128, ffn=9216, vocab=157184, theta=600_000,
        eps="1e-6", qk_norm=True, moe=dict(experts=256, top=8, inner=1024, shared=1024, n_shared=1, dense_layers=1),
        diffusion=dict(mask=156895, shift=False), total=102_889_697_280, block=32,
        **flash_like(["per expert: 4,096 × 1,024 (two)", "and 1,024 × 4,096", "router 4,096 × 256, 8 groups",
                      "shared: 4,096 × 1,024 and back", "layer 1 is dense, 9,216 wide"]),
        links=[paper("2512.15745"), code("inclusionAI/LLaDA2.X"), weights("inclusionAI/LLaDA2.0-flash")],
        abstract="LLaDA 2.0-flash is the large model of the LLaDA 2.0 family, converted from Ling-flash-2.0. It is "
                 "about 102B weights outside the embedding and output layers, of which about 4.9B work on any token.",
        features=BAILING_FEATURES + [("Very few key heads", "4 key and value heads serve 32 query heads.")],
        training=[("Training, per the model card", "about 20 trillion tokens")],
        context=[("Maximum sequence length", "32,768")],
        tokens=[("Mask token", "&lt;|mask|&gt; (ID 156,895)"), ("End-of-text token", "ID 156,892")],
        loop=loop(32),
        extra={"Default generation, code": [("Block length", "32"), ("Steps per block", "32"), ("Confidence threshold", "0.95")]}))),
}


# ---------------------------------------------------------------------------
# DiffusionGemma has its own layer: norms after each sublayer, two feed-forwards side by side, a layer scalar.
def gemma_layer(causal=False):
    """The layer of DiffusionGemma, or with causal=True of Gemma 4 26B-A4B, which has the same tensors."""
    o = []
    NAVY, cx = "#1e2a3b", 534

    def t(x, y, s, size=16, w=400, fill=NAVY, a="middle", mono=False):
        c = ' class="m"' if mono else ""
        o.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{w}" fill="{fill}" text-anchor="{a}"{c}>{s}</text>')

    def rect(x, y, w, h, fill, stroke, r=10, sw=2):
        o.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>')

    def box(x, y, w, h, k, title, sub=None, fs=16):
        rect(x - w / 2, y, w, h, *BOX[k])
        if sub:
            t(x, y + h / 2 - 3, title, fs, 700)
            t(x, y + h / 2 + 18, sub, 12.5, 600, "#1e40af", mono=True)
        else:
            t(x, y + h / 2 + 6, title, fs, 700)

    def path(d, col="#334155", head=True, dash=None):
        m = f' marker-end="url(#gm-{"b" if col == BLUE else "a"})"' if head else ""
        ds = f' stroke-dasharray="{dash}"' if dash else ""
        o.append(f'<path d="{d}" fill="none" stroke="{col}" stroke-width="2.2"{ds}{m}/>')

    def plus(y):
        o.append(f'<circle cx="{cx}" cy="{y}" r="14" fill="#fff2cc" stroke="#c9a94e" stroke-width="2.2"/>')
        t(cx, y + 8, "+", 22, 700)

    def note(y, fromx, title, *lines):
        path(f"M{fromx + 8},{y} L788,{y}", "#cbd5e1", False, "7 6")
        t(800, y - 4, title, 17, 700, a="start")
        for i, s in enumerate(lines):
            t(800, y + 19 + i * 20, s, 14.5, 400, GREY, "start")

    box(cx, 30, 330, 52, "soft", "Softmax (AR Decode)" if causal else "Sample the Canvas", fs=17)
    box(cx, 110, 330, 52, "lin", "Linear (tied) · 30·tanh(x/30)", fs=17)
    box(cx, 190, 240, 40, "norm", "Final RMSNorm")
    path(f"M{cx},110 L{cx},85")
    path(f"M{cx},190 L{cx},165")
    rect(304, 250, 460, 668, "#eef2f7", "#94a3b8", 30)
    path(f"M{cx},262 L{cx},233")
    box(cx, 262, 220, 30, "x", "× layer scalar", fs=14)
    path(f"M{cx},316 L{cx},295")
    plus(330)
    box(cx, 364, 180, 30, "norm", "RMSNorm", fs=14)
    path(f"M{cx},364 L{cx},347")
    plus(426)
    path(f"M{cx},412 L{cx},397")
    L, R = 420, 596
    for x in (L, R):
        box(x, 460, 150, 30, "norm", "RMSNorm", fs=14)
        box(x, 596, 150, 30, "norm", "RMSNorm", fs=14)
        path(f"M{x},596 L{x},575")
        path(f"M{x},512 L{x},493")
    path(f"M{L},460 L{L},426 L{cx - 17},426")
    path(f"M{R},460 L{R},426 L{cx + 17},426")
    box(L, 514, 168, 58, "ff", "Shared FFN", "2,816 → 2,112 → 2,816", 15)
    box(R, 514, 168, 58, "ff", "Top-8 of 128 Experts", "2,816 → 704 → 2,816", 13.5)
    box(722, 596, 68, 30, "x", "Router", fs=14)   # reads the state before the branch norms
    path(f"M{R},648 L722,648 L722,629")
    path(f"M722,596 L722,543 L{R + 87},543")
    path(f"M{cx},648 L{L},648 L{L},629")
    path(f"M{cx},648 L{R},648 L{R},629")
    path(f"M{cx},668 L{cx},648", head=False)
    plus(682)
    path(f"M{cx},712 L{cx},699")
    box(cx, 714, 180, 30, "norm", "RMSNorm", fs=14)
    path(f"M{cx},760 L{cx},747")
    box(cx, 762, 330, 56, "attn", "Causal Attention" if causal else "Bidirectional Attention",
        "sliding, or full every 6th" if causal else "sliding or full · over cache + canvas", 17)
    path(f"M{cx},838 L{cx},821")
    box(cx, 840, 220, 30, "norm", "RMSNorm", fs=14)
    path(f"M{cx},930 L{cx},873")
    path(f"M{cx},894 L340,894 Q324,894 324,878 L324,698 Q324,682 340,682 L{cx - 17},682", BLUE)
    path(f"M{cx},668 L{cx},660 L322,660 Q314,660 314,652 L314,338 Q314,330 322,330 L{cx - 17},330", BLUE)
    t(250, 500, "30×", 36, 700, BLUE)
    t(250, 528, "layers", 13, 700, GREY, mono=True)
    box(cx, 932, 390, 66, "emb", "Embedding × √2816", "one table, also the output" if causal else "+ self-conditioning, then RMSNorm", 17)
    path(f"M{cx},1024 L{cx},1001")
    t(cx, 1054, "Inputs (Token IDs)" if causal else "Canvas (256 token IDs, random at first)", 18, 700)
    if causal:
        note(56, cx + 165, "Output Probabilities", "[L × 262,144]", "next token from the last row")
    else:
        note(56, cx + 165, "Accept or redraw", "low-entropy spots take the new", "token, the rest become random")
    note(136, cx + 165, "262,144 logits", "W 2,816 × 262,144 · tied")
    note(529, cx + 222, "Two feed-forwards", "shared: 2,816 × 2,112, back", "expert: 2,816 × 704, back", "router 2,816 × 128")
    note(790, cx + 165, "16 heads", "see the window")
    note(965, cx + 195, "262,144 × 2,816", *(["output [L × 2,816]"] if causal else ["self-conditioning MLP", "2,816 → 2,112 → 2,816"]))
    mk = lambda i, c: (f'<marker id="gm-{i}" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" '
                       f'orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="{c}"/></marker>')
    main = (f'<svg class="arch ll-main" viewBox="204 8 896 1084" role="img" aria-label="{"Gemma 4 26B-A4B" if causal else "DiffusionGemma"} decoder layer">'
            f'<defs>{mk("a", "#334155")}{mk("b", BLUE)}</defs>{"".join(o)}</svg>')

    o = []   # the window: the two kinds of attention layer
    for y, title, lines in ((400, "25 sliding-window layers", ["16 query heads, 8 key-value, width 256",
                             "W_Q 2,816 × 4,096", "W_K, W_V 2,816 × 2,048", "W_O 4,096 × 2,816",
                             "RoPE θ = 10k on all dims", "sees the last 1,024 tokens" if causal else "sees ~1,024 prefix tokens + canvas"]),
                            (662, "5 full layers, every 6th", ["16 query heads, 2 key-value, width 512",
                             "W_Q 2,816 × 8,192", "W_K 2,816 × 1,024 (also V)", "W_O 8,192 × 2,816",
                             "RoPE θ = 1M on a quarter of dims", "sees every earlier token" if causal else "sees the whole prefix + canvas"])):
        rect(2, y, 436, 244, "#eef2f7", BOX["attn"][1], 18, 3)
        t(220, y + 34, title, 18, 700)
        for i, s in enumerate(lines):
            t(220, y + 68 + i * 29, s, 15.5, 700 if s.startswith("W_") else 400, NAVY if s.startswith("W_") else GREY)
    t(220, 936, "Q, K: QK-Norm · V: plain RMSNorm · no 1/√d · no bias", 14, 600)
    window = (f'<svg class="arch ll-win" viewBox="0 396 440 548" role="img" aria-label="The two attention layer types">'
              f'{"".join(o)}</svg>')
    return f'<div class="ll-zoom">{window}{main}</div>'


def diffusiongemma():
    d = 2816
    sliding = d * 4096 + 2 * d * 2048 + 4096 * d + 2 * 256
    full = d * 8192 + d * 1024 + 8192 * d + 2 * 512
    shared, experts = 3 * d * 2112, 128 * 3 * d * 704
    router, norms = d * 128 + d + 128, 7 * d
    layers = 25 * sliding + 5 * full + 30 * (shared + experts + router + norms)
    emb, selfcond = 262144 * d, d + 3 * d * 2112
    total = emb + layers + d + selfcond + 60    # 30 layer scalars in the decoder and 30 in the encoder
    assert total == 25_250_986_812, f"DiffusionGemma: computed {total:,}"
    model = dict(
        facts=head_figures.usual(
            total, [head_figures.kind(16, 8, 256, 25, "25 sliding layers"),
                    head_figures.kind(16, 2, 512, 5, "5 full layers")],
            emb, 25 * sliding + 5 * full, 30 * (shared + experts + router), 30 * norms + d + 60,
            extra=("Self-conditioning", selfcond), ff_label="Experts, router and shared"),
        name="DiffusionGemma 26B-A4B", svg=gemma_layer(),
        notes=[(922, 0, "262,144 × 2,816", "tied to the output"),
               (652, 0, "Sliding layers (25)", "W_Q 2,816 × 4,096 · W_K, W_V 2,816 × 2,048 · W_O 4,096 × 2,816"),
               (651, 0, "Full layers (5)", "W_Q 2,816 × 8,192 · W_K 2,816 × 1,024 · W_O 8,192 × 2,816"),
               (421, 0, "Feed-forwards", "shared 2,816 × 2,112 and back · expert 2,816 × 704 and back")],
        image=[("x", "Prompt and Images", "text, plus image tokens", "Read once", "vision tower, 27 layers,",
                "then 1,152 → 2,816"),
               ("attn", "Encoder: 30 Layers", "causal · shares weights", "Same layers as above", "used causally",
                "writes keys and values"),
               ("norm", "Per-Layer Cache", "K, V of the prompt", "The decoder only reads it"),
               ("emb", "Decoder: 30 Layers", "256-token canvas", "Up to 48 denoising steps", "attends to cache and canvas"),
               ("soft", "Finished Canvas", "256 tokens", "Then repeat", "the encoder appends it",
                "to the cache")])
    model["facts"]["scope"] = ", without the image encoder"
    params = {
        "Model": [("Released", "June 2026"), ("License", "Apache 2.0"), ("Weights without the image encoder", n(total)),
                  ("Used per token, about", "3.84B"), ("Image encoder and projection", "572,794,416"),
                  ("Weight precision", "BF16")],
        "Context and tokens": [("Context length", "up to 256K tokens"), ("Canvas", "256 tokens"), ("Vocabulary", "262,144"), ("Mask token in the canvas", "none")],
        "Network": [("Layers", "30: 25 sliding and 5 full"), ("Hidden size", "2,816"), ("Query heads", "16"),
                    ("Experts, used per token", "128, 8"), ("Activation", "gated GELU"), ("Bias terms", "none"),
                    ("Normalisation", "RMSNorm before and after each sublayer"), ("Tied embeddings", "yes")],
        "Where the weights are": [("Embedding, shared with output", n(emb)), ("Attention, sliding layer", n(sliding)),
                                  ("Attention, full layer", n(full)), ("Shared feed-forward, per layer", n(shared)),
                                  ("128 experts, per layer", n(experts)), ("Self-conditioning", n(selfcond))],
        "Default generation": [("Denoising steps", "at most 48"), ("Temperature", "0.8 falling to 0.4"),
                               ("Entropy bound", "0.1")]}
    page = dict(
        developer="Google DeepMind", size="25.2B, 3.8B active",
        links=[paper("2608.00146"), code("google-deepmind/gemma"), weights("google/diffusiongemma-26B-A4B-it")],
        abstract="DiffusionGemma is a block diffusion model with no [MASK] token. It starts a canvas of 256 random "
                 "tokens and refines it, redrawing the uncertain ones at random until they settle. One set of weights "
                 "serves as a causal encoder for the prompt and a two-way decoder for the canvas.",
        features=[
            ("Random-token canvas", "Positions that are not accepted are redrawn from the vocabulary; acceptance can be undone at the next step."),
            ("Shared encoder and decoder", "The same 30 layers cache the prompt causally, then denoise the canvas."),
            ("Self-conditioning", "Each step is given the previous step's predictions, embedded and passed through a small network."),
            ("Two feed-forwards", "A shared one and 8 routed experts run side by side and are added."),
        ],
        params=params,
        caption="One decoder layer of DiffusionGemma, read from the bottom up; it repeats 30 times. The window lists the "
                "two kinds of attention layer. Matrix sizes are written input &times; output.",
        image_caption="The whole model, read from the bottom up.")
    return block_page(model, page, dict(
        title="A full layer", square="squares 1–8 prompt, 9–12 canvas", edges=(8,),
        sees=lambda r, c: c <= r if r < 8 else True,
        notes=[("Prompt", "causal for text, in the encoder;", "one image sees itself"), ("Canvas", "sees the whole prompt and", "all of itself"),
               ("Sliding layers", "see only about the last", "1,024 prompt tokens")]),
        "Prompt text is read causally, and the tokens of one image see each other; the canvas is attended to both ways.")


SPECS["diffusiongemma-26b"] = dict(row=("block", "DiffusionGemma"), build=diffusiongemma)


# ---------------------------------------------------------------------------
def wedlm():
    model, page = transformer(dict(
        name="WeDLM-8B", developer="Tencent WeChat AI", size="8B, dense", released="December 2025",
        license="Tencent WeDLM terms (Apache-style, not for use in the EU); model card says Apache 2.0",
        d=4096, layers=36, qh=32, kvh=8, head=128, ffn=12288, vocab=151936, theta=1_000_000, eps="1e-6", qk_norm=True,
        diffusion=dict(mask=151665, shift=False), total=8_190_735_360, direction="Causal",
        input="Inputs (filled tokens, then [MASK]s)",
        out_note=["[L × 151,936]", "read at the [MASK] rows"],
        links=[paper("2512.22737"), code("Tencent/WeDLM"), weights("tencent/WeDLM-8B-Instruct")],
        abstract="WeDLM does diffusion-style decoding without giving up the causal mask. It is " + see("qwen3-8b", "Qwen3-8B")
                 + " with the same weight shapes. Inside a window, the tokens already filled are moved in front of the "
                 "masked ones, each keeping its original position number, so that an ordinary causal attention lets "
                 "every mask see all the filled tokens.",
        features=[
            ("Topological reordering", "Filled tokens go first and masks after them; rotary positions keep the true order."),
            ("Standard causal attention", "Prefix caching and fused attention kernels work as for an autoregressive model."),
            ("Streaming window", "Settled tokens leave on the left and new masks join on the right."),
            ("Trained with two streams", "Continued pretraining pairs a clean copy with a masked, reordered one."),
        ],
        training=[("Continued pretraining", "100 billion tokens")],
        context=[("Context length", "16,384 in config; 32k on the model card")],
        tokens=[("Mask token", "ID 151,665"), ("End-of-text token", "ID 151643")],
        extra={"Default generation, engine": [("Window", "16"), ("Entropy threshold", "0.4"), ("Temperature", "0.2")]}))
    model["input"] = "Inputs (filled tokens, then [MASK]s)"
    return block_page(model, page, dict(
        title="Causal mask, reordered tokens", square="squares are in the order they are fed in", edges=(4, 8),
        sees=lambda r, c: c <= r,
        notes=[("Order fed in", "cached prefix, then the filled", "window tokens, then the masks"),
               ("Example window", "A _ C _  is fed as  A C [M] [M]", "at positions p, p+2, p+1, p+3"),
               ("Decoding", "fill the low-entropy masks,", "commit the filled run on the left,", "add new masks and repeat")]),
        "An ordinary causal mask, applied after reordering. The mask never changes; the order of the tokens does.")


SPECS["wedlm-8b"] = dict(row=("block", "WeDLM-7B / WeDLM-8B"), build=wedlm)
