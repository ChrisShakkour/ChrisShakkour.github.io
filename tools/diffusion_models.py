"""The other diffusion models: foundational, from scratch, and multimodal.

Sizes come from each model's config, modeling code and weight-file headers. Where a paper and the released
code or weights disagree, the pages follow what was released. Weight totals are checked at build time.
"""
import head_figures
from code_models import build as transformer, code, n, paper, see, weights

# ---------------------------------------------------------------------------
# Diffusion transformers (SEDD, MDLM): LayerNorm, one fused QKV matrix, and a noise vector c that
# shifts, scales and gates every layer (adaLN).


def dit(a):
    d, heads, layers, vocab = a["d"], a["heads"], a["layers"], 50258
    head, ffn = d // heads, 4 * d
    emb, out = vocab * d, vocab * d + vocab
    layer = d * 3 * d + d * d + (d * ffn + ffn) + (ffn * d + d) + (128 * 6 * d + 6 * d) + 2 * d
    sigma = (256 * 128 + 128) + (128 * 128 + 128)
    final = d + (128 * 2 * d + 2 * d)
    total = emb + sigma + layers * layer + final + out
    assert total == a["total"], f'{a["name"]}: computed {total:,}, published {a["total"]:,}'
    score = a["score"]
    model = dict(
        facts=head_figures.usual(
            total, [head_figures.kind(heads, heads, head, layers)], emb, layers * 4 * d * d,
            layers * (d * ffn + ffn + ffn * d + d), layers * 2 * d + d, out,
            ("Noise conditioning", sigma + layers * (128 * 6 * d + 6 * d) + 128 * 2 * d + 2 * d)),
        name=a["name"], zoom=True, norm="LayerNorm", pre="LayerNorm · scale, shift",
        soft="Log-Scores (no softmax)" if score else "Softmax (Denoising Step)",
        lin="Linear (Output Head)", rope="RoPE", attn=f"Bidirectional MHA ({heads} heads)",
        ff="GELU Feed-Forward", ff_sub=f"{n(d)} → {n(ffn)} → {n(d)}", n=f"{layers}×", nsub="adaLN",
        emb="Input Embedding", input="Inputs (Prompt + [MASK] tokens)",
        cond=dict(sub="256 → 128 → 128", input="noise level σ" if score else "σ fixed at 0"),
        window=dict(kv="", qk_norm=False, out=f"{n(d)} × {n(d)}", scores=f"softmax(QKᵀ / √{head}) V",
                    fused=f"{n(d)} × {n(3 * d)}", heads=f"{heads} heads of width {head} · no bias",
                    dims=f"L × {n(d)} in and out · {heads} × {head} = {n(d)} inside"),
        notes=[(89, 742, "Log-score of each token" if score else "Output Probabilities",
                *([f"minus log(e^σ − 1) and log 50,257", "0 for the current token"] if score else
                  [f"[L × {n(vocab)}] · [MASK] is never picked"])),
               (177, 752, f"{n(d)} → {n(vocab)} logits", f"W {n(d)} × {n(vocab)} + bias", "position n scores its own token"),
               (421, 752, "GELU Feed-Forward", f"W_up {n(d)} × {n(ffn)}", f"W_down {n(ffn)} × {n(d)}"),
               (499, 752, "adaLN, one per layer", f"128 × {n(6 * d)} from c"),
               (652, 762, "Fused QKV Attention", f"W_QKV {n(d)} × {n(3 * d)}", f"W_O {n(d)} × {n(d)}",
                f"Q, K, V [{heads} × L × {head}]"),
               (751, 766, "RoPE on Q &amp; K (θ = 10k)"),
               (922, 749, f"{n(vocab)} × {n(d)}", f"output [L × {n(d)}]", "[MASK] ID 50,257")])
    params = {
        "Model": [("On Hugging Face since", a["released"]), ("License", a["license"]),
                  ("Trainable parameters", n(total))] + a["training"],
        "Context and tokens": [("Context length", "1,024"), ("Vocabulary", "50,258: GPT-2 and [MASK]"),
                               ("Mask token", "ID 50257"), ("End-of-text token", "ID 50256")],
        "Network": [("Layers", str(layers)), ("Embedding dimension (hidden size)", n(d)),
                    ("Heads", str(heads)), ("Head width", str(head)), ("Feed-forward inner width", n(ffn)),
                    ("Activation", "GELU (tanh form)"), ("Normalisation", "LayerNorm, scale only"),
                    ("Position encoding", "RoPE, &theta; = 10,000"),
                    ("Conditioning vector c", "128, from a 256-wide sinusoid of &sigma; through two layers with SiLU"),
                    ("Bias terms", "none in attention; feed-forward, adaLN and output have them"),
                    ("Tied embeddings", "no")],
        "Where the weights are": [("Token embedding", n(emb)), ("Output linear, with bias", n(out)),
                                  ("Noise MLP", n(sigma)), ("Final norm and its adaLN", n(final)),
                                  ("Attention, per layer", n(4 * d * d)),
                                  ("Feed-forward, per layer", n(d * ffn + ffn + ffn * d + d)),
                                  ("adaLN, per layer", n(128 * 6 * d + 6 * d)), (f"All {layers} layers", n(layers * layer))],
        "Default generation": a["generation"]}
    page = dict(
        kind="Diffusion", pillar="diffusion", developer=a["developer"], size=a["size"], links=a["links"],
        abstract=a["abstract"], features=a["features"], params=params,
        caption=f'{a["name"]}, read from the bottom up. The middle block repeats {layers} times. The noise vector c '
                "(dashed lines) shifts and scales each LayerNorm, and gates scale each branch before it is added back. "
                "Matrix sizes are written input &times; output, from the released code and weights.")
    return model, page


# ---------------------------------------------------------------------------
# Standard transformer backbones, drawn by code_models.build

LLADA = dict(d=4096, layers=32, qh=32, kvh=32, head=128, ffn=12288, vocab=126464, theta=500_000, eps="1e-5",
             diffusion=dict(mask=126336, shift=False), total=8_015_581_184)
LLADA_TOKENS = [("Mask token", "ID 126,336"), ("End-of-text and padding token", "&lt;|endoftext|&gt; (ID 126,081)")]
LLADA_CTX = [("Maximum sequence length", "4,096")]


def text(a):
    return lambda: transformer(a)


def multimodal(a):
    """A text backbone plus an image path, drawn as a second figure."""
    def go():
        model, page = transformer(a)
        parts = a["parts"]
        total = a["total"] + sum(v for _, v in parts)
        assert total == a["all"], f'{a["name"]}: computed {total:,}, published {a["all"]:,}'
        extra = sum(v for _, v in parts)
        model["facts"] = head_figures.extend(
            model["facts"], "Image tokenizer" if "tokenizer" in parts[0][0] else "Image encoder and projector", extra)
        model["image"] = a["image"]
        model["input"] = a["input"]
        model["splice"] = a.get("splice", False)
        rows = page["params"]["Model"]
        page["params"]["Model"] = [("Total parameters", n(total)) if k == "Total parameters" else (k, v)
                                   for k, v in rows if not (k == "Weight precision" and a.get("precision") == "")]
        page["params"]["Image path"] = a["image_params"]
        page["params"]["All the weights"] = [("Language model", n(a["total"]))] + [(k, n(v)) for k, v in parts]
        page["image_caption"] = a["image_caption"]
        page["caption"] = (f'{a["name"]}: the language model, read from the bottom up. The middle block repeats '
                           f'{a["layers"]} times. Image and text tokens pass through it together. Matrix sizes are '
                           "written input &times; output.")
        return model, page
    return go


# SigLIP So400m/14-384, as used by LLaDA-V and LaViDa: 26 of its 27 layers
SIGLIP_LAYER = 4 * (1152 * 1152 + 1152) + (1152 * 4304 + 4304) + (4304 * 1152 + 1152) + 2 * 2 * 1152
SIGLIP = 26 * SIGLIP_LAYER + (1152 * 3 * 14 * 14 + 1152) + 729 * 1152
MLP_PROJECTOR = (1152 * 4096 + 4096) + (4096 * 4096 + 4096)
SIGLIP_STAGES = [
    ("x", "Patch Embedding", "729 × 1,152 per view", "14 × 14 patches",
     "conv 3 → 1,152, stride 14", "plus 729 × 1,152 positions"),
    ("attn", "26 × ViT Layer", "16 heads × 72 · MLP 4,304", "Full attention",
     "Q, K, V, O 1,152 × 1,152", "FC1 1,152 × 4,304 · FC2 4,304 × 1,152", "LayerNorm, GELU, biases"),
    ("lin", "Projector", "1,152 → 4,096 → 4,096", "Two-layer MLP",
     "W1 1,152 × 4,096", "W2 4,096 × 4,096", "GELU between, with biases")]
SIGLIP_PARAMS = [("Image encoder", "SigLIP So400m/14, 26 layers"), ("Input per view", "384 &times; 384, 729 patches"),
                 ("Width, heads", "1,152 and 16"), ("Feed-forward inner width", "4,304"),
                 ("Projector", "1,152 &rarr; 4,096 &rarr; 4,096")]

# ---------------------------------------------------------------------------
SPECS = {
    "sedd-medium": dict(row=("diffusion", "SEDD"), build=lambda: dit(dict(
        name="SEDD-Medium", developer="Stanford (Lou, Meng, Ermon)", size="424M", d=1024, heads=16, layers=24,
        score=True, total=424_477_010, released="February 2024", license="none stated on the weights; code is MIT",
        links=[paper("2310.16834"), code("louaaron/Score-Entropy-Discrete-Diffusion"), weights("louaaron/sedd-medium")],
        abstract="SEDD is a discrete diffusion model trained from scratch on web text. Instead of predicting the clean "
                 "token, it estimates how much more likely the sequence would be with each other token in a given "
                 "position. It starts from all [MASK] tokens. This page describes the medium model.",
        features=[
            ("Score, not probability", "The output is a log ratio per position and token, trained with the score entropy loss."),
            ("Noise conditioning", "The noise level σ becomes a 128-wide vector that shifts, scales and gates all 24 layers."),
            ("Absorbing noise", "Tokens turn into [MASK] as noise grows, and unmasking is permanent during sampling."),
            ("Infilling without retraining", "Known tokens are held fixed at every step."),
        ],
        training=[("Training data", "OpenWebText")],
        generation=[("Sampling script", "1,024 steps, analytic predictor"), ("Checkpoint config", "128 steps, Euler")]))),

    "mdlm-owt": dict(row=("diffusion", "MDLM"), build=lambda: dit(dict(
        name="MDLM (OpenWebText)", developer="Kuleshov Group, Cornell Tech", size="170M", d=768, heads=12, layers=12,
        score=False, total=169_627_218, released="June 2024", license="Apache 2.0",
        links=[paper("2406.07524"), code("kuleshov-group/mdlm"), weights("kuleshov-group/mdlm-owt")],
        abstract="MDLM shows that masked diffusion can be trained with a simple loss: cross-entropy on the masked "
                 "tokens, weighted by 1/t. This released model is small, trained from scratch on OpenWebText. It "
                 "reuses a diffusion-transformer design, but its noise input is always zero.",
        features=[
            ("A simple loss", "Weighted cross-entropy on masked positions, the loss that LLaDA also uses; Dream adds a per-token weight."),
            ("Noise input switched off", "The code sets σ to zero, so the conditioning layers give the same values for every input."),
            ("Cached sampling", "The network is run again only after some token has been unmasked."),
            ("Bidirectional", "Every position attends to every other, and each row predicts its own token."),
        ],
        training=[("Training data", "OpenWebText")],
        generation=[("Steps in the config", "128"), ("Steps in the README examples", "1,000")]))),

    "diffullama-7b": dict(row=("diffusion", "DiffuLLaMA / DiffuGPT"), build=text(dict(
        name="DiffuLLaMA-7B", developer="HKU NLP and others", size="6.7B, dense", released="October 2024",
        license="Apache 2.0 on the model card; built on Llama 2", d=4096, layers=32, qh=32, kvh=32, head=128,
        ffn=11008, vocab=32000, theta=10_000, eps="1e-5", diffusion=dict(mask=811), total=6_738_415_616,
        links=[paper("2410.17891"), code("HKUNLP/DiffuLLaMA"), weights("diffusionfamily/diffullama")],
        abstract="DiffuLLaMA turns Llama-2-7B into a diffusion model by continuing its pretraining to fill in masked "
                 "tokens. It adds no weights and keeps every shape: what changes is the attention mask, the training "
                 "objective and the way text is generated. The same work also adapts GPT-2, as DiffuGPT.",
        features=[
            ("No causal mask", "Attention runs in both directions from the start of the adaptation."),
            ("Shifted outputs", "It keeps the next-token habit of the base model: row n − 1 fills token n."),
            ("No time input", "The network is not told the noise level."),
            ("An old word as the mask", "The mask is an existing token (ID 811), so the vocabulary is unchanged."),
        ],
        training=[("Adaptation data", "SlimPajama and StarCoder, about 60–65 billion tokens")],
        context=[("max_position_embeddings in config", "4,096")], tokens=[("Mask token", "ID 811")],
        extra={"Default generation": [("Denoising steps", "64"), ("Temperature", "0.9"), ("Top-p", "0.9")],
               "DiffuGPT, the GPT-2 versions": [
                   ("DiffuGPT-S", "124,439,808 parameters, 12 layers, width 768"),
                   ("DiffuGPT-M", "354,824,192 parameters, 24 layers, width 1,024"),
                   ("Differences", "learned positions, LayerNorm, biases, tied output; trained with attention-mask annealing")]}))),

    "llada-1-5": dict(row=("diffusion", "LLaDA-1.5"), build=text(dict(
        LLADA, name="LLaDA-1.5", developer="GSAI-ML", size="8B, dense", released="May 2025", license="MIT",
        links=[paper("2505.19223"), code("ML-GSAI/LLaDA"), weights("GSAI-ML/LLaDA-1.5")],
        abstract="LLaDA 1.5 is " + see("llada-8b", "LLaDA-8B") + " after preference training. The network, its code and "
                 "its configuration are the same; only the weights differ. It starts from LLaDA-8B-Instruct and uses "
                 "VRPO, a version of direct preference optimisation that works for diffusion models.",
        features=[
            ("Same architecture", "Identical configuration and weight shapes to LLaDA-8B."),
            ("VRPO", "Each likelihood in preference optimisation is replaced by a diffusion lower bound, with its variance reduced."),
            ("Shared randomness", "The policy and the reference model see the same timesteps and masks."),
            ("Better on benchmarks", "The paper reports GSM8K rising from 78.6 to 83.3 over the instruct model."),
        ],
        training=[("Preference data", "350,000 pairs")], context=LLADA_CTX, tokens=LLADA_TOKENS,
        extra={"Default generation, official script": [("Denoising steps", "128"), ("Block length", "128"), ("Temperature", "0")]}))),

    "llada-moe-7b": dict(row=("diffusion", "LLaDA-MoE-7B-A1B"), build=text(dict(
        name="LLaDA-MoE-7B-A1B", developer="inclusionAI, Renmin University and others", size="7.4B, 1.4B active",
        released="September 2025", license="Apache 2.0", d=2048, layers=16, qh=16, kvh=16, head=128, ffn=8192,
        vocab=157184, theta=50_000, eps="1e-5", qk_norm=True, moe=dict(experts=64, top=8, inner=1024),
        diffusion=dict(mask=156895, shift=False), total=7_356_880_896,
        links=[paper("2509.24389"), weights("inclusionAI/LLaDA-MoE-7B-A1B-Instruct")],
        abstract="LLaDA-MoE is a diffusion model with a sparse mixture of experts, trained from scratch. Every one of "
                 "its 16 layers picks 8 of 64 experts per token, so about 1.4B of its 7.4B weights work on any one "
                 "token. This matters for diffusion, which runs the whole sequence at every step.",
        features=[
            ("Sparse experts", "A router picks 8 of 64 experts in every layer; there is no shared expert."),
            ("QK-Norm", "Queries and keys are normalised per head before RoPE."),
            ("In-place predictions", "Row n predicts token n."),
            ("Long pretraining", "About 20 trillion tokens from scratch."),
        ],
        training=[("Training", "about 20 trillion tokens, from scratch")],
        context=[("Context length", "4,096 on the model card, 8,192 in config")],
        tokens=[("Mask token", "&lt;|mask|&gt; (ID 156,895)"), ("End-of-text and padding token", "ID 156,892")],
        extra={"Default generation, model card": [("Denoising steps", "128"), ("Block length", "128"), ("Temperature", "0")]}))),

    "llada-moe-v2-30b": dict(row=("diffusion", "LLaDA-MoE-v2-30B-A3B"), build=text(dict(
        name="LLaDA-MoE-v2-30B-A3B", developer="Renmin University of China and Ant Group", size="31.8B; about 3.6B active without embedding and output",
        released="August 2026", license="Apache 2.0", d=3072, layers=32, qh=32, kvh=4, head=128, ffn=3072,
        vocab=157184, theta=500_000, eps="1e-5", qk_norm=True,
        moe=dict(experts=128, top=8, inner=768, shared=3072, n_shared=1),
        diffusion=dict(mask=156895, shift=False), total=31_781_497_856,
        links=[paper("2608.03457"), weights("GSAI-ML/LLaDA-MoE-v2-30B-A3B-Base")],
        abstract="LLaDA-MoE-v2 is a 32-layer mixture-of-experts diffusion model trained from scratch. The released weights "
                 "count 31.8B. The paper reports 30.6B total and 3.4B active, which come from a formula that assumes "
                 "narrower attention heads than the released model has and leaves out the embedding and output layers. This page "
                 "follows the weights.",
        features=[
            ("Routed and shared experts", "8 of 128 experts are picked for each token, and one wide shared expert always runs."),
            ("Scaled routing", "The routed experts' output is multiplied by 2.5 before it is added."),
            ("Wider inside attention", "32 heads of width 128 make attention 4,096 wide in a 3,072-wide model."),
            ("Few key heads", "4 key and value heads serve 32 query heads."),
        ],
        training=[("Training", "23.5 trillion tokens, from scratch")],
        context=[("Maximum sequence length", "32,768")],
        tokens=[("Mask token", "&lt;|mask|&gt; (ID 156,895)"), ("End-of-text and padding token", "ID 156,892")],
        extra={"Default generation, model card": [("Denoising steps", "64 per block"), ("Block length", "64"),
                                                  ("Generated length", "1,024"), ("Temperature", "0")]}))),

    "mmada-8b": dict(row=("diffusion", "MMaDA-8B"), build=multimodal(dict(
        LLADA, name="MMaDA-8B", developer="Gen-Verse", size="8.2B", released="May 2025", license="MIT",
        vocab=134656, total=8_082_690_048, precision="BF16 (language model), F32 (image tokenizer)", parts=[("MAGVIT-v2 image tokenizer", 95_387_004)], all=8_178_077_052,
        links=[paper("2505.15809"), code("Gen-Verse/MMaDA"), weights("Gen-Verse/MMaDA-8B-Base")],
        abstract="MMaDA is one diffusion model for text, image understanding and image generation. A separate image "
                 "tokenizer turns pictures into discrete codes, and the codes are just more tokens to the "
                 "transformer, which starts from " + see("llada-8b", "LLaDA-8B-Instruct") + ". There is no projector "
                 "and no image-specific head.",
        features=[
            ("One vocabulary", "8,192 image codes are added after the text tokens, sharing the embedding and output tables."),
            ("Images in and out", "Understanding reads 1,024 image tokens; generation starts from 1,024 masks and fills them."),
            ("Classifier-free guidance", "Image generation mixes predictions with and without the prompt."),
            ("Mixed training", "Text, image-text pairs and reasoning data. The paper adds reinforcement learning (UniGRPO), but that checkpoint is not released."),
        ],
        context=LLADA_CTX,
        tokens=LLADA_TOKENS + [("Image code tokens", "IDs 126,349 to 134,540")],
        input="Inputs (text + image codes + [MASK])",
        image=[
            ("x", "Image", "3 × 512 × 512", "Preprocessing", "resize and centre crop"),
            ("ff", "MAGVIT-v2 Encoder", "13 × 32 × 32", "Frozen convolutional net", "5 levels, 128 → 512 channels",
             "4 halvings: 512 → 32 pixels"),
            ("norm", "Lookup-Free Quantiser", "sign of 13 channels", "No learned codebook", "13 bits → 8,192 codes"),
            ("emb", "Image Token IDs", "32 × 32 = 1,024", "Offset into vocabulary", "ID = code + 126,349"),
            ("emb", "Shared Embedding", "134,656 × 4,096", "Same table as the text", "then the 32 layers above")],
        image_caption="How an image becomes tokens, read from the bottom up. To generate an image the model predicts "
                      "1,024 code tokens, and the MAGVIT-v2 decoder turns them back into 512 &times; 512 pixels.",
        image_params=[("Image tokenizer", "MAGVIT-v2, frozen"), ("Input", "512 &times; 512"),
                      ("Latent grid", "32 &times; 32, 13 bits each"), ("Codebook", "8,192")],
        extra={"Default generation": [("Text steps", "128 in generate.py"), ("Image steps", "50 in the paper, 15 in the demo"),
                                      ("Image guidance scale", "3.5")]}))),

    "llada-v": dict(row=("diffusion", "LLaDA-V"), build=multimodal(dict(
        LLADA, name="LLaDA-V", developer="GSAI-ML", size="8.4B", released="May 2025",
        license="none stated on the weights", precision="", vocab=126349, total=8_014_639_104,
        parts=[("SigLIP 2 image encoder", SIGLIP), ("Encoder's unused final norm", 2 * 1152),
               ("Projector", MLP_PROJECTOR), ("Image newline token", 4096)], all=8_433_894_944,
        links=[paper("2505.16933"), code("ML-GSAI/LLaDA-V"), weights("GSAI-ML/LLaDA-V")],
        abstract="LLaDA-V adds vision to " + see("llada-8b", "LLaDA-8B-Instruct") + ". A SigLIP 2 encoder reads the "
                 "image, a two-layer projector maps its features to 4,096 wide, and they are placed in the text "
                 "sequence where the image was mentioned. The whole sequence is attended to in both directions.",
        features=[
            ("Tiling for detail", "Every image gets a resized whole view, and is also padded to the best-fitting grid, up to 2,304 pixels a side, and cut into 384-pixel tiles."),
            ("Features in-line", "Visual features replace the image placeholder; there is no cross-attention."),
            ("Fully bidirectional", "Image, prompt and answer all see each other."),
            ("Video", "Each frame is pooled to 14 × 14 features."),
        ],
        context=[("Maximum sequence length", "16,384")], tokens=[("Mask token", "ID 126,336"), ("End-of-turn token", "ID 126,348")],
        input="Inputs (text + [MASK])", splice=True,
        image=[("x", "Image Views", "384 × 384 each", "Whole image and tiles", "one resized view", "plus tiles of the padded image")]
        + SIGLIP_STAGES[:2] + [SIGLIP_STAGES[2],
            ("emb", "Stitch, Flatten, Splice", "tokens × 4,096", "729 + h × (w + 1) tokens", "tiles joined, padding cut",
             "large maps shrunk to about 4 × 729", "a newline token ends each tile row", "placed at the image tag")],
        image_caption="The image path, read from the bottom up. Each view goes through the encoder and projector "
                      "separately before the features are stitched back together.",
        image_params=[("Image encoder", "SigLIP 2 So400m/14, 26 layers")] + SIGLIP_PARAMS[1:] + [("Tiles", "best grid up to 2,304 &times; 2,304 pixels")],
        extra={"Default generation": [("Denoising steps", "128"), ("Block length", "128"), ("Temperature", "0")]}))),

    "lavida-llada": dict(row=("diffusion", "LaViDa"), build=multimodal(dict(
        LLADA, name="LaViDa-LLaDA", developer="UCLA and collaborators", size="8.4B", released="May 2025",
        license="none stated on the weights; code is Apache 2.0",
        parts=[("SigLIP image encoder, with unused final norm", SIGLIP + 2 * 1152), ("Projector", MLP_PROJECTOR),
               ("Image newline token", 4096)], all=8_434_837_024,
        links=[paper("2505.16839"), code("jacklishufan/LaViDa"), weights("jacklishufan/lavida-llada-v1.0-instruct")],
        abstract="LaViDa is a vision-language diffusion model. This page draws the LLaDA-based instruct version: the "
                 "weights of its language model have the same shapes as " + see("llada-8b", "LLaDA-8B") + ", with a "
                 "SigLIP image encoder in front. For training and serving diffusion models it adds "
                 "complementary masking, a prefix cache and timestep shifting.",
        features=[
            ("Complementary masking", "Each training answer is used twice with opposite masks, so every token gets a loss."),
            ("Prefix cache", "For inference, the keys and values of the image and prompt can be computed once and reused."),
            ("Pooled features", "Each view's 27 × 27 features are interpolated down to 14 × 14."),
            ("Code and paper differ", "The released code projects before pooling and uses bilinear interpolation."),
        ],
        context=LLADA_CTX, tokens=LLADA_TOKENS,
        input="Inputs (text + [MASK])", splice=True,
        image=[("x", "Image Views", "384 × 384 each", "Whole image and tiles", "1 squashed view first", "plus 2 to 4 tiles")]
        + SIGLIP_STAGES[:2] + [SIGLIP_STAGES[2],
            ("norm", "Bilinear Downsampling", "27 × 27 → 14 × 14", "196 features per view", "after the projector"),
            ("emb", "Flatten and Splice", "tokens × 4,096", "1,008 tokens if square, over 384 px", "a newline token ends each tile row",
             "placed at the image tag")],
        image_caption="The image path, read from the bottom up, as the released code does it.",
        image_params=SIGLIP_PARAMS + [("Pooled grid", "14 &times; 14"), ("Tiles", "2 to 4, plus the whole view")],
        extra={"Generation, predict.py": [("New tokens", "64"), ("Steps", "32"), ("Temperature", "0.1"),
                                          ("Prefix cache", "on")]}))),

    "dimple-7b": dict(row=("diffusion", "Dimple-7B"), build=multimodal(dict(
        d=3584, layers=28, qh=28, kvh=4, head=128, ffn=18944, vocab=152064, theta=1_000_000, bias="qkv", eps="1e-6",
        diffusion=dict(mask=151666), total=7_615_616_512, rope_note=", multimodal 3D (t, h, w)",
        name="Dimple-7B", developer="National University of Singapore", size="8.3B", released="May 2025",
        license="Apache 2.0", parts=[("Image encoder, with its merger", 676_550_144), ("Projector", 25_697_280)],
        all=8_317_863_936,
        links=[paper("2505.16990"), code("yu-rp/Dimple"), weights("rp-yu/Dimple-7B")],
        abstract="Dimple puts the vision encoder of Qwen2.5-VL in front of " + see("dream-7b", "Dream-7B") + ". It is "
                 "trained first with a causal mask, as an autoregressive model, and then switched to diffusion with "
                 "the mask removed. Its decoder can reveal every token it is confident about in one step.",
        features=[
            ("Autoregressive first", "Alignment and instruction tuning use a causal mask; diffusion tuning then restores full attention."),
            ("Confident decoding", "An option that unmasks all tokens above a probability threshold at once."),
            ("Positions in three axes", "Rotary positions index time, height and width, so image patches keep their layout."),
            ("Shifted outputs", "As in Dream, row n − 1 fills token n."),
        ],
        training=[("Training", "about 1.3 million samples")],
        context=[("max_position_embeddings in the Dream backbone", "131,072")],
        tokens=[("Mask token", "ID 151,666"), ("Image placeholder", "ID 151655")],
        input="Inputs (text + [MASK])", splice=True,
        image=[
            ("x", "Image", "up to 112,896 pixels", "A still is two frames", "sides multiple of 28"),
            ("x", "Patch Embedding", "1,176 → 1,280", "Conv, 2 × 14 × 14", "no position embedding"),
            ("attn", "32 × ViT Block", "16 heads × 80", "Mostly windowed attention", "QKV 1,280 × 3,840 · O 1,280 × 1,280",
             "gate, up 1,280 × 3,420 · down back", "full attention in blocks 8, 16, 24, 32"),
            ("lin", "Patch Merger", "5,120 → 5,120 → 3,584", "Joins 2 × 2 patches", "W1 5,120 × 5,120",
             "W2 5,120 × 3,584"),
            ("lin", "Projector", "3,584 → 3,584 → 3,584", "Two layers, SiLU", "W 3,584 × 3,584, twice"),
            ("emb", "Splice", "tokens × 3,584", "Replaces image placeholders", "then the 28 layers above")],
        image_caption="The image path, read from the bottom up. A 336 &times; 336 image gives 576 patches and then 144 tokens.",
        image_params=[("Image encoder", "Qwen2.5-VL ViT, 32 blocks"), ("Width, heads", "1,280 and 16"),
                      ("Feed-forward inner width", "3,420"), ("Merger output", "3,584"),
                      ("Tokens for 336 &times; 336", "144")],
        extra={"Default generation": [("Denoising steps", "512"), ("Temperature", "0"),
                                      ("README example", "64 steps, threshold 0.95")]}))),
}
