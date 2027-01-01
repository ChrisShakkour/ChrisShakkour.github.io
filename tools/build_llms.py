#!/usr/bin/env python3
"""Build llms/data.js from the LLM-KB catalogs, and one page per model in PAGES from arch_cards.py.

Usage:
    python tools/build_llms.py [catalog_dir]      (default: ../LLM-KB)
"""
import html
import json
import re
import sys
from pathlib import Path

from code_models import SPECS
from diffusion_models import SPECS as DIFFUSION
from block_models import SPECS as BLOCK
from dense_models import SPECS as DENSE
import build_sitemap
from moe_models import SPECS as MOE
from ssm_models import SPECS as SSM
from model_pages import stamp, write_page

ROOT = Path(__file__).resolve().parent.parent

PILLARS = [
    ("ar", "Autoregressive", "One token at a time, left to right.",
     "01-autoregressive/AR-LLMs-80GB-Catalog.md", ["Dense", "Code", "Sparse MoE", "SSM / hybrid"]),
    ("diffusion", "Diffusion", "The whole canvas at once, filled in any order over several steps.",
     "02-full-diffusion/Full-Diffusion-LLMs-80GB-Catalog.md",
     ["Foundational", "From scratch", "Adapted from AR", "Multimodal"]),
    ("block", "Block diffusion", "Block by block, left to right, in parallel inside each block.",
     "03-block-diffusion/Block-Diffusion-LLMs-80GB-Catalog.md",
     ["Foundational", "Dense", "Sparse MoE", "Causal attention"]),
]
# The AR catalog's quantised section is folded into the architecture groups.
QUANTISED = {"gpt-oss-120b": "Sparse MoE", "Llama 4 Scout": "Sparse MoE", "Mixtral-8x7B": "Sparse MoE",
             "Llama 3.3-70B": "Dense", "Qwen2.5-72B": "Dense", "Jamba-1.5-Mini": "SSM / hybrid"}
# Wording about particular GPUs is not part of the page.
REWORD = {"Designed natively to run on **1× 80 GB H100** in MXFP4": "Ships natively in MXFP4",
          " on 1× H100": "",
          "google-gemma/gemma": "google-deepmind/gemma"}   # the old address is a 404
# Models that have their own page: key in arch_cards.models -> its row in the tables.
PAGES = {"qwen3-8b": ("ar", "Qwen3"), "llada-8b": ("diffusion", "LLaDA-8B")}
PAGES.update({key: spec["row"] for key, spec in {**SPECS, **DIFFUSION, **BLOCK, **DENSE, **MOE, **SSM}.items()})
# Where the catalog disagrees with the paper or the released weights: (model, column) -> (old, new).
CORRECTIONS = {("DiffuLLaMA / DiffuGPT", "idea"): ("attention-mask annealing + shifted <code>+1</code> logit alignment",
                                                  "shifted <code>+1</code> logit alignment, with attention-mask annealing for DiffuGPT only"),
               ("Dimple-7B", "idea"): ("Qwen2-VL", "Qwen2.5-VL"),
               ("LLaDA-MoE-v2-30B-A3B", "org"): ("GSAI-ML / inclusionAI", "Renmin University / Ant Group"),
               ("Seed-Coder-8B", "idea"): ("Qwen2 arch", "Llama arch"),
               ("Stable-DiffCoder-8B", "base"): ("<code>Qwen2</code> arch", "<code>Llama</code> arch"),
               ("Stable-DiffCoder-8B", "code"): (
                   'href="https://github.com/ByteDance-Seed/Seed-Coder" target="_blank" rel="noopener">ByteDance-Seed/Seed-Coder<',
                   'href="https://github.com/ByteDance-Seed/Stable-DiffCoder" target="_blank" rel="noopener">ByteDance-Seed/Stable-DiffCoder<'),
               ("TraDo", "size"): ("<em>(Instruct &amp; Thinking)</em>", "<em>(Instruct)</em>; 8B <em>(Thinking)</em>"),
               ("TraDo", "idea"): ("for long-CoT math &amp; code", "for math &amp; code reasoning; 8B-Thinking adds long-CoT SFT"),
               ("WeDLM-7B / WeDLM-8B", "idea"): ("than vLLM AR (up to 10× low-entropy)",
                   "than vLLM AR on math (2–3× code, 1.5–2× open QA; up to 10× on counting-type tasks)"),
               ("LLaDA 2.0-mini / 2.1-mini", "idea"): ("128K ctx", "32K ctx"),
               ("E2D2", "size"): ("~170M–1B", "~100M–1.7B"),
               ("E2D2", "base"): ("<em>(scratch)</em>", "<em>(scratch)</em>; Qwen3-1.7B for the GSM8K model"),
               ("D2F (Discrete Diffusion Forcing)", "org"): ("ICLR", "Shanghai Jiao Tong University — ICLR 2026"),
               ("Qwen2.5", "idea"): ("128K ctx", "128K ctx (32K below 7B)"),
               ("Gemma 4", "size"): ("E4B, ", "E4B, 12B, "),
               ("Gemma 4", "idea"): ("5:1 Sliding/Global GQA", "5:1 Sliding/Global GQA (4:1 in E2B)"),
               ("Gemma 3", "size"): ("1B, ", "270M, 1B, "),
               ("Gemma 3", "idea"): ("128K ctx", "128K ctx (4B–27B; 32K below)"),
               ("Llama 3 / 3.1 / 3.2", "idea"): ("(32Q/8KV), SwiGLU, RoPE (θ=500k), 128K ctx",
                                               "(8 KV heads), SwiGLU, RoPE (θ=500k), 128K ctx (3.1 and 3.2; 8K in 3)"),
               ("OLMo 2 / OLMo 3", "size"): ("7B, 13B, 32B", "1B, 7B, 13B, 32B <em>(1B and 13B: OLMo 2 only)</em>"),
               ("OLMo 2 / OLMo 3", "code"): (
                   'href="https://github.com/allenai/OLMo" target="_blank" rel="noopener">allenai/OLMo<',
                   'href="https://github.com/allenai/OLMo-core" target="_blank" rel="noopener">allenai/OLMo-core<'),
               ("DeepSeek-R1-Distill", "size"): ("14B, 32B", "14B, 32B, 70B"),
               ("Mistral 7B & Small 3.1/3.2", "idea"): ("Sliding Window Attention (7B)", "Sliding Window Attention (7B v0.1 only)"),
               ("GLM-4", "idea"): ("(128K ctx)", "(0414 release: 32K native, 128K with YaRN)"),
               ("EXAONE 4.0", "idea"): ("hybrid local/global attention", "hybrid local/global attention (32B)"),
               ("SmolLM2 / SmolLM3", "idea"): ("compact GQA decoders", "compact decoders (GQA except SmolLM2-1.7B)"),
               ("Llama 3.3-70B", "size"): ("70B / 70B", "70B"),
               ("Qwen2.5-72B", "size"): ("72B / 72B", "72B"),
               ("Ling-mini-2.0", "code"): (
                   'href="https://huggingface.co/inclusionAI/Ling-mini-2.0" target="_blank" rel="noopener">inclusionAI/Ling-mini-2.0 (HF)<',
                   'href="https://github.com/inclusionAI/Ling-V2" target="_blank" rel="noopener">inclusionAI/Ling-V2<'),
               ("Granite 3.x / 4.0", "size"): ("2B, 8B <em>(+ Hybrid/MoE)</em>", "3.x: 2B, 8B; 4.0 hybrid: 350M to 32B"),
               ("Granite 3.x / 4.0", "paper"): ("<em>(IBM Granite Tech Docs)</em>",
                   '<a href="https://www.ibm.com/new/announcements/ibm-granite-4-0-hyper-efficient-high-performance-hybrid-models" target="_blank" rel="noopener">Granite 4.0 announcement</a>'),
               ("Nemotron-H", "idea"): ("(majority Mamba-2 layers + sparse attention)",
                                        "(8B: 24 Mamba-2, 24 feed-forward and 4 attention layers)"),
               ("RWKV-7 \"Goose\"", "size"): ("2.9B, 7B", "2.9B, 7.2B, 13.3B"),
               ("RWKV-7 \"Goose\"", "code"): (
                   'href="https://github.com/RWKV/RWKV-LM" target="_blank" rel="noopener">RWKV/RWKV-LM<',
                   'href="https://github.com/BlinkDL/RWKV-LM" target="_blank" rel="noopener">BlinkDL/RWKV-LM<'),
               ("Jamba-1.5-Mini", "code"): (
                   'href="https://huggingface.co/ai21labs/AI21-Jamba-1.5-Mini" target="_blank" rel="noopener">ai21labs/Jamba-1.5-Mini (HF)<',
                   'href="https://huggingface.co/ai21labs/AI21-Jamba-Mini-1.5" target="_blank" rel="noopener">ai21labs/AI21-Jamba-Mini-1.5 (HF)<'),
               ("Llama 4 Scout", "paper"): ("<em>(Meta Llama 4 Card)</em>",
                   '<a href="https://github.com/meta-llama/llama-models/blob/main/models/llama4/MODEL_CARD.md" target="_blank" rel="noopener">Llama 4 model card</a>')}


def inline(text):
    """The little markdown used in table cells, as HTML."""
    for old, new in REWORD.items():
        text = text.replace(old, new)
    text = html.escape(text.replace("\\|", "|"), quote=False).replace("&lt;br&gt;", "<br>")
    text = re.sub(r"`([^`]+)`", r"<code>\1</code>", text)
    text = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", text)
    text = re.sub(r"(?<![\w*])\*(?!\s)(.+?)\*", r"<em>\1</em>", text)
    return re.sub(r"\[([^\]]+)\]\((https://[^)\s\"]+)\)",
                  r'<a href="\2" target="_blank" rel="noopener">\1</a>', text)


def cells(line):
    return [c.strip() for c in re.split(r"(?<!\\)\|", line.strip())[1:-1]]


def parse(path, groups):
    rows, section, header = [], 0, None
    for line in path.read_text(encoding="utf-8").splitlines():
        m = re.match(r"## (\d+)\. ", line)
        if line.startswith("## "):
            section, header = (int(m.group(1)) if m else 0), None
            continue
        if not section or not line.startswith("|"):
            header = None
            continue
        row = cells(line)
        if header is None:
            header = row
            continue
        if set("".join(row)) <= set(":- "):
            continue

        def col(*names):
            return next((row[i] for i, h in enumerate(header) if h.startswith(names)), "")

        first = re.match(r"\*\*(.+?)\*\*\s*(?:\*\((.+?)\)\*)?\s*(.*)", row[0])
        name, org, extra = first.group(1), first.group(2) or "", first.group(3)
        if extra:
            name = f"{name} {extra}"
        group = groups[section - 1] if section <= len(groups) else QUANTISED[name]
        rows.append({"name": name, "org": org.replace("**", ""), "group": group,
                     "size": inline(col("Sizes", "Total", "Params", "Model Family Sizes")),
                     "base": inline(col("Original AR Base", "Base Model")),
                     "idea": inline(col("Key")), "paper": inline(col("Paper")),
                     "code": inline(col("GitHub"))})
    return rows


def main():
    kb = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT.parent / "LLM-KB"
    pillars = []
    for pid, name, desc, file, groups in PILLARS:
        rows = parse(kb / file, groups)
        if pid == "block":   # listed in the catalog as a note under the MoE table
            rows.append({"name": "LLaDA 2.0-flash", "org": "inclusionAI", "group": "Sparse MoE",
                         "size": "103B / 6.1B active", "base": "Ling-flash-2.0",
                         "idea": "The large model of the LLaDA 2.0 family",
                         "paper": inline("[arXiv:2512.15745](https://arxiv.org/abs/2512.15745)"),
                         "code": inline("[inclusionAI/LLaDA2.X](https://github.com/inclusionAI/LLaDA2.X)")})
        for key, (p, row) in PAGES.items():
            if p == pid:
                next(r for r in rows if r["name"] == row)["page"] = f"{key}.html"
        for (model, column), (old, new) in CORRECTIONS.items():
            for r in rows:
                if r["name"] == model:
                    assert old in r[column], f"{model}: the catalog changed, check the correction"
                    r[column] = r[column].replace(old, new)
        pillars.append({"id": pid, "name": name, "desc": desc, "groups": groups, "rows": rows})

    assert [p["name"] for p in pillars] == [p[1] for p in PILLARS], "a pillar name was overwritten"
    data = json.dumps({"pillars": pillars}, ensure_ascii=False)
    assert not re.search(r"80 ?GB|H100", data), "GPU wording left in the data"
    out = ROOT / "llms" / "data.js"
    out.parent.mkdir(exist_ok=True)
    out.write_text("// Generated by tools/build_llms.py. Do not edit.\nwindow.LLM_DATA = " + data + ";\n",
                   encoding="utf-8", newline="\n")
    index = ROOT / "llms" / "index.html"
    index.write_text(stamp(index.read_text(encoding="utf-8")), encoding="utf-8", newline="\n")
    for key in PAGES:
        write_page(key)
    build_sitemap.main()
    print(", ".join(f"{p['id']}: {len(p['rows'])}" for p in pillars), "->", out)


if __name__ == "__main__":
    main()
