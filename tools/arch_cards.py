"""The three model architecture diagrams on the LLMs page (imported by build_llms.py).
Sizes and wiring come from each model's config.json and modeling code."""
BOX=dict(soft=("#d5e8d4","#67a062"),lin=("#e1d5e7","#8e6ba6"),norm=("#fff2cc","#c9a94e"),attn=("#f8cbad","#d07a2e"),ff=("#dae8fc","#5b8ec4"),emb=("#fde4d6","#c87b5a"),x=("#eef0f3","#94a3b8"))
NAVY="#1e2a3b"; GREY="#64748b"; BLUE="#4a6fa5"
def make(m):
    o=[]
    def t(x,y,s,size=16,w=400,fill=NAVY,a="middle",mono=False):
        f=' font-family="JetBrains Mono, Consolas, monospace"' if mono else ''
        o.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{w}" fill="{fill}" text-anchor="{a}"{f}>{s}</text>')
    def rect(x,y,w,h,fill,stroke,r=12,sw=2):
        o.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>')
    def box(cx,y,w,h,k,title,sub=None,fs=18):
        rect(cx-w/2,y,w,h,*BOX[k])
        if sub: t(cx,y+h/2-3,title,fs,700); t(cx,y+h/2+19,sub,13,600,"#1e40af",mono=True)
        else: t(cx,y+h/2+6,title,fs,700)
    def path(d,col="#334155",head=True,dash=None):
        o.append(f'<path d="{d}" fill="none" stroke="{col}" stroke-width="2.2"'+(f' stroke-dasharray="{dash}"' if dash else '')+(f' marker-end="url(#{"b" if col==BLUE else "a"})"' if head else '')+'/>')
    def up(x,a,b): path(f"M{x},{a} L{x},{b}")
    def plus(cx,cy):
        o.append(f'<circle cx="{cx}" cy="{cy}" r="15" fill="#fff2cc" stroke="#c9a94e" stroke-width="2.2"/>'); t(cx,cy+8,"+",24,700)
    def note(y,fromx,title,*subs):
        path(f"M{fromx+8},{y} L{898},{y}","#cbd5e1",False,"9 7")
        t(920,y-4 if subs else y+6,title,18,700,a="start")
        for i,s in enumerate(subs): t(920,y+20+i*21,s,14.5,400,GREY,"start")
    rect(6,8,1520,1084,"#f8fafc","#e2e8f0",22)
    cx=534
    X=190 if m.get("detail") else 0
    # head
    moe=m.get("moe"); d=18 if moe else 0
    box(cx,58-d*0.6,416,58,"soft",m["soft"]); box(cx,148-d,436,58,"lin",m["lin"]); box(cx,230-d,304,42,"norm","Final RMSNorm",fs=17)
    up(cx,148-d,119-d*0.6); up(cx,230-d,209-d)
    rect(150,292-d,700,562+d+X,"#eef2f7","#94a3b8",30)
    up(cx,283 if moe else 315,275-d)
    up(cx,887+X,826+X)
    # residual 1 (attention)
    path(f"M{cx},{834+X} L200,{834+X} Q184,{834+X} 184,{818+X} L184,592 Q184,576 200,576 L{cx-18},576",BLUE)
    box(cx,780+X,278,42,"norm","Pre-RMSNorm",fs=17)
    if X:
        q,k,v=cx-198,cx,cx+198
        path(f"M{cx},970 L{cx},946",head=False); path(f"M{q},946 L{v},946",head=False)
        for x,name,size in [(q,"Linear W_Q","4,096 → 4,096"),(k,"Linear W_K","4,096 → 1,024"),(v,"Linear W_V","4,096 → 1,024")]:
            up(x,946,926); box(x,876,170,48,"lin",name,size,16)
        for x,l in [(q,"Q"),(k,"K")]:
            up(x,876,852); box(x,820,150,30,"norm","QK-Norm",fs=14)
            up(x,820,800); box(x,768,150,30,"norm","RoPE",fs=14)
            up(x,768,742); t(x+20,760,l,18,700)
        up(v,876,742); t(v+20,812,"V",18,700)
        box(cx,676,480,64,"attn","Scaled Dot-Product Attention","softmax(QKᵀ / √128) V · causal")
        up(cx,676,652); box(cx,612,300,38,"lin","Linear W_O · 4,096 → 4,096",fs=16)
        up(cx,612,595)
    else:
        path(f"M{cx},780 L{cx},765",head=False)
        path(f"M336,765 L732,765",head=False)
        for x,l in [(336,"Q"),(cx,"K"),(732,"V")]:
            up(x,765,704); t(x+(-28 if l=="Q" else 26),752,l,19,700)
        rect(350,727,166,36,*BOX["norm"],r=8); t(433,751,m["rope"],14,700,"#7a5c0a")
        box(cx,630,456,70,"attn",m["attn"],m.get("attn_sub"))
        up(cx,630,595)
    plus(cx,576)
    path(f"M{cx},560 L{cx},548",head=False)
    if not moe:
        path(f"M{cx},548 L200,548 Q184,548 184,532 L184,346 Q184,330 200,330 L{cx-18},330",BLUE)
        up(cx,548,523); box(cx,478,278,42,"norm","Pre-RMSNorm",fs=17)
        up(cx,478,460); box(cx,386,436,70,"ff",m["ff"],m["ff_sub"]); up(cx,386,349); plus(cx,330)
    else:
        path(f"M{cx},548 L200,548 Q184,548 184,532 L184,314 Q184,298 200,298 L{cx-18},298",BLUE)
        L,R=cx-160,cx+160
        path(f"M{cx},548 L{cx},540",head=False)
        for x in (L,R):
            path(f"M{cx},540 L{x},540 L{x},531")
            box(x,500,200,28,"norm","Pre-RMSNorm",fs=14); up(x,500,485)
        box(L,426,296,56,"ff","Shared FFN (gated GELU)","2,816 → 2,112 → 2,816",16)
        box(R,426,296,56,"ff","MoE (Top-8 / 128)","2,816 → 704 → 2,816",16)
        for x in (L,R):
            up(x,426,415); box(x,384,200,28,"norm","RMSNorm",fs=14)
        path(f"M{L},384 L{L},364 L{cx-18},364"); path(f"M{R},384 L{R},364 L{cx+18},364")
        plus(cx,364); up(cx,349,346); box(cx,320,150,24,"norm","RMSNorm",fs=13); path(f"M{cx},320 L{cx},315",head=False)
        plus(cx,298)
    t(92,566,m["n"],38,700,BLUE); t(92,596,m["nsub"],13,700,GREY,mono=True)
    box(cx,889+X,430,66,"emb",m["emb"])
    up(cx,1004+X,958+X); t(cx,1040+X,m["input"],20,700)
    if m.get("enc"):
        rect(170,884,130,76,*BOX["x"]); t(235,916,"Encoder",17,700); t(235,939,"causal prefix",13,400,GREY)
        up(235,1004,963); t(235,1040,"Prefix (P tokens)",15,600)
        path(f"M235,884 L235,665 L{cx-231},665","#d07a2e")
        t(246,656,"K, V",13,700,"#a85d1c","start")
    for y,fx,title,*subs in m["notes"]: note(y,fx,title,*subs)
    mk=lambda i,c:f'<marker id="{i}" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="{c}"/></marker>'
    body=f'<defs>{mk("a","#334155")}{mk("b",BLUE)}</defs>'+''.join(o)
    p=m["id"]   # marker ids must be unique per diagram
    body=body.replace('id="a"',f'id="{p}-a"').replace('id="b"',f'id="{p}-b"').replace('url(#a)',f'url(#{p}-a)').replace('url(#b)',f'url(#{p}-b)')
    body=body.replace(' font-family="JetBrains Mono, Consolas, monospace"',' class="m"')
    return f'<svg class="arch" viewBox="6 8 1520 {1084+X}" role="img" aria-label="{m["name"]} architecture diagram">{body}</svg>'
C1,C2,C3,C4="#4a6fa5","#5b8ec4","#d97a2b","#8e6ba6"
models={
"qwen3-8b":dict(soft="Softmax (AR Decode)",lin="Linear (LM Head)",rope="RoPE",attn="Causal GQA (32Q / 8KV · QK-Norm)",detail=True,ff="SwiGLU Feed-Forward",ff_sub="4,096 → 12,288 → 4,096",
  n="36×",nsub="Dense",emb="Input Embedding",input="Inputs (Token IDs)",
  notes=[(89,742,"Output Probabilities","[L × 151,936] · next token from the last row"),(177,752,"4,096 → 151,936 logits","W 4,096 × 151,936"),
   (421,752,"SwiGLU Feed-Forward","W_gate, W_up 4,096 × 12,288","W_down 12,288 × 4,096"),
   (631,684,"Output projection","W_O 4,096 × 4,096 · joins the 32 heads"),
   (708,774,"Scaled dot-product attention","Q [32 × L × 128] · K,V [8 × L × 128] · scores [32 × L × L]","No weights · each K,V head serves 4 query heads"),
   (783,815,"RoPE on Q &amp; K (θ = 1M)"),(835,815,"QK-Norm on Q &amp; K","RMSNorm over each head's 128 values"),
   (900,822,"Q, K, V projections","W_Q 4,096 × 4,096 · W_K, W_V 4,096 × 1,024"),
   (1112,749,"151,936 × 4,096","output [L × 4,096]")],
  kicker="AR · DENSE GQA · ALIBABA",name="Qwen3-8B",meta="arXiv:2505.09388 · 8B dense",
  points=[(C1,"Grouped-Query Attention","32 query heads share 8 key/value","heads, so the KV cache is 4× smaller than with 32."),
   (C2,"QK-Norm","RMSNorm on each head's queries and keys","keeps attention scores stable."),
   (C3,"SwiGLU","A gated feed-forward that widens 4,096 to 12,288","and projects back."),
   (C4,"Pre-RMSNorm","36 identical layers, normalised before each","sub-layer, with no bias terms in the linear layers.")],
  why=("A plain dense baseline. <tspan font-weight=\"700\">SDAR, TraDo and WeDLM-8B</tspan>","are built on Qwen3.")),
"llada-8b":dict(soft="Softmax (Denoising Step)",lin="Linear (LM Head · in-place)",rope="RoPE",attn="Bidirectional MHA (32Q / 32KV)",ff="SwiGLU Feed-Forward",ff_sub="4,096 → 12,288 → 4,096",
  n="32×",nsub="Dense",emb="Input Embedding",input="Inputs (Prompt + [MASK] tokens)",
  notes=[(89,742,"Output Probabilities","[L × 126,464] · every position, over T steps"),(177,752,"4,096 → 126,464 logits","W 4,096 × 126,464 · row n predicts token n"),
   (421,752,"SwiGLU Feed-Forward","W_gate, W_up 4,096 × 12,288","W_down 12,288 × 4,096"),
   (652,762,"Full Multi-Head Attention","W_Q, W_K, W_V, W_O 4,096 × 4,096","Q, K, V [32 × L × 128] · scores [32 × L × L]"),
   (751,766,"RoPE on Q &amp; K (θ = 500k)"),(922,749,"126,464 × 4,096","output [L × 4,096] · [MASK] ID 126,336")],
  kicker="DIFFUSION · FULL CANVAS · GSAI-ML",name="LLaDA-8B",meta="arXiv:2502.09992 · 8B dense",
  points=[(C1,"Bidirectional Attention","No causal mask: every position","sees every other position."),
   (C2,"Masked Diffusion","Generation starts from [MASK] tokens and","fills them in over several denoising steps."),
   (C3,"In-Place Logits","Each output row predicts the token at its own","position, not the next one."),
   (C4,"Standard MHA","32 key/value heads for 32 query heads,","so K and V are full width.")],
  why=("The from-scratch reference for diffusion LLMs. <tspan font-weight=\"700\">LLaDA-1.5,</tspan>","<tspan font-weight=\"700\">MMaDA and LLaDA-V</tspan> build on it.")),
"diffusiongemma-26b":dict(soft="Softmax (Canvas Denoising)",lin="Linear (LM Head · tied)",rope="RoPE",attn="Bidirectional Attention (16H · QK-Norm)",attn_sub="over prefix + 256-token canvas",moe=True,enc=True,
  n="30×",nsub="Attn+MoE",emb="Input Embedding + Self-Conditioning",input="Canvas (256 random tokens)",
  notes=[(89,742,"Output Probabilities","[256 × 262,144] · commit block, then repeat"),(177,752,"2,816 → 262,144 logits","W 2,816 × 262,144 · tied to embedding"),
   (436,842,"Two parallel feed-forwards","Shared: W_gate,up 2,816×2,112 · W_down 2,112×2,816","Each expert: 2,816×704 · 704×2,816 · router 2,816×128"),
   (646,762,"25 sliding-window layers","W_Q 2,816×4,096 · W_K,W_V 2,816×2,048 · W_O 4,096×2,816","Q [16×256×256] · K,V [8×(P+256)×256]"),
   (728,762,"5 full layers (every 6th)","W_Q 2,816×8,192 · W_K 2,816×1,024 (V = K) · W_O 8,192×2,816","Q [16×256×512] · K,V [2×(P+256)×512]"),
   (922,749,"262,144 × 2,816","output [256 × 2,816]")],
  kicker="BLOCK DIFFUSION · MoE · GOOGLE DEEPMIND",name="DiffusionGemma 26B-A4B",meta="arXiv:2608.00146 · 25.2B Total / 3.8B Active",
  points=[(C1,"Encoder + Decoder","A causal encoder caches the prefix; a","bidirectional decoder refines the canvas. Shared weights."),
   (C2,"Uniform-State Diffusion","The canvas starts as random","tokens, with no [MASK] token."),
   (C3,"Two Attention Types","Sliding-window layers (1,024 tokens)","with a full-attention layer every 6th."),
   (C4,"MoE + Shared FFN","8 of 128 experts run beside a shared","feed-forward, and the two outputs are added.")],
  why=("Shows how an autoregressive MoE model <tspan font-weight=\"700\">(Gemma 4 26B-A4B)</tspan>","can be turned into a block-diffusion one.")),
}
