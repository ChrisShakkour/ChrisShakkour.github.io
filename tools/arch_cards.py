"""The three model architecture diagrams on the LLMs page (imported by build_llms.py).
Sizes and wiring come from each model's config.json and modeling code."""
BOX=dict(soft=("#d5e8d4","#67a062"),lin=("#e1d5e7","#8e6ba6"),norm=("#fff2cc","#c9a94e"),attn=("#f8cbad","#d07a2e"),ff=("#dae8fc","#5b8ec4"),emb=("#fde4d6","#c87b5a"),x=("#eef0f3","#94a3b8"))
NAVY="#1e2a3b"; GREY="#64748b"; BLUE="#4a6fa5"
def window(p, kv, qk_norm, heads, q="4,096 × 4,096", out="4,096 × 4,096",
           scores="softmax(QKᵀ / √128) V", mla=None,
           dims="L × 4,096 in and out · 32 × 128 = 4,096 inside", fused=None, rope="RoPE", inputs=None, norm_after=False):
    """An attention block, magnified. Drawn small, level with the block it opens up."""
    o=[]
    def t(x,y,s,size=15,w=400,fill=NAVY,a="middle",mono=False):
        c=' class="m"' if mono else ''
        o.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{w}" fill="{fill}" text-anchor="{a}"{c}>{s}</text>')
    def box(cx,y,w,h,k,title,sub=None,fs=16):
        o.append(f'<rect x="{cx-w/2}" y="{y}" width="{w}" height="{h}" rx="9" fill="{BOX[k][0]}" stroke="{BOX[k][1]}" stroke-width="2"/>')
        if sub: t(cx,y+h/2-3,title,fs,700); t(cx,y+h/2+17,sub,13,600,"#1e40af",mono=True)
        else: t(cx,y+h/2+6,title,fs,700)
    def path(d,head=True):
        end=f' marker-end="url(#{p}-z)"' if head else ''
        o.append(f'<path d="{d}" fill="none" stroke="#334155" stroke-width="2.2"{end}/>')
    o.append(f'<rect x="2" y="400" width="436" height="510" rx="20" fill="#eef2f7" stroke="{BOX["attn"][1]}" stroke-width="3"/>')
    t(220,434,"Inside the attention block",18,700)
    box(220,452,250,42,"lin",f"Linear W_O · {out}",fs=15)
    path("M220,522 L220,497")
    box(220,524,400,64,"attn","Scaled Dot-Product Attention",scores)
    if mla:   # as in modeling_deepseek.py: only a 64-wide part of Q and K is rotated
        down,up_=mla
        def small(x,y,s,a="start"): t(x,y,s,13,600,GREY,a,mono=True)
        # Q = 128 plain + 64 rotary, concatenated
        path("M52,778 L52,612 L90,612",False); path("M128,778 L128,681"); box(128,648,60,30,"norm","RoPE",fs=13)
        path("M128,646 L128,612 L90,612",False); path("M90,612 L90,591")
        small(58,716,"128"); small(134,716,"64"); t(100,608,"Q",17,700,a="start")
        # K = 128 plain from the latent + 64 rotary taken before it, shared by all heads
        path("M200,778 L200,681"); box(200,648,60,30,"norm","RoPE",fs=13)
        path("M200,646 L200,612 L246,612",False); path("M292,700 L292,612 L246,612",False); path("M246,612 L246,591")
        small(206,716,"64"); small(298,676,"128"); t(256,608,"K",17,700,a="start")
        path("M390,700 L390,591"); small(384,676,"128","end"); t(400,608,"V",17,700,a="start")
        box(342,702,164,56,"lin","RMSNorm, latent up",up_,fs=14); path("M342,778 L342,761")
        box(90,780,156,56,"lin","Linear W_Q",q,fs=15); box(303,780,254,56,"lin","Latent down",down,fs=15)
        path("M200,862 L200,856",False); path("M90,856 L303,856",False)
        for x in (90,303): path(f"M{x},856 L{x},839")
    for x,l in [] if mla else [(84,"Q"),(220,"K")]:
        path(f"M{x},644 L{x},591")
        box(x,646,116,30,"norm","QK-Norm*" if norm_after else rope,fs=14)
        if qk_norm:
            path(f"M{x},698 L{x},678"); box(x,700,116,30,"norm",rope if norm_after else "QK-Norm",fs=14); path(f"M{x},752 L{x},732")
        else:
            path(f"M{x},752 L{x},678")
        t(x+10,621,l,17,700,a="start")
    if not mla:
        path("M356,752 L356,591")
        t(346,621,"V",17,700,a="end")
        if fused: box(220,754,400,58,"lin","Linear QKV, then split in three",fused,fs=15)
        for x,name,size in [] if fused else [(84,"Linear W_Q",q),(220,"Linear W_K",kv),(356,"Linear W_V",kv)]:
            box(x,754,128,58,"lin",name,size,fs=15)
        if fused: path("M220,862 L220,815")   # one input; the split is above the matrix
        elif inputs:   # queries read one sequence, keys and values another
            qin,kvin=inputs
            path("M84,862 L84,815"); path("M288,862 L288,838",False); path("M220,838 L356,838",False)
            for x in (220,356): path(f"M{x},838 L{x},815")
            t(94,856,qin,13,700,"#a85d1c","start"); t(298,856,kvin,13,700,"#a85d1c","start")
        else:
            path("M220,860 L220,838",False); path("M84,838 L356,838",False)
            for x in (84,220,356): path(f"M{x},838 L{x},815")
    t(220,880,heads,13.5,400,GREY)
    t(220,900,dims,13.5,600,NAVY)
    marker=(f'<marker id="{p}-z" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">'
            '<path d="M0,0 L10,5 L0,10 z" fill="#334155"/></marker>')
    return (f'<svg class="arch ll-win" viewBox="0 396 440 518" role="img" aria-label="Inside the attention block">'
            f'<defs>{marker}</defs>{"".join(o)}</svg>')

def pipeline(p, stages, name):
    """The image path as one column, read from the bottom up like the main drawing.
    A stage is (colour, title, subtitle, note title, *note lines)."""
    o=[]
    def t(x,y,s,size=16,w=400,fill=NAVY,a="middle",mono=False):
        c=' class="m"' if mono else ''
        o.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{w}" fill="{fill}" text-anchor="{a}"{c}>{s}</text>')
    y=10; step=[]
    for st in reversed(stages):   # top first
        h=max(76, 34+21*len(st[4:]))
        step.append((y,h,st)); y+=h+34
    for i,(y0,h,(k,title,sub,head,*lines)) in enumerate(step):
        o.append(f'<rect x="20" y="{y0+h/2-35}" width="380" height="70" rx="12" fill="{BOX[k][0]}" stroke="{BOX[k][1]}" stroke-width="2"/>')
        t(210,y0+h/2-3 if sub else y0+h/2+6,title,18,700)
        if sub: t(210,y0+h/2+20,sub,14,600,"#1e40af",mono=True)
        o.append(f'<path d="M408,{y0+h/2} L446,{y0+h/2}" fill="none" stroke="#cbd5e1" stroke-width="2.2" stroke-dasharray="7 6"/>')
        top=y0+h/2-(len(lines)*21)/2+1
        t(458,top,head,17,700,a="start")
        for j,l in enumerate(lines): t(458,top+22+j*21,l,15,400,GREY,"start")
        if i: o.append(f'<path d="M210,{y0+h/2-35} L210,{step[i-1][0]+step[i-1][1]/2+37}" fill="none" stroke="#334155" stroke-width="2.2" marker-end="url(#{p}-i)"/>')
    mk=(f'<marker id="{p}-i" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto">'
        '<path d="M0,0 L10,5 L0,10 z" fill="#334155"/></marker>')
    return (f'<svg class="arch ll-img" viewBox="0 0 860 {y-24}" role="img" aria-label="{name}">'
            f'<defs>{mk}</defs>{"".join(o)}</svg>')

def mask_figure(spec, name):
    """Which tokens see which, beside the decoding loop. Twelve squares a side."""
    o=[]
    def t(x,y,s,size=16,w=400,fill=NAVY,a="middle"):
        o.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{w}" fill="{fill}" text-anchor="{a}">{s}</text>')
    c,x0,y0=26,60,46
    t(x0+6*c,24,spec["title"],18,700)
    for r in range(12):
        for k in range(12):
            on=spec["sees"](r,k)
            o.append(f'<rect x="{x0+k*c}" y="{y0+r*c}" width="{c-3}" height="{c-3}" rx="4" fill="{BOX["attn"][0] if on else "#eef0f3"}" stroke="{BOX["attn"][1] if on else "#94a3b8"}" stroke-width="1.2"/>')
    for e in spec.get("edges",(4,8)):
        for d in (f"M{x0+e*c-1.5},{y0-4} L{x0+e*c-1.5},{y0+12*c}", f"M{x0-4},{y0+e*c-1.5} L{x0+12*c},{y0+e*c-1.5}"):
            o.append(f'<path d="{d}" fill="none" stroke="#334155" stroke-width="1.6"/>')
    o.append(f'<text x="{x0-14}" y="{y0+6*c}" font-size="14" fill="{GREY}" text-anchor="middle" transform="rotate(-90 {x0-14} {y0+6*c})">each token (row)</text>')
    t(x0+6*c,y0+12*c+22,"the tokens it sees (column)",14,400,GREY)
    t(x0+6*c,y0+12*c+44,spec["square"],14,600)
    y=y0+14
    for head,*lines in spec["notes"]:
        t(428,y,head,17,700,a="start")
        for j,l in enumerate(lines): t(428,y+22+j*21,l,15,400,GREY,"start")
        y+=22+21*len(lines)+20
    return (f'<svg class="arch ll-img" viewBox="0 0 860 {max(y0+12*c+58,y)}" role="img" aria-label="{name}">{"".join(o)}</svg>')

def make(m):
    if m.get("svg"): return m["svg"]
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
    norm=m.get("norm","RMSNorm")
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
    Z=bool(m.get("zoom"))
    W=lambda normal,narrow: narrow if Z else normal
    rx=W(184,cx-200)   # residual wires
    qx,vx=W(336,cx-130),W(732,cx+130)
    # head
    moe=m.get("moe"); d=18 if moe else 0
    box(cx,58-d*0.6,W(416,300),58,"soft",m["soft"]); box(cx,148-d,W(436,310),58,"lin",m["lin"],m.get("lin_sub")); box(cx,230-d,W(304,230),42,"norm",m.get("final",f"Final {norm}"),fs=17)
    up(cx,148-d,119-d*0.6); up(cx,230-d,209-d)
    join=m.get("join")   # a second sequence that enters inside every layer, after the residual branches
    rect(W(150,cx-230),292-d,W(700,460),592 if join else 562+d,"#eef2f7","#94a3b8",30)
    up(cx,283 if moe else 315,275-d)
    up(cx,887,826)
    # residual 1 (attention)
    yb=872 if join else 834
    path(f"M{cx},{yb} L{rx+16},{yb} Q{rx},{yb} {rx},{yb-16} L{rx},592 Q{rx},576 {rx+16},576 L{cx-18},576",BLUE)
    if join:
        t(cx-118,851,join,14,700,"#a85d1c","end"); path(f"M{cx-112},846 L{cx-4},846","#d07a2e",True,"6 5")
    box(cx,780,W(278,220),42,"norm",m.get("pre",f"Pre-{norm}"),fs=17)
    path(f"M{cx},780 L{cx},765",head=False)
    path(f"M{qx},765 L{vx},765",head=False)
    for x,l in [(qx,"Q"),(cx,"K"),(vx,"V")]:
        up(x,765,704); t(x+(-28 if l=="Q" else 26),752,l,19,700)
    rect(W(350,cx-112),727,W(166,90),36,*BOX["norm"],r=8); t(W(433,cx-67),751,m["rope"],14,700,"#7a5c0a")
    box(cx,630,W(456,330),70,"attn",m["attn"],m.get("attn_sub"))
    up(cx,630,595); plus(cx,576)
    path(f"M{cx},560 L{cx},548",head=False)
    if not moe:
        path(f"M{cx},548 L{rx+16},548 Q{rx},548 {rx},532 L{rx},346 Q{rx},330 {rx+16},330 L{cx-18},330",BLUE)
        up(cx,548,523); box(cx,478,W(278,220),42,"norm",m.get("pre",f"Pre-{norm}"),fs=17)
        up(cx,478,460); box(cx,386,W(436,330),70,"ff",m["ff"],m["ff_sub"]); up(cx,386,349); plus(cx,330)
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
    t(W(92,cx-270),566,m["n"],38,700,BLUE); t(W(92,cx-270),596,m["nsub"],13,700,GREY,mono=True)
    box(cx,889,W(430,310),66,"emb",m["emb"],m.get("emb_sub"))
    up(cx,1004,958); t(cx,1040,m["input"],20,700)
    if m.get("enc"):
        rect(170,884,130,76,*BOX["x"]); t(235,916,"Encoder",17,700); t(235,939,"causal prefix",13,400,GREY)
        up(235,1004,963); t(235,1040,"Prefix (P tokens)",15,600)
        path(f"M235,884 L235,665 L{cx-231},665","#d07a2e")
        t(246,656,"K, V",13,700,"#a85d1c","start")
    cond=m.get("cond")
    if cond:   # the noise level becomes a vector c that shifts, scales and gates every layer
        for gy in (599,353):
            rect(cx-34,gy,68,23,*BOX["x"],r=7,sw=1.6); t(cx,gy+16,"× gate",13,700)
        rect(212,889,148,66,*BOX["x"]); t(286,916,"Noise MLP",17,700); t(286,940,cond["sub"],13,600,"#1e40af",mono=True)
        up(286,1004,958); t(286,1040,cond["input"],15,600)
        path("M222,889 L222,251","#d07a2e",False,"6 5")
        for y,x in ((801,cx-110),(610,cx-34),(499,cx-110),(364,cx-34),(251,cx-115)): path(f"M222,{y} L{x-2},{y}","#d07a2e",True,"6 5")
        t(228,686,"c",15,700,"#a85d1c","start")
    if m.get("splice"):   # something that joins after the text embedding, not through it
        t(cx-118,862,"image features" if m["splice"] is True else m["splice"],14,700,"#a85d1c","end")
        path(f"M{cx-112},857 L{cx-4},857","#d07a2e",True,"6 5")
    if not Z:
        for y,fx,title,*subs in m["notes"]: note(y,fx,title,*subs)
    else:
        for y,fx,title,*subs in m["notes"]:
            lines=[part for s in subs for part in s.split(" · ")]
            attention=600<y<700
            ly=665 if attention else y                    # where the leader line leaves the block
            top=604 if attention else y-4 if lines else y+6
            edge=cx+{89:150,177:155,421:165,499:110,751:178,922:155}.get(y,165)   # right side of that block
            path(f"M{edge+8},{ly} L{cx+254},{ly}","#cbd5e1",False,"7 6")
            t(cx+266,top,title,18,700,a="start")
            for i,s in enumerate(lines): t(cx+266,top+23+i*21,s,15.5,400,GREY,"start")
        # outline the magnified block; the lines run on to the window's corners
        rect(cx-165,630,330,70,"none",BOX["attn"][1],12,5)
        o.append('<g class="ll-leader">')
        for y0,y1 in ((630,400),(700,910)): path(f"M{cx-165},{y0} L{cx-330},{y1}",BOX["attn"][1],False,"10 8")
        o.append('</g>')
    mk=lambda i,c:f'<marker id="{i}" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="{c}"/></marker>'
    body=f'<defs>{mk("a","#334155")}{mk("b",BLUE)}</defs>'+''.join(o)
    p=m["id"]   # marker ids must be unique per diagram
    body=body.replace('id="a"',f'id="{p}-a"').replace('id="b"',f'id="{p}-b"').replace('url(#a)',f'url(#{p}-a)').replace('url(#b)',f'url(#{p}-b)')
    body=body.replace(' font-family="JetBrains Mono, Consolas, monospace"',' class="m"')
    if m.get("zoom"):
        main=f'<svg class="arch ll-main" viewBox="204 8 896 1084" role="img" aria-label="{m["name"]} architecture diagram">{body}</svg>'
        return f'<div class="ll-zoom">{window(p, **m["window"])}{main}</div>'
    return f'<svg class="arch" viewBox="6 8 1520 1084" role="img" aria-label="{m["name"]} architecture diagram">{body}</svg>'
C1,C2,C3,C4="#4a6fa5","#5b8ec4","#d97a2b","#8e6ba6"
models={
"qwen3-8b":dict(soft="Softmax (AR Decode)",lin="Linear (LM Head)",rope="RoPE",attn="Causal GQA (32Q / 8KV · QK-Norm)",zoom=True,window=dict(kv="4,096 × 1,024",qk_norm=True,heads="32 query heads · 8 key and value heads"),ff="SwiGLU Feed-Forward",ff_sub="4,096 → 12,288 → 4,096",
  n="36×",nsub="Dense",emb="Input Embedding",input="Inputs (Token IDs)",
  notes=[(89,742,"Output Probabilities","[L × 151,936] · next token from the last row"),(177,752,"4,096 → 151,936 logits","W 4,096 × 151,936"),
   (421,752,"SwiGLU Feed-Forward","W_gate, W_up 4,096 × 12,288","W_down 12,288 × 4,096"),
   (652,762,"Grouped-Query Attention","W_Q, W_O 4,096 × 4,096 · W_K, W_V 4,096 × 1,024","Q [32 × L × 128] · K,V [8 × L × 128] · scores [32 × L × L]"),
   (751,766,"RoPE on Q &amp; K (θ = 1M)"),(922,749,"151,936 × 4,096","output [L × 4,096]")],
  kicker="AR · DENSE GQA · ALIBABA",name="Qwen3-8B",meta="arXiv:2505.09388 · 8B dense",
  points=[(C1,"Grouped-Query Attention","32 query heads share 8 key/value","heads, so the KV cache is 4× smaller than with 32."),
   (C2,"QK-Norm","RMSNorm on each head's queries and keys","keeps attention scores stable."),
   (C3,"SwiGLU","A gated feed-forward that widens 4,096 to 12,288","and projects back."),
   (C4,"Pre-RMSNorm","36 identical layers, normalised before each","sub-layer, with no bias terms in the linear layers.")],
  why=("A plain dense baseline. <tspan font-weight=\"700\">SDAR, TraDo and WeDLM-8B</tspan>","are built on Qwen3.")),
"llada-8b":dict(soft="Softmax (Denoising Step)",lin="Linear (LM Head · in-place)",rope="RoPE",attn="Bidirectional MHA (32Q / 32KV)",zoom=True,window=dict(kv="4,096 × 4,096",qk_norm=False,heads="32 query heads · 32 key and value heads"),ff="SwiGLU Feed-Forward",ff_sub="4,096 → 12,288 → 4,096",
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
}
