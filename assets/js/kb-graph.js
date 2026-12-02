// kb-graph.js: Obsidian-style graph view on <canvas>.
// d3-force physics · drag nodes · scroll/pinch zoom · pan · hover highlights neighbours
// · labels fade in with zoom · click opens a note · live "Forces" settings.
//
//   const g = KBGraph(container, { nodes:[{id,title,tags}], links:[{source,target}] }, {
//     zoom: true,            // wheel / pinch zoom + pan (false for embedded previews)
//     fitPad: 48,            // margin kept around the graph when fitting it to the frame
//     drift: 0,              // > 0: gentle idle motion after the layout settles (e.g. 0.012)
//     current: "Note id",    // ring around the open note
//     onOpen: id => {},      // node clicked
//     forces: { repel, linkDistance, center, nodeSize, textFade, orphans }
//   });
//   g.setCurrent(id) · g.focusNode(id) · g.search(q) · g.setForces({...}) · g.fit() · g.destroy()
(function () {
  "use strict";

  const reduce = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const idOf = (x) => (typeof x === "object" && x ? x.id : x);
  const clamp = (v, a, b) => Math.max(a, Math.min(b, v));

  function readColors() {
    const cs = getComputedStyle(document.documentElement);
    const v = (n, d) => cs.getPropertyValue(n).trim() || d;
    return {
      ink: v("--ink", "#111"), ink2: v("--ink-2", "#444"), ink3: v("--ink-3", "#777"),
      rule: v("--rule", "#ddd"), paper: v("--paper", "#fff"),
      accent: v("--accent", "#111"), node: v("--graph-node", "") || v("--ink-2", "#444"),
      font: v("--ui", "monospace")
    };
  }

  function KBGraph(container, data, options) {
    const opts = Object.assign({ zoom: true, current: null, onOpen: null, maxScale: 1.6 }, options || {});
    const F = Object.assign({}, KBGraph.defaults, opts.forces || {});

    const canvas = document.createElement("canvas");
    canvas.className = "kb-canvas";
    canvas.setAttribute("aria-hidden", "true");
    container.appendChild(canvas);
    const ctx = canvas.getContext("2d");

    let W = 0, H = 0, dpr = 1;
    let C = readColors();
    let transform = d3.zoomIdentity;
    let hover = null, lastFocus = null, current = opts.current, matches = null, dragging = false, touched = false;
    let fade = 0, fadeTarget = 0, raf = 0;

    /* ---------- Data ---------- */
    // Canvas label: an optional short name from build_kb.py ("ChipNeMo"); the pane shows the full title.
    const all = data.nodes.map((n) => {
      const title = n.title || n.id;
      return { id: n.id, title, label: n.label || title, tags: n.tags || [],
               color: n.g != null && data.colors ? data.colors[n.g] : null };
    });
    const byId = new Map(all.map((n) => [n.id, n]));
    const edges = [], seen = new Set();
    data.links.forEach((l) => {
      const a = idOf(l.source), b = idOf(l.target);
      if (a === b || !byId.has(a) || !byId.has(b)) return;
      const key = a < b ? a + "\u0000" + b : b + "\u0000" + a;
      if (seen.has(key)) return;
      seen.add(key);
      edges.push({ a: a, b: b });
    });
    const nbrs = new Map(all.map((n) => [n.id, new Set()]));
    edges.forEach((e) => { nbrs.get(e.a).add(e.b); nbrs.get(e.b).add(e.a); });
    all.forEach((n, i) => {
      n.deg = nbrs.get(n.id).size;
      const a = i * 2.39996, r = 8 * Math.sqrt(i + 1);   // golden-angle seed → organic bloom
      n.x = Math.cos(a) * r; n.y = Math.sin(a) * r;
    });

    let nodes = [], links = [];
    const radius = (n) => (3 + Math.sqrt(n.deg) * 1.5) * F.nodeSize;

    /* ---------- Physics ---------- */
    const sim = d3.forceSimulation()
      .force("link", d3.forceLink().id((d) => d.id))
      .force("charge", d3.forceManyBody())
      .force("x", d3.forceX(0))
      .force("y", d3.forceY(0))
      .force("collide", d3.forceCollide())
      .alphaDecay(0.028)
      .velocityDecay(0.35)
      .on("tick", requestDraw)
      .stop();

    function applyForces() {
      sim.force("link").distance(F.linkDistance).strength(F.linkStrength);
      sim.force("charge").strength(-F.repel).distanceMax(700);
      // Equal pull in x and y, like Obsidian: with no link force the notes settle into a round disc.
      sim.force("x").strength(F.center);
      sim.force("y").strength(F.center);
      sim.force("collide").radius((d) => radius(d) + 3);
    }
    function applyData() {
      nodes = F.orphans ? all : all.filter((n) => n.deg > 0);
      const ids = new Set(nodes.map((n) => n.id));
      links = edges.filter((e) => ids.has(e.a) && ids.has(e.b)).map((e) => ({ source: e.a, target: e.b }));
      sim.nodes(nodes);
      sim.force("link").links(links);
    }
    applyForces();
    applyData();

    /* ---------- Zoom / pan ---------- */
    let zoomB = null;
    function setTransform(t, duration) {
      if (zoomB) {
        const sel = d3.select(canvas);
        (duration && !reduce ? sel.transition().duration(duration).ease(d3.easeCubicOut) : sel).call(zoomB.transform, t);
      } else {
        transform = t;
        requestDraw();
      }
    }
    function fit(duration) {
      if (!nodes.length || !W) return;
      let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
      nodes.forEach((n) => { x0 = Math.min(x0, n.x); y0 = Math.min(y0, n.y); x1 = Math.max(x1, n.x); y1 = Math.max(y1, n.y); });
      const pad = opts.fitPad != null ? opts.fitPad : 48;
      const k = clamp(Math.min((W - 2 * pad) / Math.max(1, x1 - x0), (H - 2 * pad) / Math.max(1, y1 - y0)), 0.2, opts.maxScale);
      setTransform(d3.zoomIdentity.translate(W / 2 - k * (x0 + x1) / 2, H / 2 - k * (y0 + y1) / 2).scale(k), duration);
    }

    /* ---------- Sizing ---------- */
    function resize() {
      const r = container.getBoundingClientRect();
      const w = Math.max(1, Math.round(r.width)), h = Math.max(1, Math.round(r.height));
      if (w === W && h === H) return;
      const first = W === 0;
      dpr = window.devicePixelRatio || 1;
      const t = first ? transform : transform.translate((w - W) / 2 / transform.k, (h - H) / 2 / transform.k);
      W = w; H = h;
      canvas.width = Math.round(W * dpr);
      canvas.height = Math.round(H * dpr);
      canvas.style.width = W + "px";
      canvas.style.height = H + "px";
      if (!first) setTransform(t, 0);
      requestDraw();
    }

    /* ---------- Rendering ---------- */
    function requestDraw() { if (!raf) raf = requestAnimationFrame(frame); }
    function frame() {
      raf = 0;
      if (fade !== fadeTarget) {
        fade += (fadeTarget - fade) * (reduce ? 1 : 0.22);
        if (Math.abs(fadeTarget - fade) < 0.01) fade = fadeTarget;
        else requestDraw();
      }
      draw();
    }

    function draw() {
      const k = transform.k;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, W, H);
      ctx.translate(transform.x, transform.y);
      ctx.scale(k, k);

      const focus = hover ? hover.id : (fade > 0 ? lastFocus : null);
      const near = focus ? nbrs.get(focus) : null;
      const lit = (id) => (focus ? id === focus || near.has(id) : true);
      const searching = !focus && matches;
      const dim = focus ? fade : 0;
      // The open note keeps its highlight only while nothing else is hovered, or when it is
      // the hovered note or one of its neighbours; otherwise it dims like any other node.
      const isCur = (id) => id === current && (!focus || lit(id));
      const sk = Math.sqrt(k);

      // Edges
      ctx.lineWidth = 1 / sk;
      for (const l of links) {
        const a = l.source, b = l.target;
        const on = focus && (a.id === focus || b.id === focus);
        let alpha = 0.5;
        if (focus) alpha = on ? 0.5 + 0.5 * dim : 0.5 * (1 - 0.85 * dim);
        else if (searching) alpha = matches.has(a.id) && matches.has(b.id) ? 0.6 : 0.08;
        ctx.globalAlpha = alpha;
        ctx.strokeStyle = on ? C.accent : C.ink3;
        ctx.beginPath();
        ctx.moveTo(a.x, a.y);
        ctx.lineTo(b.x, b.y);
        ctx.stroke();
      }

      // Nodes
      for (const n of nodes) {
        const r = radius(n);
        let alpha = 1;
        if (focus && !lit(n.id)) alpha = 1 - 0.8 * dim;
        else if (searching && !matches.has(n.id)) alpha = 0.18;
        ctx.globalAlpha = alpha;
        // Only the hovered note and the open note take the accent; linked notes keep their colour group.
        ctx.fillStyle = (focus && n.id === focus && dim > 0.5) || isCur(n.id) ? C.accent : (n.color || C.node);
        ctx.beginPath();
        ctx.arc(n.x, n.y, r, 0, Math.PI * 2);
        ctx.fill();
        if (isCur(n.id) || (searching && matches.has(n.id))) {
          ctx.globalAlpha = 1;
          ctx.strokeStyle = C.accent;
          ctx.lineWidth = 1.5 / sk;
          ctx.beginPath();
          ctx.arc(n.x, n.y, r + 3.5 / sk, 0, Math.PI * 2);
          ctx.stroke();
        }
      }

      // Labels: fade in as you zoom (Obsidian's "text fade threshold")
      const zoomA = clamp((k - (F.textFade - 0.6)) / 0.6, 0, 1);
      const fs = 11 / sk;
      ctx.font = fs + "px " + C.font;
      ctx.textAlign = "center";
      ctx.textBaseline = "top";
      ctx.lineJoin = "round";
      ctx.lineWidth = 3 / sk;
      ctx.strokeStyle = C.paper;
      for (const n of nodes) {
        const strong = isCur(n.id) || (focus && lit(n.id)) || (searching && matches.has(n.id));
        let alpha = strong ? Math.max(zoomA, focus ? dim : 1) : zoomA * (focus ? 1 - 0.85 * dim : searching ? 0.25 : 1);
        if (alpha < 0.02) continue;
        ctx.globalAlpha = alpha;
        const y = n.y + radius(n) + 3 / sk;
        ctx.strokeText(n.label, n.x, y);
        ctx.fillStyle = strong ? C.ink : C.ink2;
        ctx.fillText(n.label, n.x, y);
      }
      ctx.globalAlpha = 1;
    }

    /* ---------- Hit testing ---------- */
    function nearest(wx, wy) {
      let best = null, bd = Infinity;
      for (const n of nodes) {
        const dx = n.x - wx, dy = n.y - wy, d = dx * dx + dy * dy, r = radius(n) + 6 / transform.k;
        if (d < r * r && d < bd) { bd = d; best = n; }
      }
      return best;
    }
    function nodeAtEvent(ev) {
      const p = d3.pointer(ev, canvas);
      const w = transform.invert(p);
      return nearest(w[0], w[1]);
    }
    function setHover(n) {
      if (n === hover) return;
      hover = n;
      if (n) lastFocus = n.id;
      fadeTarget = n ? 1 : 0;
      canvas.style.cursor = n ? "pointer" : opts.zoom ? "grab" : "default";
      requestDraw();
    }

    /* ---------- Interaction ---------- */
    const drag = d3.drag()
      .container(canvas)
      .subject((event) => {
        const w = transform.invert([event.x, event.y]);
        const n = nearest(w[0], w[1]);
        return n ? { x: event.x, y: event.y, node: n } : null;
      })
      .on("start", (event) => {
        dragging = true;
        touched = true;
        const n = event.subject.node;
        if (!event.active) sim.alphaTarget(0.25).restart();
        n.fx = n.x; n.fy = n.y;
        setHover(n);
        canvas.style.cursor = "grabbing";
      })
      .on("drag", (event) => {
        const w = transform.invert([event.x, event.y]);
        const n = event.subject.node;
        n.fx = w[0]; n.fy = w[1];
      })
      .on("end", (event) => {
        dragging = false;
        const n = event.subject.node;
        if (!event.active) sim.alphaTarget(idleAlpha);
        n.fx = null; n.fy = null;
        canvas.style.cursor = "pointer";
      });

    const sel = d3.select(canvas).call(drag);
    if (opts.zoom) {
      zoomB = d3.zoom()
        .scaleExtent([0.15, 6])
        .on("zoom", (e) => {
          transform = e.transform;
          if (e.sourceEvent) touched = true;   // user gesture, not a programmatic fit/focus
          requestDraw();
        });
      sel.call(zoomB).on("dblclick.zoom", null);
      canvas.style.cursor = "grab";
    }

    canvas.addEventListener("mousemove", (ev) => { if (!dragging) setHover(nodeAtEvent(ev)); });
    canvas.addEventListener("mouseleave", () => { if (!dragging) setHover(null); });
    canvas.addEventListener("click", (ev) => {
      const n = nodeAtEvent(ev);
      if (n && opts.onOpen) opts.onOpen(n.id);
    });

    /* ---------- Theme + resize observers ---------- */
    const recolor = () => { C = readColors(); requestDraw(); };
    const mo = new MutationObserver(recolor);
    mo.observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme", "data-style"] });
    if (document.fonts) document.fonts.addEventListener("loadingdone", recolor);
    const mq = matchMedia("(prefers-color-scheme: dark)");
    mq.addEventListener("change", recolor);
    const ro = new ResizeObserver(resize);
    ro.observe(container);

    /* ---------- Start: settle silently to frame the view, then bloom from the seeds ---------- */
    resize();
    applyForces();   // now that the frame's aspect ratio is known
    const seeds = nodes.map((n) => [n.x, n.y]);
    sim.alpha(1);
    for (let i = 0; i < 300; i++) sim.tick();
    fit(0);
    // Where each node ends up; used to aim focusNode() while the bloom is still moving.
    const settled = new Map(nodes.map((n) => [n.id, [n.x, n.y]]));
    let blooming = !reduce;

    /* ---------- Idle drift: each node wanders slowly in its own small loop ---------- */
    let idleAlpha = 0, driftIO = null;
    function startDrift() {
      if (!opts.drift || reduce) return;
      const A = opts.drift, t0 = performance.now();
      all.forEach((n) => {
        n.p1 = Math.random() * 6.283; n.p2 = Math.random() * 6.283;
        n.w1 = 0.25 + Math.random() * 0.2; n.w2 = 0.25 + Math.random() * 0.2;   // ~15-25 s per loop
      });
      sim.force("drift", () => {
        const t = (performance.now() - t0) / 1000;
        for (const n of nodes) {
          n.vx += Math.cos(t * n.w1 + n.p1) * A;
          n.vy += Math.sin(t * n.w2 + n.p2) * A;
        }
      });
      idleAlpha = 0.02;   // keep the simulation just warm enough to move
      sim.alphaTarget(idleAlpha).restart();
      // Only animate while the graph is on screen.
      if ("IntersectionObserver" in window) {
        driftIO = new IntersectionObserver((es) => {
          if (es[0].isIntersecting) sim.restart(); else sim.stop();
        });
        driftIO.observe(container);
      }
    }
    if (reduce) {
      requestDraw();
    } else {
      nodes.forEach((n, i) => { n.x = seeds[i][0]; n.y = seeds[i][1]; n.vx = 0; n.vy = 0; });
      sim.alpha(1).restart();
      // Re-frame once when the bloom settles, unless the reader already zoomed or dragged.
      sim.on("end.fit", () => {
        sim.on("end.fit", null);
        blooming = false;
        if (!touched) fit(600);
        startDrift();
      });
    }

    /* ---------- Public API ---------- */
    return {
      setCurrent(id) { current = id; requestDraw(); },
      focusNode(id, minScale) {
        const n = byId.get(id);
        if (!n || !nodes.includes(n) || !W) return;
        touched = true;   // don't let the settle-refit undo this
        const k = Math.max(transform.k, minScale || 1.3);
        const [x, y] = blooming && settled.has(id) ? settled.get(id) : [n.x, n.y];
        setTransform(d3.zoomIdentity.translate(W / 2 - x * k, H / 2 - y * k).scale(k), 650);
      },
      search(q) {
        q = (q || "").trim().toLowerCase();
        if (!q) { matches = null; requestDraw(); return []; }
        const hits = nodes.filter((n) => n.title.toLowerCase().includes(q) || n.tags.some((t) => t.toLowerCase().includes(q)));
        hits.sort((a, b) => (b.title.toLowerCase().startsWith(q) - a.title.toLowerCase().startsWith(q)) || a.title.localeCompare(b.title));
        matches = new Set(hits.map((n) => n.id));
        requestDraw();
        return hits.map((n) => n.id);
      },
      setForces(p) {
        Object.assign(F, p);
        applyForces();
        if ("orphans" in p) applyData();
        sim.alpha(reduce ? 0.3 : 0.6).restart();
        requestDraw();
      },
      fit() { fit(500); },
      stats() { return { nodes: nodes.length, links: links.length }; },
      destroy() {
        sim.stop(); ro.disconnect(); mo.disconnect(); if (driftIO) driftIO.disconnect();
        mq.removeEventListener("change", recolor);
        if (document.fonts) document.fonts.removeEventListener("loadingdone", recolor);
        cancelAnimationFrame(raf);
        canvas.remove();
      }
    };
  }

  // Close to Obsidian's graph: no link pull, short links, a firm pull to the centre,
  // so notes settle into a round, evenly spaced disc and links are drawn across it.
  KBGraph.defaults = {
    center: 0.12,        // pull toward the middle
    repel: 140,          // node repulsion
    linkDistance: 30,
    linkStrength: 0,     // 0 = links do not pull notes together (Obsidian "link force")
    nodeSize: 1,
    textFade: 1.6,       // zoom level at which labels are fully visible
    orphans: false       // hide notes with no links
  };

  window.KBGraph = KBGraph;
})();
