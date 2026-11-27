// diagrams.js: anime.js choreography for SVG figures + the knowledge-graph preview.
//
// Authoring convention for any <svg data-draw>:
//   class="d-stroke"  → line is drawn in (rects, paths, lines)
//   class="d-fade"    → fades in (text, dashed wires, dots)
//   data-step="N"     → elements with the same N animate together; steps play in order
//   <circle class="pulse" data-along="#pathId" data-loops="3"> → travels a path after drawing
//
// Without JS, or with reduced motion, every figure is simply shown complete.
(function () {
  "use strict";

  const reduce = matchMedia("(prefers-reduced-motion: reduce)").matches;

  /* ---------- Knowledge-graph preview (built from data, so it's easy to edit) ---------- */
  const graphHost = document.getElementById("kb-graph");
  if (graphHost) buildGraph(graphHost);

  if (reduce || !window.anime || !("IntersectionObserver" in window)) return;

  const io = new IntersectionObserver(function (entries) {
    entries.forEach(function (e) {
      if (e.isIntersecting) { io.unobserve(e.target); play(e.target); }
    });
  }, { threshold: 0.3 });

  document.querySelectorAll("svg[data-draw]").forEach(function (svg) {
    prepare(svg);
    io.observe(svg);
  });

  function prepare(svg) {
    svg.querySelectorAll(".d-stroke").forEach(function (el) {
      const len = el.getTotalLength ? Math.ceil(el.getTotalLength()) : 0;
      el.style.strokeDasharray = len;
      el.style.strokeDashoffset = len;
      el.dataset.len = len;
      el.style.fillOpacity = 0;
      // Hide arrowheads until their wire has been drawn
      const m = el.getAttribute("marker-end");
      if (m) { el.dataset.marker = m; el.removeAttribute("marker-end"); }
    });
    svg.querySelectorAll(".d-fade").forEach(function (el) { el.style.opacity = 0; });
  }

  function play(svg) {
    const steps = new Map();
    svg.querySelectorAll(".d-stroke, .d-fade").forEach(function (el) {
      const s = Number(el.dataset.step || 0);
      if (!steps.has(s)) steps.set(s, []);
      steps.get(s).push(el);
    });
    const order = Array.from(steps.keys()).sort(function (a, b) { return a - b; });
    const speed = Number(svg.dataset.speed || 1);

    const tl = anime.timeline({ easing: "easeInOutCubic", complete: function () { pulses(svg); } });

    // Safety net: whatever happens to the timeline, never leave a figure half-drawn.
    // (Pause first: an active timeline keeps re-applying "from" values to unstarted steps.)
    setTimeout(function () {
      if (!tl.completed) { tl.pause(); finish(svg); }
    }, 9000);

    order.forEach(function (s, i) {
      const els = steps.get(s);
      const strokes = els.filter(function (el) { return el.classList.contains("d-stroke"); });
      const fades = els.filter(function (el) { return el.classList.contains("d-fade"); });
      const offset = i === 0 ? 0 : "-=" + Math.round(180 / speed);

      if (strokes.length) {
        tl.add({
          targets: strokes,
          strokeDashoffset: function (el) { return [Number(el.dataset.len), 0]; },
          fillOpacity: [0, 1],
          duration: function (el) { return Math.round(Math.min(900, 260 + Number(el.dataset.len) * 0.9) / speed); },
          delay: anime.stagger(Math.round(70 / speed)),
          complete: function () {
            strokes.forEach(function (el) {
              el.style.strokeDasharray = "";
              el.style.strokeDashoffset = "";
              el.style.fillOpacity = "";
              if (el.dataset.marker) el.setAttribute("marker-end", el.dataset.marker);
            });
          }
        }, offset);
      }
      if (fades.length) {
        tl.add({
          targets: fades,
          opacity: [0, 1],
          duration: Math.round(420 / speed),
          easing: "easeOutQuad",
          delay: anime.stagger(Math.round(60 / speed))
        }, strokes.length ? "-=" + Math.round(260 / speed) : offset);
      }
    });
  }

  function finish(svg) {
    svg.querySelectorAll(".d-stroke").forEach(function (el) {
      el.style.strokeDasharray = "";
      el.style.strokeDashoffset = "";
      el.style.fillOpacity = "";
      if (el.dataset.marker) el.setAttribute("marker-end", el.dataset.marker);
    });
    svg.querySelectorAll(".d-fade").forEach(function (el) { el.style.opacity = ""; });
  }

  // A token travelling the feedback path a few times: shows iteration, then stops.
  function pulses(svg) {
    svg.querySelectorAll(".pulse[data-along]").forEach(function (dot) {
      const path = svg.querySelector(dot.dataset.along);
      if (!path) return;
      const len = path.getTotalLength();
      const state = { t: 0 };
      anime({
        targets: state,
        t: [0, 1],
        duration: 2600,
        easing: "easeInOutSine",
        loop: Number(dot.dataset.loops || 3),
        begin: function () { dot.style.opacity = 1; },
        update: function () {
          const p = path.getPointAtLength(state.t * len);
          dot.setAttribute("cx", p.x);
          dot.setAttribute("cy", p.y);
        },
        complete: function () {
          anime({ targets: dot, opacity: 0, duration: 400, easing: "linear" });
        }
      });
    });
  }

  /* ---------- Graph builder ---------- */
  function buildGraph(host) {
    // Placeholder topics: replace with your real notes later (or generate from the KB).
    const nodes = [
      { id: "agents", x: 430, y: 128, label: "Agents" },
      { id: "tools",  x: 300, y: 70,  label: "Tool use" },
      { id: "rag",    x: 560, y: 60,  label: "RAG" },
      { id: "plan",   x: 330, y: 200, label: "Planning" },
      { id: "rtl",    x: 610, y: 168, label: "RTL" },
      { id: "hls",    x: 740, y: 110, label: "HLS" },
      { id: "formal", x: 740, y: 214, label: "Formal" },
      { id: "sva",    x: 840, y: 168, label: "SVA" },
      { id: "sim",    x: 590, y: 240, label: "Simulation" },
      { id: "amba",   x: 140, y: 120, label: "AMBA" },
      { id: "axi",    x: 60,  y: 60,  label: "AXI" },
      { id: "apb",    x: 50,  y: 190, label: "APB" },
      { id: "evals",  x: 450, y: 30,  label: "Evals" },
      { id: "bench",  x: 200, y: 236, label: "Benchmarks" },
      { id: "prompt", x: 190, y: 40,  label: "Prompting" }
    ];
    const edges = [
      ["agents", "tools"], ["agents", "rag"], ["agents", "plan"], ["agents", "rtl"],
      ["agents", "evals"], ["tools", "prompt"], ["tools", "amba"], ["rag", "amba"],
      ["rag", "evals"], ["rtl", "hls"], ["rtl", "formal"], ["rtl", "sim"],
      ["formal", "sva"], ["hls", "sva"], ["sim", "formal"], ["amba", "axi"],
      ["amba", "apb"], ["plan", "bench"], ["bench", "evals"], ["plan", "sim"],
      ["prompt", "evals"], ["rag", "rtl"]
    ];
    const deg = {};
    edges.forEach(function (e) { deg[e[0]] = (deg[e[0]] || 0) + 1; deg[e[1]] = (deg[e[1]] || 0) + 1; });
    const byId = {};
    nodes.forEach(function (n) { byId[n.id] = n; });

    const NS = "http://www.w3.org/2000/svg";
    const svg = document.createElementNS(NS, "svg");
    svg.setAttribute("viewBox", "0 0 900 270");
    svg.setAttribute("class", "diagram kb-graph");
    svg.setAttribute("role", "img");
    svg.setAttribute("aria-label", "Preview of the knowledge-base graph: topics linked by shared notes.");

    const gE = document.createElementNS(NS, "g");
    const gN = document.createElementNS(NS, "g");
    svg.appendChild(gE); svg.appendChild(gN);

    const edgeEls = edges.map(function (e) {
      const a = byId[e[0]], b = byId[e[1]];
      const l = document.createElementNS(NS, "line");
      l.setAttribute("x1", a.x); l.setAttribute("y1", a.y);
      l.setAttribute("x2", b.x); l.setAttribute("y2", b.y);
      l.setAttribute("class", "edge");
      l.dataset.a = e[0]; l.dataset.b = e[1];
      gE.appendChild(l);
      return l;
    });

    const nodeEls = nodes.map(function (n) {
      const g = document.createElementNS(NS, "g");
      g.setAttribute("class", "node");
      g.setAttribute("tabindex", "0");
      g.dataset.id = n.id;
      const r = 4 + (deg[n.id] || 0) * 1.4;
      const c = document.createElementNS(NS, "circle");
      c.setAttribute("cx", n.x); c.setAttribute("cy", n.y); c.setAttribute("r", r);
      const t = document.createElementNS(NS, "text");
      t.setAttribute("x", n.x); t.setAttribute("y", n.y + r + 13);
      t.setAttribute("text-anchor", "middle");
      t.textContent = n.label;
      const title = document.createElementNS(NS, "title");
      title.textContent = n.label;
      g.appendChild(title); g.appendChild(c); g.appendChild(t);
      gN.appendChild(g);
      return g;
    });

    // Hover / focus: highlight a node and its neighbours, like Obsidian.
    function highlight(id) {
      svg.classList.toggle("is-hovering", !!id);
      const near = new Set([id]);
      edgeEls.forEach(function (l) {
        const on = id && (l.dataset.a === id || l.dataset.b === id);
        l.classList.toggle("hl", !!on);
        if (on) { near.add(l.dataset.a); near.add(l.dataset.b); }
      });
      nodeEls.forEach(function (g) { g.classList.toggle("hl", !!id && near.has(g.dataset.id)); });
    }
    nodeEls.forEach(function (g) {
      g.addEventListener("mouseenter", function () { highlight(g.dataset.id); });
      g.addEventListener("focus", function () { highlight(g.dataset.id); });
      g.addEventListener("mouseleave", function () { highlight(null); });
      g.addEventListener("blur", function () { highlight(null); });
    });

    host.replaceChildren(svg);

    // Entrance: nodes pop in from the centre outward, then edges draw.
    if (reduce || !window.anime || !("IntersectionObserver" in window)) return;
    nodeEls.forEach(function (g) { g.style.opacity = 0; });
    edgeEls.forEach(function (l) { l.style.opacity = 0; });
    const once = new IntersectionObserver(function (entries) {
      if (!entries[0].isIntersecting) return;
      once.disconnect();
      anime.timeline({ easing: "easeOutCubic" })
        .add({ targets: nodeEls, opacity: [0, 1], duration: 500, delay: anime.stagger(45, { from: "first" }) })
        .add({
          targets: edgeEls,
          opacity: [0, 0.55],
          duration: 500,
          delay: anime.stagger(25),
          complete: function () { edgeEls.forEach(function (l) { l.style.opacity = ""; }); }
        }, "-=300");
    }, { threshold: 0.3 });
    once.observe(svg);
  }
})();
