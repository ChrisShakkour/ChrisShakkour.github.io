// diagrams.js: anime.js choreography for SVG figures + the homepage knowledge-graph preview.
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
  const hasIO = "IntersectionObserver" in window;

  /* ---------- Knowledge-graph preview (Obsidian-style, live physics) ---------- */
  const graphHost = document.getElementById("kb-graph");
  if (graphHost && window.KBGraph && window.KB && window.d3) {
    const start = function () {
      graphHost.replaceChildren();
      window.KBGraph(graphHost, window.KB, {
        zoom: false,                       // no zoom or pan: hover and explore only
        maxScale: 1.3,
        fitPad: 26,                        // fill the stage, with room for the drift
        drift: 0.025,                      // slight idle motion
        onOpen: function (id) { location.href = "kb/index.html#n=" + encodeURIComponent(id); }
      });
      const hint = document.createElement("p");
      hint.className = "kb-preview-hint";
      hint.textContent = "hover to explore · click to open";
      graphHost.appendChild(hint);
    };
    if (hasIO) {
      // Start the "bloom" only when the reader gets there.
      const once = new IntersectionObserver(function (entries) {
        if (entries[0].isIntersecting) { once.disconnect(); start(); }
      }, { threshold: 0.25 });
      once.observe(graphHost);
    } else {
      start();
    }
  }

  if (reduce || !window.anime || !hasIO) return;

  /* ---------- SVG figure choreography ---------- */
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
      el.style.fillOpacity = 0;
      el.dataset.len = len;
      // Hide arrowheads until their wire has been drawn
      const m = el.getAttribute("marker-end");
      if (m) { el.dataset.marker = m; el.removeAttribute("marker-end"); }
    });
    svg.querySelectorAll(".d-fade").forEach(function (el) { el.style.opacity = 0; });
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

    // Safety net: never leave a figure half-drawn.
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
})();
