// floorplan.js: signals firing on the home-page chip floorplan (SVG from tools/floorplan.py).
// Short accent-coloured pulses run along the routed wires at random, sometimes chaining
// block to block like a design loop. When one lands, the block's logic flickers.
// Hover a block to light only its own nets. Runs only while on screen; off under reduced motion.
(function () {
  "use strict";
  const svg = document.querySelector("svg.die");
  if (!svg) return;
  const NS = "http://www.w3.org/2000/svg";
  const wires = Array.from(svg.querySelectorAll(".die-wire"));
  const layer = document.createElementNS(NS, "g");
  layer.setAttribute("class", "die-pulses");
  svg.querySelector(".die-pins").before(layer);

  const blocks = {};
  svg.querySelectorAll(".die-blk").forEach(function (g) { blocks[g.dataset.domain] = g; });
  const nets = wires.map(function (w) {
    return { el: w, from: w.dataset.from, to: w.dataset.to, len: w.getTotalLength() };
  });

  /* ---------- Hover: light a block's own nets, dim the rest ---------- */
  Object.keys(blocks).forEach(function (id) {
    const g = blocks[id];
    g.addEventListener("mouseenter", function () {
      svg.classList.add("is-focus");
      g.classList.add("is-hot");
      nets.forEach(function (n) { if (n.from === id || n.to === id) n.el.classList.add("is-lit"); });
    });
    g.addEventListener("mouseleave", function () {
      svg.classList.remove("is-focus");
      g.classList.remove("is-hot");
      nets.forEach(function (n) { n.el.classList.remove("is-lit"); });
    });
  });

  if (matchMedia("(prefers-reduced-motion: reduce)").matches || !("IntersectionObserver" in window) ||
      !Element.prototype.animate) return;

  /* ---------- Pulses ---------- */
  const SPEED = 260;          // px per second along the wire
  const SEG = 26;             // pulse length
  const MAX = 4;              // pulses in flight at once
  let live = 0, running = false, timer = 0;

  function flicker(id) {
    const g = blocks[id];
    if (!g) return;
    g.classList.remove("is-active");
    void g.getBoundingClientRect();           // restart the CSS animation
    g.classList.add("is-active");
    setTimeout(function () { g.classList.remove("is-active"); }, 700);
  }

  function fire(net, chain) {
    if (!running || live >= MAX) return;
    live++;
    const p = document.createElementNS(NS, "path");
    p.setAttribute("d", net.el.getAttribute("d"));
    p.setAttribute("class", "die-pulse");
    p.style.strokeDasharray = SEG + " " + (net.len + SEG);
    layer.appendChild(p);
    const anim = p.animate(
      [{ strokeDashoffset: SEG }, { strokeDashoffset: -net.len }],
      { duration: Math.max(450, (net.len + SEG) / SPEED * 1000), easing: "cubic-bezier(.45,.05,.55,.95)" }
    );
    flicker(net.from);
    anim.onfinish = function () {
      p.remove(); live--;
      flicker(net.to);
      // Sometimes the receiving block answers: chains read like spec -> RTL -> verify -> back to RTL.
      if (chain > 0 && Math.random() < 0.55) {
        const next = nets.filter(function (n) { return n.from === net.to; });
        if (next.length) setTimeout(function () { fire(next[Math.floor(Math.random() * next.length)], chain - 1); }, 120);
      }
    };
  }

  function tick() {
    if (!running) return;
    fire(nets[Math.floor(Math.random() * nets.length)], 3);
    timer = setTimeout(tick, 400 + Math.random() * 800);
  }

  new IntersectionObserver(function (es) {
    const v = es[0].isIntersecting;
    if (v && !running) { running = true; tick(); }
    if (!v && running) { running = false; clearTimeout(timer); }
  }, { threshold: 0.2 }).observe(svg);
})();
