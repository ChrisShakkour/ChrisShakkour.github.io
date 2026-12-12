// timeline.js: two-sided, to-scale timeline (home page), newest at the top.
// Markup: .tl2 > .tl2-body > ol.tl2-ind / .tl2-axis / ol.tl2-aca, each li.tl2-item with
//   data-start="YYYY-MM" and data-end="YYYY-MM" | "present".
// Today at the top, oldest at the bottom. Each entry gets a bar on the axis spanning its
// dates; its card sits at the bar's start and is pushed down only if it would overlap the card above.
(function () {
  "use strict";

  const root = document.querySelector(".tl2");
  if (!root) return;
  const body = root.querySelector(".tl2-body");
  const axis = root.querySelector(".tl2-axis");

  const PX_PER_YEAR = 120;
  const PAD_TOP = 64;      // room above today
  const PAD_BOTTOM = 56;   // room for the oldest card to centre on its dot
  const GAP = 10;          // min vertical gap between stacked cards

  const now = (function () {
    const d = new Date();
    return d.getFullYear() + d.getMonth() / 12 + (d.getDate() - 1) / 365;
  })();
  const parse = function (s) {
    if (!s || s === "present") return now;
    const p = s.split("-").map(Number);
    return p[0] + ((p[1] || 1) - 1) / 12;
  };

  const items = Array.from(root.querySelectorAll(".tl2-item")).map(function (el) {
    return {
      el: el,
      s: parse(el.dataset.start),
      e: parse(el.dataset.end),
      side: el.closest(".tl2-ind") ? "ind" : "aca",
      current: el.dataset.end === "present"
    };
  });
  if (!items.length) return;

  const top = Math.max.apply(null, items.map(function (i) { return i.e; }));
  const first = Math.min.apply(null, items.map(function (i) { return i.s; }));
  const y = function (t) { return PAD_TOP + (top - t) * PX_PER_YEAR; };   // newest at the top

  /* ---------- Axis: line, years, "Now", bars ---------- */
  const add = function (cls, text) {
    const n = document.createElement("div");
    n.className = cls;
    if (text) n.textContent = text;
    axis.appendChild(n);
    return n;
  };
  add("tl2-line");
  for (let yr = Math.ceil(first); yr <= Math.floor(top); yr++) {
    if (y(yr) - y(top) < 20) continue;  // too close to the top of the line
    add("tl2-year", String(yr)).style.top = y(yr) + "px";
  }

  items.forEach(function (it, i) {
    const cur = it.current ? " is-current" : "";       // ongoing roles are filled gold, past ones hollow
    const bar = add("tl2-bar " + it.side + cur);
    // 3px shorter so back-to-back roles (e.g. one job ending the month the next starts) stay visibly separate
    bar.style.top = (y(it.e) + 3) + "px";
    bar.style.height = Math.max(4, (it.e - it.s) * PX_PER_YEAR - 3) + "px";
    bar.style.transitionDelay = (i * 90) + "ms";
    it.bar = bar;
    const dot = add("tl2-dot " + it.side + cur);        // start date
    dot.style.top = y(it.s) + "px";
    it.dot = dot;

    // Hovering or focusing a card highlights its bar (and vice versa visually)
    const on = function () { [it.el, bar, dot].forEach(function (n) { n.classList.add("is-hot"); }); };
    const off = function () { [it.el, bar, dot].forEach(function (n) { n.classList.remove("is-hot"); }); };
    it.el.addEventListener("mouseenter", on);
    it.el.addEventListener("mouseleave", off);
    it.el.tabIndex = 0;
    it.el.addEventListener("focus", on);
    it.el.addEventListener("blur", off);
  });

  root.classList.add("is-laid");

  /* ---------- Place cards: at their bar's top, pushed down to avoid overlaps ---------- */
  const narrow = matchMedia("(max-width: 760px)");
  function layout() {
    // Same size for every card: equal width comes from CSS, equal height from the tallest card.
    items.forEach(function (it) { it.el.style.height = ""; });
    const h = Math.max.apply(null, items.map(function (it) { return it.el.offsetHeight; }));
    items.forEach(function (it) { it.el.style.height = h + "px"; });
    const groups = narrow.matches
      ? [items]
      : [items.filter(function (i) { return i.side === "ind"; }), items.filter(function (i) { return i.side === "aca"; })];
    let bottom = y(first) + PAD_BOTTOM;
    groups.forEach(function (g) {
      let cursor = -Infinity;
      g.slice().sort(function (a, b) { return b.s - a.s; }).forEach(function (it) {
        const want = Math.max(0, y(it.s) - it.el.offsetHeight / 2);   // card centred on its start dot
        const at = Math.max(want, cursor + GAP);
        it.el.style.top = at + "px";
        cursor = at + it.el.offsetHeight;
        bottom = Math.max(bottom, cursor + 8);
      });
    });
    body.style.height = bottom + "px";
  }
  layout();

  let lastW = root.clientWidth;
  if ("ResizeObserver" in window) {
    new ResizeObserver(function () {
      if (root.clientWidth !== lastW) { lastW = root.clientWidth; layout(); }
    }).observe(root);
  }
  narrow.addEventListener("change", layout);
  if (document.fonts && document.fonts.ready) document.fonts.ready.then(layout);
  if (document.fonts) document.fonts.addEventListener("loadingdone", layout);

  /* ---------- Grow the bars when the timeline scrolls into view ---------- */
  if ("IntersectionObserver" in window) {
    const io = new IntersectionObserver(function (es) {
      if (es[0].isIntersecting) { root.classList.add("is-in"); io.disconnect(); }
    }, { threshold: 0.15 });
    io.observe(root);
  } else {
    root.classList.add("is-in");
  }
})();
