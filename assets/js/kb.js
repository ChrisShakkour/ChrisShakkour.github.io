// kb.js: the /kb page: graph view + note pane (rendered note, backlinks, local graph).
// Routing: #n=<note id>  (wikilinks inside notes are built as these links by build_kb.py)
(function () {
  "use strict";

  const pane = document.getElementById("kb-pane");
  const host = document.getElementById("kb-canvas");
  const KB = window.KB;

  if (!KB || !window.d3 || !window.KBGraph) {
    pane.innerHTML = '<p class="muted mono">The knowledge base could not load (JavaScript or network blocked).</p>';
    return;
  }

  const byId = new Map(KB.nodes.map((n) => [n.id, n]));
  const back = new Map(), nbrs = new Map();
  KB.nodes.forEach((n) => { back.set(n.id, new Set()); nbrs.set(n.id, new Set()); });
  KB.links.forEach((l) => {
    if (!byId.has(l.source) || !byId.has(l.target)) return;
    back.get(l.target).add(l.source);
    nbrs.get(l.source).add(l.target);
    nbrs.get(l.target).add(l.source);
  });

  // Graph-only data (private vault): titles and links only, no note text.
  const graphOnly = !!KB.graphOnly;

  const go = (id) => { location.hash = "n=" + encodeURIComponent(id); };
  const href = (id) => "#n=" + encodeURIComponent(id);
  const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);

  /* ---------- Global graph ---------- */
  const graph = KBGraph(host, KB, { onOpen: go });
  const count = document.querySelector(".kb-count");
  const showStats = () => {
    const s = graph.stats();
    count.textContent = s.nodes + " notes · " + s.links + " links";
  };
  showStats();

  /* ---------- Search ---------- */
  const search = document.getElementById("kb-search");
  if (graphOnly) search.placeholder = "Search notes…";
  let hits = [];
  search.addEventListener("input", () => {
    hits = graph.search(search.value);
    if (search.value.trim()) count.textContent = hits.length + (hits.length === 1 ? " match" : " matches");
    else showStats();
  });
  search.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && hits.length) go(hits[0]);
    if (e.key === "Escape") { search.value = ""; search.dispatchEvent(new Event("input")); }
  });
  addEventListener("keydown", (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") { e.preventDefault(); search.focus(); search.select(); }
  });

  /* ---------- Forces panel ---------- */
  const inputs = document.querySelectorAll(".kb-forces [data-f]");
  function syncInputs(values) {
    inputs.forEach((el) => {
      const v = values[el.dataset.f];
      if (el.type === "checkbox") el.checked = !!v; else el.value = v;
    });
  }
  syncInputs(KBGraph.defaults);
  inputs.forEach((el) => {
    el.addEventListener("input", () => {
      graph.setForces({ [el.dataset.f]: el.type === "checkbox" ? el.checked : Number(el.value) });
      if (el.type === "checkbox") showStats();
    });
  });
  document.querySelector("[data-reset]").addEventListener("click", () => {
    syncInputs(KBGraph.defaults);
    graph.setForces(Object.assign({}, KBGraph.defaults));
    showStats();
  });
  document.querySelector("[data-fit]").addEventListener("click", () => graph.fit());
  document.querySelector("[data-home]").addEventListener("click", (e) => {
    e.preventDefault();
    history.pushState(null, "", location.pathname);
    route();
  });

  /* ---------- Note pane ---------- */
  let local = null;

  function render(md, title) {
    const html = window.marked ? marked.parse(md, { gfm: true }) : "<pre>" + esc(md) + "</pre>";
    const clean = window.DOMPurify ? DOMPurify.sanitize(html) : esc(md);
    const wrap = document.createElement("div");
    wrap.className = "note-body";
    wrap.innerHTML = clean;

    // Drop a leading "# Title" that just repeats the note title (Obsidian's inline title)
    const first = wrap.firstElementChild;
    if (first && first.tagName === "H1" && first.textContent.trim().toLowerCase() === String(title).trim().toLowerCase()) first.remove();

    // Obsidian callouts:  > [!note] Title
    wrap.querySelectorAll("blockquote").forEach((bq) => {
      const p = bq.querySelector("p");
      const m = p && p.innerHTML.match(/^\[!(\w+)\][+-]?\s*([^<\n]*)(?:<br>|\n)?/);
      if (!m) return;
      p.innerHTML = p.innerHTML.slice(m[0].length);
      bq.classList.add("callout");
      const t = document.createElement("div");
      t.className = "callout-title";
      t.textContent = m[2].trim() || m[1];
      bq.prepend(t);
      if (!p.textContent.trim()) p.remove();
    });
    // External links open in a new tab
    wrap.querySelectorAll('a[href^="http"]').forEach((a) => { a.target = "_blank"; a.rel = "noopener"; });
    return wrap;
  }

  function list(ids) {
    const items = Array.from(ids)
      .map((id) => byId.get(id))
      .filter(Boolean)
      .sort((a, b) => a.title.localeCompare(b.title))
      .map((n) => '<li><a href="' + href(n.id) + '">' + esc(n.title) + "</a></li>");
    return items.length ? '<ul class="kb-list">' + items.join("") + "</ul>" : '<p class="muted">None yet.</p>';
  }

  function openNote(id) {
    const n = byId.get(id);
    pane.innerHTML =
      '<article class="note">' +
        '<p class="kicker">Note</p>' +
        "<h1>" + esc(n.title) + "</h1>" +
        (/^https:\/\//.test(n.url || "")
          ? '<p class="kb-paper"><a href="' + esc(n.url) + '" target="_blank" rel="noopener">Read the paper ↗</a>' +
            ' <span class="mono muted">' + esc(new URL(n.url).hostname.replace(/^www\./, "")) + "</span></p>"
          : "") +
        (n.tags && n.tags.length ? '<ul class="kb-tags">' + n.tags.map((t) => "<li>#" + esc(t) + "</li>").join("") + "</ul>" : "") +
        '<div data-body></div>' +
        (graphOnly
          ? '<p class="muted">The notes themselves are private; only titles and links are shown here.</p>' +
            '<section class="kb-sub"><h2>Linked notes</h2>' + list(nbrs.get(id)) + "</section>"
          : '<section class="kb-sub"><h2>Linked mentions</h2>' + list(back.get(id)) + "</section>") +
        '<section class="kb-sub"><h2>Local graph</h2><div class="kb-local"></div></section>' +
      "</article>";
    const slot = pane.querySelector("[data-body]");
    if (graphOnly) slot.remove(); else slot.replaceWith(render((KB.notes || {})[id] || "", n.title));

    // Local graph: this note + its neighbours
    if (local) local.destroy();
    const ids = new Set([id].concat(Array.from(nbrs.get(id))));
    local = KBGraph(pane.querySelector(".kb-local"), {
      nodes: KB.nodes.filter((x) => ids.has(x.id)),
      links: KB.links.filter((l) => ids.has(l.source) && ids.has(l.target)),
      colors: KB.colors   // keep the colour groups in the local graph
    }, { zoom: false, current: id, onOpen: go, maxScale: 1.4, forces: { textFade: 0.2, linkDistance: 55, repel: 180 } });

    graph.setCurrent(id);   // mark it, but leave the view where the reader put it (no auto-zoom)
    document.title = n.title + " · Knowledge Base";
    pane.scrollTop = 0;
    if (matchMedia("(max-width: 860px)").matches) pane.scrollIntoView({ behavior: "smooth", block: "start" });
  }

  function showIndex() {
    if (local) { local.destroy(); local = null; }
    graph.setCurrent(null);
    document.title = "Knowledge Base · Chris Shakkour";
    pane.innerHTML =
      '<article class="note">' +
        '<p class="kicker">Knowledge Base</p>' +
        "<h1>Notes</h1>" +
        '<div class="note-body"><p>' + (graphOnly
          ? "A map of my research notes on agentic AI for chip design: papers on LLMs for RTL, verification " +
            "and EDA, and the knowledge and retrieval methods they build on. Each node is a note and each edge a link. " +
            "The notes themselves are private. Click a node to see what it connects to."
          : "Placeholder: a public, linked notebook on agentic AI for chip design. " +
            "Each node is a note and each edge a link. Click a node, or pick a note below.") + "</p></div>" +
        '<p class="mono muted kb-meta">' + KB.nodes.length + " notes · updated " + esc(KB.generated || "") + "</p>" +
        '<section class="kb-sub"><h2>Index</h2>' + list(byId.keys()) + "</section>" +
      "</article>";
  }

  function route() {
    const m = location.hash.match(/^#n=(.+)$/);
    const id = m ? decodeURIComponent(m[1]) : null;
    if (id && byId.has(id)) openNote(id); else showIndex();
  }
  addEventListener("hashchange", route);
  route();
})();
