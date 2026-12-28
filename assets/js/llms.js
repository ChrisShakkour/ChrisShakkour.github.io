// llms.js: pillar switch, model table and search (data from llms/data.js). Rows with a `page` link to it.
(function () {
  "use strict";
  const D = window.LLM_DATA;
  if (!D) return;
  const $ = function (id) { return document.getElementById(id); };
  const plain = function (s) { return s.replace(/<[^>]+>/g, " "); };

  // Token strips: the number in each square is the step that generates it, "." stays empty
  // and "|" is a block edge. With motion off, the finished strip is shown.
  const STRIPS = {
    ar:        "012345678",
    diffusion: "031402314",   // two scattered tokens per step
    block:     "010|232|454"
  };
  const CYCLE = 5000;    // ms: fill, hold the finished strip, clear everything together
  function strip(id) {
    return Array.from(STRIPS[id]).map(function (c) {
      if (c === "|") return "<b></b>";
      return c === "." ? "<i></i>" : '<i class="on" data-step="' + c + '"></i>';
    }).join("");
  }
  const squaresAll = function (card) { return card.querySelectorAll(".ll-toks i"); };
  // A generated token is kept until the whole strip is done.
  function animate() {
    if (!Element.prototype.animate || matchMedia("(prefers-reduced-motion: reduce)").matches) return;
    document.querySelectorAll(".ll-col").forEach(function (card) {
      const squares = card.querySelectorAll(".ll-toks i[data-step]");
      const steps = 1 + Math.max.apply(null, Array.from(squares, function (i) { return +i.dataset.step; }));
      squares.forEach(function (sq) {
        const at = 0.04 + (+sq.dataset.step / steps) * 0.72;
        const empty = "var(--fill-2)", full = "var(--c)";
        sq.animate([
          { background: empty, offset: 0 }, { background: empty, offset: at },
          { background: full, offset: at + 0.02 }, { background: full, offset: 0.94 },
          { background: empty, offset: 0.97 }, { background: empty, offset: 1 }
        ], { duration: CYCLE, iterations: Infinity });
      });
      // the token's row of the mask lights up while the token is filled
      Array.from(squaresAll(card)).forEach(function (sq, r) {
        const cells = card.querySelectorAll('.ll-row[data-row="' + r + '"] i.on');
        if (sq.dataset.step === undefined) {   // never generated in the strip: stays faint
          cells.forEach(function (cell) { cell.style.opacity = 0.25; });
          return;
        }
        const at = 0.04 + (+sq.dataset.step / steps) * 0.72;
        cells.forEach(function (cell) {
          cell.animate([
            { opacity: 0.25, offset: 0 }, { opacity: 0.25, offset: at },
            { opacity: 1, offset: at + 0.02 }, { opacity: 1, offset: 0.94 },
            { opacity: 0.25, offset: 0.97 }, { opacity: 0.25, offset: 1 }
          ], { duration: CYCLE, iterations: Infinity });
        });
      });
    });
  }

  // Attention masks, one square per token of the strip: row = a token, filled = what it can see.
  const MASKS = {
    ar:        { label: "Causal",        size: 9,  block: 0, sees: function (r) { return r + 1; } },
    diffusion: { label: "Bidirectional", size: 9,  block: 0, sees: function () { return 9; } },
    block:     { label: "Block-causal",  size: 9,  block: 3, sees: function (r) { return 3 * (Math.floor(r / 3) + 1); } }
  };
  function mask(id) {
    const m = MASKS[id];
    const edge = function (i) { return m.block && i % m.block === m.block - 1 && i < m.size - 1; };
    let rows = "";
    for (let r = 0; r < m.size; r++) {
      let cells = "";
      for (let c = 0; c < m.size; c++) {
        cells += "<i class=\"" + (c < m.sees(r) ? "on" : "off") + (edge(c) ? " edge" : "") + "\"></i>";
      }
      rows += '<div class="ll-row' + (edge(r) ? " edge" : "") + '" data-row="' + r + '">' + cells + "</div>";
    }
    return '<figure class="ll-mask" data-id="' + id + '"><div class="ll-grid" role="img" aria-label="' + m.label +
      ' attention mask">' + rows + "</div><figcaption>" + m.label + " mask</figcaption></figure>";
  }

  let pillar, group;

  $("pillars").innerHTML = D.pillars.map(function (p, i) {
    return '<div class="ll-col p-' + p.id + '"><button type="button" class="ll-pillar" data-id="' + p.id + '">' +
      '<span class="ll-num">0' + (i + 1) + '</span><span class="ll-name">' + p.name + '</span>' +
      '<span class="ll-toks" aria-hidden="true">' + strip(p.id) + '</span>' +
      '<span class="ll-desc">' + p.desc + '</span><span class="ll-count">' + p.rows.length + ' entries</span></button>' + mask(p.id) + "</div>";
  }).join("");

  animate();

  // Pointing at (or tapping) a mask row says what that token sees.
  function explain(e) {
    const fig = e.target.closest(".ll-mask");
    if (!fig) return;
    const row = e.type === "pointerleave" ? null : e.target.closest(".ll-row");
    const m = MASKS[fig.dataset.id];
    fig.querySelectorAll(".ll-row").forEach(function (x) { x.classList.toggle("hl", x === row); });
    const r = row ? +row.dataset.row : 0;
    fig.querySelector("figcaption").textContent =
      row ? "Token " + (r + 1) + " sees tokens 1–" + m.sees(r) : m.label + " mask";
  }
  document.querySelectorAll(".ll-mask").forEach(function (fig) {
    ["pointerover", "click", "pointerleave"].forEach(function (type) { fig.addEventListener(type, explain); });
  });

  function press(box, attr, value) {
    box.querySelectorAll("button").forEach(function (b) {
      b.setAttribute("aria-pressed", String(b.dataset[attr] === value));
    });
  }

  // A search looks through every group of the current pillar.
  function table() {
    const q = $("search").value.trim().toLowerCase();
    const rows = pillar.rows.filter(function (r) {
      return q ? plain([r.name, r.org, r.size, r.base, r.idea].join(" ")).toLowerCase().indexOf(q) !== -1
               : r.group === group;
    });
    const based = pillar.id !== "ar";
    $("models").innerHTML = "<thead><tr><th>Model</th><th>Size</th>" + (based ? "<th>Based on</th>" : "") +
      "<th>Key idea</th><th>Paper</th><th>Code</th></tr></thead><tbody>" + rows.map(function (r) {
        const name = r.page ? '<a class="ll-model" href="' + r.page + '"><strong>' + r.name + "</strong> →</a>"
                            : "<strong>" + r.name + "</strong>";
        return "<tr><td>" + name + "<small>" + r.org + "</small>" +
          '</td><td data-label="Size">' + r.size + "</td>" +
          (based ? '<td data-label="Based on">' + r.base + "</td>" : "") +
          "<td>" + r.idea + '</td><td data-label="Paper">' + r.paper + '</td><td data-label="Code">' + r.code + "</td></tr>";
      }).join("") + "</tbody>";
    $("empty").hidden = rows.length > 0;
    press($("tabs"), "group", q ? "" : group);
  }

  function select(id) {
    pillar = D.pillars.find(function (p) { return p.id === id; }) || D.pillars[0];
    group = (pillar.rows.find(function (r) { return r.page; }) || {}).group || pillar.groups[0];
    $("search").value = "";
    $("tabs").innerHTML = pillar.groups.map(function (g) {
      return '<button type="button" data-group="' + g + '">' + g + "</button>";
    }).join("");
    press($("pillars"), "id", pillar.id);
    table();
  }

  $("pillars").addEventListener("click", function (e) {
    const b = e.target.closest("button");
    if (!b) return;
    select(b.dataset.id);
    history.replaceState(null, "", "#" + b.dataset.id);
  });
  $("tabs").addEventListener("click", function (e) {
    const b = e.target.closest("button");
    if (!b) return;
    group = b.dataset.group;
    $("search").value = "";
    table();
  });
  $("search").addEventListener("input", table);
  addEventListener("hashchange", function () { select(location.hash.slice(1)); });
  select(location.hash.slice(1));
})();
