// llms.js: pillar switch, model table and search (data from llms/data.js). Rows with a `page` link to it.
(function () {
  "use strict";
  const D = window.LLM_DATA;
  if (!D) return;
  const $ = function (id) { return document.getElementById(id); };
  const plain = function (s) { return s.replace(/<[^>]+>/g, " "); };

  // Token strips: "x" filled, "." empty, "|" block edge; the digits set the fill order.
  const STRIPS = {
    ar: ["xxxxxx....", "0123456789"],
    diffusion: ["x.x..x.x.x", "2050040103"],
    block: ["xxx|x.x|...", "010 4050000"]
  };
  function strip(id) {
    const s = STRIPS[id];
    return Array.from(s[0]).map(function (c, i) {
      if (c === "|") return "<b></b>";
      return c === "x" ? '<i class="on" style="--t:' + (+s[1][i] || 0) + '"></i>' : "<i></i>";
    }).join("");
  }

  let pillar, group;

  $("pillars").innerHTML = D.pillars.map(function (p, i) {
    return '<button type="button" class="ll-pillar p-' + p.id + '" data-id="' + p.id + '">' +
      '<span class="ll-num">0' + (i + 1) + '</span><span class="ll-name">' + p.name + '</span>' +
      '<span class="ll-toks" aria-hidden="true">' + strip(p.id) + '</span>' +
      '<span class="ll-desc">' + p.desc + '</span><span class="ll-count">' + p.rows.length + ' entries</span></button>';
  }).join("");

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
