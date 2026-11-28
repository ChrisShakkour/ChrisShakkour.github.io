// boot.js: runs in <head> before first paint. Sets the .js flag, the light/dark theme,
// and the visual style (Paper / Blueprint / Silicon / Distill), and loads that style's fonts.
// A style can be previewed or shared with ?style=blueprint (it is then remembered).
(function () {
  "use strict";
  var d = document.documentElement;
  d.classList.add("js");

  var STYLES = [
    ["paper", "Paper"],
    ["blueprint", "Blueprint"],
    ["silicon", "Silicon"],
    ["distill", "Distill"]
  ];
  // Paper's fonts are linked in every page; the others load on demand.
  var FONTS = {
    blueprint: "family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans:ital,wght@0,400;0,500;0,600;1,400",
    silicon: "family=Space+Grotesk:wght@400;500;600",
    distill: "family=Inter:wght@400;500;600"
  };
  var valid = function (s) { return STYLES.some(function (x) { return x[0] === s; }); };

  function store(k, v) { try { localStorage.setItem(k, v); } catch (e) {} }
  function load(k) { try { return localStorage.getItem(k); } catch (e) { return null; } }

  function apply(s) {
    if (!valid(s)) s = "paper";
    d.setAttribute("data-style", s);
    if (FONTS[s] && !document.getElementById("font-" + s)) {
      var l = document.createElement("link");
      l.id = "font-" + s;
      l.rel = "stylesheet";
      l.href = "https://fonts.googleapis.com/css2?" + FONTS[s] + "&display=swap";
      document.head.appendChild(l);
    }
    return s;
  }

  var t = load("theme");
  if (t) d.setAttribute("data-theme", t);

  var q = null;
  try { q = new URLSearchParams(location.search).get("style"); } catch (e) {}
  if (q && valid(q)) store("style", q);
  apply((q && valid(q)) ? q : load("style"));

  window.SiteStyle = {
    list: STYLES,
    current: function () { return d.getAttribute("data-style") || "paper"; },
    set: function (s) { store("style", apply(s)); },
    // Silicon is dark-first: with no explicit choice it renders dark.
    darkByDefault: function () { return d.getAttribute("data-style") === "silicon"; }
  };
})();
