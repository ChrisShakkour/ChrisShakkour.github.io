// boot.js: runs in <head> before first paint. Sets the .js flag, the light/dark theme,
// and the visual style (Paper / Blueprint / Silicon / Distill), and loads that style's fonts.
// A style can be previewed or shared with ?style=blueprint (it is then remembered).
// The default style is Silicon.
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
  var DEFAULT = "silicon";
  var valid = function (s) { return STYLES.some(function (x) { return x[0] === s; }); };

  function store(k, v) { try { localStorage.setItem(k, v); } catch (e) {} }
  function load(k) { try { return localStorage.getItem(k); } catch (e) { return null; } }

  function apply(s) {
    if (!valid(s)) s = DEFAULT;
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

  var params = null;
  try { params = new URLSearchParams(location.search); } catch (e) {}
  var tq = params && params.get("theme");
  if (tq === "light" || tq === "dark") store("theme", tq);

  var t = (tq === "light" || tq === "dark") ? tq : load("theme");
  if (t) d.setAttribute("data-theme", t);

  var q = params && params.get("style");
  if (q && valid(q)) store("style", q);
  apply((q && valid(q)) ? q : load("style"));

  window.SiteStyle = {
    list: STYLES,
    current: function () { return d.getAttribute("data-style") || DEFAULT; },
    set: function (s) { store("style", apply(s)); },
    // Hook for a style that should render dark when the visitor hasn't chosen (none currently).
    darkByDefault: function () { return false; }
  };

  // Pages opened straight from disk (file://) don't share browser storage, so the chosen
  // style and theme would reset on every page. There, carry them along in the link instead.
  if (location.protocol === "file:") {
    document.addEventListener("click", function (e) {
      var a = e.target.closest && e.target.closest("a[href]");
      if (!a) return;
      var h = a.getAttribute("href");
      if (!h || /^(#|[a-z]+:)/i.test(h) || h.indexOf("?") !== -1 || !/\.html(#|$)/.test(h)) return;
      var i = h.indexOf("#");
      var path = i === -1 ? h : h.slice(0, i), hash = i === -1 ? "" : h.slice(i);
      var qs = "?style=" + window.SiteStyle.current();
      var th = d.getAttribute("data-theme");
      if (th) qs += "&theme=" + th;
      a.setAttribute("href", path + qs + hash);
    }, true);
  }
})();
