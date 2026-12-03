// main.js: theme toggle, scroll reveals, section highlighting, reading progress.
(function () {
  "use strict";
  const root = document.documentElement;

  /* ---------- Theme toggle (light / dark), remembered per browser ---------- */
  const toggle = document.querySelector(".theme-toggle");
  function currentTheme() {
    const set = root.getAttribute("data-theme");
    if (set) return set;
    if (window.SiteStyle && SiteStyle.darkByDefault()) return "dark";
    return matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
  }
  // Shows the theme you would switch TO: a moon in light mode, a sun in dark mode.
  const MOON = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M20.5 14.2A8.5 8.5 0 0 1 9.8 3.5a8.5 8.5 0 1 0 10.7 10.7z"/></svg>';
  const SUN = '<svg viewBox="0 0 24 24" aria-hidden="true"><circle cx="12" cy="12" r="4.2"/>' +
    '<path d="M12 2.5v2.2M12 19.3v2.2M2.5 12h2.2M19.3 12h2.2M5.3 5.3l1.6 1.6M17.1 17.1l1.6 1.6M5.3 18.7l1.6-1.6M17.1 6.9l1.6-1.6"/></svg>';
  function label() {
    if (!toggle) return;
    const next = currentTheme() === "dark" ? "light" : "dark";
    toggle.innerHTML = next === "dark" ? MOON : SUN;
    toggle.setAttribute("aria-label", "Switch to " + next + " theme");
    toggle.title = "Switch to " + next + " theme";
  }
  if (toggle) {
    label();
    toggle.addEventListener("click", function () {
      const next = currentTheme() === "dark" ? "light" : "dark";
      root.setAttribute("data-theme", next);
      try { localStorage.setItem("theme", next); } catch (e) {}
      label();
    });
  }

  /* ---------- Style switcher (Paper / Blueprint / Silicon / Distill) ---------- */
  const pick = document.querySelector(".style-select");
  if (pick && window.SiteStyle) {
    SiteStyle.list.forEach(function (x) { pick.add(new Option(x[1], x[0])); });
    pick.value = SiteStyle.current();
    pick.hidden = SiteStyle.list.length < 2;
    pick.addEventListener("change", function () { SiteStyle.set(pick.value); label(); });
  }

  /* ---------- Scroll reveals ---------- */
  const reveal = document.querySelectorAll("[data-reveal]");
  if ("IntersectionObserver" in window) {
    const io = new IntersectionObserver(function (entries) {
      entries.forEach(function (e) {
        if (e.isIntersecting) { e.target.classList.add("is-visible"); io.unobserve(e.target); }
      });
    }, { rootMargin: "0px 0px -8% 0px", threshold: 0.08 });
    reveal.forEach(function (el) { io.observe(el); });
  } else {
    reveal.forEach(function (el) { el.classList.add("is-visible"); });
  }

  /* ---------- Highlight the nav item for the section in view ---------- */
  const navLinks = Array.from(document.querySelectorAll('.site-nav a[href^="#"]'));
  const sections = navLinks.map(function (a) { return document.querySelector(a.getAttribute("href")); }).filter(Boolean);
  if (sections.length && "IntersectionObserver" in window) {
    const spy = new IntersectionObserver(function (entries) {
      entries.forEach(function (e) {
        if (!e.isIntersecting) return;
        navLinks.forEach(function (a) {
          a.setAttribute("aria-current", a.getAttribute("href") === "#" + e.target.id ? "true" : "false");
        });
      });
    }, { rootMargin: "-45% 0px -50% 0px" });
    sections.forEach(function (s) { spy.observe(s); });
  }

  /* ---------- Reading progress bar (pages that include .progress) ---------- */
  const bar = document.querySelector(".progress");
  if (bar) {
    let ticking = false;
    function update() {
      const max = document.documentElement.scrollHeight - innerHeight;
      bar.style.transform = "scaleX(" + (max > 0 ? Math.min(1, scrollY / max) : 0) + ")";
      ticking = false;
    }
    addEventListener("scroll", function () {
      if (!ticking) { requestAnimationFrame(update); ticking = true; }
    }, { passive: true });
    update();
  }

  /* ---------- Copy buttons: <button data-copy="elementId"> ---------- */
  document.querySelectorAll("[data-copy]").forEach(function (btn) {
    btn.addEventListener("click", function () {
      const el = document.getElementById(btn.dataset.copy);
      if (!el) return;
      const text = el.textContent.replace(/\s+/g, " ").trim();
      const done = function () {
        btn.textContent = "Copied";
        setTimeout(function () { btn.textContent = "Copy"; }, 1600);
      };
      if (navigator.clipboard && window.isSecureContext) {
        navigator.clipboard.writeText(text).then(done, function () {});
      } else {   // fallback (file:// or old browsers): select the text so Ctrl+C works
        const r = document.createRange(); r.selectNodeContents(el);
        const sel = getSelection(); sel.removeAllRanges(); sel.addRange(r);
        try { if (document.execCommand("copy")) done(); } catch (e) {}
      }
    });
  });

  /* ---------- Footer year ---------- */
  const y = document.getElementById("year");
  if (y) y.textContent = new Date().getFullYear();

  /* ---------- Site-wide page views (GoatCounter); stays hidden if unavailable ---------- */
  const views = document.getElementById("views");
  if (views && window.fetch && location.protocol === "https:") {
    fetch("https://chrisshakkour.goatcounter.com/counter/TOTAL.json")
      .then(function (r) { return r.ok ? r.json() : null; })
      .then(function (d) {
        if (!d || d.count == null) return;
        views.textContent = String(d.count).replace(/[\s  ]/g, ",");
        views.parentElement.hidden = false;
      })
      .catch(function () {});
  }
})();
