// agent-demo.js: a prompt is typed into a chat box, then an "agent" streams code back token by token.
// Markup (the static HTML is the no-JS / screen-reader version and the source of the text):
//   <figure class="agent-demo"> ... <p class="ad-src-prompt">…</p> <pre class="ad-src-code">…</pre> ... </figure>
// Edit the prompt or code in the HTML; this script reads them from there.
// Plays when scrolled into view, loops while visible, and shows the finished state under reduced motion.
(function () {
  "use strict";

  const KEYWORDS = new Set(["always_ff", "always_comb", "always", "posedge", "negedge", "or", "begin", "end",
    "if", "else", "logic", "assign", "module", "endmodule", "input", "output", "parameter", "localparam", "int"]);
  const TOKEN_RE = /\s+|[A-Za-z_]\w*|\d*'[bdhoBDHO]?[0-9a-fA-FxXzZ_]*|\d+|<=|==|!=|>=|\/\/[^\n]*|[^\s\w]/g;

  function cls(tok) {
    if (/^\s/.test(tok)) return null;
    if (tok.startsWith("//")) return "ad-com";
    if (KEYWORDS.has(tok)) return "ad-kw";
    if (/^\d|^'/.test(tok)) return "ad-num";
    if (/^[A-Za-z_]/.test(tok)) return "ad-id";
    return "ad-op";
  }

  function rand(a, b) { return a + Math.random() * (b - a); }

  document.querySelectorAll(".agent-demo").forEach(function (fig) {
    const promptText = fig.querySelector(".ad-src-prompt").textContent.trim();
    const codeText = fig.querySelector(".ad-src-code").textContent.replace(/^\n+|\s+$/g, "");
    const tokens = codeText.match(TOKEN_RE) || [];

    // Build the animated window; the static source stays for screen readers / no-JS (hidden visually).
    fig.querySelector(".ad-src").classList.add("sr-only");
    const win = document.createElement("div");
    win.className = "ad-window";
    win.setAttribute("aria-hidden", "true");
    win.innerHTML =
      '<div class="ad-head"><span class="ad-mark"></span>agent</div>' +
      '<div class="ad-chat">' +
        '<div class="ad-msg ad-user"><span class="ad-who">You</span><p class="ad-said"></p></div>' +
        '<div class="ad-msg ad-agent"><span class="ad-who">Agent <span class="ad-status"></span></span>' +
          '<pre class="ad-code"><code></code></pre></div>' +
      '</div>' +
      '<div class="ad-input"><span class="ad-field"><span class="ad-typed"></span><span class="ad-caret"></span></span>' +
        '<span class="ad-send"><svg viewBox="0 0 16 16"><path d="M8 13V3M3.5 7.5L8 3l4.5 4.5"/></svg></span></div>';
    fig.appendChild(win);

    const user = win.querySelector(".ad-user"), said = win.querySelector(".ad-said");
    const agent = win.querySelector(".ad-agent"), status = win.querySelector(".ad-status");
    const code = win.querySelector(".ad-code code"), typed = win.querySelector(".ad-typed");
    const send = win.querySelector(".ad-send"), input = win.querySelector(".ad-input");

    function addToken(tok) {
      const c = cls(tok);
      if (!c) { code.appendChild(document.createTextNode(tok)); return; }
      const s = document.createElement("span");
      s.className = c; s.textContent = tok;
      code.appendChild(s);
    }
    function finished() {
      said.textContent = promptText;
      code.textContent = "";
      tokens.forEach(addToken);
      user.classList.add("is-on"); agent.classList.add("is-on");
      typed.textContent = ""; input.classList.remove("is-typing");
      status.textContent = "· done";
      win.classList.remove("is-streaming");
    }
    function reset() {
      said.textContent = ""; code.textContent = ""; typed.textContent = ""; status.textContent = "";
      user.classList.remove("is-on"); agent.classList.remove("is-on");
      win.classList.remove("is-streaming", "is-thinking", "is-fading"); send.classList.remove("is-hot");
      input.classList.remove("is-typing");
    }

    // Reserve the finished height so the page never jumps while the code streams in.
    function reserve() {
      const chat = win.querySelector(".ad-chat");
      chat.style.minHeight = "";
      const keep = [said.textContent, code.innerHTML, user.className, agent.className, status.textContent];
      finished();
      chat.style.minHeight = chat.offsetHeight + "px";
      said.textContent = keep[0]; code.innerHTML = keep[1]; user.className = keep[2];
      agent.className = keep[3]; status.textContent = keep[4];
    }
    reserve();
    if (document.fonts && document.fonts.ready) document.fonts.ready.then(reserve);
    let lastW = win.clientWidth;
    if ("ResizeObserver" in window) {
      new ResizeObserver(function () { if (win.clientWidth !== lastW) { lastW = win.clientWidth; reserve(); } }).observe(win);
    }

    if (matchMedia("(prefers-reduced-motion: reduce)").matches || !("IntersectionObserver" in window)) {
      finished();
      return;
    }

    // ---- Timeline: one async run, cancelled when the figure leaves the screen ----
    let run = 0, visible = false;
    const wait = function (ms, id) {
      return new Promise(function (res, rej) { setTimeout(function () { id === run ? res() : rej(); }, ms); });
    };

    async function play(id) {
      reset();
      await wait(600, id);
      input.classList.add("is-typing");
      for (let i = 0; i < promptText.length; i++) {
        typed.textContent = promptText.slice(0, i + 1);
        const ch = promptText[i];
        await wait(ch === " " ? rand(40, 110) : rand(28, 75), id);
      }
      await wait(450, id);
      send.classList.add("is-hot");
      await wait(220, id);
      send.classList.remove("is-hot");
      typed.textContent = ""; input.classList.remove("is-typing");
      said.textContent = promptText; user.classList.add("is-on");
      await wait(350, id);
      agent.classList.add("is-on"); status.textContent = "· thinking"; win.classList.add("is-thinking");
      await wait(1300, id);
      win.classList.remove("is-thinking"); status.textContent = "· writing"; win.classList.add("is-streaming");
      let i = 0;
      while (i < tokens.length) {
        const n = 1 + Math.floor(Math.random() * 2);   // models emit uneven chunks
        for (let k = 0; k < n && i < tokens.length; k++) addToken(tokens[i++]);
        await wait(rand(45, 110), id);
      }
      win.classList.remove("is-streaming"); status.textContent = "· done";
      await wait(6000, id);
      win.classList.add("is-fading");
      await wait(500, id);
      return play(id);
    }

    new IntersectionObserver(function (es) {
      const v = es[0].isIntersecting;
      if (v === visible) return;
      visible = v;
      run++;
      if (v) play(run).catch(function () {});
    }, { threshold: 0.35 }).observe(win);
  });
})();
