// Swaps the theme stylesheet and remembers your choice in this browser.
(function () {
  const link = document.getElementById("theme-css");
  const select = document.getElementById("theme-select");

  function apply(name) {
    link.href = "css/themes/" + name + ".css";
    select.value = name;
    try { localStorage.setItem("theme", name); } catch (e) {}
  }

  let saved = null;
  try { saved = localStorage.getItem("theme"); } catch (e) {}
  if (saved) apply(saved);

  select.addEventListener("change", (e) => apply(e.target.value));

  document.getElementById("year").textContent = new Date().getFullYear();
})();
