/* Applies the saved theme before first paint (external file so CSP can forbid inline scripts). */
(function () {
  try {
    var t = localStorage.getItem("aurora.theme");
    if (t === "light" || t === "dark") document.documentElement.setAttribute("data-theme", t);
  } catch (e) { /* storage unavailable: follow the OS preference */ }
})();
