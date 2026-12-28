// Pita pemeliharaan ikut berubah tanpa muat ulang, dan halaman pemeliharaan terbuka sendiri saat selesai.
// Tidak dipasang untuk admin: permintaan berkala akan membuat sesi admin tidak pernah dianggap diam.
(function () {
  "use strict";
  const closed = document.querySelector("[data-closed]");
  const bar = document.querySelector("#service-notice");
  async function check() {
    if (document.hidden) return;
    try {
      const response = await fetch("/api/public/notice" + (closed ? "?area=" + closed.dataset.closed : ""), { credentials: "same-origin" });
      if (!response.ok) return;
      const notice = await response.json();
      if (closed) {
        if (notice.state !== "active") location.reload();
      } else if (bar && bar.textContent !== notice.text) {
        bar.textContent = notice.text;
        bar.hidden = !notice.text;
      }
    } catch (error) { /* server sedang tidak terjangkau: coba lagi nanti */ }
  }
  setInterval(check, 30000);
  document.addEventListener("visibilitychange", check);
})();
