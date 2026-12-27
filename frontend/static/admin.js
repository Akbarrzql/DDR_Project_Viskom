// Panel admin: konfirmasi tindakan berisiko dan tombol salin tautan sekali tampil.
(function () {
  "use strict";
  document.addEventListener("submit", function (event) {
    var form = event.target.closest("form[data-confirm]");
    if (form && !window.confirm(form.dataset.confirm)) event.preventDefault();
  });
  document.addEventListener("click", async function (event) {
    var button = event.target.closest("[data-copy]");
    if (!button) return;
    var input = document.querySelector(button.dataset.copy);
    var status = document.querySelector("[data-copy-status]");
    input.select();
    try {
      await navigator.clipboard.writeText(input.value);
      if (status) status.textContent = "Tautan disalin.";
    } catch (error) {
      if (status) status.textContent = "Salin manual: tautan sudah terpilih, tekan Ctrl+C atau Cmd+C.";
    }
  });
})();

// Galeri: geser urutan tanpa memuat ulang halaman, supaya posisi gulir tetap di tempat.
// Tabel diganti dengan versi terbaru dari server; gambar yang sudah dimuat dipindahkan, tidak diunduh ulang.
// Bila gagal, form dikirim biasa (server mengarahkan kembali ke baris yang digeser).
document.addEventListener("submit", async event => {
  const form = event.target.closest("form[data-inplace]");
  const section = form && form.closest("[data-gallery]");
  if (!section || event.defaultPrevented) return;
  event.preventDefault();
  if (section.dataset.busy) return;
  section.dataset.busy = "1";
  const rowId = form.closest("tr").id;
  try {
    const response = await fetch(form.action, { method: "POST", body: new FormData(form), credentials: "same-origin" });
    if (!response.ok) throw new Error("HTTP " + response.status);
    const page = new DOMParser().parseFromString(await response.text(), "text/html");
    const fresh = page.querySelector("[data-gallery]");
    if (!fresh) throw new Error("bagian galeri tidak ditemukan");
    fresh.querySelectorAll("tr[id]").forEach(row => {
      const oldThumb = section.querySelector("#" + row.id + " .col-thumb");
      const newThumb = row.querySelector(".col-thumb");
      if (oldThumb && newThumb) newThumb.replaceWith(oldThumb);
    });
    // Simpan dan kembalikan posisi gulir: tanpa ini Chrome ikut menggulir mengikuti gambar yang dipindah (scroll anchoring).
    const scrollTop = window.scrollY;
    section.replaceWith(fresh);
    // Citra bisa berpindah ke halaman galeri lain: alamat ikut disesuaikan supaya muat ulang tetap di halaman itu.
    const shown = new URL(response.url).searchParams.get("halaman") || "1";
    history.replaceState(null, "", "/admin/galeri?halaman=" + shown);
    window.scrollTo({ top: scrollTop, behavior: "instant" });
    const row = document.getElementById(rowId);
    if (row) {
      const button = row.querySelector('form[data-focus="' + form.dataset.focus + '"] button:not(:disabled)')
        || row.querySelector("form[data-inplace] button:not(:disabled)");
      if (button) button.focus({ preventScroll: true });
      const box = row.getBoundingClientRect();
      if (box.top < 0 || box.bottom > window.innerHeight) row.scrollIntoView({ block: "nearest", behavior: "instant" });
      const status = document.querySelector("[data-gallery-status]");
      if (status) status.textContent = row.querySelector("strong").textContent + " sekarang di urutan " + row.dataset.position + ".";
    }
  } catch (error) {
    delete section.dataset.busy;
    form.submit();
  }
});

const side = document.querySelector("#admin-side");
const compact = matchMedia("(max-width: 850px)");
function layoutSide() {
  if (compact.matches || side.matches(":modal")) side.close(); // di desktop biarkan terbuka supaya tidak berkedip
  if (!compact.matches) side.setAttribute("open", "");
}
layoutSide();
compact.addEventListener("change", layoutSide);
document.querySelector('[aria-controls="admin-side"]').addEventListener("click", () => side.showModal());
side.querySelector("[data-close]").addEventListener("click", () => side.close());
side.addEventListener("click", event => {
  if (event.target === side && event.clientX > side.getBoundingClientRect().right) side.close();
});

// Kalender dashboard: titik menandai hari yang ada pembaruannya, klik tanggal untuk melihat rinciannya.
const calendar = document.querySelector(".calendar");
if (calendar) {
  const iso = value => [value.getFullYear(), String(value.getMonth() + 1).padStart(2, "0"), String(value.getDate()).padStart(2, "0")].join("-");
  const today = calendar.dataset.today;
  const month = new Date(today.slice(0, 7) + "-01T12:00:00");
  const dates = calendar.querySelector(".dates");
  const detail = calendar.querySelector(".day-detail");
  const months = new Map();
  let selected = today;

  function line(text, value, href) {
    const item = document.createElement("li");
    const row = document.createElement(href ? "a" : "div");
    if (href) row.href = href;
    const label = document.createElement("span");
    label.textContent = text;
    row.append(label);
    if (value !== undefined) {
      const amount = document.createElement("strong");
      amount.textContent = value;
      row.append(amount);
    }
    item.append(row);
    return item;
  }

  function showDay() {
    const title = document.createElement("h3");
    title.textContent = new Date(selected + "T12:00:00").toLocaleDateString("id-ID", { weekday: "long", day: "numeric", month: "long", year: "numeric" });
    const list = document.createElement("ul");
    const loaded = months.get(selected.slice(0, 7));
    if (!loaded || loaded.failed) {
      list.append(line(loaded ? "Data tanggal ini gagal dimuat. Muat ulang halaman." : "Memuat…"));
      detail.replaceChildren(title, list);
      return;
    }
    const day = loaded[selected];
    if (day) {
      if (day.detections) list.append(line("Deteksi publik", day.detections));
      if (day.events) list.append(line("Log audit", day.events, `/admin/audit?tanggal=${selected}`));
      if (day.failed_logins) list.append(line("Gagal masuk", day.failed_logins, `/admin/audit?kategori=login&tanggal=${selected}`));
      for (const post of day.posts) list.append(line(post.title, post.scheduled ? "Terjadwal" : "Terbit", `/admin/pembaruan/${post.id}`));
    }
    if (!list.children.length) list.append(line(selected > today ? "Belum ada pembaruan terjadwal." : "Tidak ada aktivitas."));
    detail.replaceChildren(title, list);
    if (selected >= today) {
      const add = document.createElement("a");
      add.className = "day-add";
      add.href = `/admin/pembaruan/baru?tanggal=${selected}`;
      add.textContent = selected === today ? "Tulis pembaruan" : "Jadwalkan pembaruan";
      detail.append(add);
    }
  }

  function drawMonth() {
    const key = iso(month).slice(0, 7);
    const data = months.get(key) || {};
    calendar.querySelector("h2").textContent = month.toLocaleDateString("id-ID", { month: "long", year: "numeric" });
    dates.replaceChildren();
    const last = new Date(month.getFullYear(), month.getMonth() + 1, 0).getDate();
    for (let number = 1; number <= last; number++) {
      const value = `${key}-${String(number).padStart(2, "0")}`;
      const day = data[value];
      const cell = document.createElement("button");
      cell.type = "button";
      cell.dataset.day = value;
      cell.textContent = number;
      cell.setAttribute("aria-pressed", String(value === selected));
      if (number === 1) cell.style.gridColumnStart = (month.getDay() + 6) % 7 + 1;
      if (value === today) cell.setAttribute("aria-current", "date");
      const post = Boolean(day && day.posts.length);
      cell.classList.toggle("has-post", post);
      cell.setAttribute("aria-label", new Date(value + "T12:00:00").toLocaleDateString("id-ID", { day: "numeric", month: "long" })
        + (post ? ", ada pembaruan" : ""));
      dates.append(cell);
    }
  }

  async function load() {
    const key = iso(month).slice(0, 7);
    drawMonth();
    showDay();
    if (months.has(key) && !months.get(key).failed) return;
    try {
      const response = await fetch(`/api/admin/calendar?month=${key}`, { credentials: "same-origin" });
      if (!response.ok) throw new Error("HTTP " + response.status);
      months.set(key, (await response.json()).days);
    } catch (error) {
      months.set(key, { failed: true });
    }
    if (iso(month).slice(0, 7) === key) drawMonth();
    if (selected.startsWith(key)) showDay();
  }

  dates.addEventListener("click", event => {
    const cell = event.target.closest("button");
    if (!cell) return;
    selected = cell.dataset.day;
    for (const other of dates.children) other.setAttribute("aria-pressed", String(other === cell));
    showDay();
  });
  calendar.querySelectorAll(".calendar-head button").forEach((button, index) => button.addEventListener("click", () => {
    month.setMonth(month.getMonth() + (index ? 1 : -1));
    // Pilihan ikut pindah bulan supaya rincian di bawah selalu milik tanggal yang terlihat.
    const key = iso(month).slice(0, 7);
    selected = today.startsWith(key) ? today : key + "-01";
    load();
  }));
  load();
  calendar.hidden = false;
}

// Panel kanan dashboard: tombol buka/tutup dan garis yang bisa digeser. Pilihan diingat di browser ini.
const overview = document.querySelector("#overview");
if (overview) {
  const MIN = 276, MAX = 520, CLOSE_AT = 200;
  const toggle = document.querySelector("#info-toggle");
  const handle = document.querySelector("#info-handle");
  const panel = document.querySelector("#admin-info");
  let chosen = parseInt(overview.style.getPropertyValue("--info"), 10) || null;

  const widthNow = () => Math.round(panel.getBoundingClientRect().width);
  function save() {
    try {
      localStorage.setItem("fundus-admin-info", JSON.stringify({ width: chosen, closed: overview.classList.contains("is-closed") }));
    } catch (error) { /* tidak tersimpan, panel tetap bisa dipakai */ }
  }
  function setClosed(closed) {
    overview.classList.toggle("is-closed", closed);
    toggle.setAttribute("aria-expanded", String(!closed));
    toggle.querySelector("span").textContent = closed ? "Buka panel" : "Tutup panel";
  }
  function setWidth(width) {
    chosen = Math.round(Math.min(MAX, Math.max(MIN, width)));
    overview.style.setProperty("--info", chosen + "px");
    handle.setAttribute("aria-valuenow", chosen);
  }
  setClosed(overview.classList.contains("is-closed"));
  handle.setAttribute("aria-valuenow", chosen || Math.min(MAX, Math.max(MIN, widthNow())));

  toggle.addEventListener("click", () => { setClosed(!overview.classList.contains("is-closed")); save(); });
  handle.addEventListener("pointerdown", event => {
    if (event.button !== 0) return;
    event.preventDefault();
    handle.setPointerCapture(event.pointerId);
    overview.classList.add("is-dragging");
    const right = overview.getBoundingClientRect().right;
    const before = widthNow();
    let wanted = before;
    const move = moved => { wanted = right - moved.clientX; setWidth(wanted); };
    const stop = ended => {
      handle.removeEventListener("pointermove", move);
      handle.removeEventListener("pointerup", stop);
      handle.removeEventListener("pointercancel", stop);
      overview.classList.remove("is-dragging");
      if (ended.type === "pointerup" && wanted < CLOSE_AT) { setWidth(before); setClosed(true); toggle.focus(); }
      save();
    };
    handle.addEventListener("pointermove", move);
    handle.addEventListener("pointerup", stop);
    handle.addEventListener("pointercancel", stop);
  });
  handle.addEventListener("keydown", event => {
    const step = { ArrowLeft: 24, ArrowRight: -24 }[event.key];
    if (!step) return;
    event.preventDefault();
    setWidth(widthNow() + step);
    save();
  });
}

// Form pembaruan: kalender yang selalu terbuka. Nilainya tetap disimpan di <input type="date"> asli.
const picker = document.querySelector(".date-picker");
if (picker) {
  const input = picker.querySelector("input");
  const card = picker.querySelector(".date-card");
  const days = card.querySelector(".date-days");
  const result = card.querySelector(".date-result");
  const form = picker.closest("form");
  const today = picker.dataset.today;
  const toDate = value => new Date(value + "T12:00:00");
  const toText = value => [value.getFullYear(), String(value.getMonth() + 1).padStart(2, "0"), String(value.getDate()).padStart(2, "0")].join("-");
  const label = value => toDate(value).toLocaleDateString("id-ID", { weekday: "long", day: "numeric", month: "long", year: "numeric" });
  const shift = (value, amount) => { const moved = toDate(value); moved.setDate(moved.getDate() + amount); return toText(moved); };
  const month = toDate((input.value || today).slice(0, 7) + "-01");

  function describe() {
    const value = input.value;
    // Form pemeliharaan tidak punya status terbit, yang ada jam mulai.
    if (!form.elements.status) {
      const clock = form.elements.start_time.value.replace(":", ".");
      result.textContent = value && clock ? `Mulai ${label(value)} pukul ${clock} WIB.` : "Pilih tanggal dan jam mulai.";
      return;
    }
    const draft = form.elements.status.value !== "published";
    result.classList.toggle("is-draft", draft);
    if (draft) result.textContent = value > today ? `Disimpan sebagai draf. Pilih status Terbit supaya tampil mulai ${label(value)}.` : "Disimpan sebagai draf, belum tampil ke siapa pun.";
    else if (value > today) result.textContent = `Terjadwal: tampil mulai ${label(value)}.`;
    else if (!value && picker.dataset.published) result.textContent = "Tanggal terbit sebelumnya tetap dipakai.";
    else if (value && value < today) result.textContent = `Tampil setelah disimpan, dengan tanggal ${label(value)}.`;
    else result.textContent = "Langsung tampil setelah disimpan.";
  }
  function draw() {
    const key = toText(month).slice(0, 7);
    card.querySelector(".date-head strong").textContent = month.toLocaleDateString("id-ID", { month: "long", year: "numeric" });
    days.replaceChildren();
    const last = new Date(month.getFullYear(), month.getMonth() + 1, 0).getDate();
    // Satu tanggal saja yang bisa dicapai dengan Tab; sisanya lewat tombol panah.
    const reachable = [input.value, today].find(value => value.startsWith(key)) || key + "-01";
    for (let number = 1; number <= last; number++) {
      const value = `${key}-${String(number).padStart(2, "0")}`;
      const cell = document.createElement("button");
      cell.type = "button";
      cell.dataset.value = value;
      cell.textContent = number;
      cell.tabIndex = value === reachable ? 0 : -1;
      cell.setAttribute("aria-label", label(value));
      cell.setAttribute("aria-pressed", String(value === input.value));
      if (value === today) cell.setAttribute("aria-current", "date");
      cell.classList.toggle("is-past", value < today);
      if (number === 1) cell.style.gridColumnStart = (month.getDay() + 6) % 7 + 1;
      days.append(cell);
    }
  }
  function show(value) { month.setFullYear(Number(value.slice(0, 4)), Number(value.slice(5, 7)) - 1, 1); draw(); }
  function choose(value) { input.value = value; show(value || today); describe(); }

  card.addEventListener("click", event => {
    const button = event.target.closest("button");
    if (!button) return;
    if (button.dataset.days) choose(shift(today, Number(button.dataset.days)));
    else if (button.dataset.step) { month.setMonth(month.getMonth() + Number(button.dataset.step)); draw(); }
    else {
      // Klik tanggal yang sama sekali lagi untuk mengosongkan.
      const value = button.dataset.value;
      if (value === input.value) { input.value = ""; draw(); describe(); }
      else choose(value);
      days.querySelector(`[data-value="${value}"]`).focus();
    }
  });
  days.addEventListener("keydown", event => {
    const step = { ArrowLeft: -1, ArrowRight: 1, ArrowUp: -7, ArrowDown: 7 }[event.key];
    if (!step) return;
    event.preventDefault();
    const target = shift(event.target.dataset.value, step);
    show(target);
    const cell = days.querySelector(`[data-value="${target}"]`);
    days.querySelectorAll('[tabindex="0"]').forEach(other => { other.tabIndex = -1; });
    cell.tabIndex = 0;
    cell.focus();
  });
  form.addEventListener("change", describe);
  draw();
  describe();
  input.hidden = true;
  card.hidden = false;
}
