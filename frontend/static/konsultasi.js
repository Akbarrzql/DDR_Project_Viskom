// Konsultasi antar dokter: angka di menu samping, jawaban permintaan, formulir, dan ruang percakapan.
(() => {
  "use strict";
  const $ = (selector, root = document) => root.querySelector(selector);

  async function call(url, body) {
    const response = await fetch(url, body === undefined ? { cache: "no-store" } : {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
    const result = response.status === 204 ? null : await response.json().catch(() => ({}));
    if (!response.ok) {
      const text = response.status === 401 ? "Sesi Anda berakhir. Masuk lagi untuk melanjutkan."
        : typeof result?.detail === "string" ? result.detail : "Permintaan gagal. Coba lagi.";
      throw Object.assign(new Error(text), { status: response.status });
    }
    return result;
  }
  const explain = problem => problem instanceof TypeError ? "Server tidak bisa dihubungi. Coba lagi." : problem.message;

  // Satu pengiriman pada satu waktu; galatnya tampil di formulir itu sendiri.
  function onSubmit(form, error, run) {
    let busy = false;
    form.addEventListener("submit", async event => {
      event.preventDefault();
      if (busy) return;
      busy = true;
      error.textContent = "";
      const button = $("[type=submit]", form);
      button.disabled = true;
      try {
        await run();
      } catch (problem) {
        error.textContent = explain(problem);
      } finally {
        busy = button.disabled = false;
      }
    });
  }

  // Dipanggil berulang selama tab terlihat. Berhenti bila `run` mengembalikan false.
  function every(seconds, run) {
    let timer;
    const loop = async () => {
      clearTimeout(timer);
      if (document.hidden) return;
      if (await run() !== false) timer = setTimeout(loop, seconds * 1000);
    };
    document.addEventListener("visibilitychange", () => { if (!document.hidden) loop(); });
    timer = setTimeout(loop, seconds * 1000);
    return loop;
  }

  // --- Angka pesan baru di menu samping ---
  const badge = $("[data-consult-badge]");
  async function updateBadge() {
    try {
      const { count } = await call("/api/consultations/unread");
      badge.textContent = count > 99 ? "99+" : count;
      badge.hidden = !count;
      badge.setAttribute("aria-label", `${count} pesan baru`);
    } catch (problem) {
      return problem.status !== 401;
    }
  }
  if (badge) every(30, updateBadge);

  // --- Pilih dokter: hasil berganti saat mengetik atau pindah halaman, tanpa memuat ulang ---
  const peerForm = $(".peer-search");
  if (peerForm) {
    const input = $("input[type=search]", peerForm), clear = $(".peer-clear", peerForm);
    const results = $("#peer-results"), total = $("#peer-count");
    let timer, request, shown = input.value.trim();
    const showClear = () => { clear.hidden = !input.value; };

    async function load(url) {
      clearTimeout(timer);
      request?.abort();
      const mine = request = new AbortController();
      results.setAttribute("aria-busy", "true");
      try {
        const response = await fetch(url, { signal: mine.signal, cache: "no-store" });
        const page = new DOMParser().parseFromString(await response.text(), "text/html");
        const fresh = page.getElementById("peer-results");
        if (mine !== request) return false;
        if (!response.ok || !fresh) throw new Error("halaman lain");
        results.replaceChildren(...fresh.childNodes);
        total.textContent = page.getElementById("peer-count").textContent;
        history.replaceState(null, "", url);
        return true;
      } catch (problem) {
        // Sesi berakhir atau server terputus: buka alamatnya secara biasa supaya sebabnya terlihat.
        if (mine === request && problem.name !== "AbortError") location.assign(url);
        return false;
      } finally {
        if (mine === request) results.removeAttribute("aria-busy");
      }
    }
    function search() {
      clearTimeout(timer);
      const text = input.value.trim();
      if (text === shown) return;
      shown = text;
      const url = new URL(location.href);
      url.hash = "";
      url.searchParams.delete("hal_dokter");
      if (text) url.searchParams.set("q", text); else url.searchParams.delete("q");
      load(url.href);
    }
    input.addEventListener("input", () => { showClear(); clearTimeout(timer); timer = setTimeout(search, 250); });
    peerForm.addEventListener("submit", event => { event.preventDefault(); search(); });
    clear.addEventListener("click", () => { input.value = ""; showClear(); search(); input.focus(); });
    results.addEventListener("click", async event => {
      const link = event.target.closest(".pager-link[href], .history-empty a");
      if (!link || event.metaKey || event.ctrlKey || event.shiftKey) return;
      event.preventDefault();
      const all = !link.matches(".pager-link");
      if (all) { input.value = shown = ""; showClear(); }
      if (!await load(link.href)) return;
      if (all) return input.focus();
      $(".pager-link.is-current", results)?.setAttribute("tabindex", "-1");
      $(".pager-link.is-current", results)?.focus({ preventScroll: true });
      const top = $("#pilih-dokter");
      if (top.getBoundingClientRect().top < 0) top.scrollIntoView({ block: "start" });
    });
    showClear();
  }

  // --- Terima atau tolak permintaan ---
  document.addEventListener("click", async event => {
    const button = event.target.closest("[data-answer]");
    if (!button) return;
    const accept = button.dataset.accept === "1";
    const box = button.parentElement, card = button.closest(".consult-request");
    const error = card ? $(".dialog-error", card) : $("#room-error");
    for (const item of box.querySelectorAll("button")) item.disabled = true;
    error.textContent = "";
    try {
      const { url } = await call(`/api/consultations/${button.dataset.answer}/answer`, { accept });
      window.location.assign(accept ? url : "/dokter/konsultasi");
    } catch (problem) {
      error.textContent = explain(problem);
      for (const item of box.querySelectorAll("button")) item.disabled = false;
    }
  });

  // --- Pemilih foto: enam foto terbaru, atau hasil pencarian ---
  function photoPicker(root, onPick) {
    const options = $("[data-photo-options]", root), note = $("[data-photo-note]", root), search = $("[data-photo-search]", root);
    let chosen = null, turn = 0, timer;
    const pick = photo => { chosen = photo; onPick?.(photo); };
    function draw(photos) {
      options.replaceChildren(...photos.map(photo => {
        const label = document.createElement("label"), input = document.createElement("input");
        const image = document.createElement("img"), text = document.createElement("span");
        const name = document.createElement("strong"), detail = document.createElement("span");
        label.className = "photo-option";
        Object.assign(input, { type: "radio", name: "consult-photo", value: photo.case_id, checked: chosen?.case_id === photo.case_id });
        input.addEventListener("change", () => pick(photo));
        Object.assign(image, { src: photo.thumb_url, alt: "", loading: "lazy" });
        name.textContent = photo.name;
        detail.textContent = `${photo.eye}\n${photo.date}`;
        text.append(name, detail);
        label.append(input, image, text);
        return label;
      }));
    }
    async function find() {
      const current = ++turn, query = search.value.trim();
      try {
        const photos = await call(`/api/consultations/shareable?q=${encodeURIComponent(query)}`);
        if (current !== turn) return;
        draw(photos);
        note.textContent = photos.length ? (photos.length === 6 ? "Menampilkan 6 foto terbaru. Cari nama pasien untuk foto lain." : "")
          : query ? "Tidak ada foto yang cocok." : "Belum ada foto yang bisa dibagikan.";
      } catch (problem) {
        if (current === turn) note.textContent = explain(problem);
      }
    }
    search.addEventListener("input", () => { clearTimeout(timer); timer = setTimeout(find, 250); });
    search.addEventListener("keydown", event => { if (event.key === "Enter") event.preventDefault(); });
    const first = JSON.parse($("[data-photo-data]", root).textContent);
    chosen = first.find(photo => photo.case_id === root.dataset.selected) || null;
    draw(first);
    if (first.length === 6) note.textContent = "Menampilkan 6 foto terbaru. Cari nama pasien untuk foto lain.";
    return {
      get chosen() { return chosen; },
      reset() { chosen = null; search.value = ""; return find(); },
    };
  }

  // --- Minta pendapat ---
  const consultForm = $("#consult-form");
  if (consultForm) {
    const question = $("#question"), hide = $("#hide-name"), DRAFT = "consult-draft";
    const image = $("#share-image");
    // Pertanyaan tidak hilang saat dokter tujuannya diganti.
    question.value = sessionStorage.getItem(DRAFT) || "";
    sessionStorage.removeItem(DRAFT);
    $("[data-change-peer]").addEventListener("click", event => {
      sessionStorage.setItem(DRAFT, question.value);
      if (picker.chosen) event.currentTarget.href = `/dokter/konsultasi?kasus=${picker.chosen.case_id}#pilih-dokter`;
    });
    function preview() {
      const photo = picker?.chosen;
      image.hidden = $("#share-facts").hidden = !photo;
      $("#share-empty").hidden = Boolean(photo);
      if (photo) {
        if (image.getAttribute("src") !== photo.image_url) image.src = photo.image_url;
        $("#share-name").textContent = hide.checked ? "Nama pasien disembunyikan" : photo.name === photo.rm ? photo.rm : `${photo.name} · ${photo.rm}`;
        $("#share-detail").textContent = `${photo.eye} · ${photo.date} · Lahir ${photo.birth_year}`;
      }
      $("#share-question").textContent = question.value.trim() || "Pertanyaan Anda akan tampil di sini.";
    }
    let picker;
    picker = photoPicker($("[data-photo-picker]"), () => queueMicrotask(preview));
    question.addEventListener("input", preview);
    hide.addEventListener("change", preview);
    preview();
    onSubmit(consultForm, $("#consult-error"), async () => {
      if (!picker.chosen) throw new Error("Pilih foto yang ingin dibagikan.");
      if (!question.value.trim()) { question.focus(); throw new Error("Tulis pertanyaan Anda."); }
      const { url } = await call("/api/consultations", {
        doctor_id: Number(consultForm.dataset.doctor), case_id: picker.chosen.case_id,
        question: question.value, show_name: !hide.checked });
      window.location.assign(url);
    });
  }

  // --- Ruang percakapan ---
  const roomData = $("#room-data");
  if (!roomData) return;
  const data = JSON.parse(roomData.textContent);
  const api = `/api/consultations/${data.id}`;
  const log = $("#chat-log"), roomError = $("#room-error"), photos = new Map();
  let last = 0, lastDay = "", current = null;

  const pad = value => String(value).padStart(2, "0");
  const MONTHS = ["Jan", "Feb", "Mar", "Apr", "Mei", "Jun", "Jul", "Agu", "Sep", "Okt", "Nov", "Des"];
  function dayName(date) {
    const today = new Date(), yesterday = new Date();
    yesterday.setDate(today.getDate() - 1);
    if (date.toDateString() === today.toDateString()) return "Hari ini";
    if (date.toDateString() === yesterday.toDateString()) return "Kemarin";
    return `${date.getDate()} ${MONTHS[date.getMonth()]} ${date.getFullYear()}`;
  }
  const el = (tag, className, text) => {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined) node.textContent = text;
    return node;
  };
  const EVENTS = {
    accepted: mine => mine ? "Anda menerima konsultasi ini" : `${data.other} menerima permintaan Anda`,
    declined: mine => mine ? "Anda menolak permintaan ini" : `${data.other} belum bisa menerima permintaan Anda`,
    closed: mine => mine ? "Anda menyelesaikan konsultasi ini" : `${data.other} menyelesaikan konsultasi ini`,
  };

  function photoCard(caseId) {
    const photo = photos.get(caseId);
    if (!photo) return el("p", "bubble-gone", data.role === "peer" ? "Foto tidak bisa dibuka lagi" : "Foto sudah dihapus");
    const button = el("button", "bubble-photo"), image = el("img"), text = el("span");
    button.type = "button";
    Object.assign(image, { src: photo.thumb_url, alt: "" });
    const total = photo.boxes.length;
    text.append(el("strong", "", `Foto ${photo.eye.toLowerCase()}`), el("span", "", `${photo.date} · ${photo.has_result ? `${total} kotak` : "belum ada hasil"}`));
    button.append(image, text);
    button.addEventListener("click", () => {
      show(caseId);
      const panel = $("#room-photo"), box = panel.getBoundingClientRect();
      if (box.top < 0 || box.top > window.innerHeight - 120) panel.scrollIntoView({ block: "start" });
    });
    return button;
  }

  function add(message) {
    const date = new Date(message.at * 1000), day = date.toDateString();
    if (day !== lastDay) {
      lastDay = day;
      log.append(el("p", "chat-day", dayName(date)));
    }
    if (message.kind !== "text") {
      log.append(el("p", "chat-event", EVENTS[message.kind](message.mine)));
      return;
    }
    const bubble = el("article", message.mine ? "bubble is-mine" : "bubble");
    bubble.append(el("span", "visually-hidden", message.mine ? "Anda:" : `${data.other}:`));
    if (message.case_id) bubble.append(photoCard(message.case_id));
    if (message.text) bubble.append(el("p", "", message.text));
    bubble.append(el("time", "", `${pad(date.getHours())}.${pad(date.getMinutes())}`));
    log.append(bubble);
  }

  const SVG = "http://www.w3.org/2000/svg";
  function shape(tag, attributes) {
    const node = document.createElementNS(SVG, tag);
    for (const [name, value] of Object.entries(attributes)) node.setAttribute(name, value);
    return node;
  }
  function show(caseId) {
    const photo = photos.get(caseId);
    if (!photo) return;
    current = caseId;
    const svg = $("#photo-svg"), group = shape("g", { class: "compare-boxes" });
    svg.setAttribute("viewBox", `0 0 ${photo.width} ${photo.height}`);
    svg.setAttribute("aria-label", `Foto retina ${photo.eye.toLowerCase()}, ${photo.date}, ${photo.boxes.length} kotak`);
    // Lesi beberapa piksel saja akan tertutup garisnya sendiri, jadi bingkainya dilonggarkan.
    const least = photo.width * 0.02;
    for (const { label, bbox: [x1, y1, x2, y2] } of photo.boxes) {
      const width = Math.max(x2 - x1, least), height = Math.max(y2 - y1, least);
      group.append(shape("rect", { "data-label": label, x: (x1 + x2 - width) / 2, y: (y1 + y2 - height) / 2, width, height }));
    }
    svg.replaceChildren(shape("image", { href: photo.image_url, width: photo.width, height: photo.height }), group);
    $("#photo-title").textContent = `${photo.eye}, ${photo.date}`;
    for (const count of document.querySelectorAll("[data-count]")) count.textContent = photo.has_result ? photo.counts[count.dataset.count] : "—";
    $("#photo-state").textContent = !photo.has_result ? "Foto ini belum punya hasil deteksi yang tersimpan."
      : photo.reviewed ? "" : "Kotaknya belum ditandai selesai ditinjau, jadi masih bisa berubah.";
    $("#photo-identity").textContent = [photo.identity, photo.birth_year && `Lahir ${photo.birth_year}`].filter(Boolean).join(" · ");
    const link = $("#photo-link");
    if (link) link.href = photo.case_url;
    group.style.display = $("#show-boxes").checked ? "" : "none";
    $("#photo-view").hidden = false;
  }
  $("#show-boxes").addEventListener("change", event => {
    const group = $("#photo-svg .compare-boxes");
    if (group) group.style.display = event.target.checked ? "" : "none";
  });

  // Percakapan ikut turun hanya bila pembacanya memang sedang di pesan terbaru.
  function receive(result, force) {
    const nearEnd = log.scrollHeight - log.scrollTop - log.clientHeight < 80;
    for (const photo of result.photos) photos.set(photo.case_id, photo);
    for (const message of result.messages) {
      if (message.id <= last) continue;
      last = message.id;
      add(message);
      if (message.case_id && photos.has(message.case_id)) show(message.case_id);
    }
    if (result.messages.length && (force || nearEnd)) log.scrollTop = log.scrollHeight;
  }
  let refreshing = null;
  async function load(force) {
    const result = await call(`${api}/messages?after=${last}`);
    if (result.status !== data.status) return window.location.reload();
    receive(result, force);
    if (result.messages.length && badge) updateBadge();
  }
  // Permintaan berurutan, supaya pesan yang sama tidak pernah diambil dua kali.
  const refresh = force => refreshing = (refreshing || Promise.resolve()).catch(() => {}).then(() => load(force));

  receive(data, true);
  $("#photo-gone").hidden = photos.size > 0;

  if (data.status === "active" || data.status === "pending") {
    let failures = 0;
    every(3, async () => {
      try {
        await refresh(false);
        if (failures > 2) roomError.textContent = "";
        failures = 0;
      } catch (problem) {
        failures += 1;
        if (problem.status === 401 || problem.status === 404) { roomError.textContent = problem.message; return false; }
        if (failures > 2) roomError.textContent = "Sambungan terputus. Pesan baru akan muncul setelah tersambung lagi.";
      }
    });
  }

  const chatForm = $("#chat-form");
  if (chatForm) {
    const text = $("#chat-text");
    const fit = () => { text.style.height = "auto"; text.style.height = `${Math.min(text.scrollHeight + 2, 140)}px`; };
    text.addEventListener("input", fit);
    text.addEventListener("keydown", event => {
      if (event.key === "Enter" && !event.shiftKey && !event.isComposing) { event.preventDefault(); chatForm.requestSubmit(); }
    });
    onSubmit(chatForm, roomError, async () => {
      const sent = text.value;
      if (!sent.trim()) return;
      await call(`${api}/messages`, { text: sent });
      if (text.value === sent) text.value = "";  // yang diketik selagi mengirim tidak ikut terhapus
      fit();
      text.focus();
      await refresh(true).catch(() => {});  // pesan sudah terkirim; akan muncul pada pengecekan berikutnya
    });
  }

  $("[data-cancel-consult]")?.addEventListener("click", async event => {
    const button = event.currentTarget;
    button.disabled = true;
    try {
      await call(`${api}/finish`, {});
      window.location.reload();
    } catch (problem) {
      roomError.textContent = explain(problem);
      button.disabled = false;
    }
  });

  const finishForm = $("#finish-form");
  if (finishForm) {
    onSubmit(finishForm, $(".dialog-error", finishForm), async () => {
      await call(`${api}/finish`, { summary: $("#summary").value });
      window.location.reload();
    });
  }
  const shareForm = $("#share-form");
  if (shareForm) {
    const dialog = $("#share-dialog"), picker = photoPicker($("[data-photo-picker]", shareForm));
    $("[data-share-photo]").addEventListener("click", () => {
      $(".dialog-error", shareForm).textContent = "";
      picker.reset();
      dialog.showModal();
    });
    onSubmit(shareForm, $(".dialog-error", shareForm), async () => {
      if (!picker.chosen) throw new Error("Pilih foto yang ingin dibagikan.");
      await call(`${api}/messages`, { case_id: picker.chosen.case_id });
      dialog.close();
      await refresh(true).catch(() => {});
    });
  }
})();
