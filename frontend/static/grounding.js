// Visual grounding: tampilkan kata mana di perintah yang menjadi jenis lesi dan wilayah citra.
// Dipakai di Beranda (contoh statis dari server) dan di ruang kerja dokter (hasil /api/cases/grounding).
(function () {
  "use strict";

  const NAMES = { MA: "Mikroaneurisma", HE: "Perdarahan", EX: "Eksudat keras", SE: "Eksudat lunak" };
  const SVG = "http://www.w3.org/2000/svg";

  // Isi elemen dengan teks perintah; potongan yang dikenali dibungkus <mark>.
  function renderPrompt(element, explanation) {
    const text = explanation.query || "";
    const parts = [];
    let cursor = 0;
    for (const span of explanation.spans || []) {
      if (span.start < cursor) continue;
      if (span.start > cursor) parts.push(document.createTextNode(text.slice(cursor, span.start)));
      const mark = document.createElement("mark");
      mark.textContent = text.slice(span.start, span.end);
      mark.className = `ground-mark ground-mark--${span.kind}`;
      if (span.code) mark.dataset.label = span.code;
      parts.push(mark);
      cursor = span.end;
    }
    if (cursor < text.length) parts.push(document.createTextNode(text.slice(cursor)));
    element.replaceChildren(...parts);
  }

  // Daftar hasil terjemahan: kelas lesi lalu wilayah, atau pesan bila perintah belum bisa dipakai.
  function renderChips(list, explanation) {
    const items = [];
    if (explanation.error) {
      const li = document.createElement("li");
      li.className = "ground-chip ground-chip--error";
      li.textContent = explanation.error;
      items.push(li);
    } else {
      for (const code of explanation.classes || []) {
        const li = document.createElement("li");
        li.className = "ground-chip";
        li.dataset.label = code;
        const badge = document.createElement("span");
        badge.className = "legend-code";
        badge.textContent = code;
        li.append(badge, document.createTextNode(NAMES[code] || code));
        items.push(li);
      }
      const where = document.createElement("li");
      where.className = "ground-chip ground-chip--position";
      where.textContent = explanation.position_label || "Seluruh citra";
      items.push(where);
    }
    list.replaceChildren(...items);
  }

  // Persegi yang menutupi bagian citra di luar wilayah perintah (koordinat dalam satuan citra).
  function outsideRegion(position, width, height) {
    const half = { separuh_kiri: [width / 2, 0, width / 2, height], separuh_kanan: [0, 0, width / 2, height],
      separuh_atas: [0, height / 2, width, height / 2], separuh_bawah: [0, 0, width, height / 2] };
    return half[position] || null;
  }

  function shade(rect, position, width, height) {
    const region = outsideRegion(position, width, height);
    if (!rect) return;
    if (!region) {
      rect.setAttribute("width", 0);
      rect.setAttribute("height", 0);
      return;
    }
    const [x, y, w, h] = region;
    rect.setAttribute("x", x);
    rect.setAttribute("y", y);
    rect.setAttribute("width", w);
    rect.setAttribute("height", h);
  }

  window.FundusGrounding = { renderPrompt, renderChips, shade, NAMES };

  // --- Contoh foto di Beranda ---------------------------------------------------------------
  const data = document.querySelector("#grounding-data");
  if (!data) return;
  const examples = JSON.parse(data.textContent);
  const prompt = document.querySelector("#grounding-prompt");
  const chips = document.querySelector("#grounding-chips");
  const boxes = document.querySelector("#map-boxes");
  const shadeRect = document.querySelector("#map-shade");
  const picker = document.querySelector("#grounding-examples");
  const photo = document.querySelector("#map-photo");
  const SIZE = 400; // foto dan kotak penanda DDR memakai bidang 400 × 400
  const PAD = 4; // ruang di sekitar kotak agar lesi kecil tetap terlihat

  function inside(position, x, y) {
    if (position === "separuh_kiri") return x < SIZE / 2;
    if (position === "separuh_kanan") return x >= SIZE / 2;
    if (position === "separuh_atas") return y < SIZE / 2;
    if (position === "separuh_bawah") return y >= SIZE / 2;
    return true;
  }

  function show(index) {
    const explanation = examples[index];
    renderPrompt(prompt, explanation);
    renderChips(chips, explanation);
    shade(shadeRect, explanation.position, SIZE, SIZE);
    photo.setAttribute("href", `/static/retina/${explanation.photo}.webp`);
    const rects = [];
    for (const { label, box: [x, y, w, h] } of explanation.boxes) {
      if (!explanation.classes.includes(label) || !inside(explanation.position, x + w / 2, y + h / 2)) continue;
      const rect = document.createElementNS(SVG, "rect");
      rect.setAttribute("class", "preview-box");
      rect.dataset.label = label;
      rect.setAttribute("x", x - PAD);
      rect.setAttribute("y", y - PAD);
      rect.setAttribute("width", w + PAD * 2);
      rect.setAttribute("height", h + PAD * 2);
      rect.setAttribute("rx", 2);
      rect.style.setProperty("--i", rects.length);
      rects.push(rect);
    }
    boxes.replaceChildren(...rects);
    for (const button of picker.querySelectorAll("button")) {
      button.setAttribute("aria-pressed", String(Number(button.dataset.index) === index));
    }
  }

  picker.addEventListener("click", (event) => {
    const button = event.target.closest("button[data-index]");
    if (button) show(Number(button.dataset.index));
  });
  show(0);
})();
