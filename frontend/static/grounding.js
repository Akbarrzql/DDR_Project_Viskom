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
  const scenes = document.querySelector("#map-scenes");
  const picker = document.querySelector("#grounding-examples");
  const reading = document.querySelector(".grounding-read");
  const calm = matchMedia("(prefers-reduced-motion: reduce)");
  const SIZE = 400; // foto dan kotak penanda DDR memakai bidang 400 × 400
  const PAD = 4; // ruang di sekitar kotak agar lesi kecil tetap terlihat
  let current = -1;

  function inside(position, x, y) {
    if (position === "separuh_kiri") return x < SIZE / 2;
    if (position === "separuh_kanan") return x >= SIZE / 2;
    if (position === "separuh_atas") return y < SIZE / 2;
    if (position === "separuh_bawah") return y >= SIZE / 2;
    return true;
  }

  const photoUrl = (example) => `/static/retina/${example.photo}.webp`;

  function svg(name, attributes, ...children) {
    const node = document.createElementNS(SVG, name);
    for (const [key, value] of Object.entries(attributes)) node.setAttribute(key, value);
    node.append(...children);
    return node;
  }

  // Satu gambar utuh per contoh: foto, bagian yang dipudarkan, dan kotaknya.
  function buildScene(example) {
    let rects = 0;
    const marks = example.boxes
      .filter(({ label, box: [x, y, w, h] }) => example.classes.includes(label) && inside(example.position, x + w / 2, y + h / 2))
      .map(({ label, box: [x, y, w, h] }) => svg("rect", {
        class: "preview-box", "data-label": label,
        // Jarak dari tengah mata: kotak melesat dari sana ke tempatnya.
        style: `--dx: ${SIZE / 2 - x - w / 2}px; --dy: ${SIZE / 2 - y - h / 2}px; --i: ${rects++}`, x: x - PAD, y: y - PAD, width: w + PAD * 2, height: h + PAD * 2, rx: 2,
      }));
    const view = svg("g", { "clip-path": "url(#fov)" }, svg("image", { href: photoUrl(example), width: SIZE, height: SIZE }));
    if (outsideRegion(example.position, SIZE, SIZE)) {
      view.append(svg("rect", { class: "map-shade", width: SIZE, height: SIZE, fill: `url(#pudar-${example.position})` }));
    }
    return svg("g", { class: "map-scene" }, view, svg("g", { class: "map-boxes" }, ...marks));
  }

  function showText(example) {
    renderPrompt(prompt, example);
    renderChips(chips, example);
  }

  // Tinggi teks disamakan dengan contoh yang paling tinggi, supaya kartu tidak berubah ukuran saat contohnya diganti.
  function reserveHeight() {
    const areas = [prompt, reading];
    for (const area of areas) area.style.minHeight = "";
    const tallest = [0, 0];
    for (const example of examples) {
      showText(example);
      areas.forEach((area, i) => { tallest[i] = Math.max(tallest[i], area.getBoundingClientRect().height); });
    }
    areas.forEach((area, i) => { area.style.minHeight = `${Math.ceil(tallest[i])}px`; });
    showText(examples[current]);
  }

  async function show(index) {
    if (index === current) return;
    current = index;
    const example = examples[index];
    for (const button of picker.querySelectorAll("button")) {
      button.setAttribute("aria-pressed", String(Number(button.dataset.index) === index));
    }
    const image = new Image();
    image.src = photoUrl(example);
    const fades = calm.matches ? [] : [prompt, reading].map((area) =>
      area.animate({ opacity: 0 }, { duration: 160, easing: "ease-out", fill: "forwards" }));
    // Kotak lama ditarik kembali ke tengah mata sebelum gambarnya berganti.
    if (!calm.matches) for (const box of scenes.querySelectorAll(".preview-box")) {
      const now = getComputedStyle(box);
      fades.push(box.animate([
        { transform: now.transform, opacity: now.opacity },
        { transform: `translate(${box.style.getPropertyValue("--dx")}, ${box.style.getPropertyValue("--dy")}) scale(.2)`, opacity: 0 },
      ], { duration: 200, easing: "cubic-bezier(.5, 0, .9, .4)", fill: "forwards" }));
    }
    // Tunggu fotonya siap, supaya yang memudar masuk bukan gambar kosong.
    await Promise.allSettled([image.decode(), ...fades.map((fade) => fade.finished)]);
    if (index !== current) return; // contoh lain sudah dipilih
    showText(example);
    for (const area of [prompt, reading]) {
      for (const old of area.getAnimations()) old.cancel();
      if (!calm.matches) area.animate({ opacity: [0, 1] }, { duration: 260, easing: "ease-out" });
    }
    const scene = buildScene(example);
    const clear = () => { while (scene.previousSibling) scene.previousSibling.remove(); };
    scenes.append(scene);
    if (calm.matches) clear();
    else scene.addEventListener("animationend", (event) => { if (event.target === scene) clear(); });
  }

  picker.addEventListener("click", (event) => {
    const button = event.target.closest("button[data-index]");
    if (button) show(Number(button.dataset.index));
  });
  current = 0;
  const first = buildScene(examples[0]);
  first.classList.add("is-first");
  scenes.replaceChildren(first);
  reserveHeight();
  document.fonts?.ready.then(reserveHeight);
  let lastWidth = window.innerWidth;
  window.addEventListener("resize", () => {
    if (window.innerWidth === lastWidth) return;
    lastWidth = window.innerWidth;
    reserveHeight();
  });
  window.addEventListener("load", () => { for (const example of examples) new Image().src = photoUrl(example); });
})();
