(() => {
const canvas = document.querySelector("#editor-canvas");
const tools = document.querySelector("#editor-tools");
const status = document.querySelector("#editor-status");
const labels = document.querySelector("#editor-label");
const labelTitle = document.querySelector("#editor-label-title");
const labelInputs = [...labels.querySelectorAll("input")];
const getLabel = () => labelInputs.find(input => input.checked)?.value ?? "";
const setLabel = code => {
  for (const input of labelInputs) input.checked = input.value === code;
};
const list = document.querySelector("#editor-list");
const boxSource = document.querySelector("#editor-box-source");
const deleteButton = document.querySelector("#editor-delete");
const pager = document.querySelector("#editor-pager");
const pagePrev = document.querySelector("#editor-prev");
const pageNext = document.querySelector("#editor-next");
const pageInfo = document.querySelector("#editor-page");
const saveButton = document.querySelector("#editor-save");
const saveStatus = document.querySelector("#editor-save-status");
const detectButton = document.querySelector("#detect-button");
const detectQuery = document.querySelector("#detect-query");
const detectResultMode = document.querySelector("#detect-result-mode");
const detectModel = document.querySelector("#detect-model");
const detectionSummary = document.querySelector("#editor-detection-summary");
const detectPrompt = document.querySelector("#detect-prompt");
const detectClasses = document.querySelector("#detect-classes");
const detectStatus = document.querySelector("#detect-status");
const editToggle = document.querySelector("#edit-toggle");
const PAGE_SIZE = 7;
const TOAST_MS = 3000;

// Notifikasi singkat di pojok layar; elemennya dibuat sejak awal agar pembaca layar ikut mengumumkan.
const toast = document.createElement("div");
toast.className = "toast";
toast.setAttribute("role", "status");
document.body.append(toast);
let toastTimer;

function showToast(message, ok, action) {
  const icon = document.createElement("span");
  icon.setAttribute("aria-hidden", "true");
  icon.className = ok ? "toast-ok" : "toast-fail";
  toast.replaceChildren(icon, message);
  if (action) {
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = action.label;
    button.addEventListener("click", () => {
      toast.classList.remove("is-visible");
      action.run();
    });
    toast.append(button);
  }
  toast.dataset.state = ok ? "success" : "error";
  toast.classList.add("is-visible");
  clearTimeout(toastTimer);
  startToastTimer();
}
function startToastTimer() {
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => toast.classList.remove("is-visible"), TOAST_MS);
}
// Selama kursor di atasnya, hitungan berhenti supaya "Urungkan" tidak hilang saat hendak diklik.
toast.addEventListener("pointerenter", () => clearTimeout(toastTimer));
toast.addEventListener("pointerleave", startToastTimer);
const classColors = { MA: "#ff7189", HE: "#ff9957", EX: "#f5da73", SE: "#83e1ea" };
const unclassifiedColor = "#d8d8d8";
const lesionNames = { MA: "Mikroaneurisma", HE: "Perdarahan", EX: "Eksudat keras", SE: "Eksudat lunak" };
const modeHelp = {
  select: "Pilih kotak dari kanvas atau daftar, lalu geser, ubah ukurannya, atau tekan Delete untuk menghapus.",
  draw: "Tarik dari satu sudut ke sudut lain untuk menambah kotak.",
  pan: "Tarik kanvas untuk menggeser tampilan citra.",
};

async function startEditor() {
  const image = new Image();
  image.src = canvas.dataset.imageUrl;
  await image.decode();

  const width = image.naturalWidth;
  const height = image.naturalHeight;
  const stage = new Konva.Stage({ container: canvas });
  const imageLayer = new Konva.Layer({ listening: false });
  const annotationLayer = new Konva.Layer();
  const transformer = new Konva.Transformer({
    rotateEnabled: false,
    flipEnabled: false,
    keepRatio: false,
    ignoreStroke: true,
    // Pegangan kecil di luar kotak supaya lesi kecil tetap terlihat; lebih besar untuk layar sentuh.
    padding: 6,
    anchorSize: matchMedia("(pointer: coarse)").matches ? 14 : 8,
    enabledAnchors: ["top-left", "top-right", "bottom-left", "bottom-right"],
  });
  imageLayer.add(new Konva.Image({ image, width, height }));
  annotationLayer.add(transformer);
  // Nomor kotak yang dipilih atau disorot, supaya kotak di daftar bisa dicocokkan dengan fotonya.
  const tag = new Konva.Label({ listening: false, visible: false });
  const tagText = new Konva.Text({ fontFamily: "Nunito Sans", fontStyle: "700", fontSize: 13, padding: 4, fill: "#333333" });
  tag.add(new Konva.Tag({ cornerRadius: 4 }), tagText);
  annotationLayer.add(tag);
  stage.add(imageLayer, annotationLayer);

  const boxes = [];
  let nextNumber = 1; // nomor kotak tetap selama diedit; diurutkan ulang saat disimpan
  let hovered = null;
  let page = 0;
  let shownBox = null; // kotak terpilih yang halamannya sudah dibuka
  let dirty = false;
  let boxesVersion = 0;   // naik setiap kali seluruh isi editor diganti
  let saving = false;
  let mode = "select";
  let selected = null;
  let draft = null;
  let start = null;
  let fitScale = 1;
  let zoom = 1;

  const limit = (value, max) => Math.min(max, Math.max(0, value));

  function bboxFor(box) {
    return [box.x(), box.y(), box.x() + box.width(), box.y() + box.height()];
  }

  // Seberapa besar dua kotak berimpit: 0 terpisah, 1 persis sama.
  function overlap([ax1, ay1, ax2, ay2], [bx1, by1, bx2, by2]) {
    const shared = Math.max(0, Math.min(ax2, bx2) - Math.max(ax1, bx1)) * Math.max(0, Math.min(ay2, by2) - Math.max(ay1, by1));
    return shared / ((ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - shared);
  }

  const numberOf = box => box.getAttr("number");

  function placeTag() {
    const box = hovered ?? selected;
    tag.visible(Boolean(box));
    if (!box) return;
    tagText.text(`Kotak ${numberOf(box)}`);
    tag.getTag().fill(box.stroke());
    // Ukuran tulisan tetap di layar berapa pun zoom-nya; pindah ke bawah kotak bila di atas tidak muat, dan tidak keluar dari kanvas.
    const scale = stage.scaleX();
    const gap = 14;
    const top = stage.y() + box.y() * scale - gap - tag.height();
    const left = stage.x() + box.x() * scale;
    const bottom = stage.y() + (box.y() + box.height() * box.scaleY()) * scale + gap;
    const screenX = limit(left, stage.width() - tag.width());
    tag.setAttrs({
      x: (screenX - stage.x()) / scale, y: ((top < 0 ? bottom : top) - stage.y()) / scale,
      scaleX: 1 / scale, scaleY: 1 / scale,
    });
    tag.moveToTop();
  }

  function setHovered(box) {
    hovered = box;
    placeTag();
  }

  function showScore() {
    const score = selected?.getAttr("modelScore");
    const phrase = selected?.getAttr("modelPhrase");
    // Barisnya tetap ada selama editor berisi hasil model, supaya tombol simpan tidak bergeser saat kotak dipilih.
    boxSource.hidden = !boxes.some(box => box.getAttr("modelScore") != null);
    boxSource.textContent = !selected ? "Pilih kotak untuk melihat skor model." : score == null ? "Skor model: tidak ada" :
      `Skor model: ${score.toFixed(3)}${phrase ? ` · Frasa model: “${phrase}”` : ""}`;
  }

  function updateSaveState(message) {
    canvas.dataset.dirty = String(dirty);
    const unclassified = boxes.filter(box => !box.getAttr("classCode")).length;
    saveButton.disabled = !dirty || saving || unclassified > 0;
    if (unclassified) {
      saveStatus.textContent = `Pilih label atau hapus ${unclassified} kotak yang belum diklasifikasikan.`;
      return;
    }
    saveStatus.textContent = message ?? (dirty
      ? `Ada perubahan yang belum disimpan.${boxes.some((box, index) => numberOf(box) !== index + 1) ? " Nomor kotak diurutkan ulang setelah disimpan." : ""}`
      : `Tersimpan · ${boxes.length} kotak.`);
  }

  function markDirty() {
    dirty = true;
    updateSaveState();
  }

  function refreshControls() {
    transformer.nodes(mode === "select" && selected ? [selected] : []);
    if (mode === "draw") {
      if (!getLabel()) setLabel("MA");
      labelTitle.textContent = "Jenis lesi untuk kotak baru";
    } else {
      setLabel(selected?.getAttr("classCode"));
      labelTitle.textContent = selected
        ? `Jenis lesi kotak ${numberOf(selected)}` : "Pilih kotak dulu untuk mengubah lesinya";
    }
    labels.disabled = mode !== "draw" && !selected;

    const pages = Math.max(1, Math.ceil(boxes.length / PAGE_SIZE));
    // Hanya saat pilihan berganti; kalau setiap kali, tombol halaman tidak bisa dipakai selama ada kotak terpilih.
    if (selected && selected !== shownBox) page = Math.floor(boxes.indexOf(selected) / PAGE_SIZE);
    shownBox = selected;
    page = Math.min(page, pages - 1);
    const first = page * PAGE_SIZE;
    const hadFocus = list.contains(document.activeElement);
    list.replaceChildren(...boxes.slice(first, first + PAGE_SIZE).map(box => {
      const item = document.createElement("li");
      const button = document.createElement("button");
      button.type = "button";
      const code = box.getAttr("classCode");
      const chip = document.createElement("span");
      chip.className = "lesion-code";
      chip.textContent = code || "?";
      button.dataset.label = code || "";
      button.append(chip, `Kotak ${numberOf(box)}`, Object.assign(document.createElement("small"), {
        textContent: lesionNames[code] ?? "Belum diklasifikasikan",
      }));
      button.setAttribute("aria-pressed", String(box === selected));
      button.addEventListener("click", () => setMode("select", box));
      button.addEventListener("pointerenter", () => setHovered(box));
      button.addEventListener("pointerleave", () => setHovered(null));
      item.append(button);
      if (box === selected) {
        deleteButton.setAttribute("aria-label", `Hapus kotak ${numberOf(box)}`);
        item.append(deleteButton);
      }
      return item;
    }));
    // Halaman terakhir yang tidak penuh diisi baris kosong: tinggi kartu tetap, jadi halaman tidak bergeser saat berpindah.
    if (pages > 1) while (list.children.length < PAGE_SIZE) {
      const filler = list.firstElementChild.cloneNode(true);
      filler.querySelector("#editor-delete")?.remove();
      filler.inert = true;
      filler.style.visibility = "hidden";
      list.append(filler);
    }
    if (hadFocus) list.querySelector("[aria-pressed=true]")?.focus({ preventScroll: true });
    pager.hidden = boxes.length <= PAGE_SIZE;
    pageInfo.textContent = `Halaman ${page + 1} dari ${pages}`;
    pagePrev.disabled = page === 0;
    pageNext.disabled = page >= pages - 1;
    showScore();
    placeTag();
  }

  function setMode(nextMode, box = null) {
    mode = nextMode;
    selected = box;
    hovered = null;
    stage.draggable(mode === "pan");
    canvas.dataset.mode = mode;
    for (const node of boxes) {
      node.listening(mode === "select");
      node.draggable(mode === "select");
    }
    for (const button of tools.querySelectorAll("[data-mode]")) {
      button.setAttribute("aria-pressed", String(button.dataset.mode === mode));
    }
    status.textContent = modeHelp[mode];
    refreshControls();
  }

  function fitImage() {
    const viewWidth = canvas.clientWidth;
    const viewHeight = canvas.clientHeight;
    if (!viewWidth || !viewHeight) return;
    stage.size({ width: viewWidth, height: viewHeight });
    fitScale = Math.min(viewWidth / width, viewHeight / height);
    zoom = 1;
    stage.scale({ x: fitScale, y: fitScale });
    stage.position({ x: (viewWidth - width * fitScale) / 2, y: (viewHeight - height * fitScale) / 2 });
    placeTag();
  }

  function changeZoom(multiplier) {
    const center = { x: stage.width() / 2, y: stage.height() / 2 };
    const original = stage.getAbsoluteTransform().copy().invert().point(center);
    zoom = Math.min(12, Math.max(1, zoom * multiplier));
    if (zoom === 1) {
      fitImage();
      return;
    }
    const scale = fitScale * zoom;
    stage.scale({ x: scale, y: scale });
    stage.position({ x: center.x - original.x * scale, y: center.y - original.y * scale });
    placeTag();
  }

  function pointerInImage() {
    const pointer = stage.getRelativePointerPosition();
    return pointer && { x: limit(pointer.x, width), y: limit(pointer.y, height) };
  }

  function createBox({ classCode, x, y, width: boxWidth, height: boxHeight, score, phrase, number }) {
    const box = new Konva.Rect({
      x, y, width: boxWidth, height: boxHeight, classCode, number: number ?? nextNumber++,
      modelScore: score, modelPhrase: phrase,
      stroke: classColors[classCode] ?? unclassifiedColor, strokeWidth: 2,
      strokeScaleEnabled: false, hitStrokeWidth: 8, listening: false,
      fill: "rgba(255, 255, 255, 0.04)",
    });
    box.on("pointerdown", event => {
      selected = event.target;
      refreshControls();
    });
    box.on("pointerenter", () => setHovered(box));
    box.on("pointerleave", () => setHovered(null));
    box.on("transform", placeTag);
    box.on("dragmove", () => {
      box.position({ x: limit(box.x(), width - box.width()), y: limit(box.y(), height - box.height()) });
      showScore();
      placeTag();
    });
    box.on("dragend", markDirty);
    box.on("transformend", () => {
      const x = limit(box.x(), width - 2);
      const y = limit(box.y(), height - 2);
      box.setAttrs({
        x, y,
        width: Math.max(2, limit(box.width() * box.scaleX(), width - x)),
        height: Math.max(2, limit(box.height() * box.scaleY(), height - y)),
        scaleX: 1,
        scaleY: 1,
      });
      transformer.forceUpdate();
      showScore();
      placeTag();
      markDirty();
    });
    annotationLayer.add(box);
    boxes.push(box);
    return box;
  }

  function finishBox() {
    if (!draft) return;
    const { x, y, width: boxWidth, height: boxHeight } = draft.attrs;
    const classCode = draft.getAttr("classCode");
    draft.destroy();
    draft = null;
    // Klik tanpa menarik, atau tarikan di bawah 3 piksel layar, bukan kotak.
    if (!(Math.min(boxWidth, boxHeight) * stage.scaleX() >= 3)) {
      status.textContent = `Kotak belum dibuat. ${modeHelp.draw}`;
      return;
    }
    status.textContent = modeHelp.draw;

    // Tetap di mode "Tambah kotak" agar bisa langsung menggambar kotak berikutnya;
    // kotak baru dipilih sendiri lewat "Pilih kotak".
    createBox({ classCode, x, y, width: boxWidth, height: boxHeight });
    transformer.moveToTop();
    page = Math.floor((boxes.length - 1) / PAGE_SIZE);
    markDirty();
    refreshControls();
  }

  stage.on("pointerdown", event => {
    if (mode === "select" && event.target === stage) setMode("select");
    if (mode !== "draw" || draft || (event.evt.button ?? 0) !== 0) return;
    start = pointerInImage();
    if (!start) return;
    const classCode = getLabel();
    draft = new Konva.Rect({
      ...start, width: 0, height: 0, classCode, stroke: classColors[classCode], strokeWidth: 2,
      strokeScaleEnabled: false, hitStrokeWidth: 8, listening: false,
      fill: "rgba(255, 255, 255, 0.04)",
    });
    annotationLayer.add(draft);
  });

  stage.on("pointermove", () => {
    if (!draft) return;
    const pointer = pointerInImage();
    if (!pointer) return;
    draft.setAttrs({
      x: Math.min(start.x, pointer.x), y: Math.min(start.y, pointer.y),
      width: Math.abs(start.x - pointer.x), height: Math.abs(start.y - pointer.y),
    });
  });
  window.addEventListener("pointerup", finishBox);
  stage.on("pointercancel", () => {
    draft?.destroy();
    draft = null;
  });

  tools.addEventListener("click", event => {
    const button = event.target.closest("button");
    if (!button) return;
    if (button.dataset.mode) setMode(button.dataset.mode, button.dataset.mode === "select" ? selected : null);
    if (button.id === "zoom-in") changeZoom(1.35);
    if (button.id === "zoom-out") changeZoom(1 / 1.35);
    if (button.id === "zoom-fit") fitImage();
  });
  labels.addEventListener("change", () => {
    if (!selected) return;
    const code = getLabel();
    selected.setAttrs({ classCode: code, stroke: classColors[code] });
    markDirty();
    refreshControls();
  });
  function deleteSelected() {
    if (!selected || saving) return;
    const index = boxes.indexOf(selected);
    const code = selected.getAttr("classCode");
    const removed = {
      classCode: code, x: selected.x(), y: selected.y(), width: selected.width(), height: selected.height(),
      score: selected.getAttr("modelScore"), phrase: selected.getAttr("modelPhrase"),
      number: numberOf(selected),
    };
    boxes.splice(index, 1);
    selected.destroy();
    markDirty();
    setMode("select");
    const version = boxesVersion;
    showToast(`Kotak ${removed.number} dihapus`, true, {
      label: "Urungkan",
      run() {
        // Isi editor sudah diganti (deteksi ulang atau perubahan dibuang): kotak lama tidak relevan lagi.
        if (version !== boxesVersion) return;
        // Sudah disimpan sebelum diurungkan: nomor lamanya dipakai kotak lain, jadi kotak ini mendapat nomor baru.
        if (boxes.some(box => numberOf(box) === removed.number)) removed.number = undefined;
        const box = createBox(removed);
        boxes.pop();
        boxes.splice(Math.min(index, boxes.length), 0, box);
        transformer.moveToTop();
        markDirty();
        setMode("select", box);
      },
    });
  }

  deleteButton.remove(); // hanya tampil di baris kotak yang dipilih
  deleteButton.hidden = false;
  deleteButton.addEventListener("click", deleteSelected);

  // Tombol Delete (di Mac: delete/Backspace) menghapus kotak terpilih, kecuali saat sedang mengetik di kolom isian.
  document.addEventListener("keydown", event => {
    if (event.key !== "Delete" && event.key !== "Backspace") return;
    if (event.repeat || event.ctrlKey || event.metaKey || event.altKey) return;
    if (!selected || !canvas.offsetParent || document.querySelector("dialog:modal")) return;
    if (event.target.closest?.("input:not([type=radio]), textarea, select, [contenteditable]")) return;
    event.preventDefault();
    deleteSelected();
  });

  pagePrev.addEventListener("click", () => {
    page -= 1;
    refreshControls();
  });
  pageNext.addEventListener("click", () => {
    page += 1;
    refreshControls();
  });

  saveButton.addEventListener("click", async () => {
    saving = true;
    updateSaveState("Menyimpan…");
    const payload = boxes.map(box => ({
      label: box.getAttr("classCode"),
      bbox: bboxFor(box).map((value, index) =>
        Math.min(index % 2 ? height : width, Math.round(value * 100) / 100)),
    }));
    try {
      const response = await fetch(canvas.dataset.annotationsUrl, {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ annotations: payload }),
      });
      if (!response.ok) {
        const detail = (await response.json().catch(() => null))?.detail;
        throw Object.assign(new Error(typeof detail === "string" ? detail : "Server sedang bermasalah. Coba lagi sebentar lagi."), { status: response.status });
      }
      dirty = false;
      saving = false;
      boxes.forEach((box, index) => box.setAttr("number", index + 1));
      nextNumber = boxes.length + 1;
      refreshControls();
      updateSaveState();
      showToast(`Berhasil disimpan · ${boxes.length} kotak`, true);
      canvas.dispatchEvent(new CustomEvent("annotations-saved", { detail: { count: boxes.length, annotations: payload } }));
    } catch (error) {
      saving = false;
      if (error.status === 401) {
        updateSaveState("Belum tersimpan karena Anda sudah keluar. Kotaknya masih ada di sini: masuk lagi, lalu klik Simpan perubahan. ");
        saveStatus.append(Object.assign(document.createElement("a"), {
          href: "/login", target: "_blank", rel: "noopener", textContent: "Masuk di tab baru",
        }));
      } else {
        updateSaveState(`Belum tersimpan. ${error.status ? error.message : "Server tidak bisa dihubungi. Periksa koneksi, lalu coba lagi."}`);
      }
      showToast("Belum tersimpan", false);
    }
  });

  function updateDetectionMode() {
    const usesPrompt = detectModel.value === "gdino";
    detectPrompt.hidden = !usesPrompt;
    detectClasses.hidden = usesPrompt;
    detectQuery.required = usesPrompt;
    detectStatus.textContent = "";
  }

  detectModel.addEventListener("change", updateDetectionMode);
  updateDetectionMode();

  detectQuery.addEventListener("keydown", event => {
    if (event.key === "Enter" && !event.isComposing) detectButton.click();
  });

  function addAnnotations(items) {
    if (!boxes.length) nextNumber = 1;
    for (const { label, bbox: [x1, y1, x2, y2], score, phrase } of items) {
      createBox({ classCode: label || "", x: x1, y: y1, width: x2 - x1, height: y2 - y1, score, phrase });
    }
    transformer.moveToTop();
  }

  detectButton.addEventListener("click", async () => {
    const append = detectResultMode.value === "append";
    const usesPrompt = detectModel.value === "gdino";
    const query = usesPrompt ? detectQuery.value.trim() : "";
    if (usesPrompt && !query) {
      detectStatus.textContent = "Isi deskripsi lesi untuk Grounding DINO.";
      detectQuery.focus();
      return;
    }

    detectButton.disabled = true;
    detectModel.disabled = true;
    detectResultMode.disabled = true;
    detectQuery.disabled = true;
    editToggle.disabled = true;
    const modelName = detectModel.selectedOptions[0].textContent.trim();
    const url = new URL(canvas.dataset.detectUrl, window.location.href);
    url.searchParams.set("model", detectModel.value);
    if (usesPrompt) {
      url.searchParams.set("query", query);
    }
    detectStatus.textContent = usesPrompt
      ? `${modelName} sedang memproses “${query}”…`
      : `${modelName} sedang mendeteksi semua jenis lesi…`;
    try {
      const response = await fetch(url, { method: "POST" });
      const result = await response.json();
      if (!response.ok) throw new Error(result.detail);
      if (result.query !== query) {
        throw new Error("Server belum mengonfirmasi deskripsi. Muat ulang server lalu coba lagi.");
      }
      if (result.width !== width || result.height !== height) {
        throw new Error("Ukuran hasil deteksi berbeda dari citra di editor.");
      }
      const skipped = result.unlabeled_count
        ? `${result.unlabeled_count} kandidat tanpa kelas yang jelas disaring.`
        : "";
      if (!result.detections.length) {
        detectStatus.textContent = skipped || "Tidak ada kandidat untuk pilihan ini.";
        if (!boxes.length) canvas.dispatchEvent(new Event("detection-empty"));
        return;
      }
      // Hasil yang jenisnya sama dan hampir berimpit dengan kotak lama dilewati supaya satu lesi tidak terhitung dua kali.
      const existing = append ? boxes.map(box => [box.getAttr("classCode"), bboxFor(box)]) : [];
      const added = result.detections.filter(({ label, bbox }) =>
        !existing.some(([code, area]) => code === (label || "") && overlap(area, bbox) >= 0.5));
      const repeated = result.detections.length - added.length;
      if (!added.length) {
        detectStatus.textContent = `Tidak ada kotak baru: ${repeated} hasil sama dengan kotak yang sudah ada.`;
        return;
      }
      const maxAnnotations = Number(canvas.dataset.maxAnnotations);
      if ((append ? boxes.length : 0) + added.length > maxAnnotations) {
        detectStatus.textContent = `Maksimal ${maxAnnotations} kotak per citra. Kurangi anotasi atau pilih lesi yang lebih spesifik.`;
        return;
      }
      if (!append && boxes.length && !window.confirm(
        "Ganti semua kotak di editor dengan hasil baru? Anotasi di riwayat berubah setelah kamu menyimpan."
      )) {
        detectStatus.textContent = "Pemuatan kotak dibatalkan.";
        return;
      }
      if (!append) {
        transformer.nodes([]);
        for (const box of boxes) box.destroy();
        boxes.length = 0;
        boxesVersion += 1;
      }
      page = Math.floor(boxes.length / PAGE_SIZE);
      addAnnotations(added);
      const counts = Object.fromEntries(result.requested_labels.map(label => [label, 0]));
      for (const { label } of added) {
        const name = label || "Belum diklasifikasikan";
        counts[name] = (counts[name] ?? 0) + 1;
      }
      const breakdown = Object.entries(counts).filter(([, count]) => count).map(([label, count]) => `${count} ${label}`).join(", ");
      detectionSummary.textContent = `${added.length} kotak baru dari ${modelName}: ${breakdown}.${repeated ? ` ${repeated} dilewati karena sudah ada.` : ""}${skipped ? ` ${skipped}` : ""}`;
      detectionSummary.hidden = false;
      markDirty();
      setMode("select");
      editToggle.disabled = false;
      editToggle.click();
      showToast(repeated
        ? `${added.length} kotak baru ditambahkan, ${repeated} dilewati karena sudah ada.`
        : `${added.length} kotak baru · ${boxes.length} kotak di editor. Tinjau lalu simpan.`, true);
      detectStatus.textContent = "";
    } catch (error) {
      detectStatus.textContent = error.message || "Deteksi gagal. Coba lagi.";
    } finally {
      detectButton.disabled = false;
      detectModel.disabled = false;
      detectResultMode.disabled = false;
      detectQuery.disabled = false;
      editToggle.disabled = false;
    }
  });

  window.addEventListener("beforeunload", event => {
    if (dirty && !canvas.dataset.leaving) event.preventDefault();
  });

  // Muat kotak yang tersimpan di database; dipakai saat awal dan saat perubahan dibuang.
  async function loadSaved() {
    const response = await fetch(canvas.dataset.annotationsUrl);
    if (!response.ok) throw new Error("Anotasi tersimpan tidak dapat dimuat.");
    const annotations = await response.json();
    transformer.nodes([]);
    for (const box of boxes) box.destroy();
    boxes.length = 0;
    boxesVersion += 1;
    selected = null;
    page = 0;
    addAnnotations(annotations);
    transformer.moveToTop();
    dirty = false;
  }

  try {
    await loadSaved();
    detectButton.disabled = false;
  } catch {
    detectStatus.textContent = "Anotasi tersimpan tidak dapat dimuat. Muat ulang halaman.";
    status.textContent = detectStatus.textContent;
  }

  canvas.addEventListener("editor-revert", async () => {
    detectionSummary.hidden = true;
    detectButton.disabled = true;
    try {
      await loadSaved();
      detectButton.disabled = false;
    } catch {
      detectStatus.textContent = "Anotasi tersimpan tidak dapat dimuat. Muat ulang halaman.";
      status.textContent = detectStatus.textContent;
    }
    setMode("select");
    updateSaveState();
  });

  new ResizeObserver(fitImage).observe(canvas);
  fitImage();
  for (const button of tools.querySelectorAll("button")) button.disabled = false;
  setMode("select");
  updateSaveState();
}

startEditor().catch(() => {
  status.textContent = "Citra gagal dimuat. Buka kembali citra dari riwayat unggahan.";
});
})();
