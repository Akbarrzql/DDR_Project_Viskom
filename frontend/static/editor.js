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
const UNDO_MS = 8000;

// Notifikasi singkat di pojok layar; elemennya dibuat sejak awal agar pembaca layar ikut mengumumkan.
const toast = document.createElement("div");
toast.className = "toast";
toast.setAttribute("role", "status");
document.body.append(toast);
let toastTimer;

function showToast(message, ok, action) {
  const icon = document.createElement("span");
  icon.setAttribute("aria-hidden", "true");
  icon.textContent = ok ? "✓" : "✕";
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
  toastTimer = setTimeout(() => toast.classList.remove("is-visible"), action ? UNDO_MS : TOAST_MS);
}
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
  stage.add(imageLayer, annotationLayer);

  const boxes = [];
  let page = 0;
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

  function showScore() {
    const score = selected?.getAttr("modelScore");
    const phrase = selected?.getAttr("modelPhrase");
    boxSource.hidden = score == null;
    boxSource.textContent = score == null ? "" :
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
      ? "Ada perubahan yang belum disimpan."
      : `Tersimpan · ${boxes.length} kotak.`);
  }

  function markDirty() {
    dirty = true;
    updateSaveState();
  }

  function refreshControls() {
    transformer.nodes(mode === "select" && selected ? [selected] : []);
    deleteButton.disabled = !selected;
    if (mode === "draw") {
      if (!getLabel()) setLabel("MA");
      labelTitle.textContent = "Jenis lesi untuk kotak baru";
    } else {
      setLabel(selected?.getAttr("classCode"));
      labelTitle.textContent = selected
        ? `Jenis lesi kotak ${boxes.indexOf(selected) + 1}` : "Pilih kotak dulu untuk mengubah lesinya";
    }
    labels.disabled = mode !== "draw" && !selected;

    const pages = Math.max(1, Math.ceil(boxes.length / PAGE_SIZE));
    if (selected) page = Math.floor(boxes.indexOf(selected) / PAGE_SIZE);
    page = Math.min(page, pages - 1);
    const first = page * PAGE_SIZE;
    list.replaceChildren(...boxes.slice(first, first + PAGE_SIZE).map((box, offset) => {
      const item = document.createElement("li");
      const button = document.createElement("button");
      button.type = "button";
      const code = box.getAttr("classCode");
      const chip = document.createElement("span");
      chip.className = "lesion-code";
      chip.textContent = code || "?";
      button.dataset.label = code || "";
      button.append(chip, `Kotak ${first + offset + 1}`, Object.assign(document.createElement("small"), {
        textContent: lesionNames[code] ?? "Belum diklasifikasikan",
      }));
      button.setAttribute("aria-pressed", String(box === selected));
      button.addEventListener("click", () => setMode("select", box));
      item.append(button);
      return item;
    }));
    pager.hidden = boxes.length <= PAGE_SIZE;
    pageInfo.textContent = `Halaman ${page + 1} dari ${pages}`;
    pagePrev.disabled = page === 0;
    pageNext.disabled = page >= pages - 1;
    showScore();
  }

  function setMode(nextMode, box = null) {
    mode = nextMode;
    selected = box;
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
  }

  function pointerInImage() {
    const pointer = stage.getRelativePointerPosition();
    return pointer && { x: limit(pointer.x, width), y: limit(pointer.y, height) };
  }

  function createBox({ classCode, x, y, width: boxWidth, height: boxHeight, score, phrase }) {
    const box = new Konva.Rect({
      x, y, width: boxWidth, height: boxHeight, classCode,
      modelScore: score, modelPhrase: phrase,
      stroke: classColors[classCode] ?? unclassifiedColor, strokeWidth: 2,
      strokeScaleEnabled: false, hitStrokeWidth: 8, listening: false,
      fill: "rgba(255, 255, 255, 0.04)",
    });
    box.on("pointerdown", event => {
      selected = event.target;
      refreshControls();
    });
    box.on("dragmove", () => {
      box.position({ x: limit(box.x(), width - box.width()), y: limit(box.y(), height - box.height()) });
      showScore();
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
    if (boxWidth < 2 || boxHeight < 2) return;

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
      ...start, classCode, stroke: classColors[classCode], strokeWidth: 2,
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
    };
    boxes.splice(index, 1);
    selected.destroy();
    markDirty();
    setMode("select");
    const version = boxesVersion;
    showToast(`Kotak ${index + 1} (${lesionNames[code] ?? "belum diklasifikasikan"}) dihapus`, true, {
      label: "Urungkan",
      run() {
        // Isi editor sudah diganti (deteksi ulang atau perubahan dibuang): kotak lama tidak relevan lagi.
        if (version !== boxesVersion) return;
        const box = createBox(removed);
        boxes.pop();
        boxes.splice(Math.min(index, boxes.length), 0, box);
        transformer.moveToTop();
        markDirty();
        setMode("select", box);
      },
    });
  }

  deleteButton.addEventListener("click", deleteSelected);

  // Tombol Delete (di Mac: delete/Backspace) menghapus kotak terpilih, kecuali saat sedang mengetik di kolom isian.
  document.addEventListener("keydown", event => {
    if (event.key !== "Delete" && event.key !== "Backspace") return;
    if (event.repeat || event.ctrlKey || event.metaKey || event.altKey) return;
    if (!selected || !canvas.offsetParent) return;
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
      if (!response.ok) throw new Error();
      dirty = false;
      saving = false;
      updateSaveState();
      showToast(`Berhasil disimpan · ${boxes.length} kotak`, true);
      canvas.dispatchEvent(new CustomEvent("annotations-saved", { detail: { count: boxes.length, annotations: payload } }));
    } catch {
      saving = false;
      updateSaveState("Gagal menyimpan. Coba lagi.");
      showToast("Gagal disimpan. Coba lagi.", false);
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
        return;
      }
      const maxAnnotations = Number(canvas.dataset.maxAnnotations);
      if ((append ? boxes.length : 0) + result.detections.length > maxAnnotations) {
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
      addAnnotations(result.detections);
      const counts = Object.fromEntries(result.requested_labels.map(label => [label, 0]));
      for (const { label } of result.detections) {
        const name = label || "Belum diklasifikasikan";
        counts[name] = (counts[name] ?? 0) + 1;
      }
      const breakdown = Object.entries(counts).filter(([, count]) => count).map(([label, count]) => `${count} ${label}`).join(", ");
      detectionSummary.textContent = `${modelName} menemukan ${result.detections.length} kotak: ${breakdown}.${skipped ? ` ${skipped}` : ""}`;
      detectionSummary.hidden = false;
      markDirty();
      setMode("select");
      editToggle.disabled = false;
      editToggle.click();
      showToast(`${result.detections.length} kotak baru · ${boxes.length} kotak di editor. Tinjau lalu simpan.`, true);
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
    if (dirty) event.preventDefault();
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
