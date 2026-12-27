(() => {
const canvas = document.querySelector("#editor-canvas");
const tools = document.querySelector("#editor-tools");
const status = document.querySelector("#editor-status");
const labels = document.querySelector("#editor-label");
const list = document.querySelector("#editor-list");
const boxSource = document.querySelector("#editor-box-source");
const coordinates = document.querySelector("#editor-coordinates");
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
const compare = document.querySelector("#threshold-compare");
const compareRows = document.querySelector("#threshold-rows");
const comparePreview = document.querySelector("#threshold-preview");
const compareHint = document.querySelector("#threshold-hint");
const compareReset = document.querySelector("#threshold-reset");
const compareApply = document.querySelector("#threshold-apply");
const PAGE_SIZE = 7;
const TOAST_MS = 3000;

// Notifikasi singkat di pojok layar; elemennya dibuat sejak awal agar pembaca layar ikut mengumumkan.
const toast = document.createElement("div");
toast.className = "toast";
toast.setAttribute("role", "status");
document.body.append(toast);
let toastTimer;

function showToast(message, ok) {
  const icon = document.createElement("span");
  icon.setAttribute("aria-hidden", "true");
  icon.textContent = ok ? "✓" : "✕";
  toast.replaceChildren(icon, message);
  toast.dataset.state = ok ? "success" : "error";
  toast.classList.add("is-visible");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => toast.classList.remove("is-visible"), TOAST_MS);
}
const classColors = { MA: "#ff7189", HE: "#ff9957", EX: "#f5da73", SE: "#83e1ea" };
const unclassifiedColor = "#d8d8d8";
const lesionNames = { MA: "Mikroaneurisma", HE: "Perdarahan", EX: "Eksudat keras", SE: "Eksudat lunak" };
const GHOST_DASH = [6, 4];
const modeHelp = {
  select: "Pilih kotak dari kanvas atau daftar, lalu geser atau ubah ukurannya.",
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
    enabledAnchors: ["top-left", "top-right", "bottom-left", "bottom-right"],
  });
  imageLayer.add(new Konva.Image({ image, width, height }));
  annotationLayer.add(transformer);
  stage.add(imageLayer, annotationLayer);

  const boxes = [];
  let page = 0;
  let dirty = false;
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

  function showCoordinates() {
    coordinates.textContent = selected
      ? `Koordinat xyxy: ${bboxFor(selected).map(Math.round).join(", ")} px` : "";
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
    if (selected) labels.value = selected.getAttr("classCode");
    if (mode === "draw" && !labels.value) labels.value = "MA";

    const pages = Math.max(1, Math.ceil(boxes.length / PAGE_SIZE));
    if (selected) page = Math.floor(boxes.indexOf(selected) / PAGE_SIZE);
    page = Math.min(page, pages - 1);
    const first = page * PAGE_SIZE;
    list.replaceChildren(...boxes.slice(first, first + PAGE_SIZE).map((box, offset) => {
      const item = document.createElement("li");
      const button = document.createElement("button");
      button.type = "button";
      button.textContent = `Kotak ${first + offset + 1} · ${box.getAttr("classCode") || "Belum diklasifikasikan"}`;
      button.setAttribute("aria-pressed", String(box === selected));
      button.addEventListener("click", () => setMode("select", box));
      item.append(button);
      return item;
    }));
    pager.hidden = boxes.length <= PAGE_SIZE;
    pageInfo.textContent = `Halaman ${page + 1} dari ${pages}`;
    pagePrev.disabled = page === 0;
    pageNext.disabled = page >= pages - 1;
    showCoordinates();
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
      showCoordinates();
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
      showCoordinates();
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
    const classCode = labels.value;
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
    selected.setAttrs({ classCode: labels.value, stroke: classColors[labels.value] });
    markDirty();
    refreshControls();
  });
  deleteButton.addEventListener("click", () => {
    if (!selected) return;
    boxes.splice(boxes.indexOf(selected), 1);
    const gone = pool?.items.find(item => item.node === selected);
    if (gone) {
      gone.removed = true;
      gone.node = null;
    }
    selected.destroy();
    markDirty();
    setMode("select");
    updateCompare();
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
    const created = items.map(({ label, bbox: [x1, y1, x2, y2], score, phrase }) => createBox({
      classCode: label || "", x: x1, y: y1, width: x2 - x1, height: y2 - y1,
      score, phrase,
    }));
    transformer.moveToTop();
    return created;
  }

  // ---- Bandingkan threshold ----
  // `pool` berisi hasil deteksi terakhir: kotak yang lolos threshold bawaan (punya node di editor) dan
  // kandidat di bawahnya (belum punya node). Slider hanya memberi pratinjau; "Terapkan" mengubah editor.
  let pool = null;
  const ghosts = [];
  const fmt = value => value.toFixed(2);

  function poolActive(item) {
    return !item.removed;
  }

  function clearPreview() {
    for (const ghost of ghosts) ghost.destroy();
    ghosts.length = 0;
    if (!pool) return;
    for (const item of pool.items) {
      if (item.node && boxes.includes(item.node)) {
        item.node.opacity(1);
        item.node.dash([]);
      }
    }
  }

  function planTrial() {
    const add = [];
    const drop = [];
    for (const item of pool.items.filter(poolActive)) {
      const shown = item.score >= pool.trial[item.label];
      const present = item.node && boxes.includes(item.node);
      if (shown && !present) add.push(item);
      if (!shown && present) drop.push(item);
    }
    return { add, drop };
  }

  function updateCompare() {
    if (!pool) return;
    clearPreview();
    const { add, drop } = planTrial();
    for (const item of add) {
      const [x1, y1, x2, y2] = item.bbox;
      const ghost = new Konva.Rect({
        x: x1, y: y1, width: x2 - x1, height: y2 - y1,
        stroke: classColors[item.label] ?? unclassifiedColor, strokeWidth: 2, dash: GHOST_DASH,
        strokeScaleEnabled: false, listening: false, fill: "rgba(255, 255, 255, 0.04)",
      });
      annotationLayer.add(ghost);
      ghosts.push(ghost);
    }
    for (const item of drop) {
      item.node.opacity(0.3);
      item.node.dash(GHOST_DASH);
    }
    transformer.moveToTop();
    for (const row of compareRows.children) {
      const code = row.dataset.label;
      const items = pool.items.filter(item => poolActive(item) && item.label === code);
      const atDefault = items.filter(item => item.score >= pool.defaults[code]).length;
      const atTrial = items.filter(item => item.score >= pool.trial[code]).length;
      const diff = atTrial - atDefault;
      row.querySelector("output").textContent = fmt(pool.trial[code]);
      row.querySelector(".threshold-counts").innerHTML =
        `Default ${fmt(pool.defaults[code])} → <b>${atDefault}</b> kotak · ` +
        `Coba ${fmt(pool.trial[code])} → <b>${atTrial}</b> kotak` +
        (diff ? ` (${diff > 0 ? "+" : "−"}${Math.abs(diff)})` : "");
    }
    comparePreview.textContent = add.length || drop.length
      ? `Pratinjau di kanvas: ${add.length} kotak bertambah (garis putus-putus), ${drop.length} kotak berkurang (pudar). ` +
        "Simpan tidak ikut menyimpan pratinjau; klik “Terapkan ke editor” dulu."
      : "Pratinjau sama dengan kotak yang ada di editor.";
    compareApply.disabled = !(add.length || drop.length);
  }

  function resetCompare() {
    clearPreview();
    pool = null;
    compare.hidden = true;
    compareRows.replaceChildren();
    comparePreview.textContent = "";
  }

  function setupCompare(result, nodes) {
    resetCompare();
    // Server lama (belum mengirim threshold) tidak punya fitur ini: sembunyikan saja.
    if (!result.thresholds || !Array.isArray(result.candidates)) return;
    const codes = Object.keys(result.thresholds);
    const items = [
      ...result.detections.map((detection, index) => ({ ...detection, node: nodes[index] })),
      ...result.candidates.map(candidate => ({ ...candidate, node: null })),
    ].filter(item => codes.includes(item.label));
    const raiseOnly = result.threshold_scope === "raise_only";
    pool = { items, defaults: { ...result.thresholds }, trial: { ...result.thresholds } };
    compareHint.textContent = raiseOnly
      ? "Perintah posisi/ukuran tunggal: hanya menaikkan threshold yang bisa dibandingkan."
      : "Geser untuk melihat berapa kotak yang muncul bila threshold berbeda dari yang sudah kita tetapkan.";
    compareRows.replaceChildren(...codes.map(code => {
      const row = document.createElement("li");
      row.className = "threshold-row";
      row.dataset.label = code;
      const chip = document.createElement("span");
      chip.className = "class-legend-code";
      chip.textContent = code;
      chip.title = lesionNames[code] ?? code;
      const slider = document.createElement("input");
      slider.type = "range";
      slider.step = "0.01";
      const floor = raiseOnly ? pool.defaults[code] : (result.threshold_floors?.[code] ?? 0);
      slider.min = String(Math.min(pool.defaults[code], Math.ceil(floor * 100) / 100));
      slider.max = String(Math.max(0.9, pool.defaults[code]));
      slider.value = String(pool.defaults[code]);
      slider.setAttribute("aria-label", `Threshold ${lesionNames[code] ?? code}`);
      slider.addEventListener("input", () => {
        pool.trial[code] = Number(slider.value);
        updateCompare();
      });
      const value = document.createElement("output");
      const counts = document.createElement("p");
      counts.className = "threshold-counts";
      row.append(chip, slider, value, counts);
      return row;
    }));
    compare.hidden = false;
    updateCompare();
  }

  compareReset.addEventListener("click", () => {
    if (!pool) return;
    pool.trial = { ...pool.defaults };
    for (const row of compareRows.children) row.querySelector("input").value = String(pool.defaults[row.dataset.label]);
    updateCompare();
  });

  compareApply.addEventListener("click", () => {
    if (!pool) return;
    const { add, drop } = planTrial();
    const maxAnnotations = Number(canvas.dataset.maxAnnotations);
    if (boxes.length - drop.length + add.length > maxAnnotations) {
      comparePreview.textContent = `Maksimal ${maxAnnotations} kotak per citra. Naikkan threshold atau hapus kotak lain.`;
      return;
    }
    clearPreview();
    for (const item of drop) {
      boxes.splice(boxes.indexOf(item.node), 1);
      item.node.destroy();
      item.node = null;
    }
    for (const item of add) {
      const [x1, y1, x2, y2] = item.bbox;
      item.node = createBox({
        classCode: item.label, x: x1, y: y1, width: x2 - x1, height: y2 - y1,
        score: item.score, phrase: item.phrase,
      });
    }
    transformer.moveToTop();
    markDirty();
    setMode("select");
    updateCompare();
    showToast(`Threshold diterapkan · ${add.length} kotak bertambah, ${drop.length} berkurang. Tinjau lalu simpan.`, true);
  });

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
      resetCompare();
      if (!append) {
        transformer.nodes([]);
        for (const box of boxes) box.destroy();
        boxes.length = 0;
      }
      page = Math.floor(boxes.length / PAGE_SIZE);
      const newNodes = addAnnotations(result.detections);
      setupCompare(result, newNodes);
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
    resetCompare();
    transformer.nodes([]);
    for (const box of boxes) box.destroy();
    boxes.length = 0;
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
  labels.disabled = false;
  setMode("select");
  updateSaveState();
}

startEditor().catch(() => {
  status.textContent = "Citra gagal dimuat. Buka kembali citra dari riwayat unggahan.";
});
})();
