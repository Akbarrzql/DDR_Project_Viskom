// Demo publik /coba: pilih foto contoh atau unggahan (dengan persetujuan), kirim job, pantau antrean,
// lalu tampilkan kotak hanya-baca. Token job hanya disimpan di memori halaman ini.
(function () {
  "use strict";

  const $ = (selector) => document.querySelector(selector);
  const consent = $("#try-consent");
  const fileInput = $("#try-file");
  const fileLabel = $("#try-file-label");
  const detectButton = $("#try-detect");
  const status = $("#try-status");
  const meta = $("#try-meta");
  const state = $("#try-state");
  const flow = $("#try-flow");
  const progress = $("#try-progress");
  const placeholder = $("#try-placeholder");
  const placeholderText = $("#try-placeholder-text");
  const stage = $("#try-stage");
  const image = $("#try-image");
  const svg = $("#try-svg");
  const boxLayer = $("#try-boxes");
  const result = $("#try-result");
  const summary = $("#try-summary");
  const legend = $("#try-legend");
  const empty = $("#try-empty");
  const panel = $("#try-panel");
  const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)");
  const NAMES = { MA: "titik merah kecil", HE: "bercak merah", EX: "bercak kuning", SE: "bercak putih" };
  const STATES = {
    idle: "Menunggu foto", ready: "Siap diperiksa", sending: "Mengirim", queued: "Dalam antrean",
    running: "Sedang diperiksa", done: "Selesai", failed: "Gagal",
  };

  let choice = null;      // { sampleId } atau { file }
  let objectUrl = null;
  let busy = false;
  let runningSince = null;

  function setState(key, text) {
    state.dataset.state = key;
    state.textContent = text || STATES[key];
    stage.classList.toggle("is-scanning", key === "sending" || key === "queued" || key === "running");
  }

  // Alur 1-2-3: langkah sebelum yang aktif ditandai selesai.
  function setStep(step) {
    if (!flow) return;
    const order = ["pick", "detect", "result"];
    for (const item of flow.querySelectorAll("li")) {
      const position = order.indexOf(item.dataset.step) - order.indexOf(step);
      item.dataset.state = position < 0 ? "done" : position === 0 ? "active" : "";
      if (position === 0) item.setAttribute("aria-current", "step");
      else item.removeAttribute("aria-current");
    }
  }

  function setProgress(fraction) {
    progress.hidden = fraction === null;
    if (fraction === "wait") {
      progress.dataset.mode = "wait";
      return;
    }
    delete progress.dataset.mode;
    progress.style.setProperty("--p", `${Math.round(Math.min(Math.max(fraction || 0, 0.04), 1) * 100)}%`);
  }

  function resetResult() {
    boxLayer.replaceChildren();
    svg.removeAttribute("data-focus");
    result.hidden = true;
    legend.hidden = true;
    for (const item of legend.querySelectorAll("li")) {
      item.querySelector("b").textContent = "0";
      item.querySelector("input").checked = true;
    }
  }

  function showImage(src, label) {
    resetResult();
    setProgress(null);
    placeholderText.textContent = "Memuat foto…";
    placeholder.hidden = false;
    stage.hidden = true;
    image.onload = () => {
      svg.setAttribute("viewBox", `0 0 ${image.naturalWidth} ${image.naturalHeight}`);
      stage.style.setProperty("--ratio", (image.naturalWidth / image.naturalHeight).toFixed(4));
      placeholder.hidden = true;
      stage.hidden = false;
      meta.textContent = `${label} · ${image.naturalWidth} × ${image.naturalHeight} px`;
      detectButton.disabled = busy;
      setState("ready");
      setStep("detect");
    };
    image.onerror = () => {
      placeholderText.textContent = "Foto tidak dapat dibuka. Pilih file JPG atau PNG lain.";
      meta.textContent = "Pratinjau gagal";
      choice = null;
      detectButton.disabled = true;
      setState("failed", "Foto tidak terbaca");
      setStep("pick");
    };
    image.src = src;
  }

  for (const radio of document.querySelectorAll('input[name="sample"]')) {
    radio.addEventListener("change", () => {
      if (busy || !radio.checked) return;
      confirmSwitch(radio.dataset.title.split(":")[0], radio.parentElement.querySelector("img").src, () => {
        fileInput.value = "";
        choice = { sampleId: radio.value };
        status.textContent = "";
        showImage(radio.dataset.src, radio.dataset.title);
      }, () => {
        // Batal: tandai lagi foto yang hasilnya sedang tampil.
        for (const other of document.querySelectorAll('input[name="sample"]')) {
          other.checked = Boolean(choice) && other.value === choice.sampleId;
        }
      });
    });
  }

  consent.addEventListener("change", () => {
    fileInput.disabled = !consent.checked || busy;
    fileLabel.setAttribute("aria-disabled", String(fileInput.disabled));
    if (!consent.checked && choice && choice.file) {
      choice = null;
      fileInput.value = "";
      detectButton.disabled = true;
      status.textContent = "Persetujuan dibatalkan. Pilih foto contoh atau setujui lagi untuk mengunggah.";
    }
  });

  fileInput.addEventListener("change", () => {
    const file = fileInput.files[0];
    if (!file || !consent.checked) return;
    confirmSwitch("foto yang Anda pilih dari perangkat", "", () => {
      for (const radio of document.querySelectorAll('input[name="sample"]')) radio.checked = false;
      if (objectUrl) URL.revokeObjectURL(objectUrl);
      objectUrl = URL.createObjectURL(file);
      choice = { file };
      status.textContent = "";
      showImage(objectUrl, file.name);
    }, () => { fileInput.value = ""; });
  });

  // Hasil deteksi hilang saat foto diganti, jadi tanyakan dulu. Tanpa hasil di layar, langsung ganti.
  const dialog = $("#switch-dialog");
  let onSwitch = null;

  function confirmSwitch(name, thumb, proceed, undo) {
    if (result.hidden) {
      proceed();
      return;
    }
    $("#switch-text").textContent = `Pindah ke ${name}? Hasil foto yang sekarang akan hilang dari layar.`;
    const picture = $("#switch-thumb");
    picture.hidden = !thumb;
    if (thumb) picture.src = thumb;
    onSwitch = { proceed, undo };
    dialog.returnValue = "cancel";
    dialog.showModal();
    // Fokus ke pop-up, bukan ke tombol: tanpa ini tombol pertama langsung tampil bergaris fokus.
    dialog.focus();
  }

  dialog.addEventListener("close", () => {
    const pending = onSwitch;
    onSwitch = null;
    if (pending) (dialog.returnValue === "ok" ? pending.proceed : pending.undo)();
  });
  dialog.addEventListener("click", (event) => {
    if (event.target === dialog) dialog.close("cancel");
  });

  function setBusy(on) {
    busy = on;
    detectButton.disabled = on || !choice;
    for (const input of panel.querySelectorAll("input")) input.disabled = on || (input === fileInput && !consent.checked);
    fileLabel.setAttribute("aria-disabled", String(fileInput.disabled));
    panel.setAttribute("aria-busy", String(on));
  }

  function friendlySeconds(seconds) {
    if (seconds < 60) return `sekitar ${Math.max(5, Math.round(seconds / 5) * 5)} detik`;
    return `sekitar ${Math.round(seconds / 60)} menit`;
  }

  function render(detections) {
    boxLayer.replaceChildren(...detections.map(({ label, bbox: [x1, y1, x2, y2] }, index) => {
      const rect = document.createElementNS("http://www.w3.org/2000/svg", "rect");
      rect.setAttribute("class", "preview-box");
      rect.dataset.label = label;
      rect.setAttribute("x", x1);
      rect.setAttribute("y", y1);
      rect.setAttribute("width", x2 - x1);
      rect.setAttribute("height", y2 - y1);
      rect.style.setProperty("--i", Math.min(index, 60));
      return rect;
    }));
    const counts = {};
    for (const item of legend.querySelectorAll("li")) {
      const count = detections.filter((d) => d.label === item.dataset.label).length;
      counts[item.dataset.label] = count;
      item.querySelector("b").textContent = count;
      item.dataset.empty = String(count === 0);
    }
    const found = Object.entries(counts).filter(([, count]) => count > 0)
      .map(([code, count]) => `${count} ${NAMES[code]}`);
    summary.textContent = found.length
      ? `Fundus menandai ${detections.length} bagian: ${found.join(", ")}.`
      : "";
    summary.hidden = !found.length;
    empty.hidden = detections.length > 0;
    legend.hidden = detections.length === 0;
    result.hidden = false;
    setState("done", detections.length ? `Selesai · ${detections.length} tanda` : "Selesai · tidak ada tanda");
    setStep("result");
    result.scrollIntoView({ behavior: reduceMotion.matches ? "auto" : "smooth", block: "nearest" });
  }

  legend.addEventListener("change", (event) => {
    const input = event.target.closest("input[type=checkbox]");
    if (!input) return;
    for (const rect of boxLayer.querySelectorAll(`rect[data-label="${input.value}"]`)) {
      rect.style.display = input.checked ? "" : "none";
    }
  });

  // Arahkan kursor atau fokus ke satu jenis lesi: kotak jenis lain diredupkan.
  function focusLabel(event) {
    const item = event.target.closest("li[data-label]");
    if (item && item.querySelector("input").checked) svg.dataset.focus = item.dataset.label;
    else svg.removeAttribute("data-focus");
  }
  legend.addEventListener("pointerover", focusLabel);
  legend.addEventListener("focusin", focusLabel);
  legend.addEventListener("pointerleave", () => svg.removeAttribute("data-focus"));
  legend.addEventListener("focusout", () => svg.removeAttribute("data-focus"));

  async function poll(jobId, token) {
    try {
      const response = await fetch(`/api/public/jobs/${jobId}`, { headers: { "X-Job-Token": token } });
      const body = await response.json();
      if (!response.ok) throw new Error(body.detail || "Hasil tidak ditemukan.");
      if (body.status === "queued") {
        setState("queued", body.position > 1 ? `Antrean ke-${body.position}` : "Berikutnya");
        setProgress("wait");
        status.textContent = `Dalam antrean (posisi ${body.position}). Perkiraan ${friendlySeconds(body.eta_seconds)}.`;
      } else if (body.status === "running") {
        runningSince = runningSince || Date.now();
        const elapsed = (Date.now() - runningSince) / 1000;
        setState("running");
        setProgress(elapsed / (elapsed + body.eta_seconds));
        status.textContent = `Fundus sedang memeriksa foto… ${friendlySeconds(body.eta_seconds)} lagi.`;
      } else if (body.status === "done") {
        setProgress(1);
        status.textContent = "Selesai. Hasil tampil di foto.";
        render(body.result.detections);
        setBusy(false);
        setTimeout(() => setProgress(null), 800);
        return;
      } else {
        throw new Error(body.error || "Pemeriksaan foto gagal. Silakan coba lagi.");
      }
      setTimeout(() => poll(jobId, token), 2000);
    } catch (error) {
      status.textContent = error.message;
      setState("failed");
      setProgress(null);
      setStep("detect");
      setBusy(false);
    }
  }

  detectButton.addEventListener("click", async () => {
    if (!choice || busy) return;
    resetResult();
    setBusy(true);
    runningSince = null;
    setState("sending");
    setProgress("wait");
    status.textContent = "Mengirim foto…";
    const data = new FormData();
    if (choice.file) {
      data.append("image", choice.file);
      data.append("consent", "true");
    } else {
      data.append("sample_id", choice.sampleId);
    }
    try {
      const response = await fetch("/api/public/jobs", { method: "POST", body: data });
      const body = await response.json();
      if (!response.ok) throw new Error(typeof body.detail === "string" ? body.detail : "Foto tidak bisa diproses.");
      poll(body.job_id, body.token);
    } catch (error) {
      status.textContent = error.message;
      setState("failed");
      setProgress(null);
      setBusy(false);
    }
  });
})();
