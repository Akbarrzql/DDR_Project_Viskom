// Pasien dan kunjungan: dialog tambah/ubah pasien, hubungkan kasus, formulir foto, dan perbandingan.
(() => {
  "use strict";
  const $ = (selector, root = document) => root.querySelector(selector);

  // Kirim data; galat server (detail) dilempar sebagai Error supaya formulir menampilkannya apa adanya.
  async function send(url, method, body) {
    const json = body && !(body instanceof FormData);
    const response = await fetch(url, {
      method,
      headers: json ? { "Content-Type": "application/json" } : {},
      body: json ? JSON.stringify(body) : body,
    });
    const result = response.status === 204 ? null : await response.json().catch(() => ({}));
    if (!response.ok) {
      throw new Error(typeof result?.detail === "string" ? result.detail : "Data gagal disimpan. Periksa isian lalu coba lagi.");
    }
    return result;
  }

  // Satu pengiriman pada satu waktu, supaya klik ganda tidak membuat data ganda.
  function onSubmit(form, error, run) {
    form.addEventListener("submit", async event => {
      event.preventDefault();
      const button = $("[type=submit]", form);
      if (button.disabled) return;
      error.textContent = "";
      button.disabled = true;
      try {
        await run();
      } catch (problem) {
        error.textContent = problem instanceof TypeError ? "Server tidak bisa dihubungi. Coba lagi." : problem.message;
      } finally {
        button.disabled = false;
      }
    });
  }

  document.addEventListener("click", event => {
    const opener = event.target.closest("[data-open-dialog]");
    if (opener) document.getElementById(opener.dataset.openDialog).showModal();
    const closer = event.target.closest("[data-close-dialog]");
    if (closer) closer.closest("dialog").close();
  });

  // --- Tambah atau ubah pasien. Di halaman yang punya pilihan pasien, pasien baru langsung terpilih. ---
  const patientForm = $("[data-patient-form]");
  if (patientForm) {
    onSubmit(patientForm, $(".dialog-error", patientForm), async () => {
      const patient = await send(patientForm.getAttribute("action"), patientForm.dataset.method, {
        name: patientForm.elements.name.value, rm: patientForm.elements.rm.value, birth_year: patientForm.elements.birth_year.value,
      });
      const selects = document.querySelectorAll("[data-patient-select]");
      if (!selects.length) return window.location.assign(patient.url);
      for (const select of selects) {
        const option = new Option(`${patient.name} · ${patient.rm} · Lahir ${patient.birth_year}`, patient.id);
        Object.assign(option.dataset, { name: patient.name, rm: patient.rm, year: patient.birth_year });
        select.add(option);
        select.value = patient.id;
        select.dispatchEvent(new Event("change", { bubbles: true }));
      }
      patientForm.reset();
      patientForm.closest("dialog").close();
    });
  }

  // --- Hapus pasien. Jumlah foto yang disetujui dikirim ke server; kalau sudah berubah, tidak ada yang dihapus. ---
  const deleteForm = $("[data-delete-form]");
  if (deleteForm) {
    document.addEventListener("click", event => {
      const button = event.target.closest("[data-delete-patient]");
      if (!button) return;
      const { name, photos, visits, deletePatient } = button.dataset;
      Object.assign(deleteForm.dataset, { url: `${deletePatient}?foto=${photos}`, name });
      $("h2", deleteForm).textContent = `Hapus ${name}?`;
      $(".dialog-note", deleteForm).textContent = Number(photos)
        ? `${photos} foto dari ${visits} kunjungan, beserta kotak, hasil deteksi, dan konsultasinya, ikut terhapus. Ini tidak bisa dikembalikan.`
        : "Data pasien ini akan dihapus dan tidak bisa dikembalikan.";
      $("[type=submit]", deleteForm).textContent = Number(photos) ? `Hapus pasien dan ${photos} foto` : "Hapus pasien";
      $(".dialog-error", deleteForm).textContent = "";
      deleteForm.closest("dialog").showModal();
    });
    onSubmit(deleteForm, $(".dialog-error", deleteForm), async () => {
      await send(deleteForm.dataset.url, "DELETE");
      sessionStorage.setItem("patient-flash", `${deleteForm.dataset.name} dihapus.`);
      // Dari daftar: tetap di halaman dan saringan yang sama.
      if (window.location.pathname === "/dokter/pasien") window.location.reload();
      else window.location.assign("/dokter/pasien");
    });
  }
  const flash = $("[data-patient-flash]");
  if (flash && sessionStorage.getItem("patient-flash")) {
    flash.textContent = sessionStorage.getItem("patient-flash");
    sessionStorage.removeItem("patient-flash");
  }

  // --- Hubungkan kasus ke pasien, atau perbaiki pilihannya ---
  const linkForm = $("[data-link-form]");
  if (linkForm) {
    const fields = linkForm.elements;
    document.addEventListener("click", event => {
      const button = event.target.closest("[data-link-case]");
      if (!button) return;
      linkForm.dataset.url = button.dataset.linkCase;
      fields.patient_id.value = button.dataset.patient;
      fields.patient_id.dispatchEvent(new Event("change"));
      fields.visit_date.value = button.dataset.date;
      fields.visit_date.dispatchEvent(new Event("change"));  // isian.js menampilkan nilainya
      for (const radio of fields.eye) radio.checked = radio.value === button.dataset.eye;
      $(".dialog-error", linkForm).textContent = "";
      linkForm.closest("dialog").showModal();
    });
    onSubmit(linkForm, $(".dialog-error", linkForm), async () => {
      if (!fields.patient_id.value) throw new Error("Pilih pasien.");
      if (!fields.visit_date.value) throw new Error("Isi tanggal kunjungan.");
      if (!fields.eye.value) throw new Error("Pilih mata kanan atau kiri.");
      await send(linkForm.dataset.url, "PUT", {
        patient_id: fields.patient_id.value, visit_date: fields.visit_date.value, eye: fields.eye.value,
      });
      window.location.reload();
    });
  }

  // --- Deteksi baru: satu atau dua foto untuk satu kunjungan ---
  const visitForm = $("#visit-form");
  // Tanya server apakah fotonya tampak seperti foto retina. Yang dikirim hanya salinan kecil dan tidak disimpan.
  // Kalau pemeriksaannya sendiri gagal, dokter tidak dihalangi.
  async function looksLikeRetina(image) {
    try {
      const scale = Math.min(1, 800 / Math.max(image.naturalWidth, image.naturalHeight));
      const canvas = Object.assign(document.createElement("canvas"), {
        width: Math.round(image.naturalWidth * scale), height: Math.round(image.naturalHeight * scale) });
      if (Math.min(canvas.width, canvas.height) < 200) return true;
      canvas.getContext("2d").drawImage(image, 0, 0, canvas.width, canvas.height);
      const data = new FormData();
      data.append("image", await new Promise(done => canvas.toBlob(done, "image/jpeg", .92)), "periksa.jpg");
      return (await send("/api/photos/check", "POST", data)).retina !== false;
    } catch {
      return true;
    }
  }
  const checks = new Map();  // pemeriksaan foto yang sedang berjalan, per kolom foto
  if (visitForm) {
    for (const slot of document.querySelectorAll("[data-photo-slot]")) {
      const input = $("input", slot), drop = $(".photo-drop", slot), image = $("img", slot);
      const text = $(".drop-text", slot), button = $(".drop-button", slot), clear = $("[data-clear-photo]", slot);
      const warning = $(".photo-warning", slot);
      let url;
      const show = async () => {
        if (url) URL.revokeObjectURL(url);
        const file = input.files[0];
        url = file && URL.createObjectURL(file);
        const current = url;
        slot.classList.toggle("has-photo", Boolean(file));
        image.hidden = true;
        clear.hidden = !file;
        warning.hidden = true;
        checks.delete(slot);
        text.textContent = file ? file.name : text.dataset.empty;
        button.textContent = file ? "Ganti foto" : "Pilih foto";
        if (!file) return;
        image.src = url;
        try {
          await image.decode();
          if (current !== url) return;
          image.hidden = false;
          checks.set(slot, looksLikeRetina(image).then(retina => { if (current === url) warning.hidden = retina; }));
        } catch {
          if (current !== url) return;
          input.value = "";
          await show();
          text.textContent = "Foto tidak bisa dibuka. Pilih JPG atau PNG lain.";
        }
      };
      input.addEventListener("change", show);
      $("[data-change-photo]", slot).addEventListener("click", () => input.click());
      $("[data-keep-photo]", slot).addEventListener("click", () => {
        warning.hidden = true;
        $("#visit-error").textContent = "";
        clear.focus();
      });
      clear.addEventListener("click", () => { input.value = ""; show(); input.focus(); });
      drop.addEventListener("dragover", event => { event.preventDefault(); drop.classList.add("is-over"); });
      drop.addEventListener("dragleave", () => drop.classList.remove("is-over"));
      drop.addEventListener("drop", event => {
        event.preventDefault();
        drop.classList.remove("is-over");
        if (!event.dataTransfer.files.length) return;
        const only = new DataTransfer();
        only.items.add(event.dataTransfer.files[0]);
        input.files = only.files;
        show();
      });
    }
    visitForm.addEventListener("change", () => { $("#visit-error").textContent = ""; });
    const button = $("[type=submit]", visitForm), label = button.textContent;
    onSubmit(visitForm, $("#visit-error"), async () => {
      const { patient_id, visit_date, image_right, image_left } = visitForm.elements;
      if (!patient_id.value) throw new Error("Pilih pasien, atau tambahkan pasien baru.");
      if (!visit_date.value) throw new Error("Isi tanggal kunjungan.");
      if (!image_right.files.length && !image_left.files.length) throw new Error("Pilih paling sedikit satu foto.");
      await Promise.all(checks.values());
      const doubtful = $(".photo-warning:not([hidden])", visitForm);
      if (doubtful) {
        doubtful.scrollIntoView({ block: "center" });
        throw new Error("Ada foto yang tidak tampak seperti foto retina. Ganti fotonya, atau pilih Tetap pakai.");
      }
      const data = new FormData(visitForm);
      for (const input of [image_right, image_left]) if (!input.files.length) data.delete(input.name);
      button.textContent = "Menyimpan…";
      try {
        const [first] = await send(visitForm.getAttribute("action"), "POST", data);
        // ?baru=1: halaman kasus tetap berada di alur deteksi, bukan dianggap dibuka dari riwayat.
        window.location.assign(`${first.review_url}?baru=1`);
      } finally {
        button.textContent = label;
      }
    });
  }

  // --- Perbandingan ---
  const compareForm = $("[data-auto-submit]");
  compareForm?.addEventListener("change", () => compareForm.submit());
  $("#show-boxes")?.addEventListener("change", event => {
    for (const layer of document.querySelectorAll(".compare-boxes")) layer.style.display = event.target.checked ? "" : "none";
  });
})();
