// Kolom isian situs yang menggantikan bawaan browser: kalender untuk <input type="date" max="hari ini">, dan pencarian
// pasien untuk <select data-patient-select>. Nilainya tetap tersimpan di elemen asli; yang mengubahnya dari kode
// mengirim event "change" supaya tampilannya ikut. Tanpa dukungan popover, elemen asli tetap dipakai.
(() => {
  "use strict";
  if (!("popover" in HTMLElement.prototype)) return;
  const toDate = value => new Date(value + "T12:00:00");
  const toText = day => [day.getFullYear(), String(day.getMonth() + 1).padStart(2, "0"), String(day.getDate()).padStart(2, "0")].join("-");
  const say = (value, options) => toDate(value).toLocaleDateString("id-ID", options);
  const FULL = { weekday: "long", day: "numeric", month: "long", year: "numeric" };
  const icon = path => `<svg aria-hidden="true" width="20" height="20" viewBox="0 0 512 512" fill="none" stroke="currentColor" stroke-width="38" stroke-linecap="round" stroke-linejoin="round">${path}</svg>`;

  const make = (tag, className, text = "") => Object.assign(document.createElement(tag), { className, textContent: text });

  // Tombol pembuka mengambil alih label elemen asli.
  function takeLabel(field, button) {
    const label = field.labels[0];
    label.id ||= `label-${field.id}`;
    button.id = field.id;
    field.removeAttribute("id");
    button.setAttribute("aria-labelledby", `${label.id} ${button.id}`);
  }
  // Kartu muncul di bawah tombol, atau di atasnya bila tidak muat, dan mengikuti saat halaman digulir.
  function attach(button, card, height, width, onOpen, onShown) {
    card.popover = "auto";
    button.after(card);
    button.popoverTargetElement = card;
    const place = () => {
      const at = button.getBoundingClientRect(), room = visualViewport?.height ?? innerHeight, gap = 6;
      const wide = width ?? at.width;
      card.style.width = `${wide}px`;
      card.style.maxHeight = `${Math.min(height, room - 16)}px`;
      card.style.left = `${Math.max(8, Math.min(at.left, document.documentElement.clientWidth - wide - 8))}px`;
      const below = room - at.bottom - gap >= height, above = !below && at.top - gap >= height;
      card.style.top = below ? `${at.bottom + gap}px` : above ? "auto" : `${Math.max(8, room - height - 8)}px`;
      card.style.bottom = above ? `${innerHeight - at.top + gap}px` : "auto";
    };
    card.addEventListener("beforetoggle", event => {
      if (event.newState !== "open") return;
      onOpen();
      place();
    });
    card.addEventListener("toggle", event => {
      const open = event.newState === "open", change = open ? "addEventListener" : "removeEventListener";
      if (open) onShown();
      window[change]("resize", place);
      window.visualViewport?.[change]("resize", place);
      document[change]("scroll", place, true);
    });
  }

  function calendar(input) {
    const today = input.max;
    const button = document.createElement("button");
    button.type = "button";
    button.className = "date-field";
    button.innerHTML = `<span></span>${icon('<rect x="48" y="80" width="416" height="384" rx="48"/><path d="M128 48v32M384 48v32M464 160H48"/>')}`;
    const card = document.createElement("div");
    card.className = "date-pop";
    card.setAttribute("role", "dialog");
    card.setAttribute("aria-label", "Pilih tanggal");
    card.innerHTML = `
      <div class="date-pop-head">
        <button type="button" data-title aria-live="polite"></button>
        <button type="button" data-step="-1">${icon('<path d="M328 112 184 256l144 144"/>')}</button>
        <button type="button" data-step="1">${icon('<path d="m184 112 144 144-144 144"/>')}</button>
      </div>
      <div class="date-pop-names" aria-hidden="true">${["Sen", "Sel", "Rab", "Kam", "Jum", "Sab", "Min"].map(name => `<span>${name}</span>`).join("")}</div>
      <div class="date-pop-grid"></div>
      <div class="date-pop-foot"><button type="button" data-today>Hari ini</button></div>`;
    takeLabel(input, button);
    input.type = "hidden";
    input.after(button);

    const title = card.querySelector("[data-title]"), grid = card.querySelector(".date-pop-grid");
    const [back, next] = card.querySelectorAll("[data-step]");
    let focused = today, choosingMonth = false;

    const showValue = () => {
      button.firstElementChild.textContent = input.value ? say(input.value, { day: "numeric", month: "long", year: "numeric" }) : "Pilih tanggal";
      button.classList.toggle("is-empty", !input.value);
    };
    function cell(text, value, name, pressed, current, off) {
      const item = document.createElement("button");
      item.type = "button";
      item.textContent = text;
      item.dataset.value = value;
      item.setAttribute("aria-label", name);
      item.setAttribute("aria-pressed", String(pressed));
      if (current) item.setAttribute("aria-current", "date");
      item.disabled = off;
      item.tabIndex = value === focused ? 0 : -1;
      grid.append(item);
      return item;
    }
    function draw() {
      const year = Number(focused.slice(0, 4)), month = Number(focused.slice(5, 7)), key = focused.slice(0, 7);
      card.classList.toggle("is-months", choosingMonth);
      grid.replaceChildren();
      if (choosingMonth) {
        title.textContent = year;
        for (let number = 1; number <= 12; number++) {
          const of = `${year}-${String(number).padStart(2, "0")}`;
          const value = of === key ? focused : `${of}-01`;
          cell(say(value, { month: "short" }), value, say(value, { month: "long", year: "numeric" }), input.value.startsWith(of), today.startsWith(of), of > today.slice(0, 7));
        }
      } else {
        title.textContent = say(focused, { month: "long", year: "numeric" });
        const last = new Date(year, month, 0).getDate();
        for (let number = 1; number <= last; number++) {
          const value = `${key}-${String(number).padStart(2, "0")}`;
          const item = cell(number, value, say(value, FULL), value === input.value, value === today, value > today);
          if (number === 1) item.style.gridColumnStart = (toDate(value).getDay() + 6) % 7 + 1;
        }
      }
      title.setAttribute("aria-label", `${title.textContent}, ${choosingMonth ? "kembali ke tanggal" : "pilih bulan lain"}`);
      const unit = choosingMonth ? "Tahun" : "Bulan";
      back.setAttribute("aria-label", `${unit} sebelumnya`);
      next.setAttribute("aria-label", `${unit} berikutnya`);
      back.disabled = year <= 1900 && (choosingMonth || month === 1);
      next.disabled = choosingMonth ? year >= Number(today.slice(0, 4)) : key >= today.slice(0, 7);
    }
    function moveTo(value, focus) {
      focused = value > today ? today : value < "1900-01-01" ? "1900-01-01" : value;
      draw();
      if (focus) grid.querySelector('[tabindex="0"]').focus();
    }
    function shiftMonths(value, amount) {
      const day = toDate(value), wanted = day.getDate();
      day.setDate(1);
      day.setMonth(day.getMonth() + amount);
      day.setDate(Math.min(wanted, new Date(day.getFullYear(), day.getMonth() + 1, 0).getDate()));
      return toText(day);
    }
    const shiftDays = (value, amount) => { const day = toDate(value); day.setDate(day.getDate() + amount); return toText(day); };
    function choose(value) {
      input.value = value;
      card.hidePopover();
      button.focus();
      input.dispatchEvent(new Event("change", { bubbles: true }));
    }
    attach(button, card, 412, 328, () => { choosingMonth = false; moveTo(input.value || today); },
      () => grid.querySelector('[tabindex="0"]').focus({ preventScroll: true }));
    card.addEventListener("click", event => {
      const pressed = event.target.closest("button");
      if (!pressed) return;
      if (pressed.dataset.step) moveTo(shiftMonths(focused, pressed.dataset.step * (choosingMonth ? 12 : 1)));
      else if (pressed === title) { choosingMonth = !choosingMonth; draw(); }
      else if ("today" in pressed.dataset) choose(today);
      else if (choosingMonth) { choosingMonth = false; moveTo(pressed.dataset.value, true); }
      else choose(pressed.dataset.value);
    });
    grid.addEventListener("keydown", event => {
      const row = choosingMonth ? 3 : 7;
      const step = { ArrowLeft: -1, ArrowRight: 1, ArrowUp: -row, ArrowDown: row }[event.key];
      const page = { PageUp: -1, PageDown: 1 }[event.key];
      if (!step && !page) return;
      event.preventDefault();
      if (page) moveTo(shiftMonths(focused, page * (choosingMonth ? 12 : 1)), true);
      else moveTo(choosingMonth ? shiftMonths(focused, step) : shiftDays(focused, step), true);
    });
    input.addEventListener("change", showValue);
    window.addEventListener("pageshow", showValue);
    showValue();
  }

  // Kolom ketik: daftar baru muncul setelah ada huruf, paling banyak LIMIT pasien. Yang terpilih tampil sebagai nama lengkap dengan tombol Ganti.
  function patientSearch(select) {
    const LIMIT = 4;
    const field = make("div", "patient-search-field");
    field.innerHTML = icon('<path d="M221.09 64a157.09 157.09 0 1 0 157.09 157.09A157.1 157.1 0 0 0 221.09 64M338.29 338.29 448 448"/>');
    const input = make("input", "");
    const list = make("ul", "patient-pop-list");
    list.id = `daftar-${select.id}`;
    list.setAttribute("role", "listbox");
    list.setAttribute("aria-label", "Pasien yang cocok");
    for (const [name, value] of Object.entries({ type: "text", role: "combobox", maxlength: 80, autocomplete: "off", autocapitalize: "words", spellcheck: "false", enterkeyhint: "done",
      placeholder: "Ketik nama pasien", "aria-autocomplete": "list", "aria-expanded": "false", "aria-controls": list.id })) input.setAttribute(name, value);
    const status = make("p", "patient-pop-status");
    status.setAttribute("role", "status");
    const add = make("button", "patient-pop-add");
    add.type = "button";
    const card = make("div", "patient-pop");
    card.popover = "manual";
    card.append(list, status, add);
    field.append(input);
    const chosenField = make("div", "patient-field");
    const label = select.labels[0];
    label.id ||= `label-${select.id}`;
    chosenField.setAttribute("role", "group");
    chosenField.setAttribute("aria-labelledby", label.id);
    const change = make("button", "text-button", "Ganti");
    change.type = "button";
    change.setAttribute("aria-label", "Ganti pasien");
    input.id = select.id;
    select.removeAttribute("id");
    select.hidden = true;
    select.after(field, card, chosenField);

    const patients = () => [...select.options].filter(option => option.value).map(option => ({ id: option.value, ...option.dataset }));
    const nameOf = patient => patient.name || patient.rm;
    const detail = patient => `${patient.name ? patient.rm + " · " : ""}Lahir ${patient.year}`;
    const avatar = patient => {
      const words = nameOf(patient).split(/\s+/).filter(word => !word.endsWith("."));
      const mark = make("i", "patient-avatar", (patient.name ? words.slice(0, 2).map(word => word[0]).join("") : "").toUpperCase() || "#");
      mark.setAttribute("aria-hidden", "true");
      return mark;
    };
    function marked(tag, text, words) {
      const holder = make(tag, ""), low = text.toLowerCase();
      const hit = words.map(word => [low.indexOf(word), word.length]).find(([at]) => at >= 0);
      if (!hit) holder.textContent = text;
      else holder.append(text.slice(0, hit[0]), make("mark", "", text.slice(hit[0], hit[0] + hit[1])), text.slice(hit[0] + hit[1]));
      return holder;
    }
    let active = -1;
    function point(index) {
      const items = [...list.children];
      active = items.length ? (index + items.length) % items.length : -1;
      items.forEach((item, at) => item.classList.toggle("is-active", at === active));
      if (active < 0) return input.removeAttribute("aria-activedescendant");
      input.setAttribute("aria-activedescendant", items[active].id);
      items[active].scrollIntoView({ block: "nearest" });
    }
    // Di bawah kolom; pindah ke atas hanya bila di sana lebih lega. Tidak pernah menutupi kolomnya, termasuk saat papan ketik ponsel terbuka.
    function place() {
      const at = field.getBoundingClientRect(), gap = 6;
      card.style.width = `${at.width}px`;
      card.style.left = `${at.left}px`;
      card.style.maxHeight = "none";
      const below = (visualViewport?.height ?? innerHeight) - at.bottom - gap - 8, above = at.top - gap - 8;
      const up = card.offsetHeight > below && above > below;
      card.style.maxHeight = `${Math.max(120, up ? above : below)}px`;
      card.style.top = up ? "auto" : `${at.bottom + gap}px`;
      card.style.bottom = up ? `${innerHeight - at.top + gap}px` : "auto";
    }
    function toggle(open) {
      if (open !== card.matches(":popover-open")) {
        card.togglePopover(open);
        input.setAttribute("aria-expanded", String(open));
        const listen = open ? "addEventListener" : "removeEventListener";
        window[listen]("resize", place);
        window.visualViewport?.[listen]("resize", place);
        document[listen]("scroll", place, true);
      }
      if (open) place();
      else input.removeAttribute("aria-activedescendant");
    }
    function draw() {
      const typed = input.value.trim(), words = typed.toLowerCase().split(/\s+/).filter(Boolean);
      const found = words.length ? patients().filter(patient => words.every(word => `${patient.name} ${patient.rm} ${patient.year}`.toLowerCase().includes(word))) : [];
      list.replaceChildren(...found.slice(0, LIMIT).map((patient, index) => {
        const item = make("li", "");
        item.id = `${list.id}-${index}`;
        item.dataset.value = patient.id;
        item.setAttribute("role", "option");
        const text = make("span", "");
        text.append(marked("strong", nameOf(patient), words), marked("small", detail(patient), words.filter(word => /\d/.test(word))));
        item.append(avatar(patient), text);
        return item;
      }));
      status.textContent = !found.length ? "Tidak ada pasien yang cocok."
        : found.length > LIMIT ? `${found.length - LIMIT} pasien lain cocok. Ketik lebih lengkap.` : "";
      add.hidden = found.length > 0;
      add.textContent = `+ Tambah “${typed}” sebagai pasien baru`;
      toggle(words.length > 0);
      point(0);
    }
    function showValue() {
      const chosen = patients().find(patient => patient.id === select.value);
      field.hidden = Boolean(chosen);
      chosenField.hidden = !chosen;
      input.value = "";
      toggle(false);
      if (!chosen) return;
      const text = make("span", "");
      text.append(make("strong", "", nameOf(chosen)), make("small", "", detail(chosen)));
      chosenField.replaceChildren(avatar(chosen), text, change);
    }
    function choose(value) {
      select.value = value;
      select.dispatchEvent(new Event("change", { bubbles: true }));
      (value ? change : input).focus();
    }
    input.addEventListener("input", draw);
    input.addEventListener("focus", () => { if (input.value.trim()) draw(); });
    input.addEventListener("keydown", event => {
      const open = card.matches(":popover-open");
      if (event.key === "Enter") event.preventDefault();  // jangan mengirim formulirnya
      if (!open) return;
      if (event.key === "ArrowDown" || event.key === "ArrowUp") {
        event.preventDefault();
        point(active + (event.key === "ArrowDown" ? 1 : -1));
      } else if (event.key === "Escape") {
        event.preventDefault();  // tutup daftarnya saja, bukan dialog di belakangnya
        toggle(false);
      } else if (event.key === "Enter") {
        if (active >= 0) choose(list.children[active].dataset.value);
        else add.click();
      }
    });
    // Menekan isi daftar tidak memindahkan fokus dari kolom; berpindah ke tempat lain menutup daftarnya.
    card.addEventListener("mousedown", event => event.preventDefault());
    for (const part of [input, card]) part.addEventListener("focusout", event => {
      if (event.relatedTarget !== input && !card.contains(event.relatedTarget)) toggle(false);
    });
    list.addEventListener("click", event => {
      const item = event.target.closest("li");
      if (item) choose(item.dataset.value);
    });
    change.addEventListener("click", () => choose(""));
    add.addEventListener("click", () => {
      const typed = input.value.trim(), dialog = document.querySelector("#patient-dialog");
      toggle(false);
      const { name, rm } = dialog.querySelector("form").elements;
      (/\d/.test(typed) ? rm : name).value = typed;
      dialog.showModal();
    });
    select.addEventListener("change", showValue);
    window.addEventListener("pageshow", showValue);
    showValue();
  }

  document.querySelectorAll('input[type="date"][max]').forEach(calendar);
  if (document.querySelector("#patient-dialog")) document.querySelectorAll("select[data-patient-select]").forEach(patientSearch);
})();
