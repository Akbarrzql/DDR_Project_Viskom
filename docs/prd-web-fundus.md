# PRD Web Peninjauan Anotasi Fundus

**Status:** Usulan sebelum implementasi · **Cakupan:** MVP demo akademik · **Model aktif awal:** YOLOv8 tile 400 sementara

## 1. Tujuan dan cakupan

[Proposal proyek](../Proposal_Visi_Komputer.pdf) menargetkan dokter umum dan tenaga kesehatan yang perlu melihat lokasi tanda pada citra fundus dengan perintah singkat. Web yang diusulkan menambah alur peninjauan. Peninjau dapat menggeser kotak, menyesuaikan ukurannya, mengoreksi label, melengkapi temuan yang terlewat, dan menyimpan hasil tinjauan per citra. Untuk MVP, asdos dapat membuka workspace dan mencoba alur dokter langsung tanpa login. Login dengan peran dokter dipertimbangkan setelah MVP jika akses perlu dibatasi.

Rilis awal menangani satu citra per kasus dan empat kelas DDR. Setiap unggahan yang berhasil membuat satu entri di **Riwayat Unggahan**, sehingga citra dan tinjauannya bisa dibuka lagi. Cakupan demo menggunakan sampel DDR yang diizinkan atau citra demo yang telah mendapat izin. Aplikasi memberi penanda lesi untuk ditinjau. Diagnosis, penentuan grade, rekomendasi rujukan, data pasien nyata, dan pelatihan ulang otomatis berada di luar cakupan demo.

**Cakupan model.** Web menjalankan satu model aktif. Untuk tahap awal, pakai checkpoint **YOLOv8 tile 400** agar tim dapat belajar dan menguji cara deploy model yang sudah siap. Setelah **Grounding DINO** selesai divalidasi, gunakan Grounding DINO sebagai pengganti YOLO pada backend. Tombol **Jalankan deteksi** memakai model yang aktif saat FastAPI dinyalakan. Pada tahap YOLO, perintah seperti “pendarahan terbesar” diterjemahkan oleh kamus dan aturan geometri yang menyaring kotak hasil deteksi.

| Kode | Label editor |
| --- | --- |
| `MA` | Mikroaneurisma |
| `HE` | Perdarahan |
| `EX` | Eksudat keras |
| `SE` | Eksudat lunak |

## 2. Tech stack yang direkomendasikan

| Lapisan | Pilihan | Alasan |
| --- | --- | --- |
| Web | FastAPI dan Jinja2, dengan HTML dan CSS | Satu aplikasi Python menyajikan halaman riwayat, halaman peninjauan, dan API. Halaman dirender oleh FastAPI pada port yang sama dengan API. [FastAPI templates](https://fastapi.tiangolo.com/advanced/templates/) |
| Editor | JavaScript dan Konva | `Rect` dan `Transformer` mendukung seleksi, drag, serta resize. Simpan versi Konva yang dipakai sebagai aset statis lokal agar browser dapat memuatnya saat demo offline. [Konva Transformer](https://konvajs.org/docs/select_and_transform/Basic_demo.html) · [FastAPI static files](https://fastapi.tiangolo.com/tutorial/static-files/) |
| Inferensi | Satu model dalam proses FastAPI | Mulai dengan checkpoint YOLOv8 dan pipeline tiling yang sudah dipakai Gradio. Arahkan API ke satu fungsi prediksi dengan format hasil yang sama saat model diganti. |
| Penyimpanan | Satu file SQLite dan satu folder unggahan | SQLite menyimpan daftar kasus, prediksi awal, dan hasil tinjauan terakhir. Citra disimpan di folder data lokal dan dilayani lewat API. |
| Demo | Laptop tim dan Cloudflare Quick Tunnel opsional | Jalankan FastAPI satu kali, lalu buka `localhost`. Aktifkan tunnel gratis saat asdos perlu mencoba dari perangkat lain. [Cloudflare Quick Tunnel](https://developers.cloudflare.com/tunnel/get-started/quick-tunnels/) |

FastAPI adalah framework web untuk proyek ini. Jinja2 merender halaman `/cases` dan `/review/{id}`. Pada halaman peninjauan, JavaScript mengatur kotak dengan Konva dan memanggil `/api` lewat `fetch`. Setup tim terdiri dari environment Python proyek, checkpoint YOLO, dan satu proses web. [FastAPI](https://fastapi.tiangolo.com/) · [FastAPI templates](https://fastapi.tiangolo.com/advanced/templates/)

```mermaid
flowchart LR
    B[Browser dan editor Konva] --> A[FastAPI menyajikan halaman dan API]
    A --> Y[YOLOv8 dengan tiling]
    A --> D[(SQLite)]
    A --> I[Folder unggahan lokal]
```

## 3. Alur utama dan tampilan

1. Peninjau membuka web dan langsung mengunggah satu citra JPG atau PNG, atau membuka citra dari **Riwayat Unggahan**. Unggahan yang berhasil langsung masuk riwayat. Daftar menampilkan thumbnail, nama berkas, waktu unggah, dan status proses, dengan unggahan terbaru di atas.
2. Peninjau memilih **Jalankan deteksi**. Setelah selesai, web menampilkan citra dan prediksi keempat kelas. Peninjau melihat daftar kotak, jumlah per kelas, serta legenda.
3. Peninjau memperbesar atau menggeser tampilan, memilih kotak dari citra atau daftar, lalu menggeser, resize, atau mengganti label lewat dropdown. Peninjau juga bisa menggambar kotak baru dan menghapus deteksi keliru.
4. Filter teks dan filter kelas membantu fokus pada kotak tertentu. Tombol **Tampilkan semua** mengembalikan tampilan penuh. Peninjau dapat membandingkan prediksi awal dengan draf yang sedang diedit.
5. Peninjau menyimpan draf atau menandai kasus **Sudah ditinjau**. Saat citra dipilih kembali dari riwayat, web memuat citra, prediksi, dan revisi terakhir jika tersedia. Peninjau bisa memulai deteksi untuk citra yang belum dianalisis atau mencoba lagi jika deteksi sebelumnya gagal.

### Rancangan UI untuk demo

Jadikan citra fundus sebagai elemen utama workspace. Ambil inspirasi dari navigasi sederhana, area judul yang lega, dan penempatan tindakan utama pada halaman referensi. Untuk Fundus, gunakan satu baris navigasi **Peninjauan** dan **Riwayat Unggahan**, diikuti area judul ringkas dengan tombol **Pilih citra**. Pada desktop, beri kanvas ruang terbesar dengan panel peninjauan sekitar 340 px di kanan. Riwayat memakai daftar dengan thumbnail dan status agar peninjau bisa menemukan citra dengan cepat. [Referensi visual Siloam](https://www.siloamhospitals.com/cari-dokter)

```text
Fundus                      Peninjauan     Riwayat Unggahan

Peninjauan citra fundus                                      Pilih citra

Citra aktif dan status tinjauan                        Jalankan deteksi
┌───────────────────────────────────────┬──────────────────────────┐
│ Zoom −   Zoom +   Pas ke layar        │ Anotasi                  │
│                                       │ Filter lesi              │
│            Citra fundus               │ MA  Mikroaneurisma       │
│            dan bounding box           │ EX  Eksudat keras        │
│                                       │                          │
│                                       │ Label kotak terpilih     │
│                                       │ Simpan koreksi           │
└───────────────────────────────────────┴──────────────────────────┘
```

**Gaya visual.** Arah desain menggunakan latar `#F6F9FA`, panel putih `#FFFFFF`, teks utama `#182F40`, tombol utama biru `#185572`, aksen teal `#006C69`, dan kanvas gelap `#132431`. Gunakan teal pada navigasi aktif dan kotak yang dipilih. Warna kelas tampil bersama kode dan nama lesi agar arti kotak tetap terbaca. Pakai `system-ui`, judul rata kiri, dan garis pemisah tipis untuk membedakan toolbar, kanvas, dan panel. Di layar sempit, prioritaskan lebar citra dan susun panel di bawahnya.

**Perilaku yang perlu terlihat.** Sejajarkan seleksi antara kotak di kanvas dan baris di daftar. Tampilkan kode kelas beserta nama, dan gunakan garis atau handle yang lebih jelas pada kotak terpilih. Selama inferensi, tampilkan status **Sedang mendeteksi** dan cegah klik berulang. Jika gagal, tampilkan alasan singkat dan opsi **Coba lagi**. Tampilkan **Tersimpan** setelah server mengonfirmasi koreksi. Pada layar sempit, letakkan panel di bawah kanvas dan pertahankan akses ke tombol tindakan.

**Pemeriksaan UI.** Uji pada lebar sekitar 1366 px dan 390 px untuk memastikan halaman bebas scroll horizontal dan tindakan tetap terbaca. Uji navigasi dengan `Tab`, fokus yang terlihat, label pada kontrol, dan kontras teks antarmuka setidaknya 4,5:1 untuk teks biasa. Uji juga keadaan riwayat kosong, file gagal, proses deteksi berjalan, hasil kosong, dan koreksi tersimpan. Gunakan status nyata dari aplikasi saat demo. [Kontras teks WCAG 2.2](https://www.w3.org/WAI/WCAG22/Understanding/contrast-minimum.html) · [Fokus keyboard WCAG 2.2](https://www.w3.org/WAI/WCAG22/Understanding/focus-visible.html)

## 4. Requirement fungsional dan acceptance criteria

| ID | Prioritas | Requirement | Kriteria penerimaan |
| --- | --- | --- | --- |
| FR-01 | P0 | Buka workspace demo | Dari browser baru, peninjau bisa langsung mengunggah citra atau membuka kasus demo dan mengeditnya tanpa membuat akun atau login. |
| FR-02 | P0 | Upload citra | JPG atau PNG yang valid tampil dalam orientasi yang sama dengan input YOLO. Berkas rusak, jenis salah, atau ukuran di luar batas menghasilkan pesan yang bisa ditindaklanjuti. |
| FR-03 | P0 | Jalankan deteksi | Citra contoh menghasilkan kotak dan label dari checkpoint proyek. Web menampilkan status memproses, selesai, atau gagal dengan opsi mencoba lagi. Bila hasil kosong, tampil “Model tidak menandai lesi pada citra ini” dan peninjau tetap dapat menambah kotak. |
| FR-04 | P0 | Pilih, geser, resize, dan relabel | Peninjau bisa memilih kotak lewat kanvas atau daftar, mengubah posisi dan ukuran, lalu memilih label `MA`, `HE`, `EX`, atau `SE`. Kotak tetap menempel pada lokasi yang sama saat zoom, pan, resize jendela, dan setelah kasus dibuka ulang. |
| FR-05 | P0 | Tambah dan hapus kotak | Peninjau bisa menggambar kotak kecil dari berbagai arah, memberi label, dan menghapus kotak. API menolak label di luar daftar dan geometri di luar citra. |
| FR-06 | P0 | Pertahankan perintah teks | “Bercak kuning” memfilter `EX`. “Pendarahan terbesar” menampilkan kotak `HE` terbesar pada anotasi yang sedang dilihat. Perintah yang tidak didukung diberi contoh yang tersedia. Mengganti atau menghapus filter tidak mengubah kotak yang tersimpan. |
| FR-07 | P0 | Simpan dan buka ulang | Posisi dan label hasil koreksi muncul lagi setelah refresh dan restart server. Kotak yang sebelumnya tersembunyi oleh filter tetap tersimpan. Prediksi YOLO asli dapat ditampilkan lagi. |
| FR-08 | P0 | Status tinjauan | Status draf atau sudah ditinjau dan waktu simpan tercatat. Draf dapat ditandai sudah ditinjau meski tinjauannya mengonfirmasi daftar kosong. Jika simpan gagal, browser mempertahankan edit. |
| FR-12 | P0 | Riwayat unggahan citra | Setiap upload yang berhasil langsung muncul dengan thumbnail, nama berkas, waktu unggah, dan status. Entri bisa dibuka setelah refresh dan restart server tanpa unggah ulang, termasuk bila YOLO belum dijalankan atau gagal. Upload yang gagal divalidasi tidak membuat entri. |
| FR-09 | P1 | Percepat koreksi | Undo dan redo untuk edit dalam sesi kerja. Shortcut keyboard untuk tindakan yang sering digunakan. |
| FR-10 | P1 | Ekspor | Ekspor JSON dari tinjauan tersimpan yang memuat dimensi citra, label, koordinat, serta versi checkpoint. Pertimbangkan ekspor COCO saat ada kebutuhan evaluasi atau impor ke tool anotasi. |
| FR-11 | Lanjutan, jika perlu | Login khusus dokter | Jika akses edit perlu dibatasi, hanya akun berperan dokter yang dapat mengakses dan mengubah kasus yang diberikan kepadanya. API memeriksa izin baca dan tulis, dan revisi mencatat akun penyimpan. |

P0 menentukan kelengkapan demo. P1 dapat dikerjakan setelah alur P0 teruji. Tampilan prediksi awal dan draf menunjukkan kotak sebelum dan sesudah peninjauan dari satu hasil deteksi.

## 5. Kontrak teknis yang menjaga posisi kotak

- API mengembalikan `width`, `height`, dan `bbox: [x1, y1, x2, y2]` dalam **piksel citra resolusi penuh yang dipakai untuk inferensi**, dengan titik asal di kiri atas. Terapkan orientasi EXIF sekali saat ingest agar citra yang ditampilkan dan citra yang dideteksi punya geometri identik.
- Frontend menyimpan kotak dalam ruang koordinat citra. Gunakan transformasi tampilan yang sama untuk citra dan layer kotak. Saat drag, resize, atau menggambar, ubah posisi pointer kembali ke koordinat citra. Matikan rotasi dan flip, lalu jaga ukuran handle agar kotak kecil tetap bisa diedit ketika diperbesar. [Kontrol Konva saat zoom](https://konvajs.org/docs/sandbox/Constant_Screen_Size.html)
- Server memvalidasi angka hingga dan batas `0 ≤ x1 < x2 ≤ width` serta `0 ≤ y1 < y2 ≤ height`. Ketebalan garis dan ukuran handle hanya memengaruhi tampilan.
- Setiap kotak prediksi punya ID stabil, `class_code`, `bbox`, dan skor model. Kotak hasil tinjauan dapat merujuk ID prediksi sumber. Kotak manual punya `prediction_id` kosong. Skor berasal dari prediksi awal dan hanya ditampilkan pada kotak prediksi.
- Simpan daftar kotak tinjauan terakhir secara atomik per kasus. Pertahankan prediksi awal beserta model dan versi checkpoint yang menghasilkannya agar kasus lama dapat dibuka dari riwayat setelah model aktif diganti. Jika inferensi gagal, simpan status gagal pada kasus agar pengguna bisa membuka citra dari riwayat dan mencoba lagi.

### Data dan API awal

| Data | Isi minimum |
| --- | --- |
| Kasus | ID, nama berkas untuk ditampilkan, path citra di penyimpanan, dimensi citra, waktu unggah |
| Hasil deteksi | ID kasus, nama model, versi checkpoint, status, durasi, daftar kotak awal |
| Tinjauan terakhir | ID kasus, daftar kotak lengkap, status, waktu simpan |

| Endpoint | Fungsi |
| --- | --- |
| `POST /api/cases` · `GET /api/cases` | Simpan citra dan buat entri saat upload berhasil. Kembalikan riwayat dari unggahan terbaru beserta thumbnail dan status berdasarkan hasil inferensi serta tinjauan yang tersedia. |
| `GET /api/cases/{id}` · `GET /api/cases/{id}/image` | Buka detail, prediksi, tinjauan terakhir, dan citra untuk kasus demo |
| `POST /api/cases/{id}/infer` | Jalankan model aktif dan kembalikan daftar kotak dalam format editor |
| `POST /api/cases/{id}/filter` | Terapkan perintah teks pada set kotak yang sedang dilihat dan kembalikan ID yang cocok, tanpa perubahan database |
| `PUT /api/cases/{id}/review` | Simpan daftar kotak terakhir sebagai draf atau tandai sudah ditinjau |
| `GET /api/ready` | Laporkan apakah model dan penyimpanan siap menerima permintaan |

## 6. Deploy model dan requirement nonfungsional

1. **Ambil output sebelum overlay.** Pakai ulang `detect()` dari [app/app.py](../app/app.py) dan [src/tiling.py](../src/tiling.py). Pipeline baseline menggunakan checkpoint `runs/yolo/t400_e30/weights/best.pt` (sekitar 21 MB pada checkout ini), tile 400, overlap 128, NMS per kelas, dan threshold per kelas yang digunakan Gradio. Gunakan `parse_command()` dan pemilih atribut yang sudah ada untuk filter. Cocokkan keluaran dengan fungsi deteksi Gradio pada sampel yang sama sebelum mengubah konfigurasi.
2. **Siapkan laptop demo.** Tempatkan satu checkpoint pada path konfigurasi proyek. Catat versi bobot dan konfigurasi. Muat serta lakukan warm-up sekali saat FastAPI mulai. Laporkan status belum siap bila bobot hilang atau kelasnya keliru. Simpan database SQLite dan folder citra pada disk laptop, lalu uji bahwa riwayat dan hasil koreksi tetap bisa dibuka setelah restart. [FastAPI startup](https://fastapi.tiangolo.com/advanced/events/?h=startup)
3. **Batasi beban demo.** Mulai dengan satu proses API dan satu inferensi aktif. Jalankan komputasi model di luar event loop. Tampilkan status memproses dan berikan respons sibuk yang bisa dicoba lagi untuk permintaan tambahan. Gunakan batas awal 20 MB per berkas dan panjang sisi 200–6.000 px seperti batas dimensi Gradio. Validasi jenis berkas dari isi, dimensi, dan hasil decode.
4. **Ukur di laptop demo.** Log lokal `reports/yolo/preds/val_yolo_t400_e30_time.csv` mencatat median **2,58 detik** dan p95 **4,62 detik** pada 149 citra dari evaluasi pipeline penelitian. Untuk demo, usulkan target awal **p95 ≤ 20 detik** dari klik deteksi sampai overlay tampil setelah model hangat, pada sampel representatif dan satu inferensi aktif. Ukur waktu aktual di laptop yang dipakai presentasi.
5. **Batasi akses dan data demo.** Gunakan `localhost` untuk pengembangan dan presentasi di perangkat tim. Jika asdos perlu membuka dari perangkat lain, nyalakan URL HTTPS sementara hanya selama sesi demo. Siapa pun yang memperoleh URL itu dapat membuka dan mengedit kasus demo karena MVP langsung menyediakan akses. Gunakan hanya citra demo yang diizinkan, simpan di luar direktori aset statis, dan hentikan tunnel setelah sesi. Sebelum membagikan tautan, cek ketentuan checkpoint Ultralytics dan distribusi sampel DDR yang digunakan. [Cloudflare Quick Tunnel](https://developers.cloudflare.com/tunnel/get-started/quick-tunnels/) · [Ultralytics](https://www.ultralytics.com/license) · [Sumber DDR](https://github.com/nkicsl/DDR-dataset)

### Demo lokal dan tautan gratis

Untuk presentasi di laptop tim, jalankan satu proses FastAPI dan buka alamat `localhost`. Jika asdos perlu mencoba dari perangkat lain, arahkan Cloudflare Quick Tunnel ke port FastAPI. Tautan HTTPS sementara ini gratis dan tidak memerlukan domain atau akun Cloudflare. Uji `/api/ready`, inferensi, dan buka ulang hasil simpan dari perangkat asdos sebelum demo. Tautan aktif selama laptop, koneksi, aplikasi, dan tunnel berjalan. [Cloudflare Quick Tunnel](https://developers.cloudflare.com/tunnel/get-started/quick-tunnels/)

Setelah `app/web.py`, halaman, dan integrasi model siap, gunakan perintah ini dari root repo untuk menjalankan demo dalam satu proses:

```bash
.venv/bin/python -m uvicorn app.web:app --host 127.0.0.1 --port 8000
```

Buka `http://127.0.0.1:8000/` dan pastikan `/api/ready` melaporkan model siap. Dari halaman web, unggah sampel, klik **Jalankan deteksi**, koreksi satu kotak, lalu buka hasilnya kembali dari **Riwayat Unggahan**. Hentikan dan jalankan ulang server sekali untuk memastikan unggahan dan koreksi tersimpan pada disk.

### Uji deploy YOLO dan penggantian model

Saat mengintegrasikan model ke web, jalankan FastAPI dengan checkpoint YOLO lokal, cek `GET /api/ready`, unggah satu sampel DDR lewat web, lalu panggil `POST /api/cases/{id}/infer` dengan ID kasus yang baru dibuat. Pastikan hasil memuat dimensi citra, label kelas, dan koordinat kotak dalam piksel citra asli. Ulangi pada sampel yang sama setelah restart agar tim tahu cara menyiapkan ulang layanan.

Saat Grounding DINO siap, uji dependensi, checkpoint, pemrosesan prompt, label, dan latensinya pada laptop demo. Sesuaikan fungsi inferensi di backend agar hasilnya mengikuti format kotak editor. Ganti konfigurasi model aktif dan restart FastAPI. Ulangi uji `/api/ready`, deteksi pada sampel, edit kotak, simpan, serta buka satu kasus lama dari riwayat. Sejak restart itu, permintaan deteksi baru memakai Grounding DINO.

## 7. Checklist pengerjaan sebelum demo Senin

Uji baseline YOLO sudah berhasil pada citra `007-2846-100.jpg` dengan 13 kotak. Gunakan hasil tersebut sebagai pembanding ketika API inferensi disambungkan. Halaman web, upload, dan riwayat dapat dikerjakan lebih dulu.

| Tahap | Yang Kemal kerjakan | Selesai ketika |
| --- | --- | --- |
| **1. Buat halaman web dan gaya dasar** | Buat `app/web.py`, template Jinja2, dan stylesheet web. Mulai dari header, area pilih citra, dan preview browser. Terapkan palet serta tampilan fokus sejak awal. | Halaman `localhost` dapat dibuka tanpa login dan menampilkan preview citra yang dipilih. Tampilan terbaca di laptop dan layar sempit. |
| **2. Simpan unggahan dan tampilkan riwayat** | Sambungkan tombol upload ke FastAPI. Simpan citra yang lolos validasi ke folder lokal dan metadata ke SQLite. Tambahkan daftar riwayat berisi thumbnail, nama file, waktu unggah, serta status. | Dua citra tampil setelah diunggah dan bisa dibuka kembali setelah refresh dan restart. |
| **3. Buat editor Konva** | Tampilkan citra dan kotak sebagai layer terpisah. Tambahkan seleksi, zoom, pan, geser, resize, ubah label, tambah, dan hapus kotak. Gunakan kotak contoh saat menguji interaksi sebelum model tersedia. | Kotak, termasuk kotak kecil, tetap menempel pada piksel yang benar setelah zoom, resize jendela, atau menggeser tampilan. Pengguna dapat menggambar kotak saat editor kosong. |
| **4. Sambungkan YOLO ke web** | Muat YOLO saat startup, buat `/api/ready`, dan hubungkan tombol **Jalankan deteksi** ke API inferensi. Kembalikan dimensi, label, skor, dan koordinat `xyxy` yang dipakai editor. | Satu citra DDR menghasilkan kotak yang sepadan dengan baseline lokal dan kotaknya langsung muncul di editor. |
| **5. Simpan koreksi dan uji filter** | Simpan satu daftar tinjauan terakhir per citra ke SQLite. Sediakan tampilan prediksi awal, status tinjauan, dan filter teks seperti “bercak kuning”. | Setelah menggeser kotak dan mengganti label, perubahan muncul lagi saat kasus dibuka dari riwayat. Filter hanya mengubah tampilan dan kotak yang tersembunyi tetap ikut tersimpan. |
| **6. Rapikan dan uji UI** | Uji tata letak laptop dan layar sempit, fokus keyboard, penyelarasan antara kotak dan daftar, serta keadaan kosong, memproses, gagal, dan tersimpan. | Peninjau bisa memahami dan menyelesaikan alur upload hingga simpan dari browser baru. Kontrol tetap terbaca dan bisa dijangkau. |
| **7. Deploy dan latihan demo** | Jalankan FastAPI dengan checkpoint pada laptop demo. Cek `/api/ready`, jalankan alur lengkap, lalu ulangi setelah restart. Gunakan tunnel gratis selama sesi jika asdos perlu mencoba dari perangkat lain. | Kemal bisa menjalankan demo dari awal dan menjelaskan alur checkpoint → FastAPI → JSON kotak → editor → SQLite. Citra dan koreksi bisa dibuka kembali setelah restart. |

### Panduan praktik untuk ketujuh tahap

Jalankan sendiri perintah dari folder utama repo. Contoh ini memakai terminal macOS dan `.venv` proyek. Untuk menyiapkan laptop anggota lain, gunakan [panduan setup kolaborasi](setup-kolaborasi-web.md). Saat server berjalan di Terminal A, pakai Terminal B untuk `curl`, `open`, dan perintah pengujian. Nama berkas web di bawah adalah rencana struktur. Jalankan perintah uji setelah berkas dan route yang disebut sudah dibuat.

`.venv/bin/python -m uvicorn` menjalankan web dengan Python proyek. `--reload` memuat ulang server ketika kode berubah saat pengembangan. `open` membuka file atau URL di browser. `curl` menguji HTTP dari terminal. Opsi `-F` mengirim file sebagai form, sedangkan `-fsS -o /dev/null` menyembunyikan isi respons yang berhasil dan tetap menampilkan pesan saat ada kegagalan.

#### 1. Buat halaman web dan pratinjau

**Tujuan.** Tampilkan workspace tanpa login, dengan kanvas pratinjau dan panel pemilih berkas. Pada tahap awal browser membaca citra lokal untuk pratinjau.

| File | Fungsi |
| --- | --- |
| `app/templates/index.html` | Template Jinja2 untuk halaman awal, pemilih JPG/PNG, dan JavaScript pratinjau. Tautan stylesheet dirender oleh FastAPI. |
| `app/web.py` | Entry point FastAPI. Route `/` merender `index.html` lewat Jinja2 dan FastAPI menyajikan aset dari `/static`. |
| `app/static/fundus.css` | Gaya bersama untuk halaman, kanvas, panel, warna, fokus keyboard, dan tata letak responsif. FastAPI menyajikannya di `/static/fundus.css`. |

**Terminal.** Nyalakan server pengembangan di Terminal A agar FastAPI merender template dan menyajikan CSS. Buka halaman dari Terminal B atau browser.

```bash
# Terminal A
.venv/bin/python -m uvicorn app.web:app --reload --host 127.0.0.1 --port 8000
```

```bash
# Terminal B
open http://127.0.0.1:8000/
```

**Berhasil ketika** preview tampil di kanvas dan panel pindah ke bawah saat jendela dipersempit. Gunakan URL FastAPI untuk melanjutkan ke tahap berikutnya.

#### 2. Simpan unggahan dan buat riwayat

**Tujuan.** Setiap citra valid langsung tercatat dan bisa dibuka lagi. SQLite menyimpan metadata. File citra berada di folder lokal dengan nama penyimpanan yang ditentukan aplikasi.

| File | Fungsi |
| --- | --- |
| `app/cases.py` | Buka SQLite, buat tabel saat diperlukan, dan baca atau tulis data kasus. |
| `app/web.py` | Terima form multipart dengan field `image` pada `POST /api/cases`, validasi unggahan, dan sediakan `GET /api/cases`. |
| `app/templates/cases.html` | Halaman `/cases` berisi thumbnail, nama berkas, waktu unggah, dan status. |
| `data/processed/web-demo/cases.sqlite3` dan `data/processed/web-demo/uploads/` | Database serta berkas citra yang diisi aplikasi. Keduanya berada di direktori yang sudah diabaikan Git. |

**Terminal.** Siapkan folder penyimpanan. Setelah endpoint tersedia, unggah sampel referensi dan lihat riwayatnya. Simpan `id` dari respons upload untuk tahap berikutnya.

```bash
mkdir -p data/processed/web-demo/uploads
curl -fsS -F 'image=@data/DDR/lesion_segmentation/images/val/007-2846-100.jpg' \
  http://127.0.0.1:8000/api/cases
curl -fsS http://127.0.0.1:8000/api/cases
open http://127.0.0.1:8000/cases
```

**Berhasil ketika** unggahan muncul dengan status **Belum dianalisis** dan tetap ada setelah refresh atau restart FastAPI.

#### 3. Buat workspace editor Konva

**Tujuan.** Buat interaksi anotasi dengan kotak contoh. Citra dan kotak menggunakan transformasi tampilan yang sama agar tetap sejajar saat zoom atau pan.

| File | Fungsi |
| --- | --- |
| `app/templates/review.html` | Workspace `/review/{id}`, berisi kanvas, daftar anotasi, dan kontrol label. |
| `app/static/editor.js` | Bangun layer Konva, tangani zoom, pan, gambar, geser, resize, dan perubahan label. Ubah hasil edit kembali ke piksel citra asli. |
| `app/static/vendor/konva.min.js` | Library kanvas yang disajikan dari aset lokal saat demo. |

**Terminal.** Simpan file browser Konva. Catat URL versi yang tercetak dan gunakan salinan yang sama di laptop tim. [Instalasi Konva](https://konvajs.org/docs/index.html#install-konva)

```bash
mkdir -p app/static/vendor
curl -fLsS -w 'Sumber Konva: %{url_effective}\n' \
  https://unpkg.com/konva@10/konva.min.js \
  -o app/static/vendor/konva.min.js
```

Setelah route peninjauan dan editor dibuat, ganti `ISI_ID_KASUS` dengan `id` dari tahap 2. Gunakan Terminal B yang sama untuk tahap 3–5. Jika terminal ditutup, isi kembali `DDR_CASE_ID`.

```bash
DDR_CASE_ID='ISI_ID_KASUS'
open "http://127.0.0.1:8000/review/$DDR_CASE_ID"
curl -fsS -o /dev/null http://127.0.0.1:8000/static/editor.js
curl -fsS -o /dev/null http://127.0.0.1:8000/static/vendor/konva.min.js
```

**Berhasil ketika** kotak contoh bisa dipilih, digeser, diubah ukuran dan labelnya, serta tetap sejajar dengan citra ketika tampilan diperbesar.

#### 4. Sambungkan satu model aktif ke web

**Tujuan.** Saat peninjau menekan **Jalankan deteksi**, FastAPI mengambil citra kasus dan mengembalikan kotak dalam format editor. Pakai YOLO saat model itu yang siap. Jika Grounding DINO sudah tervalidasi ketika tahap ini dimulai, gunakan Grounding DINO sebagai satu-satunya model aktif.

| File | Fungsi |
| --- | --- |
| `app/inference.py` | Muat satu checkpoint dan ubah hasil model menjadi dimensi citra, kode kelas, skor, serta kotak dalam piksel citra asli. |
| `app/app.py` dan `src/tiling.py` | Sumber pipeline YOLO yang sudah ada, termasuk `get_model()`, `detect()`, tiling, dan penggabungan prediksi. Gunakan kembali saat tahap ini memakai YOLO. |
| `app/web.py` | Muat model saat startup, layani `/api/ready` dan route inferensi, serta simpan prediksi awal per kasus. |
| `app/static/editor.js` | Panggil API saat **Jalankan deteksi** ditekan dan gambar kotak dari respons. |

**Terminal.** Jika memakai YOLO, cek checkpoint sebelum me-restart FastAPI. Setelah route tersedia dan server siap, gunakan id kasus yang sudah disimpan di Terminal B.

```bash
# Cek berkas ini jika memakai YOLO
ls -lh runs/yolo/t400_e30/weights/best.pt

curl -fsS http://127.0.0.1:8000/api/ready
curl -fsS -X POST "http://127.0.0.1:8000/api/cases/$DDR_CASE_ID/infer"
```

**Berhasil ketika** `/api/ready` menyatakan model siap, respons memuat `width`, `height`, label, dan koordinat `xyxy`, lalu kotak terlihat di editor. Untuk sampel referensi YOLO, hasil awal 13 kotak menjadi pembanding. Untuk Grounding DINO, cek label dan posisi terhadap keluaran pipeline Grounding DINO pada sampel yang sama.

#### 5. Simpan koreksi dan uji filter

**Tujuan.** Hasil edit bisa dibuka kembali dari riwayat. Filter mengubah kotak yang terlihat di layar. **Simpan koreksi** mengirim seluruh anotasi, termasuk kotak yang sedang tersembunyi oleh filter.

| File | Fungsi |
| --- | --- |
| `app/cases.py` | Simpan snapshot tinjauan terakhir per kasus di SQLite. |
| `app/web.py` | Tangani `PUT /api/cases/{id}/review` untuk simpan dan `POST /api/cases/{id}/filter` untuk filter teks. |
| `app/static/editor.js` dan `app/templates/review.html` | Hubungkan filter, dropdown label, tombol simpan, dan status hasil simpan ke API. |

**Terminal.** Buka editor, ubah posisi dan label satu kotak, lalu klik **Simpan koreksi**. Minta detail kasus dari terminal untuk melihat data yang dibaca kembali dari penyimpanan.

```bash
open "http://127.0.0.1:8000/review/$DDR_CASE_ID"
curl -fsS "http://127.0.0.1:8000/api/cases/$DDR_CASE_ID"
```

**Berhasil ketika** posisi dan label baru muncul lagi setelah refresh. Coba filter satu kelas sebelum simpan, lalu tampilkan semua kelas untuk memastikan kotak lain masih ada.

#### 6. Rapikan dan uji UI

**Tujuan.** Cek keterbacaan, fokus keyboard, posisi panel, dan status kosong, gagal, memproses, serta tersimpan pada alur nyata.

**File yang diperiksa.** `app/static/fundus.css` mengatur warna, jarak, fokus, dan layout. Template Jinja2 menentukan judul, label kontrol, dan pesan. `app/static/editor.js` mengatur sorotan kotak dan status interaksi.

**Terminal.** Buka halaman, periksa respons HTTP, lalu kirim satu berkas dengan format salah. Setelah itu, uji tampilan pesan yang sama saat berkas salah dipilih lewat browser.

```bash
open http://127.0.0.1:8000/
curl -sS -o /dev/null -w 'Halaman utama: HTTP %{http_code}\n' http://127.0.0.1:8000/
curl -sS -w '\nUpload berkas salah: HTTP %{http_code}\n' \
  -F 'image=@README.md' http://127.0.0.1:8000/api/cases
```

**Berhasil ketika** halaman memberi HTTP 200, berkas salah ditolak dengan respons `4xx` dan pesan yang jelas, serta pemeriksaan laptop, layar sempit, dan fokus keyboard di §3 lulus.

#### 7. Deploy dan latihan demo

**Tujuan.** Jalankan satu aplikasi FastAPI dengan satu model aktif di laptop demo. Cek bahwa deteksi, simpan, dan riwayat berfungsi setelah restart.

**File yang dipakai.** `app/web.py` menjalankan halaman dan API, `app/inference.py` memuat model, dan direktori `data/processed/web-demo/` menjaga database serta citra tetap tersedia antar-restart.

**Terminal.** Hentikan server pengembangan dengan `Ctrl+C`. Jalankan proses demo di Terminal A, lalu cek model dan buka halaman dari Terminal B.

```bash
# Terminal A
.venv/bin/python -m uvicorn app.web:app --host 127.0.0.1 --port 8000
```

```bash
# Terminal B
curl -fsS http://127.0.0.1:8000/api/ready
open http://127.0.0.1:8000/
```

Jika asdos perlu membuka dari perangkat lain dan `cloudflared` sudah tersedia, jalankan tunnel sementara di Terminal B selama sesi demo. Ulangi pemeriksaan dari tautan yang tercetak. [Cloudflare Quick Tunnel](https://developers.cloudflare.com/tunnel/get-started/quick-tunnels/)

```bash
cloudflared tunnel --url http://127.0.0.1:8000
```

**Berhasil ketika** kamu bisa mendemokan unggah → deteksi → edit → simpan → buka lagi, lalu menemukan kembali citra dan koreksi setelah restart. Saat presentasi, jelaskan peran FastAPI, model, editor, dan SQLite menggunakan satu citra dari alur tersebut.

### Perintah pembanding untuk integrasi YOLO di tahap 4

Jalankan dari folder repo pada checkout yang sudah memiliki `.venv`, checkpoint, dan sampel DDR berikut. CLI proyek menyimpan gambar berisi overlay ke folder sementara dan mencetak ringkasan deteksi di terminal.

```bash
.venv/bin/python -m app.app --model yolo \
  --image data/DDR/lesion_segmentation/images/val/007-2846-100.jpg \
  --query 'semua lesi' \
  --out /tmp/ddr-yolo-baseline.png
```

Sebelum demo, tentukan laptop yang dipakai, sampel yang diizinkan, dan apakah asdos perlu membuka web dari perangkat lain.

## 8. Cara kerja dengan AI untuk persiapan presentasi Senin

- **Kemal menjalankan sendiri setiap langkah implementasi.** Ini mencakup menulis dan mengubah kode, menjalankan perintah terminal, memasang dependensi, menjalankan model dan web, menguji fitur, serta menyalakan tunnel jika dipakai. AI memandu lewat chat dan menunggu Kemal menjalankan langkah tersebut serta mengabarkan hasilnya.
- **AI memberi satu langkah yang bisa diverifikasi setiap kali.** AI menjelaskan tujuan, file atau perintah yang perlu dikerjakan, hasil yang diharapkan, dan cara mengeceknya. Jika muncul error, Kemal membagikan pesan yang muncul. AI membantu menelusuri penyebab dan memberi langkah perbaikan untuk dicoba sendiri.
- **Pengambilalihan hanya atas permintaan eksplisit Kemal.** Jika Kemal menyatakan sudah menyerah pada satu langkah dan meminta AI mengerjakannya, AI boleh menjalankan perintah atau mengedit kode untuk bagian itu. Langkah berikutnya kembali dijalankan manual oleh Kemal.
- **Jelaskan setiap tindakan yang AI jalankan saat mengambil alih.** Sebelum melanjutkan ke tindakan selanjutnya, sebutkan perintah atau operasi yang baru dilakukan, nama file dan bagian atau baris yang berubah, serta fungsi perubahan itu dalam alur web. Untuk tindakan baca atau uji, sebutkan objek yang diperiksa, hasilnya, dan keputusan yang diambil dari hasil tersebut. Akhiri dengan perintah atau langkah yang bisa Kemal ulang sendiri untuk melihat hasilnya.
- **Latihan presentasi.** Kemal mencoba sendiri alur upload → deteksi YOLO → koreksi posisi dan label → simpan → refresh → buka lagi dari Riwayat Unggahan. Ia menyiapkan penjelasan singkat tentang bagaimana FastAPI menampilkan halaman dan menjalankan YOLO, bagaimana Konva menjaga kotak tetap mengikuti citra saat zoom, serta beda prediksi awal YOLO dan anotasi hasil koreksi.

### Catatan pengambilalihan pertama — tampilan masih polos

| Tindakan | Bagian dan fungsinya |
| --- | --- |
| Periksa file yang dibuat Kemal | `app/templates/index.html` sudah menunjuk ke file CSS yang ada, dan `app/static/fundus.css` sudah memuat aturan `.workspace`. Pemeriksaan ini mengarahkan perbaikan ke cara halaman dan aset disajikan. |
| Buat entry point FastAPI | `app/web.py` menyiapkan renderer Jinja2, route `/` untuk halaman awal, dan mount `/static` untuk CSS dan aset browser. |
| Hubungkan template ke aset FastAPI | Pada `<head>` di `app/templates/index.html`, `url_for` menghasilkan alamat `/static/fundus.css` saat template dirender. Browser meminta stylesheet dari server yang sama dengan halaman. |
| Rapikan ukuran kanvas | Pada `.viewer` di `app/static/fundus.css`, `min-width: 0` memungkinkan kanvas ikut mengecil mengikuti lebar kolom. |
| Nyalakan dan uji halaman | Uvicorn menyajikan halaman di `http://127.0.0.1:8000/`. Uji HTTP mengembalikan `200` untuk halaman dan CSS. Uji Chrome dengan satu citra fundus memeriksa pratinjau, tata letak desktop, dan panel yang turun ke bawah pada lebar 390 px. |

Untuk mengulang perbaikan ini saat server sudah dihentikan, jalankan FastAPI dari root repo dan buka alamat yang tercetak di terminal. Dari terminal lain, `curl -I http://127.0.0.1:8000/static/fundus.css` menampilkan status dan tipe konten stylesheet.

```bash
.venv/bin/python -m uvicorn app.web:app --host 127.0.0.1 --port 8000
```
