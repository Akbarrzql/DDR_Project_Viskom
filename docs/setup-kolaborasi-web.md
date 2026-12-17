# Setup Kolaborasi Web Fundus

Panduan ini untuk anggota tim yang ikut mengerjakan [web Fundus](prd-web-fundus.md). Web berjalan di laptop melalui FastAPI, memakai Jinja2 dan Konva untuk tampilan, dan menyimpan data demo di SQLite serta folder lokal. **YOLOv8 tile 400 adalah satu-satunya model aktif untuk pengerjaan awal.**

## 1. Ambil repo dan siapkan Python

Siapkan akses repo Git, Python **3.14.x**, dan browser. Versi Python tersebut mengikuti environment yang dipakai Kemal untuk menjalankan baseline lokal. Untuk anggota yang baru mulai, gunakan branch `feat/webapp-gradio` sebagai dasar awal. Jika tim sudah menyepakati branch integrasi baru, gunakan nama branch itu pada perintah clone dan sebagai target PR.

```bash
git clone --branch feat/webapp-gradio "URL_REPO_TIM" DDR_Project_Viskom
cd DDR_Project_Viskom
```

Ganti `URL_REPO_TIM` dengan URL Git tim. Jika repo sudah ada di laptop, buka foldernya, jalankan `git status` untuk melihat perubahan yang sedang dikerjakan, lalu ambil branch yang disepakati tim.

**macOS atau Linux**

```bash
python3.14 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python --version
```

**Windows PowerShell**

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe --version
```

Semua perintah aplikasi dijalankan dari root repo. Pakai interpreter dari `.venv` agar Python dan paketnya sesuai dengan checkout sendiri. Setup demo cukup memakai environment Python proyek dan aset lokal. Langkah pembuatan anotasi, training model, dan pengunduhan bobot pretrained pada README ditujukan untuk eksperimen.

## 2. Salin artefak demo dari folder bersama tim

| Artefak | Lokasi di laptop | Kegunaan |
| --- | --- | --- |
| `best.pt` dari run `t400_e30` | `runs/yolo/t400_e30/weights/best.pt` | Bobot YOLO lesi DDR dengan kelas `MA`, `HE`, `EX`, `SE`. Minta salinan checkpoint yang dipakai Kemal dari folder bersama tim. |
| Satu citra DDR yang diizinkan untuk demo | `data/DDR/lesion_segmentation/images/val/007-2846-100.jpg` untuk mengulang baseline Kemal, atau path sampel lain yang disediakan tim | Citra untuk uji inferensi dan uji upload. |

Git mengabaikan `runs/` dan `data/DDR/`, jadi salin kedua artefak itu setelah clone. Cocokkan run checkpoint dengan tim karena file `.pt` lain bisa berisi model dari training yang berbeda. Satu citra contoh sudah cukup untuk uji pertama.

## 3. Uji baseline untuk tugas integrasi YOLO

Anggota yang mengerjakan halaman, editor, atau riwayat bisa mulai langsung dari §4. Jalankan uji ini jika tugasmu menyambungkan model ke web atau mengecek hasil inferensi di laptop sendiri.

**macOS atau Linux**

```bash
.venv/bin/python -m app.app --model yolo \
  --image data/DDR/lesion_segmentation/images/val/007-2846-100.jpg \
  --query 'semua lesi' \
  --out /tmp/ddr-yolo-baseline.png
```

**Windows PowerShell**

```powershell
.\.venv\Scripts\python.exe -m app.app --model yolo --image data/DDR/lesion_segmentation/images/val/007-2846-100.jpg --query 'semua lesi' --out "$env:TEMP/ddr-yolo-baseline.png"
```

Jika memakai sampel lain, ubah argumen `--image`. Setup dasar selesai saat terminal menampilkan ringkasan deteksi dan file PNG hasil tersimpan. Pada citra di atas, Kemal mendapat 13 kotak, terdiri dari 12 `MA` dan 1 `EX`. Pakai angka itu sebagai pembanding saat menggunakan citra dan checkpoint yang sama.

## 4. Jalankan web setelah entry point tersedia

Jalankan tahap ini setelah `app/web.py` tersedia di branch yang dipakai. Pakai dependensi yang sudah dicantumkan branch. Jika entry point sudah ada tetapi paket web belum masuk file requirements, pasang dengan interpreter yang sama:

```bash
.venv/bin/python -m pip install fastapi uvicorn jinja2 python-multipart
```

Tambahkan dependensi langsung yang benar-benar digunakan ke file requirements dalam PR web supaya anggota berikutnya bisa mengulang instalasi. Setelah paket tersedia, jalankan server:

```bash
.venv/bin/python -m uvicorn app.web:app --host 127.0.0.1 --port 8000
```

Untuk Windows, ganti `.venv/bin/python` dengan `.\.venv\Scripts\python.exe`. Buka `http://127.0.0.1:8000/` untuk melihat halaman. Setelah model disambungkan, `http://127.0.0.1:8000/api/ready` dapat dipakai untuk mengecek model aktif. Respons awal yang diharapkan adalah `{"status":"ready","model":"YOLOv8 tile 400"}`. Untuk menghentikan server, tekan `Ctrl+C`. Jika port 8000 sedang dipakai aplikasi lain, pilih satu port lokal lain dan sesuaikan URL yang dibuka.

## 5. Bagi tugas dan gabungkan lewat PR

| Bagian | Fokus pengerjaan dan cara mengecek |
| --- | --- |
| Backend dan deploy YOLO | Muat satu checkpoint saat FastAPI siap. Uji `/api/ready`, lalu cocokkan hasil inferensi API dengan baseline lokal. |
| Upload dan Riwayat Unggahan | Simpan file serta metadata ke SQLite dan folder lokal. Uji unggah dua citra dan buka kembali keduanya setelah restart. |
| Workspace dan editor Konva | Mulai dengan halaman Jinja2 dan kotak contoh sesuai [kontrak PRD](prd-web-fundus.md#5-kontrak-teknis-yang-menjaga-posisi-kotak). Uji geser, resize, ganti label, dan posisi kotak saat zoom. Saat API tersedia, ganti kotak contoh dengan respons inferensi. |

Mulai dari branch integrasi yang disepakati. Buat branch sendiri untuk perubahan yang dikerjakan. Contoh untuk tugas riwayat:

```bash
git switch -c feat/web-riwayat
git status --short
git add path/berkas-yang-diubah
git commit -m "Tambahkan riwayat unggahan citra"
git push -u origin feat/web-riwayat
```

Ganti `path/berkas-yang-diubah` dengan file yang ingin dimasukkan. Saat membuka PR, pilih branch integrasi sebagai target dan tulis cara menguji perubahan. Masukkan kode, template, aset aplikasi, dan dependency manifest yang diperlukan. Simpan checkpoint, data DDR, unggahan, database SQLite, dan hasil uji sebagai berkas lokal. Untuk penyimpanan sementara sebelum tim menetapkan konfigurasi final, `data/processed/web-demo/` sudah tercakup aturan ignore repo.

## Jika setup gagal

| Gejala | Yang dicek dulu |
| --- | --- |
| `FileNotFoundError` untuk `best.pt` | Periksa nama dan letak checkpoint di `runs/yolo/t400_e30/weights/`. |
| Gambar gagal dibaca | Periksa path pada `--image` dan jalankan dari root repo. |
| `ModuleNotFoundError` | Jalankan perintah dengan interpreter `.venv` dan cek hasil instalasi requirements. |
| `No matching distribution found` | Catat paket yang gagal, versi Python, sistem operasi, dan arsitektur laptop. Bagikan ke tim sebelum mengubah versi di requirements bersama. |
| `Could not import module "app.web"` | Cek bahwa `app/web.py` sudah ada di branch aktif dan terminal berada di root repo. Untuk checkout yang masih berisi baseline, gunakan uji CLI pada §3. |

Saat meminta bantuan, sertakan branch, sistem operasi, `python --version` dari `.venv`, perintah yang dijalankan, dan pesan error pertama. Jalankan sendiri langkah setup dan uji supaya setiap anggota bisa menjelaskan bagian yang dikerjakannya saat demo.
