"""Uji alur Fundus v2 dan aturan keamanannya (PRD v2 §5 dan §8).

Jalankan dari akar proyek:  python -m unittest tests.test_v2_flows -v
Model tidak dimuat: deteksi diganti fungsi palsu, dan data memakai folder sementara.
"""
import os
import re
import secrets
import tempfile
import time
import unittest
from datetime import date, timedelta
from io import BytesIO
from pathlib import Path

_TMP = tempfile.TemporaryDirectory()
os.environ.update(FUNDUS_DATA_DIR=_TMP.name, FUNDUS_WORKER="0", FUNDUS_SEED_SAMPLES="0",
                  FUNDUS_SECRET="kunci-uji")

from fastapi.testclient import TestClient  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

from backend import auth, cases, db, jobs, patients, posts  # noqa: E402
from backend.web import app  # noqa: E402

PASSWORD = secrets.token_hex(12)  # sandi uji acak, dibuat ulang setiap dijalankan


def jpeg_bytes(with_exif: bool = False) -> bytes:
    image = Image.new("RGB", (400, 300), "black")
    ImageDraw.Draw(image).ellipse((60, 10, 340, 290), fill=(190, 95, 45))  # cukup mirip foto retina
    out = BytesIO()
    if with_exif:
        exif = Image.Exif()
        exif[0x010F] = "KameraRahasia"  # Make
        image.save(out, "JPEG", exif=exif.tobytes(), comment=b"PASIEN=Budi")
    else:
        image.save(out, "JPEG")
    return out.getvalue()


def fake_run(path, model=None, query="", *, labels=None, position="all"):
    return {"model": model or "yolo", "model_variant": "uji", "query": query, "requested_labels": labels or [],
            "width": 400, "height": 300, "tile_count": 1, "unlabeled_count": 0,
            "detections": [{"label": "MA", "bbox": [10.0, 10.0, 40.0, 40.0], "score": 0.9}],
            "candidates": [], "thresholds": {}, "threshold_floors": {}, "threshold_scope": "full",
            "prompt_mode": "automatic", "position": position}


class FundusV2Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client_cm = TestClient(app)
        cls.client_cm.__enter__()
        jobs.detector.run = fake_run
        sample = Path(_TMP.name) / "contoh.jpg"
        sample.write_bytes(jpeg_bytes())
        cls.sample_id = jobs.add_sample(sample, "Contoh uji", "Citra sintetis")
        auth.create_admin("admin@uji.id", PASSWORD)

    @classmethod
    def tearDownClass(cls):
        cls.client_cm.__exit__(None, None, None)

    def setUp(self):
        with db.connect(write=True) as c:
            c.execute("DELETE FROM login_failures")
            c.execute("DELETE FROM public_quota")
            c.execute("DELETE FROM public_daily")
            c.execute("DELETE FROM detection_jobs")
            c.execute("DELETE FROM settings")
            c.execute("DELETE FROM posts")

    # --- pembantu ---
    def client(self):
        return TestClient(app)

    def login(self, email, password=PASSWORD):
        client = self.client()
        response = client.post("/login", data={"email": email, "password": password}, follow_redirects=False)
        return client, response

    def csrf(self, client, page):
        html = client.get(page).text
        return re.search(r'name="csrf-token" content="([^"]+)"', html).group(1)

    def invite_and_activate(self, email):
        admin, _ = self.login("admin@uji.id")
        token = self.csrf(admin, "/admin/dokter")
        page = admin.post("/admin/dokter", data={"csrf": token, "email": email, "full_name": "dr. Uji"}).text
        link = re.search(r'value="(http://testserver/aktivasi\?token=[^"]+)"', page).group(1)
        invite_token = link.split("token=")[1]
        guest = self.client()
        self.assertEqual(guest.get(f"/aktivasi?token={invite_token}").status_code, 200)
        done = guest.post("/aktivasi", data={"token": invite_token, "password": PASSWORD, "confirmation": PASSWORD},
                          follow_redirects=False)
        self.assertEqual(done.headers["location"], "/login?status=aktif")
        return invite_token

    def doctor(self, email):
        with db.connect() as c:
            if not c.execute("SELECT 1 FROM users WHERE email = ?", (email,)).fetchone():
                self.invite_and_activate(email)
        client, response = self.login(email)
        self.assertEqual(response.headers["location"], "/dokter")
        return client, self.csrf(client, "/dokter")

    def owner(self, email):
        return auth.list_doctors(email)[0]["id"]

    def new_patient(self, client, csrf, rm="RM-0001", year="1968", name="Siti Contoh"):
        response = client.post("/api/patients", headers={"X-CSRF-Token": csrf}, json={"name": name, "rm": rm, "birth_year": year})
        self.assertEqual(response.status_code, 201, response.text)
        return response.json()

    def add_visit(self, client, csrf, patient_id, day="2026-06-22", eyes=("left",), content=None):
        return client.post("/api/visits", headers={"X-CSRF-Token": csrf}, data={"patient_id": patient_id, "visit_date": day},
                           files={f"image_{eye}": ("mata.jpg", content or jpeg_bytes(), "image/jpeg") for eye in eyes})

    def new_case(self, client, csrf, content=None):
        response = self.add_visit(client, csrf, self.new_patient(client, csrf)["id"], content=content)
        self.assertEqual(response.status_code, 201, response.text)
        return response.json()[0]

    def make_old_case(self, case_id, code):
        """Kasus dari versi sebelum ada data pasien."""
        with db.connect(write=True) as c:
            c.execute("UPDATE cases SET patient_id = NULL, visit_date = NULL, case_code = ? WHERE id = ?", (code, case_id))

    # --- akses publik dan zona ---
    def test_admin_sidebar_and_daily_counts(self):
        admin, _ = self.login("admin@uji.id")
        with db.connect(write=True) as c:
            for offset, count in [("-7 days", 12), ("-6 days", 4), ("0 days", 3)]:
                c.execute("INSERT INTO public_daily VALUES(date('now', 'localtime', ?), ?)", (offset, count))
        html = admin.get("/admin").text
        self.assertIn('id="admin-side"', html)
        self.assertNotIn('class="site-nav"', html)
        for path in ("dokter", "galeri", "pembaruan", "audit", "pengaturan", "pemeliharaan"):
            self.assertIn(f'href="/admin/{path}"', html)
        self.assertIn("7 dalam 7 hari terakhir", html)
        self.assertEqual(re.findall(r"<li><strong>([0-9]+)</strong>", html), ["4", "0", "0", "0", "0", "0", "3"])

    def test_admin_calendar_and_audit_by_date(self):
        admin, _ = self.login("admin@uji.id")
        today, future = date.today(), date.today() + timedelta(days=40)
        noon = lambda day: int(time.mktime(day.timetuple())) + 43200  # noqa: E731
        fields = {"summary": "Ringkasan", "body_md": "", "category": "feature", "audience": "all"}
        posts.create(1, {**fields, "title": "Rencana uji", "status": "published"}, False, noon(future))
        posts.create(1, {**fields, "title": "Draf rahasia", "status": "draft"}, False, noon(future))
        old = today - timedelta(days=60)
        with db.connect(write=True) as c:
            c.execute("INSERT INTO public_daily VALUES (?, 6)", (today.isoformat(),))
            c.execute("INSERT INTO audit_log (at, action) VALUES (?, 'login_failed')", (noon(old),))
        month = lambda day: admin.get(f"/api/admin/calendar?month={day:%Y-%m}").json()["days"]  # noqa: E731
        self.assertEqual(month(today)[today.isoformat()]["detections"], 6)
        self.assertGreaterEqual(month(today)[today.isoformat()]["events"], 1)
        self.assertEqual(month(old)[old.isoformat()]["failed_logins"], 1)
        planned = month(future)[future.isoformat()]["posts"]
        self.assertEqual([(p["title"], p["scheduled"]) for p in planned], [("Rencana uji", True)])
        page = admin.get(f"/admin/audit?kategori=login&tanggal={old}").text
        self.assertEqual(page.count('class="audit-event'), 1)
        self.assertIn(f"kategori=akun&amp;tanggal={old}", page)
        form = admin.get(f"/admin/pembaruan/baru?tanggal={future}").text
        self.assertIn(f'value="{future}"', form)
        self.assertEqual(re.findall(r'name="(\w+)" value="(\w+)" required checked', form),
                         [("category", "announcement"), ("audience", "all"), ("status", "published")])
        for bad in ("2026-13", "x", "2026-1", "2026-01-01"):
            self.assertEqual(admin.get("/api/admin/calendar", params={"month": bad}).status_code, 422)
        self.assertEqual(admin.get("/admin/audit?tanggal=ngawur").status_code, 200)
        doctor, _ = self.doctor("kalender@uji.id")
        self.assertEqual(doctor.get("/api/admin/calendar?month=2026-12").status_code, 403)
        self.assertEqual(self.client().get("/api/admin/calendar?month=2026-12").status_code, 401)

    def test_public_pages_need_no_account(self):
        guest = self.client()
        for path in ("/", "/coba", "/privasi", "/login", "/api/public/samples"):
            self.assertEqual(guest.get(path).status_code, 200, path)
        self.assertEqual(guest.get("/api/cases").status_code, 401)
        self.assertEqual(guest.get("/api/admin/stats").status_code, 401)
        self.assertTrue(guest.get("/dokter", follow_redirects=False).headers["location"].startswith("/login"))
        self.assertIsNone(guest.get("/register").headers.get("set-cookie"))
        self.assertEqual(guest.get("/register").status_code, 404)

    def test_security_headers(self):
        response = self.client().get("/")
        self.assertIn("nonce-", response.headers["content-security-policy"])
        self.assertEqual(response.headers["x-frame-options"], "DENY")
        self.assertEqual(response.headers["x-content-type-options"], "nosniff")

    # --- akun ---
    def test_invite_is_single_use_and_login_redirects_by_role(self):
        token = self.invite_and_activate("sekali@uji.id")
        reuse = self.client().post("/aktivasi", data={"token": token, "password": PASSWORD, "confirmation": PASSWORD})
        self.assertEqual(reuse.status_code, 400)
        self.assertIn("Tautan tidak berlaku", reuse.text)
        _, response = self.login("sekali@uji.id")
        self.assertEqual(response.headers["location"], "/dokter")
        cookie = response.headers["set-cookie"].lower()
        self.assertIn("httponly", cookie)
        self.assertIn("samesite=lax", cookie)
        _, response = self.login("admin@uji.id")
        self.assertEqual(response.headers["location"], "/admin")

    def test_login_error_is_generic_and_locks_after_five_failures(self):
        self.doctor("kunci@uji.id")
        unknown = self.login("tidak-ada@uji.id", "salah-salah-salah")[1].text
        wrong = self.login("kunci@uji.id", "salah-salah-salah")[1].text
        self.assertIn("Email atau kata sandi salah", unknown)
        self.assertIn("Email atau kata sandi salah", wrong)
        for _ in range(4):
            self.login("kunci@uji.id", "salah-salah-salah")
        client, response = self.login("kunci@uji.id")  # sandi benar pun ditolak selama dikunci
        self.assertEqual(response.status_code, 401)
        self.assertIn("Terlalu banyak percobaan", response.text)
        self.assertIn("login_locked", auth.audit_actions())

    def test_disabling_doctor_ends_sessions(self):
        doctor, _ = self.doctor("nonaktif@uji.id")
        admin, _ = self.login("admin@uji.id")
        token = self.csrf(admin, "/admin/dokter")
        with db.connect() as c:
            user_id = c.execute("SELECT id FROM users WHERE email = 'nonaktif@uji.id'").fetchone()[0]
        admin.post(f"/admin/dokter/{user_id}/status", data={"csrf": token, "status": "disabled"})
        self.assertEqual(doctor.get("/api/cases").status_code, 401)
        self.assertEqual(self.login("nonaktif@uji.id")[1].status_code, 401)

    def test_activation_link_works_while_admin_is_signed_in(self):
        # Admin mengundang lalu membuka tautan aktivasi di browser yang sama (sebelumnya 403 CSRF).
        admin, _ = self.login("admin@uji.id")
        token = self.csrf(admin, "/admin/dokter")
        page = admin.post("/admin/dokter", data={"csrf": token, "email": "satubrowser@uji.id",
                                                 "full_name": "dr. Satu Browser"}).text
        invite = re.search(r'aktivasi\?token=([^"]+)"', page).group(1)
        form = admin.get(f"/aktivasi?token={invite}").text
        self.assertIn("sedang masuk sebagai admin@uji.id", form)
        self.assertIn("sebaiknya dibuat sendiri oleh dr. Satu Browser", form)
        self.assertRegex(form, r"berlaku 7[12] jam lagi")
        self.assertNotIn("sedang masuk sebagai", self.client().get(f"/aktivasi?token={invite}").text)
        form_csrf = re.search(r'name="csrf" value="([^"]+)"', form).group(1)
        done = admin.post("/aktivasi", data={"csrf": form_csrf, "token": invite, "password": PASSWORD,
                                             "confirmation": PASSWORD}, follow_redirects=False)
        self.assertEqual(done.headers["location"], "/login?status=aktif")
        self.assertNotEqual(admin.get("/admin", follow_redirects=False).status_code, 200)  # sesi admin berakhir
        self.assertEqual(admin.get("/login", follow_redirects=False).status_code, 200)
        signed_in = admin.post("/login", data={"email": "satubrowser@uji.id", "password": PASSWORD},
                               follow_redirects=False)
        self.assertEqual(signed_in.headers["location"], "/dokter")

    def test_account_page_changes_name_and_password(self):
        new = "kata-sandi-baru-34567"
        doctor, csrf = self.doctor("akun@uji.id")
        other, _ = self.login("akun@uji.id")
        change = lambda **f: doctor.post("/dokter/akun", data={"csrf": csrf, **f}, follow_redirects=False)  # noqa: E731
        self.assertIn("akun@uji.id", doctor.get("/dokter/akun").text)
        # Nama, gelar, dan spesialisasi hanya bisa diubah admin.
        self.assertEqual(change(form="nama", full_name="Prof. Palsu", specialty="Palsu").status_code, 403)
        self.assertNotIn('name="full_name"', doctor.get("/dokter/akun").text)
        admin, _ = self.login("admin@uji.id")
        user_id, token = self.owner("akun@uji.id"), self.csrf(admin, "/admin/dokter")
        edit = lambda **f: admin.post(f"/admin/dokter/{user_id}/data?q=akun", data={"csrf": token, **f}, follow_redirects=False)  # noqa: E731
        self.assertEqual(doctor.post(f"/admin/dokter/{user_id}/data", data={"csrf": csrf, "full_name": "X"}).status_code, 403)
        self.assertIn('value="akun@uji.id"', admin.get(f"/admin/dokter?ubah={user_id}").text)
        self.assertEqual(edit(full_name="  ").status_code, 400)
        self.assertEqual(edit(full_name="dr. <b>Sari</b>", specialty="Spesialis mata").headers["location"],
                         "/admin/dokter?q=akun&halaman=1&pesan=data-dokter")
        self.assertIn("Spesialis mata", doctor.get("/dokter/akun").text)
        self.assertIn("Data dokter diubah", admin.get("/admin/audit?kategori=akun").text)
        self.assertIn("dr. &lt;b&gt;Sari&lt;/b&gt;", doctor.get("/dokter").text)
        # Isi formulir tidak bisa menunjuk akun lain atau mengubah email dan peran.
        edit(full_name="dr. Sari", id="1", email="lain@uji.id", role="admin")
        with db.connect() as c:
            row = c.execute("SELECT full_name, role FROM users WHERE email = 'akun@uji.id'").fetchone()
        self.assertEqual(tuple(row), ("dr. Sari", "doctor"))
        self.assertIn("Kata sandi lama salah", change(form="sandi", current="salah", password=new, confirmation=new).text)
        self.assertIn("belum cocok", change(form="sandi", current=PASSWORD, password=new, confirmation=new + "x").text)
        self.assertIn("minimal 12", change(form="sandi", current=PASSWORD, password="pendek", confirmation="pendek").text)
        self.assertIn("harus berbeda", change(form="sandi", current=PASSWORD, password=PASSWORD, confirmation=PASSWORD).text)
        self.assertEqual(other.get("/dokter", follow_redirects=False).status_code, 200)
        done = change(form="sandi", current=PASSWORD, password=new, confirmation=new)
        self.assertEqual(done.headers["location"], "/dokter/akun?pesan=sandi")
        self.assertEqual(doctor.get("/dokter", follow_redirects=False).status_code, 200)
        self.assertEqual(other.get("/dokter", follow_redirects=False).status_code, 303)
        self.assertEqual(self.login("akun@uji.id")[1].status_code, 401)
        self.assertEqual(self.login("akun@uji.id", new)[1].status_code, 303)
        with db.connect() as c:
            log = " ".join(str(tuple(r)) for r in c.execute("SELECT * FROM audit_log"))
        self.assertIn("password_changed", log)
        self.assertNotIn(new, log)

    def test_account_password_guessing_is_limited_and_roles_are_kept(self):
        new = "kata-sandi-baru-34567"
        doctor, csrf = self.doctor("tebak@uji.id")
        send = lambda current: doctor.post("/dokter/akun", data={"csrf": csrf, "form": "sandi", "current": current,  # noqa: E731
                                                                  "password": new, "confirmation": new})
        for _ in range(5):
            self.assertIn("Kata sandi lama salah", send("salah").text)
        self.assertIn("Terlalu banyak percobaan", send(PASSWORD).text)
        self.assertEqual(self.login("tebak@uji.id")[1].status_code, 303)  # login biasa tidak ikut terkunci
        self.assertEqual(doctor.get("/admin/akun").status_code, 403)
        self.assertEqual(doctor.post("/dokter/akun", data={"form": "nama", "full_name": "X"}).status_code, 403)
        self.assertEqual(self.client().get("/dokter/akun", follow_redirects=False).status_code, 303)
        admin, _ = self.login("admin@uji.id")
        self.assertIn("Administrator", admin.get("/admin/akun").text)
        self.assertEqual(admin.get("/dokter/akun").status_code, 403)
        self.assertIn("Gagal ganti kata sandi", admin.get("/admin/audit?kategori=akun").text)

    def test_doctor_exports_only_own_cases(self):
        import csv
        import io
        import zipfile
        owner, csrf = self.doctor("ekspor@uji.id")
        case = self.new_case(owner, csrf)
        owner.put(f"/api/cases/{case['id']}/annotations", headers={"X-CSRF-Token": csrf},
                  json={"annotations": [{"label": "HE", "bbox": [20, 30, 60, 80]}]})
        url = f"/api/cases/{case['id']}/export"
        pdf = owner.get(url)
        self.assertEqual(pdf.status_code, 200)
        self.assertTrue(pdf.content.startswith(b"%PDF"))
        self.assertIn(b"MuseoModerno", pdf.content)  # teks asli dengan font logo, bukan gambar halaman
        self.assertIn('filename="RM-0001-2026-06-22-kiri.pdf"', pdf.headers["content-disposition"])
        data = owner.get(url + "?format=json").json()
        self.assertEqual(data["annotations"], [{"label": "HE", "bbox": [20.0, 30.0, 60.0, 80.0]}])
        self.assertEqual(data["image"], {"width": 400, "height": 300})
        self.assertEqual((data["patient"], data["visit_date"]), ({"rm": "RM-0001", "birth_year": 1968}, "2026-06-22"))
        rumus = self.add_visit(owner, csrf, self.new_patient(owner, csrf, "RM-0002")["id"]).json()[0]
        self.make_old_case(rumus["id"], "=1+1")
        archive = zipfile.ZipFile(io.BytesIO(owner.get("/api/cases/export").content))
        for name in archive.namelist():  # nama pasien tidak boleh ikut ke berkas unduhan
            self.assertNotIn(b"Siti", name.encode() + archive.read(name))
        self.assertEqual(len([name for name in archive.namelist() if name.endswith(".pdf")]), 2)
        rows = list(csv.DictReader(io.StringIO(archive.read("ringkasan.csv").decode("utf-8-sig")), delimiter=";"))
        self.assertEqual({row["Pasien"] or row["Kode kasus"]: row["HE"] for row in rows}, {"RM-0001": "1", "'=1+1": "0"})

        other, _ = self.doctor("ekspor-lain@uji.id")
        self.assertEqual(other.get(url).status_code, 404)
        self.assertEqual(zipfile.ZipFile(io.BytesIO(other.get("/api/cases/export").content)).namelist(), ["ringkasan.csv"])
        self.assertEqual(self.client().get("/api/cases/export").status_code, 401)

    def test_visit_pdf_holds_both_eyes(self):
        owner, csrf = self.doctor("kedua-mata@uji.id")
        patient = self.new_patient(owner, csrf)
        self.add_visit(owner, csrf, patient["id"], eyes=("right", "left"))
        self.add_visit(owner, csrf, patient["id"], day="2026-07-01")
        url = f"/api/patients/{patient['id']}/export?tanggal="
        both, one = owner.get(url + "2026-06-22"), owner.get(url + "2026-07-01")
        self.assertIn('filename="RM-0001-2026-06-22-kedua-mata.pdf"', both.headers["content-disposition"])
        self.assertIn('filename="RM-0001-2026-07-01-kiri.pdf"', one.headers["content-disposition"])
        self.assertIn(b"/Count 2", both.content)
        self.assertIn(b"/Count 1", one.content)
        self.assertEqual(owner.get(url + "2026-01-01").status_code, 404)
        self.assertEqual(owner.get("/dokter/kasus").text.count("Unduh PDF kedua mata"), 1)
        # Di halaman pasien tombolnya baru muncul setelah semua foto kunjungan itu ditinjau.
        page = lambda: owner.get(f"/dokter/pasien/{patient['id']}").text  # noqa: E731
        for case in [case for case in owner.get("/api/cases").json() if case["visit_date"] == "2026-06-22"]:
            self.assertNotIn("Unduh PDF", page())
            owner.put(f"/api/cases/{case['id']}/annotations", headers={"X-CSRF-Token": csrf},
                      json={"annotations": [{"label": "HE", "bbox": [20, 30, 60, 80]}]})
            self.assertEqual(owner.post(f"/api/cases/{case['id']}/review", headers={"X-CSRF-Token": csrf},
                                        json={"reviewed": True}).status_code, 200)
        self.assertEqual(page().count("Unduh PDF kedua mata"), 1)
        self.assertEqual(page().count("PDF tersedia setelah semua foto ditinjau"), 1)  # kunjungan 1 Juli belum
        other, _ = self.doctor("kedua-mata-lain@uji.id")
        self.assertEqual(other.get(url + "2026-06-22").status_code, 404)

    def test_admin_deletes_disabled_doctor_with_cases(self):
        doctor, csrf = self.doctor("hapus@uji.id")
        case = self.new_case(doctor, csrf)
        with db.connect() as c:
            user_id = c.execute("SELECT id FROM users WHERE email = 'hapus@uji.id'").fetchone()[0]
            storage = c.execute("SELECT storage_name FROM cases WHERE id = ?", (case["id"],)).fetchone()[0]
        image = cases.UPLOAD_DIR / storage
        self.assertTrue(image.exists())
        admin, _ = self.login("admin@uji.id")
        token = self.csrf(admin, "/admin/dokter")
        self.assertNotIn(f"/admin/dokter/{user_id}/hapus", admin.get("/admin/dokter?q=hapus@uji.id").text)
        refused = admin.post(f"/admin/dokter/{user_id}/hapus", data={"csrf": token})
        self.assertEqual(refused.status_code, 400)
        self.assertIn("Nonaktifkan dokter ini", refused.text)
        self.assertEqual(admin.post(f"/admin/dokter/{user_id}/hapus").status_code, 403)  # tanpa CSRF
        admin.post(f"/admin/dokter/{user_id}/status", data={"csrf": token, "status": "disabled"})
        self.assertIn(f"/admin/dokter/{user_id}/hapus", admin.get("/admin/dokter?q=hapus@uji.id").text)
        # Menonaktifkan tidak menghapus: akun dan kasus tetap ada, lalu admin diberi pilihan.
        with db.connect() as c:
            self.assertEqual(c.execute("SELECT status FROM users WHERE id = ?", (user_id,)).fetchone()[0], "disabled")
            self.assertEqual(c.execute("SELECT count(*) FROM cases WHERE owner_id = ?", (user_id,)).fetchone()[0], 1)
        self.assertIn("Biarkan nonaktif", admin.get(f"/admin/dokter?nonaktif={user_id}").text)
        done = admin.post(f"/admin/dokter/{user_id}/hapus", data={"csrf": token}, follow_redirects=False)
        self.assertEqual(done.headers["location"], "/admin/dokter?pesan=dokter-dihapus")
        self.assertIsNone(auth.get_user(user_id))
        self.assertFalse(image.exists())
        with db.connect() as c:
            self.assertEqual(c.execute("SELECT COUNT(*) FROM cases WHERE id = ?", (case["id"],)).fetchone()[0], 0)
            self.assertEqual(c.execute("SELECT COUNT(*) FROM annotations WHERE case_id = ?",
                                       (case["id"],)).fetchone()[0], 0)
        log = admin.get("/admin/audit?kategori=akun").text
        self.assertIn("Akun dokter dihapus", log)
        self.assertIn("hapus@uji.id", log)
        self.assertIn("1 kasus ikut dihapus", log)
        self.assertNotIn("login_success</code></dd>", log)  # kategori akun tidak memuat login

    def test_doctor_search_matches_each_word(self):
        with db.connect() as c:
            admin_id = c.execute("SELECT id FROM users WHERE email = 'admin@uji.id'").fetchone()[0]
        auth.invite_doctor(admin_id, "indah.zulaikha@uji.id", "dr. Indah Zulaikha", "RS Mata Bandung", "STR-778")
        auth.invite_doctor(admin_id, "persen_100@uji.id", "dr. Persen", "Klinik 100%")
        found = lambda q: [d["email"] for d in auth.list_doctors(q)]  # noqa: E731
        self.assertEqual(found("dr. zulaikha"), ["indah.zulaikha@uji.id"])    # kata tidak harus bersebelahan
        self.assertEqual(found("  ZULAIKHA   bandung "), ["indah.zulaikha@uji.id"])  # instansi, huruf besar, spasi
        self.assertEqual(found("str-778"), ["indah.zulaikha@uji.id"])
        self.assertEqual(found("100%"), ["persen_100@uji.id"])
        self.assertEqual(found("n_1"), ["persen_100@uji.id"])        # _ bukan wildcard
        self.assertEqual(found("zulaikha jakarta"), [])
        self.assertEqual(auth.count_doctors("dr. zulaikha"), 1)
        admin, _ = self.login("admin@uji.id")
        self.assertIn("indah.zulaikha@uji.id", admin.get("/admin/dokter?q=dr.+zulaikha").text)

    def test_doctor_list_and_audit_are_paginated(self):
        with db.connect() as c:
            admin_id = c.execute("SELECT id FROM users WHERE email = 'admin@uji.id'").fetchone()[0]
        for i in range(12):
            auth.invite_doctor(admin_id, f"halaman{i:02d}@uji.id", f"dr. Halaman {i:02d}")
        for _ in range(30):
            auth.audit("settings_changed", admin_id, "settings", None, None, {"public_queue_limit": 20})
        admin, _ = self.login("admin@uji.id")
        rows = lambda html: re.findall(r"halaman\d\d@uji\.id</span>", html)  # noqa: E731
        first = admin.get("/admin/dokter?q=halaman").text
        self.assertEqual(len(rows(first)), 10)
        self.assertIn("1–10 dari 12 dokter", first)
        self.assertIn('href="/admin/dokter?q=halaman&amp;halaman=2"', first)  # pencarian ikut dibawa
        self.assertEqual(len(rows(admin.get("/admin/dokter?q=halaman&halaman=2").text)), 2)
        self.assertEqual(len(rows(admin.get("/admin/dokter?q=halaman&halaman=99").text)), 2)  # dijepit
        audit_page = admin.get("/admin/audit?kategori=pengaturan").text
        self.assertEqual(audit_page.count(">Pengaturan layanan diubah<"), 10)
        self.assertIn("Diubah: batas antrean", audit_page)
        self.assertIn("Hari ini, ", audit_page)
        auth.update_settings(1, {"maintenance_scope": "public"})
        auth.update_settings(1, {"maintenance_scope": "none"})
        audit_page = admin.get("/admin/audit?kategori=pengaturan").text
        self.assertIn(">Pemeliharaan diatur<", audit_page)
        self.assertIn("Untuk publik", audit_page)
        self.assertIn(">Pemeliharaan diakhiri<", audit_page)
        self.assertIn('href="/admin/audit?kategori=pengaturan&amp;halaman=2"', audit_page)
        self.assertGreaterEqual(admin.get("/admin/audit?kategori=pengaturan&halaman=2").text
                                .count(">Pengaturan layanan diubah<"), 5)

    def test_updates_cases_and_gallery_are_paginated(self):
        fields = {"summary": "Ringkasan", "body_md": "", "category": "feature", "audience": "all"}
        for i in range(12):
            posts.create(1, {**fields, "title": f"Kabar {i:02d}", "status": "published"}, False, 1_700_000_000 + i * 86400)
        posts.create(1, {**fields, "title": "Kabar draf", "status": "draft"}, False, None)
        titles = lambda html: re.findall(r"Kabar \d\d", html)  # noqa: E731
        guest = self.client()
        first, second = guest.get("/pembaruan").text, guest.get("/pembaruan?halaman=2").text
        self.assertEqual((len(titles(first)), titles(second)), (10, ["Kabar 01", "Kabar 00"]))
        self.assertIn("1–10 dari 12 pembaruan", first)
        self.assertNotIn('<header class="site-header', first)
        self.assertNotIn('<header class="site-header', guest.get("/pembaruan/kabar-01").text)
        posts.create(1, {**fields, "title": "Ada isi", "body_md": "Rincian.", "status": "published"}, False, None)
        listed = guest.get("/pembaruan").text
        self.assertIn('href="/pembaruan/ada-isi"', listed)
        self.assertEqual(listed.count("Baca selengkapnya"), 1)  # yang tanpa isi tidak bisa dibuka
        self.assertIn('class="back-link" href="/"', listed)
        for odd in ("99", "abc", "-1", "²", "9" * 30):
            self.assertEqual(guest.get("/pembaruan", params={"halaman": odd}).status_code, 200)
        admin, _ = self.login("admin@uji.id")
        self.assertIn("11–14 dari 14 pembaruan", admin.get("/admin/pembaruan?halaman=2").text)

        doctor, _ = self.doctor("banyak@uji.id")
        self.assertIn('class="back-link" href="/dokter"', doctor.get("/pembaruan").text)
        owner_id = auth.list_doctors("banyak@uji.id")[0]["id"]
        for i in range(12):
            patient = patients.create(owner_id, "Budi Contoh", f"KS-{i:02d}", 1970)
            case = cases.save_visit(owner_id, patient["id"], "2026-06-22", [("left", "a.jpg", jpeg_bytes())])[0]
        codes = lambda html: re.findall(r'class="group-rm">(KS-\d\d)<', html)  # noqa: E731
        self.assertEqual(codes(doctor.get("/dokter/kasus").text), [f"KS-{i:02d}" for i in range(11, 1, -1)])
        self.assertEqual(codes(doctor.get("/dokter/kasus?halaman=2").text), ["KS-01", "KS-00"])
        # Foto baru untuk pasien lama: tetap satu kelompok, dan naik ke urutan pertama.
        cases.save_visit(owner_id, case["patient_id"], "2026-06-22", [("right", "b.jpg", jpeg_bytes())])
        first = doctor.get("/dokter/kasus").text
        self.assertEqual(codes(first)[0], "KS-11")
        self.assertEqual(first.count(">KS-11<"), 1)
        self.assertIn("1 kunjungan · 2 foto", first)
        self.assertIn("13 foto dari 12 pasien", first)
        thumb = doctor.get(f"/api/cases/{case['id']}/thumb")
        self.assertLessEqual(max(Image.open(BytesIO(thumb.content)).size), 240)
        self.assertIn("no-store", thumb.headers["cache-control"])
        other, _ = self.doctor("banyak-lain@uji.id")
        self.assertEqual(other.get(f"/api/cases/{case['id']}/thumb").status_code, 404)

        source = Path(_TMP.name) / "contoh.jpg"
        ids = [jobs.add_sample(source, f"Galeri {i:02d}", "Sintetis") for i in range(11)]
        try:
            csrf = self.csrf(admin, "/admin/galeri")
            order = [s["id"] for s in jobs.list_all_samples()]
            moved = admin.post(f"/admin/galeri/{order[10]}/geser", data={"csrf": csrf, "direction": "up"},
                               follow_redirects=False)  # dari halaman 2 naik ke halaman 1
            self.assertIn("halaman=1#", moved.headers["location"])
            self.assertIn(f'id="contoh-{order[10]}" data-position="10"', admin.get("/admin/galeri").text)
            hidden = admin.post(f"/admin/galeri/{order[-1]}/status", data={"csrf": csrf}, follow_redirects=False)
            self.assertTrue(hidden.headers["location"].endswith("halaman=2"))
        finally:
            for sample_id in ids:
                jobs.delete_sample(sample_id)

    # --- peran dan kepemilikan ---
    def test_roles_are_enforced(self):
        doctor, _ = self.doctor("peran@uji.id")
        admin, _ = self.login("admin@uji.id")
        self.assertEqual(doctor.get("/admin").status_code, 403)
        self.assertEqual(doctor.get("/api/admin/stats").status_code, 403)
        self.assertEqual(admin.get("/dokter").status_code, 403)
        self.assertEqual(admin.get("/api/cases").status_code, 403)

    def test_doctor_cannot_see_other_doctors_case(self):
        alice, alice_csrf = self.doctor("a@uji.id")
        bob, bob_csrf = self.doctor("b@uji.id")
        case = self.new_case(alice, alice_csrf)
        self.assertNotIn("owner_id", case)
        for path in (f"/api/cases/{case['id']}", f"/api/cases/{case['id']}/image",
                     f"/api/cases/{case['id']}/annotations", f"/dokter/kasus/{case['id']}"):
            self.assertEqual(bob.get(path).status_code, 404, path)
        self.assertEqual(bob.delete(f"/api/cases/{case['id']}", headers={"X-CSRF-Token": bob_csrf}).status_code, 404)
        self.assertEqual([c["id"] for c in bob.get("/api/cases").json()], [])
        self.assertEqual(alice.get(f"/api/cases/{case['id']}").status_code, 200)

    def test_csrf_and_origin_are_required(self):
        doctor, csrf = self.doctor("csrf@uji.id")
        no_token = self.add_visit(doctor, "", self.new_patient(doctor, csrf)["id"])
        self.assertEqual(no_token.status_code, 403)
        cross = self.client().post("/api/public/jobs", data={"sample_id": self.sample_id},
                                   headers={"Origin": "https://situs-jahat.example"})
        self.assertEqual(cross.status_code, 403)

    def test_case_upload_strips_exif_and_records_prediction(self):
        doctor, csrf = self.doctor("exif@uji.id")
        case = self.new_case(doctor, csrf, jpeg_bytes(with_exif=True))
        image = Image.open(BytesIO(doctor.get(case["image_url"]).content))
        self.assertEqual(dict(image.getexif()), {})
        self.assertIsNone(image.info.get("comment"))
        result = doctor.post(f"/api/cases/{case['id']}/detect?model=yolo", headers={"X-CSRF-Token": csrf})
        self.assertEqual(result.status_code, 200, result.text)
        self.assertIn("job_id", result.json())
        saved = doctor.put(f"/api/cases/{case['id']}/annotations", headers={"X-CSRF-Token": csrf},
                           json={"annotations": [{"label": "MA", "bbox": [10, 10, 40, 40]}]})
        self.assertEqual(saved.json()["status"], "draft")
        reviewed = doctor.post(f"/api/cases/{case['id']}/review", headers={"X-CSRF-Token": csrf},
                               json={"reviewed": True})
        self.assertEqual(reviewed.json()["status"], "reviewed")

    def test_identity_fields_are_validated(self):
        doctor, csrf = self.doctor("meta@uji.id")
        send = lambda rm, year, name="Budi Contoh": doctor.post("/api/patients", headers={"X-CSRF-Token": csrf},  # noqa: E731
                                            json={"name": name, "rm": rm, "birth_year": year}).status_code
        for rm, year in (("x" * 40, "1968"), ("", "1968"), ("Budi Santoso", "1968"), ("3174012345678901", "1968"),
                         ("RM-1", "1899"), ("RM-1", "3000"), ("RM-1", "68"), ("RM<1>", "1968")):
            self.assertEqual(send(rm, year), 422, (rm, year))
        for name in ("", " ", "B", "x" * 81, "12345", "Budi 3174012345678901", "Budi\x07"):
            self.assertEqual(send("RM-1", "1968", name), 422, name)
        self.assertEqual(send(" rm-1 ", "1968", "  Ny.  Siti   Nur'aini "), 201)
        self.assertIn("Ny. Siti Nur&#39;aini</strong>", doctor.get("/dokter/pasien").text)
        self.assertEqual(send("RM-1", "1970"), 409)  # nomor sama, beda huruf besar dan spasi

    # --- pasien dan kunjungan ---
    def test_visit_saves_both_eyes_or_nothing(self):
        doctor, csrf = self.doctor("kunjungan@uji.id")
        patient = self.new_patient(doctor, csrf)
        send = lambda **kw: self.add_visit(doctor, csrf, patient["id"], **kw)  # noqa: E731
        files = lambda: len(list(cases.UPLOAD_DIR.iterdir()))  # noqa: E731
        both = send(eyes=("right", "left"))
        self.assertEqual([case["eye"] for case in both.json()], ["right", "left"])
        before = files()
        self.assertEqual(send(eyes=("right",)).status_code, 409)  # mata itu sudah punya foto
        self.assertEqual(send(eyes=()).status_code, 422)
        self.assertEqual(send(day="2999-01-01").status_code, 422)
        self.assertEqual(send(day="kemarin").status_code, 422)
        broken = doctor.post("/api/visits", headers={"X-CSRF-Token": csrf}, data={"patient_id": patient["id"], "visit_date": "2026-01-05"},
                             files={"image_right": ("a.jpg", jpeg_bytes(), "image/jpeg"), "image_left": ("b.jpg", b"bukan foto", "image/jpeg")})
        self.assertEqual(broken.status_code, 422)
        self.assertIn("Mata kiri", broken.json()["detail"])
        self.assertEqual(files(), before)
        self.assertEqual(len(doctor.get("/api/cases").json()), 2)
        page = doctor.get(patient["url"]).text
        self.assertIn("22 Juni 2026", page)
        self.assertEqual(page.count("Belum dideteksi"), 2)

    def test_patients_are_private_to_their_doctor(self):
        alice, alice_csrf = self.doctor("pasien-a@uji.id")
        bob, bob_csrf = self.doctor("pasien-b@uji.id")
        patient = self.new_patient(alice, alice_csrf, "RM-RAHASIA-1")
        case = self.add_visit(alice, alice_csrf, patient["id"]).json()[0]
        own = self.new_patient(bob, bob_csrf, "RM-RAHASIA-1")  # nomor sama boleh dipakai dokter lain
        bob_case = self.add_visit(bob, bob_csrf, own["id"]).json()[0]
        token = {"X-CSRF-Token": bob_csrf}
        for path in (patient["url"], patient["url"] + "/bandingkan"):
            self.assertEqual(bob.get(path).status_code, 404, path)
        self.assertEqual(self.add_visit(bob, bob_csrf, patient["id"], day="2026-01-01").status_code, 404)
        self.assertEqual(bob.put(f"/api/patients/{patient['id']}", headers=token, json={"name": "Budi Contoh", "rm": "X1", "birth_year": "1970"}).status_code, 404)
        self.assertEqual(bob.delete(f"/api/patients/{patient['id']}", headers=token).status_code, 404)
        link = {"patient_id": patient["id"], "visit_date": "2026-01-01", "eye": "left"}
        self.assertEqual(bob.put(f"/api/cases/{bob_case['id']}/patient", headers=token, json=link).status_code, 404)
        self.assertEqual(bob.put(f"/api/cases/{case['id']}/patient", headers=token, json={**link, "patient_id": own["id"]}).status_code, 404)
        self.assertNotIn(patient["id"], bob.get("/dokter/pasien").text + bob.get("/dokter/kasus/baru").text)
        guest = self.client()
        self.assertEqual(guest.post("/api/patients", json={"name": "Budi Contoh", "rm": "RM-1", "birth_year": "1970"}).status_code, 401)
        self.assertEqual(guest.post("/api/visits").status_code, 401)
        admin, _ = self.login("admin@uji.id")
        self.assertEqual(admin.get("/dokter/pasien").status_code, 403)
        self.assertEqual(admin.post("/api/patients", json={"name": "Budi Contoh", "rm": "RM-1", "birth_year": "1970"}).status_code, 403)

    def test_patient_search_edit_and_delete(self):
        doctor, csrf = self.doctor("cari-pasien@uji.id")
        token = {"X-CSRF-Token": csrf}
        first = self.new_patient(doctor, csrf, "RM-0010", name="Siti Rahma")
        second = self.new_patient(doctor, csrf, "RM-0020", name="Budi Santoso")
        self.add_visit(doctor, csrf, first["id"])
        for query in ("rm-001", "siti", "RAHMA"):  # nomor atau nama, tanpa peduli huruf besar
            found = doctor.get("/dokter/pasien", params={"q": query}).text
            self.assertIn("Siti Rahma</strong>", found)
            self.assertNotIn("Budi Santoso</strong>", found)
        waiting = doctor.get("/dokter/pasien?saring=belum").text
        self.assertIn("Siti Rahma</strong>", waiting)
        self.assertNotIn("Budi Santoso</strong>", waiting)
        self.assertIn("Tidak ada pasien yang cocok", doctor.get("/dokter/pasien", params={"q": "%_<b>"}).text)
        taken = doctor.put(f"/api/patients/{second['id']}", headers=token, json={"name": "Budi Contoh", "rm": "RM-0010", "birth_year": "1970"})
        self.assertEqual(taken.status_code, 409)
        doctor.put(f"/api/patients/{first['id']}", headers=token, json={"name": "Budi Contoh", "rm": "RM-0011", "birth_year": "1971"})
        history = doctor.get("/dokter/kasus").text  # kasusnya ikut memakai nama dan nomor baru
        self.assertIn("RM-0011", history)
        self.assertIn("<strong>Budi Contoh</strong>", history)
        self.assertEqual(doctor.delete(f"/api/patients/{first['id']}", headers=token).status_code, 409)  # masih punya foto
        self.assertEqual(doctor.delete(f"/api/patients/{second['id']}", headers=token).status_code, 204)
        self.assertEqual(doctor.get(second["url"]).status_code, 404)
        # Dengan foto: hanya terhapus kalau jumlah foto yang disetujui dokter masih cocok.
        case = doctor.get("/api/cases").json()[0]
        files = set(cases.UPLOAD_DIR.iterdir())
        other, other_csrf = self.doctor("cari-pasien-lain@uji.id")
        url = f"/api/patients/{first['id']}"
        self.assertEqual(other.delete(url + "?foto=1", headers={"X-CSRF-Token": other_csrf}).status_code, 404)
        self.assertEqual(doctor.delete(url + "?foto=2", headers=token).status_code, 409)
        self.assertEqual(doctor.get(first["url"]).status_code, 200)
        self.assertEqual(doctor.delete(url + "?foto=1", headers=token).status_code, 204)
        self.assertEqual(doctor.get(f"/dokter/kasus/{case['id']}").status_code, 404)
        self.assertEqual(len(files - set(cases.UPLOAD_DIR.iterdir())), 1)
        self.assertEqual(doctor.get("/api/cases").json(), [])

    def test_old_cases_can_be_linked_to_a_patient(self):
        doctor, csrf = self.doctor("lama@uji.id")
        patient = self.new_patient(doctor, csrf)
        first, second = self.add_visit(doctor, csrf, patient["id"], eyes=("right", "left")).json()
        self.make_old_case(second["id"], "RS-LAMA")
        self.assertIn("1 kasus lama belum terhubung", doctor.get("/dokter/pasien").text)
        listed = doctor.get("/dokter/kasus?pasien=belum").text
        self.assertIn("RS-LAMA", listed)
        self.assertNotIn(first["id"], listed)
        self.assertEqual(doctor.get(f"/dokter/kasus/{second['id']}").status_code, 200)
        link = lambda **kw: doctor.put(f"/api/cases/{second['id']}/patient", headers={"X-CSRF-Token": csrf},  # noqa: E731
                                       json={"patient_id": patient["id"], "visit_date": "2026-06-22", "eye": "left", **kw})
        self.assertEqual(link(eye="right").status_code, 409)
        self.assertEqual(link(eye="unknown").status_code, 422)
        self.assertEqual(link().json()["title"], "Siti Contoh")
        self.assertNotIn("belum terhubung", doctor.get("/dokter/pasien").text)

    def test_patients_without_a_name_still_work(self):
        doctor, csrf = self.doctor("tanpa-nama@uji.id")
        patient = self.new_patient(doctor, csrf, "RM-0099")
        case = self.add_visit(doctor, csrf, patient["id"]).json()[0]
        with db.connect(write=True) as c:  # basis data dari versi sebelum kolom nama ada
            c.execute("UPDATE patients SET name = '' WHERE id = ?", (patient["id"],))
        for path in ("/dokter", "/dokter/pasien", "/dokter/kasus", "/dokter/kasus/baru", patient["url"],
                     patient["url"] + "/bandingkan", f"/dokter/kasus/{case['id']}"):
            page = doctor.get(path)
            self.assertEqual(page.status_code, 200, path)
            self.assertIn("RM-0099", page.text, path)

    def test_comparison_counts_and_unknowns(self):
        doctor, csrf = self.doctor("banding@uji.id")
        token = {"X-CSRF-Token": csrf}
        patient = self.new_patient(doctor, csrf)
        url = patient["url"] + "/bandingkan"
        old, new = (self.add_visit(doctor, csrf, patient["id"], day=day).json()[0] for day in ("2026-01-10", "2026-06-22"))
        box = lambda label, n: [{"label": label, "bbox": [10 * i + 1, 5, 10 * i + 8, 12]} for i in range(n)]  # noqa: E731
        compare = lambda: {row["code"]: (row["older"], row["newer"], row["delta"])  # noqa: E731
                           for row in patients.comparison(patient["id"], self.owner("banding@uji.id"))["rows"]}
        self.assertEqual(compare()["MA"], (None, None, None))  # belum dideteksi bukan berarti nol
        save = lambda case, boxes: doctor.put(f"/api/cases/{case['id']}/annotations", headers=token, json={"annotations": boxes})  # noqa: E731
        detect = lambda case, **kw: doctor.post(f"/api/cases/{case['id']}/detect", headers=token, params=kw)  # noqa: E731
        detect(old, model="yolo")
        self.assertEqual(compare()["MA"], (None, None, None))  # hasil deteksi belum disimpan
        self.assertEqual(doctor.post(f"/api/cases/{old['id']}/review", headers=token, json={"reviewed": True}).status_code, 409)
        save(old, box("MA", 3) + box("HE", 2))
        detect(new, model="gdino", query="titik merah")
        save(new, box("MA", 5))
        self.assertEqual(compare(), {"MA": (3, 5, 2), "HE": (2, None, None), "EX": (0, None, None), "SE": (0, None, None)})
        self.assertIn("Tidak dicari", doctor.get(url).text)
        detect(new, model="yolo")
        self.assertEqual(compare()["HE"], (2, 0, -2))
        html = doctor.get(url).text
        self.assertEqual(html.count("belum ditinjau.</strong>"), 2)
        self.assertEqual(html.count("<rect data-label"), 10)
        for query in ("?mata=kanan", "?mata=x&lama=y&baru=z", "?lama=2026-06-22&baru=2026-01-10"):
            self.assertEqual(doctor.get(url + query).status_code, 200)
        self.assertIn("Belum ada foto mata kanan", doctor.get(url + "?mata=kanan").text)

    def test_finished_visit_offers_the_next_step(self):
        doctor, csrf = self.doctor("selesai@uji.id")
        token = {"X-CSRF-Token": csrf}
        patient = self.new_patient(doctor, csrf)
        right, left = self.add_visit(doctor, csrf, patient["id"], eyes=("right", "left")).json()
        single = self.add_visit(doctor, csrf, patient["id"], day="2026-01-10").json()[0]

        def review(case):
            boxes = [{"label": "MA", "bbox": [1, 5, 8, 12]}]
            doctor.put(f"/api/cases/{case['id']}/annotations", headers=token, json={"annotations": boxes})
            self.assertEqual(doctor.post(f"/api/cases/{case['id']}/review", headers=token, json={"reviewed": True}).status_code, 200)
            return doctor.get(f"/dokter/kasus/{case['id']}").text

        page = review(right)  # mata kiri belum: belum boleh disebut selesai
        self.assertIn("Lanjut ke mata kiri", page)
        self.assertNotIn("Pemeriksaan Siti Contoh selesai", page)
        self.assertNotIn("Unduh laporan PDF", page)
        page = review(left)
        self.assertIn("Pemeriksaan Siti Contoh selesai", page)
        self.assertIn("Mata kanan dan kiri sudah ditinjau", page)
        self.assertIn(f'href="{patient["url"]}">Selesai</a>', page)
        self.assertIn("Mata kiri sudah ditinjau", review(single))  # hanya satu mata yang difoto
        self.make_old_case(single["id"], "RS-LAMA-2")
        page = doctor.get(f"/dokter/kasus/{single['id']}").text
        self.assertIn('href="/dokter/kasus">Selesai</a>', page)
        self.assertNotIn("Pemeriksaan", page)

    def test_eye_without_lesions_can_be_reviewed(self):
        doctor, csrf = self.doctor("sehat@uji.id")
        token = {"X-CSRF-Token": csrf}
        case = self.new_case(doctor, csrf)
        review = lambda: doctor.post(f"/api/cases/{case['id']}/review", headers=token, json={"reviewed": True}).status_code  # noqa: E731
        self.assertEqual(review(), 409)
        jobs.detector.run = lambda *a, **kw: {**fake_run(*a, **kw), "detections": []}
        try:
            doctor.post(f"/api/cases/{case['id']}/detect?model=yolo", headers=token)
        finally:
            jobs.detector.run = fake_run
        self.assertEqual(review(), 200)
        self.assertIn("Tidak ada lesi yang ditandai", doctor.get(f"/dokter/pasien/{case['patient_id']}").text)

    # --- demo publik ---
    def test_public_job_lifecycle(self):
        guest = self.client()
        created = guest.post("/api/public/jobs", data={"sample_id": self.sample_id})
        self.assertEqual(created.status_code, 201, created.text)
        job_id, token = created.json()["job_id"], created.json()["token"]
        self.assertEqual(guest.get(f"/api/public/jobs/{job_id}").status_code, 404)  # tanpa token
        queued = guest.get(f"/api/public/jobs/{job_id}", headers={"X-Job-Token": token}).json()
        self.assertEqual((queued["status"], queued["position"]), ("queued", 1))
        jobs.process(jobs.claim_next())
        done = guest.get(f"/api/public/jobs/{job_id}", headers={"X-Job-Token": token}).json()
        self.assertEqual(done["status"], "done")
        self.assertNotIn("score", done["result"]["detections"][0])

    def test_public_upload_requires_consent_and_expires(self):
        guest = self.client()
        files = {"image": ("saya.jpg", jpeg_bytes(with_exif=True), "image/jpeg")}
        self.assertEqual(guest.post("/api/public/jobs", files=files).status_code, 422)
        created = guest.post("/api/public/jobs", data={"consent": "true"}, files=files).json()
        with db.connect(write=True) as c:
            name = c.execute("SELECT storage_name FROM detection_jobs WHERE id = ?", (created["job_id"],)).fetchone()[0]
            c.execute("UPDATE detection_jobs SET expires_at = ? WHERE id = ?", (time.time() - 1, created["job_id"]))
        self.assertTrue((jobs.PUBLIC_DIR / name).exists())
        jobs.cleanup()
        self.assertFalse((jobs.PUBLIC_DIR / name).exists())
        self.assertEqual(guest.get(f"/api/public/jobs/{created['job_id']}",
                                   headers={"X-Job-Token": created["token"]}).status_code, 404)

    def test_photo_that_is_not_retina(self):
        plain = BytesIO()
        Image.new("RGB", (400, 300), (224, 172, 140)).save(plain, "JPEG")  # warna kulit, tanpa lingkaran
        wrong, right = {"image": ("wajah.jpg", plain.getvalue(), "image/jpeg")}, {"image": ("retina.jpg", jpeg_bytes(), "image/jpeg")}
        # Masyarakat: ditolak, tidak tersimpan, dan tidak memotong jatah.
        guest = self.client()
        with db.connect() as c:
            before = c.execute("SELECT COUNT(*) FROM public_quota").fetchone()[0]
        refused = guest.post("/api/public/jobs", data={"consent": "true"}, files=wrong)
        self.assertEqual(refused.status_code, 422)
        self.assertIn("tidak tampak seperti foto retina", refused.json()["detail"])
        with db.connect() as c:
            self.assertEqual(c.execute("SELECT COUNT(*) FROM public_quota").fetchone()[0], before)
        # Dokter: hanya diperingatkan, unggahannya tetap diterima.
        doctor, csrf = self.doctor("retina@uji.id")
        token = {"X-CSRF-Token": csrf}
        self.assertEqual(doctor.post("/api/photos/check", headers=token, files=wrong).json(), {"retina": False})
        self.assertEqual(doctor.post("/api/photos/check", headers=token, files=right).json(), {"retina": True})
        self.assertEqual(self.client().post("/api/photos/check", files=right).status_code, 401)
        patient = self.new_patient(doctor, csrf)
        page = doctor.get(f"/dokter/pasien/{patient['id']}").text
        self.assertIn("memulai deteksi pertama Siti Contoh", page)
        self.assertIn(f'href="{patient["url"]}"', doctor.get(f"/dokter/kasus/baru?pasien={patient['id']}").text)
        self.assertEqual(self.add_visit(doctor, csrf, patient["id"], content=plain.getvalue()).status_code, 201)

    def test_box_without_size_is_refused(self):
        doctor, csrf = self.doctor("nol@uji.id")
        case = self.new_case(doctor, csrf)
        saved = doctor.put(f"/api/cases/{case['id']}/annotations", headers={"X-CSRF-Token": csrf},
                           json={"annotations": [{"label": "MA", "bbox": [20, 30, 20, 30]}]})
        self.assertEqual(saved.status_code, 422)
        self.assertIn("Kotak 1 tidak punya ukuran", saved.json()["detail"])

    def test_public_quota_and_switch(self):
        admin, _ = self.login("admin@uji.id")
        auth.update_settings(1, {"public_quota_per_hour": 2})
        guest = self.client()
        for _ in range(2):
            self.assertEqual(guest.post("/api/public/jobs", data={"sample_id": self.sample_id}).status_code, 201)
        limited = guest.post("/api/public/jobs", data={"sample_id": self.sample_id})
        self.assertEqual(limited.status_code, 429)
        self.assertIn("per jam", limited.json()["detail"])
        auth.update_settings(1, {"public_quota_per_hour": 5, "public_demo_enabled": False,
                                 "maintenance_message": "Sedang dirawat."})
        closed = guest.post("/api/public/jobs", data={"sample_id": self.sample_id})
        self.assertEqual((closed.status_code, closed.json()["detail"]), (429, "Sedang dirawat."))
        self.assertIn("Sedang dirawat.", guest.get("/coba").text)

    def test_maintenance_flow(self):
        admin, _ = self.login("admin@uji.id")
        doctor, doctor_csrf = self.doctor("rawat@uji.id")
        case = self.new_case(doctor, doctor_csrf)
        guest = self.client()
        csrf = self.csrf(admin, "/admin/pemeliharaan")
        send = lambda **f: admin.post("/admin/pemeliharaan", follow_redirects=False, data={  # noqa: E731
            "csrf": csrf, "audience": "all", "when": "now", "minutes": "60", "message": "Server dirawat.", **f})
        # Terjadwal: hanya pemberitahuan, layanan tetap terbuka.
        self.assertEqual(send(when="later", start_date="2020-01-01", start_time="22:00").status_code, 400)
        self.assertEqual(send(when="later", start_date="", start_time="").status_code, 400)
        self.assertEqual(send(audience="ngawur").status_code, 400)
        self.assertEqual(send(when="later", start_date="2099-01-02", start_time="22:00").status_code, 303)
        self.assertEqual(auth.get_settings()["maintenance_start"] % 86400, 15 * 3600)  # 22.00 WIB = 15.00 UTC
        for client, path in ((guest, "/"), (guest, "/coba"), (doctor, "/dokter")):
            page = client.get(path)
            self.assertEqual(page.status_code, 200)
            self.assertIn("Pemeliharaan 2 Januari 2099 pukul 22.00 WIB", page.text)
        # Berlangsung: halaman ditutup, admin tetap masuk, editan dokter tetap bisa disimpan.
        self.assertEqual(send().status_code, 303)
        for client, path in ((guest, "/coba"), (doctor, "/dokter"), (doctor, f"/dokter/kasus/{case['id']}")):
            page = client.get(path)
            self.assertEqual(page.status_code, 503)
            self.assertIn("Server dirawat.", page.text)
            self.assertIn("Diperkirakan selesai", page.text)
            self.assertIn("maintenance-art", page.text)
        self.assertEqual([guest.get(p).status_code for p in ("/", "/pembaruan", "/login")], [200] * 3)
        self.assertEqual(admin.get("/admin").status_code, 200)
        headers = {"X-CSRF-Token": doctor_csrf}
        self.assertEqual(doctor.post(f"/api/cases/{case['id']}/detect", headers=headers).status_code, 503)
        self.assertEqual(guest.post("/api/public/jobs", data={"sample_id": self.sample_id}).status_code, 429)
        saved = doctor.put(f"/api/cases/{case['id']}/annotations", headers=headers,
                           json={"annotations": [{"label": "MA", "bbox": [1, 1, 9, 9]}]})
        self.assertEqual(saved.status_code, 200)
        self.assertEqual(guest.get("/api/public/notice").json()["state"], "active")
        # Hanya publik: dokter tidak terganggu.
        send(audience="public")
        self.assertEqual((guest.get("/coba").status_code, doctor.get("/dokter").status_code), (503, 200))
        self.assertEqual(doctor.get("/api/public/notice").json()["state"], "off")
        # Waktunya habis: terbuka sendiri. Diakhiri admin: juga terbuka.
        auth.update_settings(1, {"maintenance_end": int(time.time()) - 1})
        self.assertEqual(guest.get("/coba").status_code, 200)
        send(minutes="0")
        self.assertEqual(guest.get("/coba").status_code, 503)
        admin.post("/admin/pemeliharaan/akhiri", data={"csrf": csrf})
        self.assertEqual((guest.get("/coba").status_code, doctor.get("/dokter").status_code), (200, 200))
        self.assertEqual(doctor.post("/admin/pemeliharaan/akhiri", data={"csrf": doctor_csrf}).status_code, 403)

    # --- pembaruan terbaru (ADM-06) ---
    def admin_post(self, admin, csrf, **fields):
        data = {"csrf": csrf, "title": "Judul", "summary": "Ringkas.", "body_md": "", "category": "feature",
                "audience": "public", "status": "published", **fields}
        return admin.post("/admin/pembaruan", data=data, follow_redirects=False)

    def test_posts_respect_status_audience_and_sanitize(self):
        admin, _ = self.login("admin@uji.id")
        csrf = self.csrf(admin, "/admin/pembaruan")
        self.assertEqual(admin.get("/admin/pembaruan/baru").status_code, 200)
        body = "**Tebal** <script>alert(1)</script> [jahat](javascript:alert(1)) [baik](https://contoh.id)"
        self.assertEqual(self.admin_post(admin, csrf, title="Model baru", body_md=body).status_code, 303)
        self.admin_post(admin, csrf, title="Masih draf", status="draft")
        self.admin_post(admin, csrf, title="Untuk dokter saja", audience="doctor")
        self.admin_post(admin, csrf, title="Nanti saja", published_date="2099-01-01")
        self.assertEqual(self.admin_post(admin, csrf, title="", summary="").status_code, 400)

        guest = self.client()
        listing = guest.get("/pembaruan").text
        self.assertIn("Model baru", listing)
        for hidden in ("Masih draf", "Untuk dokter saja", "Nanti saja"):
            self.assertNotIn(hidden, listing)
        detail = guest.get("/pembaruan/model-baru").text
        self.assertIn("<strong>Tebal</strong>", detail)
        self.assertNotIn("<script>alert", detail)
        self.assertNotIn('href="javascript:', detail)
        self.assertIn('href="https://contoh.id" rel="noopener noreferrer nofollow"', detail)
        self.assertEqual(guest.get("/pembaruan/untuk-dokter-saja").status_code, 404)
        self.assertEqual(guest.get("/pembaruan/masih-draf").status_code, 404)

        doctor, _ = self.doctor("kabar@uji.id")
        dashboard = doctor.get("/dokter").text
        self.assertIn("Untuk dokter saja", dashboard)
        self.assertNotIn("Model baru", dashboard)
        self.assertEqual(doctor.get("/pembaruan/untuk-dokter-saja").status_code, 200)
        self.assertEqual(doctor.post("/admin/pembaruan", data={}).status_code, 403)
        for action in ("post_created", "post_published"):
            self.assertIn(action, auth.audit_actions())

    def test_post_edit_keeps_slug_and_unpublish_hides(self):
        admin, _ = self.login("admin@uji.id")
        csrf = self.csrf(admin, "/admin/pembaruan")
        # Kategori Pemeliharaan tidak bisa dipilih lagi, tetapi pembaruan lama yang memakainya tetap tampil dan bisa diubah.
        self.assertEqual(self.admin_post(admin, csrf, title="Ditolak", category="maintenance").status_code, 400)
        self.assertNotIn('value="maintenance"', admin.get("/admin/pembaruan/baru").text)
        self.admin_post(admin, csrf, title="Pemeliharaan server")
        with db.connect(write=True) as c:
            post_id, slug = c.execute("SELECT id, slug FROM posts WHERE title = 'Pemeliharaan server'").fetchone()
            c.execute("UPDATE posts SET category = 'maintenance' WHERE id = ?", (post_id,))
        self.assertIn("Pemeliharaan", self.client().get(f"/pembaruan/{slug}").text)
        self.assertIn('value="maintenance"', admin.get(f"/admin/pembaruan/{post_id}").text)
        admin.post(f"/admin/pembaruan/{post_id}", data={
            "csrf": csrf, "title": "Judul diganti", "summary": "Baru.", "category": "maintenance",
            "audience": "public", "status": "draft"})
        with db.connect() as c:
            self.assertEqual(c.execute("SELECT slug FROM posts WHERE id = ?", (post_id,)).fetchone()[0], slug)
        self.assertEqual(self.client().get(f"/pembaruan/{slug}").status_code, 404)
        self.assertIn("post_unpublished", auth.audit_actions())
        admin.post(f"/admin/pembaruan/{post_id}/hapus", data={"csrf": csrf})
        self.assertEqual(admin.get(f"/admin/pembaruan/{post_id}").status_code, 404)
        self.assertIn("post_deleted", auth.audit_actions())

    # --- galeri contoh (ADM-08) ---
    def test_admin_manages_gallery(self):
        admin, _ = self.login("admin@uji.id")
        csrf = self.csrf(admin, "/admin/galeri")
        files = {"image": ("galeri.jpg", jpeg_bytes(with_exif=True), "image/jpeg")}
        missing = admin.post("/admin/galeri", data={"csrf": csrf, "title": "Tanpa izin", "source_note": "RS",
                                                   "permission_note": " "}, files=files)
        self.assertEqual(missing.status_code, 400)
        added = admin.post("/admin/galeri", data={"csrf": csrf, "title": "Contoh galeri", "source_note": "RS Uji",
                                                 "permission_note": "Izin tertulis"}, files=files,
                           follow_redirects=False)
        self.assertEqual(added.status_code, 303, added.text)
        sample = next(s for s in jobs.list_all_samples() if s["title"] == "Contoh galeri")
        with Image.open(jobs.SAMPLE_DIR / sample["storage_name"]) as stored:
            self.assertEqual(dict(stored.getexif()), {})
        self.assertIn("Contoh galeri", self.client().get("/coba").text)

        admin.post(f"/admin/galeri/{sample['id']}/geser", data={"csrf": csrf, "direction": "up"})
        self.assertEqual(jobs.list_all_samples()[0]["id"], sample["id"])

        admin.post(f"/admin/galeri/{sample['id']}/status", data={"csrf": csrf})
        guest = self.client()
        self.assertNotIn("Contoh galeri", guest.get("/coba").text)
        self.assertEqual(guest.get(f"/api/public/samples/{sample['id']}/image").status_code, 404)
        self.assertEqual(guest.post("/api/public/jobs", data={"sample_id": sample["id"]}).status_code, 404)
        self.assertEqual(admin.get(f"/admin/galeri/{sample['id']}/thumb").status_code, 200)

        doctor, doctor_csrf = self.doctor("galeri@uji.id")
        self.assertEqual(doctor.post(f"/admin/galeri/{sample['id']}/hapus",
                                     data={"csrf": doctor_csrf}).status_code, 403)
        admin.post(f"/admin/galeri/{sample['id']}/hapus", data={"csrf": csrf})
        self.assertFalse((jobs.SAMPLE_DIR / sample["storage_name"]).exists())
        for action in ("sample_added", "sample_moved", "sample_disabled", "sample_deleted"):
            self.assertIn(action, auth.audit_actions())

    def test_admin_gallery_upload_requires_csrf(self):
        admin, _ = self.login("admin@uji.id")
        response = admin.post("/admin/galeri", data={"title": "X", "source_note": "Y", "permission_note": "Z"},
                              files={"image": ("a.jpg", jpeg_bytes(), "image/jpeg")})
        self.assertEqual(response.status_code, 403)

    # --- alamat khusus tombol yang dibuka langsung ---
    def test_opening_logout_directly_redirects_without_ending_session(self):
        guest = self.client().get("/logout", follow_redirects=False)
        self.assertEqual((guest.status_code, guest.headers["location"]), (303, "/login"))
        doctor, _ = self.doctor("keluar@uji.id")
        self.assertEqual(doctor.get("/logout", follow_redirects=False).status_code, 303)
        self.assertEqual(doctor.get("/dokter").status_code, 200)

    # --- visual grounding ---
    def test_grounding_explains_prompt_without_model(self):
        doctor, _ = self.doctor("ground@uji.id")
        body = doctor.get("/api/cases/grounding", params={"query": "cari bercak kuning di kiri"}).json()
        self.assertEqual((body["classes"], body["position"], body["error"]), (["EX"], "separuh_kiri", None))
        self.assertEqual([s["kind"] for s in body["spans"]], ["lesion", "position"])
        self.assertIsNotNone(doctor.get("/api/cases/grounding", params={"query": "apa ini"}).json()["error"])
        self.assertEqual(self.client().get("/api/cases/grounding").status_code, 401)
        page = self.client().get("/").text
        self.assertNotIn("grounding-data", self.client().get("/coba").text)
        self.assertIn("Tulis apa yang ingin dicari", page)
        self.assertIn('href="/#kalimat"', page)
        self.assertIn("Dashboard admin", self.login("admin@uji.id")[0].get("/").text)
        self.assertIn('id="grounding-data"', page)
        for name in ("ma", "he", "ex", "se", "kuning-kiri", "titik-merah", "putih-atas"):
            self.assertEqual(self.client().get(f"/static/retina/{name}.webp").status_code, 200, name)
        self.assertIn("CC BY-NC-SA 4.0", page)

    # --- konsultasi antar dokter ---
    def ask(self, client, csrf, peer_email, case_id, question="Bercak ini perdarahan?", **extra):
        return client.post("/api/consultations", headers={"X-CSRF-Token": csrf}, json={
            "doctor_id": self.owner(peer_email), "case_id": case_id, "question": question, **extra})

    def consult_pair(self, tag):
        """Dokter A dengan satu foto, dan dokter B yang sudah dimintai pendapat."""
        a, ca = self.doctor(f"{tag}-a@uji.id")
        b, cb = self.doctor(f"{tag}-b@uji.id")
        case = self.new_case(a, ca)
        response = self.ask(a, ca, f"{tag}-b@uji.id", case["id"])
        self.assertEqual(response.status_code, 201, response.text)
        return a, {"X-CSRF-Token": ca}, b, {"X-CSRF-Token": cb}, case, response.json()["url"].rsplit("/", 1)[1]

    def test_consultation_flow(self):
        a, ha, b, hb, case, cid = self.consult_pair("alur")
        api, photo = f"/api/consultations/{cid}", f"/api/consultations/{cid}/photos/{case['id']}/image"
        listing = b.get("/dokter/konsultasi").text
        self.assertIn("meminta pendapat Anda", listing)
        self.assertIn("Bercak ini perdarahan?", listing)
        self.assertEqual(b.get("/api/consultations/unread").json(), {"count": 1})
        # Membuka permintaan belum menjawabnya: angkanya tetap ada. Fotonya sudah boleh dilihat.
        self.assertEqual(b.get(f"/dokter/konsultasi/{cid}").status_code, 200)
        self.assertEqual(b.get("/api/consultations/unread").json(), {"count": 1})
        self.assertEqual(b.get(photo).status_code, 200)
        self.assertEqual(a.post(f"{api}/messages", headers=ha, json={"text": "halo"}).status_code, 409)
        self.assertEqual(a.post(f"{api}/answer", headers=ha, json={"accept": True}).status_code, 409)
        self.assertEqual(b.post(f"{api}/answer", headers=hb, json={"accept": True}).status_code, 200)
        self.assertEqual(b.post(f"{api}/answer", headers=hb, json={"accept": False}).status_code, 409)
        self.assertEqual(a.get("/api/consultations/unread").json(), {"count": 1})
        self.assertEqual(b.post(f"{api}/messages", headers=hb, json={"text": "  <b>Menurut saya ya</b> "}).status_code, 204)
        thread = a.get(f"{api}/messages").json()
        self.assertEqual([m["kind"] for m in thread["messages"]], ["text", "accepted", "text"])
        self.assertEqual(thread["messages"][-1]["text"], "<b>Menurut saya ya</b>")
        self.assertFalse(thread["messages"][-1]["mine"])
        self.assertEqual(a.get("/api/consultations/unread").json(), {"count": 0})
        self.assertEqual(a.get(f"{api}/messages?after={thread['messages'][-1]['id']}").json()["messages"], [])
        self.assertNotIn("<b>Menurut", a.get("/dokter/konsultasi").text)
        self.assertEqual(b.post(f"{api}/messages", headers=hb, json={"text": "   "}).status_code, 422)
        self.assertEqual(b.post(f"{api}/messages", headers=hb, json={"text": "x" * 1001}).status_code, 422)
        # Hanya peminta yang bisa menyelesaikan; sesudahnya akses foto rekan berakhir dan percakapan terkunci.
        self.assertEqual(b.post(f"{api}/finish", headers=hb, json={}).status_code, 409)
        self.assertEqual(a.post(f"{api}/finish", headers=ha, json={"summary": "Rekan setuju perdarahan."}).json(), {"status": "closed"})
        self.assertEqual(b.get(photo).status_code, 404)
        self.assertEqual(b.get(f"{api}/messages").json()["photos"], [])
        self.assertEqual(a.get(photo).status_code, 200)
        for client, headers in ((a, ha), (b, hb)):
            self.assertEqual(client.post(f"{api}/messages", headers=headers, json={"text": "lagi"}).status_code, 409)
        self.assertNotIn("Rekan setuju", b.get(f"/dokter/konsultasi/{cid}").text)
        self.assertIn("Rekan setuju perdarahan.", a.get(f"/dokter/kasus/{case['id']}").text)
        self.assertIn(cid, b.get("/dokter/konsultasi?tampil=selesai").text)
        # Log audit mencatat kejadiannya tanpa pasien dan isi percakapan.
        admin, _ = self.login("admin@uji.id")
        page = admin.get("/admin/audit?kategori=konsultasi").text
        for label in ("Konsultasi diminta", "Konsultasi diterima", "Foto konsultasi dibuka rekan", "Konsultasi diselesaikan"):
            self.assertIn(label, page)
        for secret in ("Siti Contoh", "RM-0001", "perdarahan", "Menurut saya"):
            self.assertNotIn(secret, page)

    def test_consultation_is_private(self):
        a, ha, b, hb, case, cid = self.consult_pair("privat")
        other, co = self.doctor("privat-c@uji.id")
        admin, _ = self.login("admin@uji.id")
        api = f"/api/consultations/{cid}"
        for path in (f"/dokter/konsultasi/{cid}", f"{api}/messages", f"{api}/photos/{case['id']}/image"):
            self.assertEqual(other.get(path).status_code, 404)
            self.assertEqual(admin.get(path).status_code, 403)
            self.assertIn(self.client().get(path, follow_redirects=False).status_code, (303, 401))
        for action, body in (("answer", {"accept": True}), ("messages", {"text": "x"}), ("finish", {})):
            self.assertEqual(other.post(f"{api}/{action}", headers={"X-CSRF-Token": co}, json=body).status_code, 404)
        # Rekan tidak melihat identitas pasien, dan tidak mendapat jalan ke kasusnya.
        for path in (f"/dokter/konsultasi/{cid}", "/dokter/konsultasi", f"{api}/messages"):
            text = b.get(path).text
            for secret in ("Siti Contoh", "RM-0001", "mata.jpg"):
                self.assertNotIn(secret, text)
        self.assertIsNone(b.get(f"{api}/messages").json()["photos"][0]["case_url"])
        for path in (f"/dokter/kasus/{case['id']}", f"/api/cases/{case['id']}/image", f"/api/cases/{case['id']}/annotations"):
            self.assertEqual(b.get(path).status_code, 404)
        self.assertEqual(b.get(f"/api/consultations/shareable?q=siti").json(), [])
        # Foto pasien yang sama yang tidak dibagikan tetap tertutup.
        second = self.add_visit(a, ha["X-CSRF-Token"], case["patient_id"], day="2026-06-23").json()[0]
        self.assertEqual(b.get(f"{api}/photos/{second['id']}/image").status_code, 404)
        b.post(f"{api}/answer", headers=hb, json={"accept": True})
        self.assertEqual(b.post(f"{api}/messages", headers=hb, json={"case_id": second["id"]}).status_code, 422)
        self.assertEqual(a.post(f"{api}/messages", headers=ha, json={"case_id": second["id"]}).status_code, 204)
        self.assertEqual(b.get(f"{api}/photos/{second['id']}/thumb").status_code, 200)
        # Foto tambahan dihapus: pesannya tetap ada. Foto pembuka dihapus: konsultasinya ikut hilang.
        self.assertEqual(a.delete(f"/api/cases/{second['id']}", headers=ha).status_code, 204)
        self.assertEqual(len(b.get(f"{api}/messages").json()["photos"]), 1)
        self.assertEqual(a.delete(f"/api/cases/{case['id']}", headers=ha).status_code, 204)
        self.assertEqual(b.get(f"{api}/messages").status_code, 404)

    def test_consultation_requests(self):
        a, ha, b, hb, case, cid = self.consult_pair("minta")
        ca, peer = ha["X-CSRF-Token"], "minta-b@uji.id"
        self.assertEqual(self.ask(a, ca, peer, case["id"]).status_code, 409)  # pertanyaan ganda
        self.assertEqual(self.ask(a, ca, "minta-a@uji.id", case["id"]).status_code, 422)  # diri sendiri
        self.assertEqual(self.ask(a, ca, peer, "tidak-ada").status_code, 422)
        self.assertEqual(self.ask(b, hb["X-CSRF-Token"], "minta-a@uji.id", case["id"]).status_code, 422)  # foto orang lain
        self.assertEqual(a.post(f"/api/consultations/{cid}/finish", headers=ha, json={}).json(), {"status": "cancelled"})
        self.assertEqual(b.get(f"/dokter/konsultasi/{cid}").status_code, 404)
        self.assertEqual(b.get("/api/consultations/unread").json(), {"count": 0})
        self.assertEqual(self.ask(a, ca, peer, case["id"], " ").status_code, 422)
        # Nama pasien hanya tampil bila dokter memilihnya.
        shown = self.ask(a, ca, peer, case["id"], show_name=True).json()["url"].rsplit("/", 1)[1]
        self.assertIn("Siti Contoh", b.get(f"/dokter/konsultasi/{shown}").text)
        self.assertEqual(b.post(f"/api/consultations/{shown}/answer", headers=hb, json={"accept": False}).status_code, 200)
        self.assertEqual(b.get("/api/consultations/unread").json(), {"count": 0})
        self.assertEqual(b.get(f"/api/consultations/{shown}/photos/{case['id']}/image").status_code, 404)
        self.assertIn("Tanya dokter lain", a.get(f"/dokter/konsultasi/{shown}").text)
        # Kasus lama tanpa pasien harus dihubungkan dulu.
        self.make_old_case(case["id"], "LAMA-1")
        self.assertEqual(self.ask(a, ca, peer, case["id"]).status_code, 422)
        self.assertEqual(a.get(f"/dokter/kasus/{case['id']}").status_code, 200)

    def test_doctor_title_is_added_once_on_display(self):
        for name, shown in (("Kemal", "dr. Kemal"), ("dr. Ratna Dewi, Sp.M", "dr. Ratna Dewi, Sp.M"), ("Dr Budi", "Dr Budi"),
                            ("drg. Sari", "drg. Sari"), ("Prof. Dr. dr. Adi", "Prof. Dr. dr. Adi"),
                            ("Drajat", "dr. Drajat"), ("", "Dokter")):
            self.assertEqual(auth.doctor_name(name), shown)
        a, _ = self.doctor("gelar-a@uji.id")
        b, _ = self.doctor("gelar-b@uji.id")
        auth.update_doctor(1, self.owner("gelar-b@uji.id"), "Kemala Gelar")
        self.assertIn("<h3>dr. Kemala Gelar</h3>", a.get("/dokter/konsultasi?q=dr.+kemala").text)
        self.assertIn("Halo, <mark>dr. Kemala Gelar</mark>", b.get("/dokter").text)
        self.assertEqual(auth.get_user(self.owner("gelar-b@uji.id"))["full_name"], "Kemala Gelar")  # yang tersimpan tetap

    def test_doctor_directory_is_paged_and_search_keeps_pages(self):
        a, _ = self.doctor("daftar-a@uji.id")
        for n in range(11):
            auth.invite_doctor(1, f"direktori{n}@uji.id", f"dr. Direktori {n:02}", "RS Direktori")
        with db.connect(write=True) as c:
            c.execute("UPDATE users SET status = 'active' WHERE email LIKE 'direktori%@uji.id'")
        names = lambda page: re.findall(r"<h3>(dr\. Direktori \d+)</h3>", page)  # noqa: E731
        first = a.get("/dokter/konsultasi?q=direktori").text
        self.assertEqual(len(names(first)), 9)
        self.assertIn("11 dokter cocok dengan", first)
        self.assertIn("/dokter/konsultasi?q=direktori&amp;hal_dokter=2#pilih-dokter", first)
        second = a.get("/dokter/konsultasi?q=direktori&hal_dokter=2").text
        self.assertEqual(names(second), ["dr. Direktori 09", "dr. Direktori 10"])

    def test_doctor_directory_and_deleted_peer(self):
        a, ha, b, hb, case, cid = self.consult_pair("rekan")
        a_page = a.get("/dokter/konsultasi?q=rekan-b").text  # email bukan bahan pencarian dan tidak ditampilkan
        self.assertIn("Tidak ada dokter yang cocok", a_page)
        auth.update_doctor(1, self.owner("rekan-b@uji.id"), "dr. Ratna Uji", specialty="Spesialis mata, retina")
        page = a.get("/dokter/konsultasi?q=ratna+retina").text
        self.assertIn("Spesialis mata, retina", page)
        self.assertNotIn("rekan-b@uji.id", page)
        self.assertIn("Tersedia", page)
        b.post("/dokter/konsultasi/status", data={"csrf": hb["X-CSRF-Token"], "tersedia": "0"})
        self.assertIn("Tidak aktif, balasan bisa lama", a.get("/dokter/konsultasi?q=ratna+retina").text)
        peer = self.owner("rekan-b@uji.id")
        self.assertIn("Kirim permintaan", a.get(f"/dokter/konsultasi/baru?dokter={peer}&kasus={case['id']}").text)
        self.assertEqual(a.get("/dokter/konsultasi/baru?dokter=999999", follow_redirects=False).status_code, 303)
        b.post(f"/api/consultations/{cid}/answer", headers=hb, json={"accept": True})
        # Rekan dinonaktifkan lalu dihapus: riwayat peminta tetap ada dan masih bisa diselesaikan.
        auth.set_doctor_status(0, peer, "disabled")
        self.assertIn("Tidak ada dokter yang cocok", a.get("/dokter/konsultasi?q=ratna+retina").text)
        self.assertEqual(a.post(f"/api/consultations/{cid}/messages", headers=ha, json={"text": "halo"}).status_code, 409)
        auth.delete_doctor(0, peer)
        self.assertIn("dr. Uji", a.get(f"/dokter/konsultasi/{cid}").text)
        self.assertEqual(a.post(f"/api/consultations/{cid}/finish", headers=ha, json={"summary": "Selesai"}).status_code, 200)
        # Peminta dihapus: konsultasinya ikut terhapus bersama fotonya.
        asker = self.owner("rekan-a@uji.id")
        auth.set_doctor_status(0, asker, "disabled")
        auth.delete_doctor(0, asker)
        with db.connect() as c:
            self.assertEqual(c.execute("SELECT COUNT(*) FROM consult_messages WHERE consultation_id = ?", (cid,)).fetchone()[0], 0)


if __name__ == "__main__":
    unittest.main()
