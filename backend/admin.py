"""Perintah server untuk pengelola Fundus.

    python -m backend.admin create-admin admin@contoh.id      # admin pertama (kata sandi diketik di terminal)
    python -m backend.admin assign-cases dokter@contoh.id     # berikan kasus lama tanpa pemilik ke satu dokter
    python -m backend.admin add-sample citra.jpg --title "Contoh 7" --source "RS ..." --permission "Izin tertulis ..."
"""
import argparse
from getpass import getpass
from pathlib import Path

from backend import auth, cases, db, jobs, konsultasi, posts


def main() -> None:
    parser = argparse.ArgumentParser(description="Perintah pengelola Fundus.")
    commands = parser.add_subparsers(dest="command", required=True)
    create = commands.add_parser("create-admin", help="Buat akun admin")
    create.add_argument("email")
    assign = commands.add_parser("assign-cases", help="Berikan kasus tanpa pemilik ke satu dokter")
    assign.add_argument("email")
    sample = commands.add_parser("add-sample", help="Tambahkan citra ke galeri contoh publik")
    sample.add_argument("path", type=Path)
    sample.add_argument("--title", required=True)
    sample.add_argument("--source", required=True, help="Sumber citra")
    sample.add_argument("--permission", required=True, help="Izin atau lisensi untuk menampilkannya ke publik")
    args = parser.parse_args()

    db.init()
    auth.init_db()
    cases.init_db()
    jobs.init_db()
    posts.init_db()
    konsultasi.init_db()

    if args.command == "create-admin":
        password = getpass(f"Kata sandi admin (minimal {auth.MIN_PASSWORD} karakter): ")
        try:
            auth.check_new_password(password, getpass("Ulangi kata sandi: "))
            auth.create_admin(args.email, password)
        except auth.AuthError as error:
            parser.error(str(error))
        print("Akun admin siap. Masuk lewat /login.")
    elif args.command == "assign-cases":
        email = args.email.strip().lower()
        with db.connect() as c:
            row = c.execute("SELECT id FROM users WHERE email = ? AND role = 'doctor'", (email,)).fetchone()
        if not row:
            parser.error("Akun dokter dengan email itu tidak ditemukan.")
        print(f"{cases.assign_orphans(row['id'])} kasus lama diberikan ke {email}.")
    elif args.command == "add-sample":
        try:
            sample_id = jobs.add_sample(args.path, args.title.strip(), args.source.strip(),
                                        permission_note=args.permission.strip())
        except (OSError, cases.InvalidImage) as error:
            parser.error(str(error))
        print(f"Citra contoh #{sample_id} ditambahkan.")


if __name__ == "__main__":
    main()
