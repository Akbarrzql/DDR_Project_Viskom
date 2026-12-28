"""Pembaruan terbaru: pengumuman dari admin untuk publik, dokter, atau keduanya (PRD v2 ADM-06).

Isi ditulis dalam Markdown lalu dirender dengan markdown-it tanpa HTML mentah: tag yang diketik admin
di-escape, gambar dimatikan, dan tautan hanya boleh http(s), mailto, atau alamat di situs ini.
"""
import re
import time
from datetime import datetime

from markdown_it import MarkdownIt
from markupsafe import Markup

from backend import db

CATEGORIES = {"feature": "Fitur", "model": "Model", "maintenance": "Pemeliharaan", "announcement": "Pengumuman"}
# Menutup layanan diatur di menu Pemeliharaan. Kategori ini hanya dipertahankan untuk pembaruan lama.
OLD_CATEGORIES = {"maintenance"}
AUDIENCES = {"public": "Publik", "doctor": "Dokter", "all": "Publik dan dokter"}
STATUSES = {"draft": "Draf", "published": "Terbit"}
MAX_TITLE, MAX_SUMMARY, MAX_BODY = 120, 280, 20000
SAFE_LINK = re.compile(r"(https?://|mailto:|/(?!/)|#)", re.IGNORECASE)


class PostError(ValueError):
    """Pesan validasi untuk ditampilkan ke admin."""


_markdown = MarkdownIt("commonmark", {"html": False}).disable("image")
_markdown.validateLink = lambda url: bool(SAFE_LINK.match(url.strip()))


def _link_open(self, tokens, idx, options, env):
    token = tokens[idx]
    if not (token.attrGet("href") or "").startswith(("/", "#")):
        token.attrSet("rel", "noopener noreferrer nofollow")
    return self.renderToken(tokens, idx, options, env)


_markdown.add_render_rule("link_open", _link_open)


def render_markdown(text: str) -> Markup:
    return Markup(_markdown.render(text or ""))


def init_db() -> None:
    with db.connect(write=True) as c:
        c.execute("""CREATE TABLE IF NOT EXISTS posts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            slug TEXT NOT NULL UNIQUE,
            title TEXT NOT NULL,
            summary TEXT NOT NULL,
            body_md TEXT NOT NULL DEFAULT '',
            category TEXT NOT NULL CHECK (category IN ('feature', 'model', 'maintenance', 'announcement')),
            audience TEXT NOT NULL CHECK (audience IN ('public', 'doctor', 'all')),
            status TEXT NOT NULL CHECK (status IN ('draft', 'published')),
            pinned INTEGER NOT NULL DEFAULT 0,
            published_at INTEGER,
            author_id INTEGER REFERENCES users(id) ON DELETE SET NULL,
            created_at INTEGER NOT NULL,
            updated_at INTEGER NOT NULL
        )""")
        c.execute("CREATE INDEX IF NOT EXISTS posts_visible ON posts(status, audience, pinned, published_at)")


def slugify(title: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")[:80].strip("-")
    return slug or "pembaruan"


def _unique_slug(c, title: str) -> str:
    base = slugify(title)
    slug, number = base, 2
    while c.execute("SELECT 1 FROM posts WHERE slug = ?", (slug,)).fetchone():
        slug, number = f"{base}-{number}", number + 1
    return slug


def parse_date(value: str) -> int | None:
    """'YYYY-MM-DD' dari input tanggal menjadi tengah malam waktu lokal, atau None bila kosong."""
    value = (value or "").strip()
    if not value:
        return None
    try:
        return int(datetime.strptime(value, "%Y-%m-%d").timestamp())
    except ValueError as error:
        raise PostError("Tanggal terbit tidak valid.") from error


def choices(post: dict | None) -> dict:
    """Kategori yang bisa dipilih. Pembaruan lama boleh mempertahankan kategorinya."""
    return {key: label for key, label in CATEGORIES.items()
            if key not in OLD_CATEGORIES or (post and post["category"] == key)}


def clean_fields(title: str, summary: str, body_md: str, category: str, audience: str, status: str,
                 existing: dict | None = None) -> dict:
    title, summary, body_md = title.strip(), summary.strip(), body_md.strip()
    if not title or len(title) > MAX_TITLE:
        raise PostError(f"Isi judul (maksimal {MAX_TITLE} karakter).")
    if not summary or len(summary) > MAX_SUMMARY:
        raise PostError(f"Isi ringkasan (maksimal {MAX_SUMMARY} karakter).")
    if len(body_md) > MAX_BODY:
        raise PostError(f"Isi pembaruan maksimal {MAX_BODY:,} karakter.".replace(",", "."))
    if category not in choices(existing) or audience not in AUDIENCES or status not in STATUSES:
        raise PostError("Pilih kategori, sasaran, dan status dari daftar.")
    return {"title": title, "summary": summary, "body_md": body_md, "category": category,
            "audience": audience, "status": status}


def _published_at(status: str, chosen: int | None, previous: int | None) -> int | None:
    if status != "published":
        return chosen or previous
    if chosen is None:
        return previous or int(time.time())
    # Tanggal yang sama dengan sebelumnya tidak menggeser jam terbit asli.
    if previous and time.strftime("%Y-%m-%d", time.localtime(previous)) == \
            time.strftime("%Y-%m-%d", time.localtime(chosen)):
        return previous
    return chosen


def create(author_id: int, fields: dict, pinned: bool, published_date: int | None) -> dict:
    now = int(time.time())
    with db.connect(write=True) as c:
        slug = _unique_slug(c, fields["title"])
        post_id = c.execute("""INSERT INTO posts (slug, title, summary, body_md, category, audience, status, pinned,
                               published_at, author_id, created_at, updated_at)
                               VALUES (:slug, :title, :summary, :body_md, :category, :audience, :status, :pinned,
                                       :published_at, :author_id, :now, :now)""",
                            {**fields, "slug": slug, "pinned": int(pinned), "author_id": author_id, "now": now,
                             "published_at": _published_at(fields["status"], published_date, None)}).lastrowid
    return get(post_id)


def update(post_id: int, fields: dict, pinned: bool, published_date: int | None) -> tuple[dict, dict]:
    """Simpan perubahan. Kembalikan (sebelum, sesudah). Slug tidak berubah supaya tautan lama tetap hidup."""
    before = get(post_id)
    if not before:
        raise LookupError(post_id)
    with db.connect(write=True) as c:
        c.execute("""UPDATE posts SET title = :title, summary = :summary, body_md = :body_md, category = :category,
                     audience = :audience, status = :status, pinned = :pinned, published_at = :published_at,
                     updated_at = :now WHERE id = :id""",
                  {**fields, "pinned": int(pinned), "now": int(time.time()), "id": post_id,
                   "published_at": _published_at(fields["status"], published_date, before["published_at"])})
    return before, get(post_id)


def delete(post_id: int) -> dict | None:
    with db.connect(write=True) as c:
        row = c.execute("DELETE FROM posts WHERE id = ? RETURNING id, slug, title", (post_id,)).fetchone()
    return dict(row) if row else None


def get(post_id: int) -> dict | None:
    with db.connect() as c:
        row = c.execute("SELECT * FROM posts WHERE id = ?", (post_id,)).fetchone()
    return dict(row) if row else None


def count_all() -> int:
    with db.connect() as c:
        return c.execute("SELECT COUNT(*) FROM posts").fetchone()[0]


def list_all(limit: int = -1, offset: int = 0) -> list[dict]:
    """Semua pembaruan untuk admin. limit -1 berarti semua."""
    with db.connect() as c:
        rows = c.execute("SELECT * FROM posts ORDER BY status = 'published', pinned DESC, "
                         "COALESCE(published_at, created_at) DESC, id DESC LIMIT ? OFFSET ?", (limit, offset)).fetchall()
    return [dict(row) for row in rows]


def audiences_for(user: dict | None) -> tuple[str, ...]:
    """Sasaran pembaruan yang boleh dibaca pengunjung ini."""
    if not user:
        return ("public", "all")
    if user["role"] == "doctor":
        return ("doctor", "all")
    return ("public", "doctor", "all")


def count_visible(audiences: tuple[str, ...]) -> int:
    marks = ",".join("?" * len(audiences))
    with db.connect() as c:
        return c.execute(f"""SELECT COUNT(*) FROM posts WHERE status = 'published' AND published_at <= ?
                             AND audience IN ({marks})""", (int(time.time()), *audiences)).fetchone()[0]


def visible(audiences: tuple[str, ...], limit: int | None = None, offset: int = 0) -> list[dict]:
    """Pembaruan terbit yang tanggalnya sudah tiba, yang disematkan lebih dulu."""
    marks = ",".join("?" * len(audiences))
    with db.connect() as c:
        rows = c.execute(f"""SELECT * FROM posts WHERE status = 'published' AND published_at <= ?
                             AND audience IN ({marks}) ORDER BY pinned DESC, published_at DESC, id DESC
                             LIMIT ? OFFSET ?""", (int(time.time()), *audiences, limit or -1, offset)).fetchall()
    return [dict(row) for row in rows]


def visible_by_slug(slug: str, audiences: tuple[str, ...]) -> dict | None:
    marks = ",".join("?" * len(audiences))
    with db.connect() as c:
        row = c.execute(f"""SELECT * FROM posts WHERE slug = ? AND status = 'published' AND published_at <= ?
                            AND audience IN ({marks})""", (slug[:100], int(time.time()), *audiences)).fetchone()
    return dict(row) if row else None
