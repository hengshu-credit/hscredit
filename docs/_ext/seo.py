"""生成 hscredit 文档的搜索引擎入口文件。"""

from __future__ import annotations

from html import escape
from pathlib import Path


SITE_URL = "https://hscredit.hengshucredit.com"


def _page_url(relative_path: str) -> str:
    """将 HTML 相对路径转换为文档站公开 URL。"""
    if relative_path == "index.html":
        return f"{SITE_URL}/"
    return f"{SITE_URL}/{relative_path}"


def _write_robots(outdir: Path) -> None:
    """写入允许正文抓取并屏蔽构建内部文件的 robots.txt。"""
    content = "\n".join(
        (
            "User-agent: *",
            "Allow: /",
            "Disallow: /_sources/",
            "Disallow: /_modules/",
            "Disallow: /search.html",
            "Disallow: /genindex.html",
            "Disallow: /py-modindex.html",
            f"Sitemap: {SITE_URL}/sitemap.xml",
            "",
        )
    )
    (outdir / "robots.txt").write_text(content, encoding="utf-8")


def _write_sitemap(outdir: Path) -> None:
    """根据实际 HTML 输出生成站点地图，避免新增指南遗漏。"""
    excluded = {"search.html", "genindex.html", "py-modindex.html", "404.html"}
    pages = sorted(path.relative_to(outdir).as_posix() for path in outdir.rglob("*.html") if path.name not in excluded and "_sources" not in path.parts and "_modules" not in path.parts)
    urls = "\n".join(f"    <url><loc>{escape(_page_url(page))}</loc></url>" for page in pages)
    content = '<?xml version="1.0" encoding="UTF-8"?>\n' '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n' f"{urls}\n" "</urlset>\n"
    (outdir / "sitemap.xml").write_text(content, encoding="utf-8")


def _build_finished(app, exception) -> None:
    """在 HTML 构建完成后发布 robots.txt 与 sitemap.xml。"""
    if exception is not None or app.builder.format != "html":
        return
    outdir = Path(app.outdir)
    _write_robots(outdir)
    _write_sitemap(outdir)


def setup(app):
    """注册文档站搜索引擎文件生成钩子。"""
    app.connect("build-finished", _build_finished)
    return {"version": "1", "parallel_read_safe": True, "parallel_write_safe": True}
