"""生成 hscredit 文档的搜索引擎入口文件。"""

from __future__ import annotations

from html import escape
from pathlib import Path


def _page_url(app, docname: str) -> str:
    """将 HTML 相对路径转换为文档站公开 URL。"""
    base = app.config.html_context["seo_site_url"]
    uri = "" if docname == app.config.root_doc else app.builder.get_target_uri(docname)
    return f"{base}/{uri}"


def _write_robots(outdir: Path, base: str) -> None:
    """写入允许正文抓取并屏蔽构建内部文件的 robots.txt。"""
    content = "\n".join(
        (
            "User-agent: *",
            "Allow: /",
            "Disallow: /_sources/",
            f"Sitemap: {base}/sitemap.xml",
            "",
        )
    )
    (outdir / "robots.txt").write_text(content, encoding="utf-8")


def _write_sitemap(app, outdir: Path) -> None:
    """只列入本次 Sphinx 构建的正文，跳过生成页和历史文件。"""
    urls = "\n".join(f"    <url><loc>{escape(_page_url(app, doc))}</loc></url>" for doc in sorted(app.env.found_docs))
    content = '<?xml version="1.0" encoding="UTF-8"?>\n' '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n' f"{urls}\n" "</urlset>\n"
    (outdir / "sitemap.xml").write_text(content, encoding="utf-8")


def _page_context(app, pagename, templatename, context, doctree):
    """正文、分享卡片和站点地图使用相同的地址与页面摘要。"""
    context["seo_url"] = _page_url(app, pagename)
    context["seo_indexable"] = pagename in app.env.found_docs
    metadata = app.env.metadata.get(pagename, {})
    context["seo_description"] = metadata.get("description") or context["seo_descriptions"].get(pagename, context["seo_default_description"])


def _build_finished(app, exception) -> None:
    """在 HTML 构建完成后发布 robots.txt 与 sitemap.xml。"""
    if exception is not None or app.builder.name not in {"html", "dirhtml"}:
        return
    outdir = Path(app.outdir)
    _write_robots(outdir, app.config.html_context["seo_site_url"])
    _write_sitemap(app, outdir)


def setup(app):
    """注册文档站搜索引擎文件生成钩子。"""
    app.connect("build-finished", _build_finished)
    app.connect("html-page-context", _page_context)
    return {"version": "1", "parallel_read_safe": True, "parallel_write_safe": True}
