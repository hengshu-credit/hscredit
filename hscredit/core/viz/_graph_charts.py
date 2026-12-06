"""在独立 HTML 和 Jupyter 中使用随包的 ECharts 渲染图，避免外部脚本依赖。"""

import base64
import gzip
import re
from functools import lru_cache
from html import escape
from importlib.resources import files
from pathlib import Path

from pyecharts.charts import Graph as PyechartsGraph, Scatter as PyechartsScatter


@lru_cache(maxsize=1)
def _echarts_script():
    resource = files("hscredit").joinpath("resources/echarts/echarts-5.6.0.min.js.gz")
    return gzip.decompress(resource.read_bytes()).decode("utf-8").replace("</script", r"<\/script")


class _OfflineChart:
    # pyecharts 仍负责图表参数、工具栏和主题的 HTML 生成。
    def render_embed(self, template_name="simple_chart.html", env=None, **kwargs):
        page = super().render_embed(template_name, env, **kwargs)
        runtime = re.compile(r"""<script\b[^>]*\bsrc=["'][^"']*/echarts(?:\.min)?\.js(?:\?[^"']*)?["'][^>]*>\s*</script>""", re.IGNORECASE)
        return runtime.sub(lambda _: "<script>" + _echarts_script() + "</script>", page)

    def render(self, path="render.html", template_name="simple_chart.html", env=None, **kwargs):
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(self.render_embed(template_name, env, **kwargs), encoding="utf-8")
        return str(dest.resolve())

    def render_notebook(self):
        from pyecharts.render.display import HTML

        # 每个单元独立携带压缩 HTML。iframe 隔离页面的 ECharts 实例和元素编号。
        payload = base64.b64encode(gzip.compress(self.render_embed().encode("utf-8"), compresslevel=6, mtime=0)).decode("ascii")
        loader = (
            """<!doctype html><meta charset="utf-8"><script>
(async function () {
    const bytes = Uint8Array.from(atob('%s'), c => c.charCodeAt(0));
    const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'));
    const page = await new Response(stream).text();
    document.open();
    document.write(page);
    document.close();
})().catch(() => { document.body.textContent = '请在支持 gzip 解压的现代浏览器中查看，或打开导出的 HTML 文件。'; });
</script>"""
            # Base64 页面内容填入 atob 的字符串参数。
            % payload
        )
        frame = f'<iframe title="{escape(self.page_title, quote=True)}" ' f'style="width:100%;max-width:{escape(str(self.width), quote=True)};height:{escape(str(self.height), quote=True)};border:0" ' f'srcdoc="{escape(loader, quote=True)}"></iframe>'
        return HTML(frame)


class Graph(_OfflineChart, PyechartsGraph):
    """可导出单文件 HTML 的 pyecharts 关系图。"""


class Scatter(_OfflineChart, PyechartsScatter):
    """可导出单文件 HTML 的 pyecharts 嵌入散点图。"""
