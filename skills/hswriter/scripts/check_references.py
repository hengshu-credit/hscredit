"""离线检查 hswriter 的两种文末格式。只读 Markdown，不请求网络，不回显网址。"""

import argparse
import ipaddress
import re
import sys
from pathlib import Path
from urllib.parse import parse_qsl, urlsplit

_WRAPPED = re.compile(r'<span style="word-break:break-all;overflow-wrap:anywhere;letter-spacing:0">([^<>]+)</span>')
_TITLES = {"list": "## 参考资料", "table": "## 参考引用"}
_SENSITIVE = {"token", "access_token", "authkey", "session", "sessionid", "signature", "x-amz-signature", "ticket", "key", "pass_ticket", "uin"}


def _lines(text):
    """排除围栏内的示例标题，保留围栏本身以发现误包进代码的条目。"""
    fence = ""
    for number, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line:
            continue
        if fence:
            if line.startswith(fence) and not line.strip(fence[0]):
                fence = ""
            continue
        marker = re.match(r"~{3,}|\x60{3,}", line)
        if marker:
            fence = marker.group()
        yield number, raw.rstrip() if raw.startswith(("    ", "\t")) else line


def _url_problem(url):
    if not re.fullmatch(r"https?://[^\s<>|\x60\\\u200b\ufeff]+", url) or url.endswith(tuple("。，；、！？.,;")) or url.count("://") > 1:
        return "只放一个完整公开网址，去掉标题、附注、空格和末尾标点"
    try:
        parts = urlsplit(url)
        host = (parts.hostname or "").rstrip(".")
        if not host or parts.port == 0 or parts.username is not None:
            return "缺少主机名或含登录信息"
    except ValueError:
        return "网址格式错误"
    try:
        private = not ipaddress.ip_address(host).is_global
    except ValueError:
        private = "." not in host or ".." in host or host.endswith((".localhost", ".local", ".internal", ".lan"))
    if private:
        return "请改用公开地址"
    if any(k.lower() in _SENSITIVE or k.lower().startswith("utm_") for k, _ in parse_qsl(parts.query, keep_blank_values=True)):
        return "检查并移除授权、会话或跟踪参数"
    if host == "mp.weixin.qq.com" and parts.path.startswith("/s/") and parts.query:
        return "微信短链只保留文章标识"


def _cells(line):
    return [cell.strip() for cell in line[1:-1].split("|")] if line.startswith("|") and line.endswith("|") else []


def check(text, style="auto"):
    """返回行号和问题。检查指定版式时必须存在对应章节。"""
    lines = list(_lines(text))
    headings = [i for i, (_, line) in enumerate(lines) if line in _TITLES.values()]
    if not headings:
        return ["没有找到独立的二级标题 " + _TITLES.get(style, "## 参考资料 或 ## 参考引用")]
    index = headings[0]
    number, title = lines[index]
    if len(headings) > 1:
        return [f"第 {lines[headings[1]][0]} 行：资料章重复或两种版式混用"]
    if style != "auto" and title != _TITLES[style]:
        return [f"第 {number} 行：预期标题为 {_TITLES[style]}"]
    table = title == _TITLES["table"]
    rows = []
    footer = False
    for n, line in lines[index + 1 :]:
        if re.match(r"^## 开源许可(?:[（(\s]|$)", line):
            break
        if line.startswith(("![", "<WeChatFigureV1 ")):
            footer = True
            continue
        if footer:
            return [f"第 {n} 行：资料项应放在落款图之前"]
        rows.append((n, line))

    if table:
        if len(rows) < 2 or _cells(rows[0][1]) != ["参考内容", "引用地址"] or not re.fullmatch(r"\|\s*:?-{3,}:?\s*\|\s*:?-{3,}:?\s*\|", rows[1][1]):
            return [f"第 {number} 行后：应使用「参考内容」「引用地址」两列表头及分隔行"]
        for previous, current in zip(rows, rows[1:]):
            if current[0] != previous[0] + 1:
                return [f"第 {current[0]} 行：表格内不能插入空行"]
        rows = rows[2:]
    if not rows:
        return [f"第 {number} 行：资料章为空"]

    errors = []
    seen = {}
    for n, line in rows:
        if table:
            cells = _cells(line)
            if len(cells) != 2 or not cells[0] or "://" in cells[0] or "\x60**" in cells[0]:
                errors.append(f"第 {n} 行：左列写短名称，右列放完整网址")
                continue
            url = cells[1]
        elif line.startswith("- "):
            url = line[2:].strip()
        else:
            errors.append(f"第 {n} 行：应使用「- 完整网址」无序列表")
            continue
        wrapped = _WRAPPED.fullmatch(url)
        if wrapped:
            url = wrapped[1]
        problem = _url_problem(url)
        if problem:
            errors.append(f"第 {n} 行：{problem}")
        elif url in seen:
            errors.append(f"第 {n} 行：与第 {seen[url]} 行重复")
        else:
            seen[url] = n
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("article", help="包含资料章的 UTF-8 稿件路径，或 - 代表标准输入")
    parser.add_argument("--style", choices=["auto", *_TITLES], default="auto", help="自动识别、地址清单或两列索引")
    args = parser.parse_args()
    try:
        text = sys.stdin.buffer.read().decode("utf-8-sig") if args.article == "-" else Path(args.article).read_text(encoding="utf-8-sig")
        issues = check(text, args.style)
    except (OSError, UnicodeError):
        parser.error("无法读取 UTF-8 稿件")
    print("\n".join(issues) if issues else "文末参考格式检查通过。仍需核对出处、访问权限和成稿显示。")
    return int(bool(issues))


if __name__ == "__main__":
    raise SystemExit(main())
