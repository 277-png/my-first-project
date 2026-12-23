"""把 Markdown 文档转换为可直接打开 / 打印的 HTML（用于交付实验报告）。

用法：
    python scripts/md_to_html.py docs/实验报告.md
"""
from __future__ import annotations

import base64
import mimetypes
import re
import sys
from pathlib import Path

import markdown

CSS = """
body{max-width:900px;margin:32px auto;padding:0 22px;font-family:"Microsoft YaHei",
"PingFang SC",system-ui,sans-serif;line-height:1.75;color:#1f2328;background:#fff}
h1{font-size:28px;border-bottom:3px solid #2E86DE;padding-bottom:10px;margin-top:36px}
h2{font-size:22px;margin-top:32px;border-left:5px solid #2E86DE;padding-left:10px}
h3{font-size:18px;margin-top:24px;color:#0b3d6b}
table{border-collapse:collapse;width:100%;margin:16px 0;font-size:14px}
th,td{border:1px solid #d0d7de;padding:7px 10px;text-align:left}
th{background:#f2f6fa;font-weight:600}
tr:nth-child(even) td{background:#fafbfc}
code{background:#f3f4f6;padding:1px 5px;border-radius:4px;font-family:Consolas,monospace;font-size:13px}
pre{background:#0d1117;color:#e6edf3;padding:14px 16px;border-radius:8px;overflow-x:auto}
pre code{background:none;color:inherit;padding:0}
img{max-width:100%;border:1px solid #e1e4e8;border-radius:6px;margin:10px 0}
blockquote{border-left:4px solid #d0d7de;color:#57606a;margin:12px 0;padding:2px 16px}
@media print{body{max-width:none;margin:0}h2{page-break-after:avoid}img,table{page-break-inside:avoid}}
"""


def embed_images(html: str, base_dir: Path) -> str:
    """把本地图片转成 base64 内嵌，生成的 HTML 可独立分发（不会出现破图）。"""
    def repl(m: re.Match) -> str:
        src = m.group(1)
        if src.startswith(("http://", "https://", "data:")):
            return m.group(0)
        p = (base_dir / src).resolve()
        if not p.exists():
            return m.group(0)
        mime = mimetypes.guess_type(p.name)[0] or "image/png"
        data = base64.b64encode(p.read_bytes()).decode()
        return f'src="data:{mime};base64,{data}"'

    return re.sub(r'src="([^"]+)"', repl, html)


def convert(src: Path) -> Path:
    html_body = markdown.markdown(
        src.read_text(encoding="utf-8"),
        extensions=["tables", "fenced_code", "toc", "sane_lists"],
    )
    html_body = embed_images(html_body, src.parent)
    out = src.with_suffix(".html")
    out.write_text(
        f"<!DOCTYPE html><html lang='zh-CN'><head><meta charset='utf-8'>"
        f"<title>{src.stem}</title><style>{CSS}</style></head><body>{html_body}</body></html>",
        encoding="utf-8",
    )
    print(f"已生成 {out}")
    return out


if __name__ == "__main__":
    target = Path(sys.argv[1] if len(sys.argv) > 1 else "docs/实验报告.md")
    convert(target)
