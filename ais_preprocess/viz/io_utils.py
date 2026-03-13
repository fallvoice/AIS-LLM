"""viz/io_utils.py — HTML / folium 文件保存工具"""

import os
from .. import config as _cfg


def save_html(path: str, html: str) -> None:
    """将 HTML 字符串写入文件，自动创建目录，打印相对路径。"""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"  ✔ {os.path.relpath(path, _cfg.BASE_DIR)}")


def save_folium(m, path: str) -> None:
    """将 folium Map 对象保存为 HTML 文件，自动创建目录。"""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    m.save(path)
    print(f"  ✔ {os.path.relpath(path, _cfg.BASE_DIR)}")
