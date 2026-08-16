"""小工具。"""
from __future__ import annotations

import sys


def setup_console() -> None:
    """讓中文輸出在 Windows cp950 主控台上也不會炸掉。

    Windows 的預設主控台編碼是 cp950，遇到 UTF-8 字元會丟 UnicodeEncodeError
    直接中斷整個腳本。改成 UTF-8 並在無法編碼時以 replace 收尾，確保
    「印訊息」永遠不會成為腳本失敗的原因。
    """
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except (ValueError, OSError):
                pass
