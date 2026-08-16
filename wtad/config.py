"""集中載入 config.yaml，並提供衍生的常數。

所有模組都應該從這裡取設定，不要各自硬編數字。
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from functools import lru_cache
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "config.yaml"


@dataclass(frozen=True)
class Era:
    """一段儀器行為一致的時期。

    邊界候選來自 TOA5 檔頭的 logger 程式簽章，但只有在資料上真的出現
    斷點的候選才會被寫進 config（見 config.yaml 的註解）。
    """

    name: str
    start: datetime
    end: datetime
    floors: dict[str, float]

    def contains(self, ts) -> bool:
        return (ts >= self.start) & (ts < self.end)


@lru_cache(maxsize=1)
def load_config(path: Path | None = None) -> dict:
    with open(path or CONFIG_PATH, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    # 把相對路徑解析成絕對路徑，這樣不論從哪個工作目錄執行都一致
    cfg["paths"] = {k: (PROJECT_ROOT / v) for k, v in cfg["paths"].items()}
    return cfg


@lru_cache(maxsize=1)
def get_eras() -> tuple[Era, ...]:
    cfg = load_config()
    return tuple(
        Era(
            name=e["name"],
            start=datetime.fromisoformat(e["start"]),
            end=datetime.fromisoformat(e["end"]),
            floors=e["floors"],
        )
        for e in cfg["eras"]
    )


def era_of(ts) -> str:
    """回傳單一 timestamp 所屬的 era 名稱。"""
    for era in get_eras():
        if era.start <= ts < era.end:
            return era.name
    return "unknown"


# --- 常用捷徑 ---------------------------------------------------------------

COLS: list[str] = load_config()["columns"]
WS_CHANNELS: list[str] = load_config()["channels"]["wind_speed"]
WD_CHANNELS: list[str] = load_config()["channels"]["wind_dir"]
SCALAR_CHANNELS: list[str] = load_config()["channels"]["scalar"]
NUMERIC_CHANNELS: list[str] = WS_CHANNELS + WD_CHANNELS + SCALAR_CHANNELS
HEIGHTS: dict[str, float] = load_config()["heights"]
PRIMARY_WD: str = load_config()["primary_wd"]
REDUNDANT_PAIR: list[str] = load_config()["redundant_pair"]
