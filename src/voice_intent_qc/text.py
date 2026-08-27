from __future__ import annotations

import re
from collections import Counter

PUNCT_RE = re.compile(r"[，。！？、,.!?;；:：\"'“”‘’（）()\[\]{}<>《》]")
SPACE_RE = re.compile(r"\s+")

SLOT_PATTERNS = {
    "location": re.compile(r"(图书馆|教学楼|实验楼|宿舍[a-fA-F]?|食堂|操场|校医院|一号楼|二号楼|三号楼|四号楼|五号楼)"),
    "time": re.compile(r"(今天|明天|后天|上午|中午|下午|晚上|周一|周二|周三|周四|周五|周六|周日|现在|稍后)"),
    "device": re.compile(r"(空调|灯|投影仪|窗户|座椅|音量|蓝牙|音乐|屏幕)"),
    "repair_item": re.compile(r"(水管|门锁|电灯|空调|网络|洗衣机|热水器|桌椅|下水道|插座)"),
    "contact": re.compile(r"(辅导员|老师|同学|班长|舍友|维修人员|客服)"),
}


def normalize_text(text: object) -> str:
    """Normalize user utterances without destroying Chinese semantics."""
    if text is None:
        return ""
    text = str(text).strip().lower()
    text = PUNCT_RE.sub(" ", text)
    text = SPACE_RE.sub(" ", text)
    return text.strip()


def char_ngrams(text: str, min_n: int = 1, max_n: int = 2) -> list[str]:
    normalized = normalize_text(text).replace(" ", "")
    if not normalized:
        return []
    tokens: list[str] = []
    for n in range(min_n, max_n + 1):
        tokens.extend(normalized[i : i + n] for i in range(0, max(len(normalized) - n + 1, 0)))
    return tokens


def extract_slots(text: str) -> dict[str, str]:
    normalized = normalize_text(text)
    slots: dict[str, str] = {}
    for name, pattern in SLOT_PATTERNS.items():
        match = pattern.search(normalized)
        if match:
            value = match.group(1)
            if name == "location" and re.fullmatch(r"宿舍[a-f]", value):
                value = value[:-1] + value[-1].upper()
            slots[name] = value
    if "打开" in normalized or "开启" in normalized:
        slots["action"] = "open"
    elif "关闭" in normalized or "关掉" in normalized:
        slots["action"] = "close"
    elif "调高" in normalized or "升高" in normalized:
        slots["action"] = "increase"
    elif "调低" in normalized or "降低" in normalized:
        slots["action"] = "decrease"
    return slots


def top_features(texts: list[str], n: int = 30) -> list[tuple[str, int]]:
    counter: Counter[str] = Counter()
    for text in texts:
        counter.update(char_ngrams(text))
    return counter.most_common(n)
