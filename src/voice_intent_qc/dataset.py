from __future__ import annotations

import json
import random
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

from .text import extract_slots, normalize_text

INTENTS: dict[str, list[str]] = {
    "course_query": [
        "帮我查一下{time}{course}在哪里上课",
        "{time}{course}课程安排是什么",
        "我想知道{course}的考试时间",
        "查询{course}老师的课程通知",
    ],
    "repair_report": [
        "{location}的{repair_item}坏了需要报修",
        "我要提交{location}{repair_item}故障",
        "{location}{repair_item}不能用了帮我报修",
        "请记录一下{location}{repair_item}维修问题",
    ],
    "navigation_query": [
        "带我去{location}",
        "导航到{location}",
        "从宿舍到{location}怎么走",
        "帮我找一下{location}的位置",
    ],
    "device_control": [
        "帮我{action}{device}",
        "把{device}{action}",
        "请{action}{location}的{device}",
        "{device}太亮了帮我调低一点",
    ],
    "schedule_query": [
        "{time}我有什么安排",
        "提醒我{time}参加班会",
        "查看{time}的日程",
        "帮我记录{time}去{location}",
    ],
    "weather_query": [
        "{time}{location}天气怎么样",
        "查一下{time}会不会下雨",
        "{time}适合去操场吗",
        "告诉我{time}的温度",
    ],
    "contact_call": [
        "帮我联系{contact}",
        "给{contact}打电话",
        "发消息给{contact}说我晚点到",
        "帮我通知{contact}来{location}",
    ],
    "music_control": [
        "播放一首轻音乐",
        "暂停音乐",
        "下一首歌",
        "把音乐音量调高一点",
    ],
}

SLOTS = {
    "time": ["今天", "明天", "下午", "晚上", "周一", "周三", "后天"],
    "course": ["机器学习", "自然语言处理", "数据结构", "高等数学", "大学英语", "计算机视觉"],
    "location": ["图书馆", "教学楼", "实验楼", "宿舍A", "食堂", "操场", "校医院", "三号楼"],
    "repair_item": ["水管", "门锁", "电灯", "空调", "网络", "洗衣机", "热水器", "插座"],
    "device": ["空调", "灯", "投影仪", "窗户", "屏幕", "音量"],
    "action": ["打开", "关闭", "调高", "调低"],
    "contact": ["辅导员", "老师", "班长", "舍友", "维修人员"],
}

NOISE_PREFIX = ["你好", "麻烦", "小助手", "请问", "帮帮我"]
NOISE_SUFFIX = ["谢谢", "尽快", "可以吗", "拜托了", "现在就要"]


def _fill_template(template: str, rng: random.Random) -> str:
    values = {name: rng.choice(options) for name, options in SLOTS.items()}
    text = template.format(**values)
    if rng.random() < 0.28:
        text = f"{rng.choice(NOISE_PREFIX)}，{text}"
    if rng.random() < 0.24:
        text = f"{text}，{rng.choice(NOISE_SUFFIX)}"
    return text


def generate_raw_dataset(output_path: str | Path, rows_per_intent: int = 180, seed: int = 42) -> pd.DataFrame:
    rng = random.Random(seed)
    created_at = datetime(2026, 6, 1, 8, 0, 0)
    rows: list[dict[str, object]] = []
    idx = 1
    for intent, templates in INTENTS.items():
        for _ in range(rows_per_intent):
            text = _fill_template(rng.choice(templates), rng)
            rows.append(
                {
                    "id": f"cmd_{idx:05d}",
                    "text": text,
                    "intent": intent,
                    "source": rng.choice(["app_log", "manual_seed", "voice_asr"]),
                    "created_at": (created_at + timedelta(minutes=idx * 3)).isoformat(timespec="seconds"),
                    "expected_slots": json.dumps(extract_slots(text), ensure_ascii=False),
                }
            )
            idx += 1

    # Add realistic dirty rows so the QC module has useful work to do.
    rows.extend(
        [
            {**rows[3], "id": f"cmd_{idx:05d}"},
            {"id": f"cmd_{idx+1:05d}", "text": "   ", "intent": "repair_report", "source": "app_log", "created_at": created_at.isoformat(), "expected_slots": "{}"},
            {"id": f"cmd_{idx+2:05d}", "text": "帮我查一下明天课程", "intent": "", "source": "manual_seed", "created_at": created_at.isoformat(), "expected_slots": "{}"},
            {"id": f"cmd_{idx+3:05d}", "text": "播放音乐", "intent": "music", "source": "voice_asr", "created_at": created_at.isoformat(), "expected_slots": "{}"},
        ]
    )
    df = pd.DataFrame(rows)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False, encoding="utf-8-sig")
    return df


def load_dataset(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path, encoding="utf-8-sig")
    df["text"] = df["text"].map(normalize_text)
    return df
