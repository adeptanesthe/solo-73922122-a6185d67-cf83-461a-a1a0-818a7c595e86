#!/usr/bin/env python3
"""并发核对: 查询与补录同时打向 /tasks/{id}/estimate 与 /anchors。

仅用标准库, 可对本机 uvicorn 或 docker compose 暴露的端口运行:

    python scripts/concurrent_check.py
    BASE_URL=http://127.0.0.1:8000 python scripts/concurrent_check.py

核对项:
  1. 风暴期间每个查询 200, 且 original_estimate 恒等于该刻度各树叶值之和
     (本脚本用固定三档树: <=5 ->100, <=9 ->80, 否则 60);
  2. segment_lo <= moisture <= segment_hi;
  3. 合法补录全部 200, 矛盾补录全部 409, 不出现 5xx;
  4. 风暴结束解稳定后: 段两端查询与段内响应同段同值, 全程修正值单调不增,
     锚点处严格等于实测值。
"""

from __future__ import annotations

import json
import os
import sys
import threading
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

BASE_URL = os.environ.get("BASE_URL", "http://127.0.0.1:8000").rstrip("/")

PAYLOAD = {
    "gross_weight": 1000,
    "paper_type": "OCC",
    "lo": 0,
    "hi": 200,
    "trees": [
        {
            "feature": "moisture",
            "threshold": 5,
            "left": {"value": 100},
            "right": {
                "feature": "moisture",
                "threshold": 9,
                "left": {"value": 80},
                "right": {"value": 60},
            },
        }
    ],
}

# 位置递增、实测值递减 => 任意提交顺序都满足单调不增
FEASIBLE = [
    {"moisture": 20 + i * 7, "measured_dry_weight": 130 - 2 * i}
    for i in range(24)
]


def call(method: str, path: str, payload: dict | None = None):
    data = None
    headers = {"Accept": "application/json"}
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(
        BASE_URL + path, data=data, headers=headers, method=method
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode("utf-8"))


def true_original(x: int) -> int:
    if x <= 5:
        return 100
    if x <= 9:
        return 80
    return 60


def main() -> int:
    status, body = call("POST", "/tasks", PAYLOAD)
    if status != 201:
        print("创建任务失败:", status, body)
        return 1
    tid = body["id"]
    print(f"task_id={tid}")

    lock = threading.Lock()
    stats = {"queries": 0, "bad_original": [], "bad_segment": [], "err5xx": 0}

    def reader(seed: int, n: int) -> None:
        # 线性同余就够了, 避免引入 random 也行; 这里用简单确定性序列
        x = seed
        for _ in range(n):
            x = (x * 1103515245 + 12345) & 0x7FFFFFFF
            tick = x % 201
            st, b = call("GET", f"/tasks/{tid}/estimate?moisture={tick}")
            with lock:
                stats["queries"] += 1
                if st != 200:
                    if 500 <= st < 600:
                        stats["err5xx"] += 1
                    continue
                if b["original_estimate"] != true_original(tick):
                    stats["bad_original"].append(
                        (tick, b["original_estimate"], true_original(tick))
                    )
                if not (b["segment_lo"] <= tick <= b["segment_hi"]):
                    stats["bad_segment"].append((tick, b))

    write_stats = {"ok": 0, "conflict409": 0, "other": []}

    def writer(i: int) -> None:
        anchor = FEASIBLE[i]
        st, _ = call(
            "POST", f"/tasks/{tid}/anchors", {"anchors": [anchor]}
        )
        with lock:
            if st == 200:
                write_stats["ok"] += 1
            else:
                write_stats["other"].append(("feasible", i, st))
        # 同刻度换一个矛盾值 => 必须 409
        st2, _ = call(
            "POST",
            f"/tasks/{tid}/anchors",
            {"anchors": [{"moisture": anchor["moisture"],
                          "measured_dry_weight": 1}]},
        )
        with lock:
            if st2 == 409:
                write_stats["conflict409"] += 1
            else:
                write_stats["other"].append(("conflict", i, st2))

    with ThreadPoolExecutor(max_workers=24) as pool:
        futures = [pool.submit(reader, 17 + s * 101, 150) for s in range(16)]
        futures += [pool.submit(writer, i) for i in range(len(FEASIBLE))]
        for f in futures:
            f.result()

    print(f"查询总数={stats['queries']} (预期 {16 * 150})")
    print(f"合法补录 200={write_stats['ok']}, 矛盾补录 409="
          f"{write_stats['conflict409']}, 异常状态={write_stats['other']}")
    print(f"5xx={stats['err5xx']}, 原估重错误样本={stats['bad_original'][:5]}, "
          f"段不含刻度样本数={len(stats['bad_segment'])}")

    ok = (
        stats["queries"] == 16 * 150
        and not stats["bad_original"]
        and not stats["bad_segment"]
        and stats["err5xx"] == 0
        and write_stats["ok"] == len(FEASIBLE)
        and write_stats["conflict409"] == len(FEASIBLE)
        and not write_stats["other"]
    )

    # 风暴结束后的稳定态核对
    st, anchors = call("GET", f"/tasks/{tid}/anchors")
    assert st == 200
    if len(anchors) != len(FEASIBLE):
        print(f"锚点丢失: 期望 {len(FEASIBLE)}, 实际 {len(anchors)}")
        ok = False

    prev = None
    for x in range(0, 201):
        st, b = call("GET", f"/tasks/{tid}/estimate?moisture={x}")
        assert st == 200
        if b["original_estimate"] != true_original(x):
            print("稳定态原估重错误", x, b)
            ok = False
            break
        c = b["corrected_estimate"]
        if prev is not None and prev < c:
            print(f"单调性破坏 at {x}: {prev} < {c}")
            ok = False
            break
        prev = c
        # 段两端必须与本次响应同段、同修正值 (无写入后不可能混版)
        for edge in (b["segment_lo"], b["segment_hi"]):
            _, e = call("GET", f"/tasks/{tid}/estimate?moisture={edge}")
            if (
                e["segment_lo"], e["segment_hi"], e["corrected_estimate"]
            ) != (b["segment_lo"], b["segment_hi"], c):
                print("段端点不自洽", x, b, e)
                ok = False
                break
    else:
        print("稳定态: 0..200 全程原估重正确、修正值单调不增、段两端同段同值")

    for a in FEASIBLE:
        _, b = call(
            "GET", f"/tasks/{tid}/estimate?moisture={a['moisture']}"
        )
        if b["corrected_estimate"] != float(a["measured_dry_weight"]):
            print("锚点不精确", a, b)
            ok = False
    print(f"锚点精确性核对完成: {len(FEASIBLE)} 个")

    print("\n结果:", "PASS ✅" if ok else "FAIL ❌")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
