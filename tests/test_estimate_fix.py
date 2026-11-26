"""修复回归:

1. 修正块跨过树的含水率阈值时, original_estimate 仍必须是查询刻度命中的
   各树叶值之和, 不得随修正块起点取值/补录而变化;
2. 并发查询/补录时, 一次 estimate 返回的原估重、修正值、段边界必须出自
   同一版不可变 Solution (允许更新前或更新后的任一版, 不许混版)。
"""

from __future__ import annotations

import random
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.models import Anchor, TaskCreate
from app.solver import ContradictionError
from app.storage import TaskStore
from app.trees import Node, evaluate_forest

client = TestClient(app)


def _tree() -> Node:
    # moisture <=5 -> 100; <=9 -> 80; else 60 (阶跃点 6 和 10)
    return Node(
        feature="moisture",
        threshold=5,
        left=Node(value=100),
        right=Node(
            feature="moisture",
            threshold=9,
            left=Node(value=80),
            right=Node(value=60),
        ),
    )


def _spec(lo: int = 0, hi: int = 20, anchors=None) -> TaskCreate:
    return TaskCreate(
        gross_weight=1000,
        paper_type="OCC",
        lo=lo,
        hi=hi,
        trees=[_tree()],
        anchors=anchors or [],
    )


def _true_original(x: int) -> int:
    return evaluate_forest(
        [_tree()], {"gross_weight": 1000, "moisture": x}
    )


# ---------- 1. 跨阈值: 原估重始终是树叶值之和 ----------


@pytest.mark.parametrize("x", list(range(0, 21)))
def test_original_estimate_correct_at_every_tick_after_cross_threshold_anchor(
    x: int,
) -> None:
    store = TaskStore()
    rec = store.create_task(_spec())
    # 锚点 15=90: 有界 PAVA 把低 f 后缀钳到 90 并与 f=80 段合并,
    # 修正块 [6,14]=90 跨过 9->10 的树阈值。
    rec, _ = store.add_anchors(
        rec, [Anchor(moisture=15, measured_dry_weight=90)]
    )
    out = store.estimate(rec, x)
    assert out["original_estimate"] == _true_original(x)


def test_original_estimate_does_not_change_when_anchors_added() -> None:
    store = TaskStore()
    rec = store.create_task(_spec())
    before = {x: store.estimate(rec, x)["original_estimate"] for x in range(21)}

    rec, _ = store.add_anchors(
        rec, [Anchor(moisture=15, measured_dry_weight=90)]
    )
    rec, _ = store.add_anchors(
        rec, [Anchor(moisture=2, measured_dry_weight=105)]
    )
    after = {x: store.estimate(rec, x)["original_estimate"] for x in range(21)}
    assert before == after
    assert after == {x: _true_original(x) for x in range(21)}


def test_original_estimate_via_http_cross_threshold() -> None:
    created = client.post(
        "/tasks",
        json={
            "gross_weight": 1000,
            "paper_type": "OCC",
            "lo": 0,
            "hi": 20,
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
        },
    )
    assert created.status_code == 201, created.text
    tid = created.json()["id"]

    added = client.post(
        f"/tasks/{tid}/anchors",
        json={"anchors": [{"moisture": 15, "measured_dry_weight": 90}]},
    )
    assert added.status_code == 200, added.text

    expected = {x: _true_original(x) for x in range(21)}
    for x, value in expected.items():
        r = client.get(f"/tasks/{tid}/estimate", params={"moisture": x})
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["original_estimate"] == value, (x, body)
        assert body["segment_lo"] <= x <= body["segment_hi"]


def test_multi_tree_original_is_sum_across_thresholds() -> None:
    t2 = Node(
        feature="gross_weight",
        threshold=500,
        left=Node(value=5),
        right=Node(value=9),
    )
    spec = TaskCreate(
        gross_weight=1000, paper_type="OCC", lo=0, hi=20, trees=[_tree(), t2]
    )
    store = TaskStore()
    rec = store.create_task(spec)
    rec, _ = store.add_anchors(
        rec, [Anchor(moisture=15, measured_dry_weight=90)]
    )
    for x in range(21):
        out = store.estimate(rec, x)
        assert out["original_estimate"] == _true_original(x) + 9


def test_billion_tick_cross_threshold_profile_stays_small_and_exact() -> None:
    lo, hi = 0, 999_999_999
    store = TaskStore()
    rec = store.create_task(_spec(lo=lo, hi=hi))
    rec, _ = store.add_anchors(
        rec, [Anchor(moisture=500_000_000, measured_dry_weight=90)]
    )
    sol = rec.solution
    # 原估重画像只有 3 个树档位, 不随 10 亿刻度展开
    assert len(sol.original_ends) == 3
    assert sol.original_ends == [5, 9, hi]
    # 跨阈值的大修正块起点在 6 (f=80), 但阈值右侧 x=10 的原估重必须是 60
    out10 = store.estimate(rec, 10)
    assert out10["original_estimate"] == 60
    assert out10["segment_lo"] == 6
    assert out10["corrected_estimate"] == 90.0
    out_far = store.estimate(rec, 499_999_999)
    assert out_far["original_estimate"] == 60
    assert out_far["corrected_estimate"] == 90.0


# ---------- 2. 并发: 快照同版 + 矛盾补录保留原解 ----------


def test_estimate_snapshot_is_single_version_under_forced_interleave(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """确定性地在 segment_of 之后插入一次补录发布, 模拟线程交错。

    修复后的 storage.estimate 先把 record.solution 固定到局部变量,
    因此即使 segment_of 执行期间 record.solution 被整体替换,
    后续取值仍全部来自旧版快照。旧实现多次读取 record.solution,
    会拿到“旧段边界 + 新修正值”的混合响应, 本测试在旧代码上必失败。
    """
    store = TaskStore()
    rec = store.create_task(_spec())
    # 先补一个锚点 15=90: x=12 落在跨阈值修正块 [6,14], 修正值 90
    store.add_anchors(rec, [Anchor(moisture=15, measured_dry_weight=90)])
    old_solution = rec.solution
    assert old_solution.segment_of(12) == (6, 14)
    assert float(old_solution.corrected_estimate(12)) == 90.0

    original_segment_of = old_solution.segment_of

    def segment_of_then_publish_new_version(x: int):
        result = original_segment_of(x)
        # 在查询取完段边界后, 于同一刻度补入更高锚点 12=95 (与 15=90 不矛盾),
        # 发布会把 x=12 切成单刻度段、修正值变为 95。
        store.add_anchors(rec, [Anchor(moisture=12, measured_dry_weight=95)])
        assert rec.solution is not old_solution  # 确实发布了新版
        assert rec.solution.segment_of(12) == (12, 12)
        assert float(rec.solution.corrected_estimate(12)) == 95.0
        return result

    monkeypatch.setattr(
        old_solution, "segment_of", segment_of_then_publish_new_version
    )

    out = store.estimate(rec, 12)

    # 段边界是在发布前从旧版取到的 (6,14)
    assert (out["segment_lo"], out["segment_hi"]) == (6, 14)
    # 关键: 修正值也必须仍出自旧版 = 90, 而不是新版的 95
    assert out["corrected_estimate"] == 90.0
    assert out["corrected_estimate"] == float(
        old_solution.corrected_estimate(12)
    )
    assert out["original_estimate"] == old_solution.original_estimate(12)


def test_concurrent_estimate_and_anchors_all_responses_version_consistent() -> None:
    """多线程压测: 读并发 + 串行化补录写 (与服务端 asyncio 锁模型一致)。

    记录所有发布过的 Solution 版本; 每个查询响应都必须能与其中某一版
    完全对应 (段边界 + 修正值同版), 且原估重恒等于树叶值之和。
    """
    lo, hi = 0, 200
    store = TaskStore()
    rec = store.create_task(_spec(lo=lo, hi=hi))

    versions: list[object] = [rec.solution]
    write_lock = threading.Lock()

    # 位置递增、实测值递减 => 任意写入顺序下锚点集都满足单调不增
    feasible_anchors = [
        Anchor(moisture=20 + i * 4, measured_dry_weight=120 - 2 * i)
        for i in range(40)
    ]

    def writer(i: int) -> None:
        anchor = feasible_anchors[i]
        with write_lock:  # 等价于路由层 store.lock 串行化补录
            updated, added = store.add_anchors(rec, [anchor])
            assert len(added) == 1
            versions.append(updated.solution)
            # 矛盾补录: 同刻度换值, 必须拒绝且不发布新版
            before = rec.solution
            with pytest.raises(ContradictionError):
                store.add_anchors(
                    rec,
                    [Anchor(moisture=anchor.moisture, measured_dry_weight=1)],
                )
            assert rec.solution is before

    def reader(seed: int) -> list[dict]:
        local_rng = random.Random(seed)
        outs: list[dict] = []
        for _ in range(300):
            x = local_rng.randint(lo, hi)
            out = store.estimate(rec, x)
            # 与版本无关的恒真性质
            assert out["original_estimate"] == _true_original(x)
            assert out["segment_lo"] <= x <= out["segment_hi"]
            outs.append(out)
        return outs

    with ThreadPoolExecutor(max_workers=8) as read_pool, ThreadPoolExecutor(
        max_workers=8
    ) as write_pool:
        read_futs = [read_pool.submit(reader, 1000 + s) for s in range(8)]
        write_futs = [write_pool.submit(writer, i) for i in range(40)]
        for f in write_futs:
            f.result()
        all_outs: list[dict] = []
        for f in read_futs:
            all_outs.extend(f.result())

    # 所有写线程已结束 => versions 包含任何读线程可能见到的 Solution。
    # 每个响应必须能与某一个完整版本严格同版。
    assert len(all_outs) == 8 * 300
    for out in all_outs:
        x = out["moisture"]
        matched = any(
            sol.segment_of(x)
            == (out["segment_lo"], out["segment_hi"])
            and float(sol.corrected_estimate(x)) == out["corrected_estimate"]
            and sol.original_estimate(x) == out["original_estimate"]
            for sol in versions
        )
        assert matched, f"响应混版, 找不到一致 Solution: {out}"

    # 所有合法锚点最终都在, 矛盾补录没有污染
    assert len(rec.anchors) == 40
    xs = list(range(lo, hi + 1))
    corrected = [float(rec.solution.corrected_estimate(x)) for x in xs]
    assert all(corrected[i] >= corrected[i + 1] for i in range(len(xs) - 1))
    for a in feasible_anchors:
        assert float(rec.solution.corrected_estimate(a.moisture)) == float(
            a.measured_dry_weight
        )


def test_http_concurrent_patch_then_query_sees_new_solution_after_success() -> None:
    """补录 POST 成功返回后再发起的 GET 必须看到新解 (锚点严格取实测值)。"""
    tid = client.post(
        "/tasks",
        json={
            "gross_weight": 1000,
            "paper_type": "OCC",
            "lo": 0,
            "hi": 30,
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
        },
    ).json()["id"]

    r = client.post(
        f"/tasks/{tid}/anchors",
        json={"anchors": [{"moisture": 18, "measured_dry_weight": 88}]},
    )
    assert r.status_code == 200
    q = client.get(f"/tasks/{tid}/estimate", params={"moisture": 18})
    assert q.status_code == 200
    body = q.json()
    assert body["corrected_estimate"] == 88.0
    assert body["segment_lo"] == 18 and body["segment_hi"] == 18
    assert body["original_estimate"] == 60

    # 矛盾补录后原解保留
    bad = client.post(
        f"/tasks/{tid}/anchors",
        json={"anchors": [{"moisture": 18, "measured_dry_weight": 1}]},
    )
    assert bad.status_code == 409
    q2 = client.get(f"/tasks/{tid}/estimate", params={"moisture": 18})
    assert q2.json()["corrected_estimate"] == 88.0
