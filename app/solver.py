"""带锚点的单调不增 L2 修正求解器。

问题 (区间 [L, H] 上每个整数刻度等权):

    minimize  sum_{x=L..H} (g(x) - f(x))^2
    s.t.     g(x) >= g(x+1)                     (单调不增)
             g(a) = d_a    对每个锚点 (a, d_a)

其中 f(x) = 原估重 (各回归树叶值之和)。f 关于含水率是分段常数阶跃函数,
阶跃点只可能出现在树的含水率分裂阈值处, 因此 [L, H] 内只有 O(T) 个常数段
(T = 全部树的含水率阈值去重后数量), 锚点只是把段切开。整个求解过程只遍历
这些段, 区间里有多少个整数 (最多 10 亿) 与耗时/内存无关。

算法
----
1. 切点 = {L, H+1} U {树阈值 t+1 (阶跃点)} U {每个锚点 a, a+1};
   锚点因此独占一个单刻度段并携带实测值 d。
2. 锚点是不可变的“屏障”: 先校验相邻锚点 d_i >= d_{i+1}, 否则锚点矛盾。
3. 相邻两个锚点之间 (以及区间两端) 的自由段独立求解: 自由刻度必须落在
   上界 (左侧锚点值或 +inf) 与下界 (右侧锚点值或 -inf) 之间, 且自身不增。
   这是带盒约束的等权单调回归, 用 PAVA + 越界钳制解决:
     - 块均值 > 上界 => 整块钉到上界;
     - 块均值 < 下界 => 整块钉到下界;
   数学上等价于对 (f, 上/下界常量) 做凸投影, 给出全局最优解。
4. 所有求和/均值用 fractions.Fraction 精确计算, 仅 HTTP 输出时转 float,
   修正值因此可以是小数。
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Callable, Optional

INF = Fraction(10**30)  # 区间两端无界时的有限代理 (远大于任何现实叶值)


class ContradictionError(ValueError):
    """新增锚点与现有锚点矛盾, 本次修改必须被拒绝。"""


@dataclass
class Segment:
    lo: int
    hi: int
    f: int  # 该段上的原估重
    pinned: Optional[Fraction] = None  # 非 None 时为锚点实测值

    @property
    def weight(self) -> int:
        return self.hi - self.lo + 1


@dataclass
class Block:
    lo: int
    hi: int
    total: Fraction  # 块内 (修正值 * 权重) 之和
    weight: int
    value: Fraction  # 自由块为 f 的加权均值; 钳制块为边界常量
    clamped: bool = False


def build_segments(
    lo: int,
    hi: int,
    f_at: Callable[[int], int],
    moisture_thresholds: set[int],
    anchors: dict[int, Fraction],
) -> list[Segment]:
    """把 [lo, hi] 切成 f 为常数、且每个锚点独占单刻度段的分段。"""
    cuts = {lo, hi + 1}
    for t in moisture_thresholds:
        if lo <= t < hi:
            # 树规则 x<=t 走左子树, 阶跃只发生在 t -> t+1
            cuts.add(t + 1)
    for a in anchors:
        if not (lo <= a <= hi):
            raise ValueError(f"锚点刻度 {a} 超出区间 [{lo}, {hi}]")
        cuts.add(a)
        cuts.add(a + 1)
    boundaries = sorted(cuts)

    segments: list[Segment] = []
    for seg_lo, seg_hi_exclusive in zip(boundaries, boundaries[1:]):
        seg_hi = seg_hi_exclusive - 1
        segments.append(
            Segment(seg_lo, seg_hi, f_at(seg_lo), anchors.get(seg_lo))
        )
    return segments


def _bounded_pava(
    free_segments: list[Segment], upper: Fraction, lower: Fraction
) -> list[Block]:
    """自由段上的带盒约束不增回归, 要求 lower <= g <= upper 且逐块不增。

    分两步 (凸投影的标准 PAVA 实现):
      1. 自由段先跑无约束 PAVA, 得到不增的块均值;
      2. 越上界的块钉到 upper, 越下界的块钉到 lower。由于无约束解本身不增,
         越界块一定出现在序列端部 (高值端越上界 / 低值端越下界),
         钳制后仍保持不增, 且为盒约束下的精确最优解。
    """
    # 1. 无约束 PAVA
    stack: list[Block] = []
    for seg in free_segments:
        block = Block(
            lo=seg.lo,
            hi=seg.hi,
            total=Fraction(seg.f) * seg.weight,
            weight=seg.weight,
            value=Fraction(seg.f),
        )
        while stack and stack[-1].value < block.value:
            left = stack.pop()
            weight = left.weight + block.weight
            total = left.total + block.total
            block = Block(
                lo=left.lo,
                hi=block.hi,
                total=total,
                weight=weight,
                value=total / weight,
            )
        stack.append(block)

    # 2. 端部钳制 (无约束块值不增 => 越上界者必为前缀, 越下界者必为后缀)
    i = 0
    while i < len(stack) and stack[i].value > upper:
        stack[i].value = upper
        stack[i].total = upper * stack[i].weight
        stack[i].clamped = True
        i += 1
    j = len(stack) - 1
    while j >= 0 and stack[j].value < lower:
        stack[j].value = lower
        stack[j].total = lower * stack[j].weight
        stack[j].clamped = True
        j -= 1

    # 3. 同值相邻块压缩表示 (不改变解, 仅减少输出段数)
    merged: list[Block] = []
    for b in stack:
        if merged and merged[-1].value == b.value:
            prev = merged[-1]
            prev.hi = b.hi
            prev.weight += b.weight
            prev.total += b.total
            prev.clamped = prev.clamped or b.clamped
        else:
            merged.append(b)
    return merged


def solve_isotonic(segments: list[Segment]) -> list[Block]:
    """锚点屏障 + 自由段有界 PAVA, 返回覆盖整个区间的不增块序列。

    锚点块 (pinned) 原样输出且值永不改变; 锚点矛盾时抛 ContradictionError。
    """
    # 1. 校验锚点之间的单调性 (屏障本身不得冲突)
    pin_values = [
        (s.lo, s.pinned) for s in segments if s.pinned is not None
    ]
    for (x1, d1), (x2, d2) in zip(pin_values, pin_values[1:]):
        if d1 < d2:  # type: ignore[operator]
            raise ContradictionError(
                f"锚点矛盾: 刻度 {x1} 实测 {float(d1)} 必须 >= "
                f"刻度 {x2} 实测 {float(d2)} (单调不增), 不成立"
            )

    blocks: list[Block] = []
    # 2. 按锚点切出自由段, 分别套上左右锚点值作为盒边界
    boundaries: list[tuple[Optional[Segment], list[Segment]]] = []
    current_free: list[Segment] = []
    last_pin: Optional[Segment] = None
    for seg in segments:
        if seg.pinned is not None:
            boundaries.append((last_pin, current_free))
            current_free = []
            last_pin = seg
        else:
            current_free.append(seg)
    boundaries.append((last_pin, current_free))

    # boundaries 元素: (该自由段左侧最近锚点, 自由段); 右侧锚点是下一段的锚点
    pin_segments = [s for s in segments if s.pinned is not None]
    pin_index = 0
    for left_pin, free in boundaries:
        right_pin = pin_segments[pin_index] if pin_index < len(pin_segments) else None
        upper = left_pin.pinned if left_pin is not None else INF
        lower = right_pin.pinned if right_pin is not None else -INF
        if free:
            blocks.extend(_bounded_pava(free, upper, lower))
        if right_pin is not None:
            d = right_pin.pinned  # type: ignore[assignment]
            blocks.append(
                Block(
                    lo=right_pin.lo,
                    hi=right_pin.hi,
                    total=d * right_pin.weight,
                    weight=right_pin.weight,
                    value=d,
                    clamped=True,
                )
            )
            pin_index += 1
    return blocks


@dataclass
class Solution:
    lo: int
    hi: int
    block_ends: list[int]      # 每个修正块的右端点
    block_values: list[Fraction]
    f_values: list[int]        # 兼容保留: 每个修正块起点处的 f (块可能跨过树阈值)
    pinned_positions: set[int]
    # 原估重专属的常数段画像 (右端点 + 段内各树叶值之和)。
    # 它直接来自树阈值分段, 不随 PAVA 块合并/钳制变化: 修正块可以跨过
    # 树的含水率阈值, 但原估重必须始终是查询刻度真正命中的叶值之和。
    # 留空时 (旧的直接构造方式) original_estimate 回退到 f_values。
    original_ends: list[int] = field(default_factory=list)
    original_values: list[int] = field(default_factory=list)

    def locate(self, x: int) -> int:
        if not (self.lo <= x <= self.hi):
            raise ValueError(f"刻度 {x} 超出区间 [{self.lo}, {self.hi}]")
        # block_ends 为各块右端点 (升序); 第一个右端点 >= x 的块下标
        return bisect_right(self.block_ends, x - 1)

    def _check_bounds(self, x: int) -> None:
        if not (self.lo <= x <= self.hi):
            raise ValueError(f"刻度 {x} 超出区间 [{self.lo}, {self.hi}]")

    def original_estimate(self, x: int) -> int:
        """原估重 f(x): 所查刻度命中的各树叶值之和。

        在原估重专属分段上二分, O(log 树阈值段数); 与修正块是否跨过
        阈值无关, 因此补录锚点、修正块合并都不会改变这里的结果。
        """
        self._check_bounds(x)
        if self.original_ends:
            idx = bisect_left(self.original_ends, x)
            return self.original_values[idx]
        # 向后兼容: 未经 build_solution 构造、没有专属画像时的回退
        return self.f_values[self.locate(x)]

    def corrected_estimate(self, x: int) -> Fraction:
        return self.block_values[self.locate(x)]

    def segment_of(self, x: int) -> tuple[int, int]:
        idx = self.locate(x)
        left = self.lo if idx == 0 else self.block_ends[idx - 1] + 1
        return left, self.block_ends[idx]


def build_original_profile(segments: list[Segment]) -> tuple[list[int], list[int]]:
    """从基础常数段提取原估重画像 (压缩相邻同值段)。

    基础段只由树阈值阶跃点与锚点切点产生, 每段 f 严格为常数;
    锚点切点可能把同一个 f 段切开, 这里顺手合并相邻同值段。
    """
    ends: list[int] = []
    values: list[int] = []
    for seg in segments:
        if values and values[-1] == seg.f:
            ends[-1] = seg.hi
        else:
            ends.append(seg.hi)
            values.append(seg.f)
    return ends, values


def build_solution(
    lo: int,
    hi: int,
    f_at: Callable[[int], int],
    moisture_thresholds: set[int],
    anchors: dict[int, Fraction],
) -> Solution:
    """一站式: 分段 -> 有界 PAVA -> 可查询 Solution。矛盾时抛 ContradictionError。"""
    segments = build_segments(lo, hi, f_at, moisture_thresholds, anchors)
    blocks = solve_isotonic(segments)
    original_ends, original_values = build_original_profile(segments)
    return Solution(
        lo=lo,
        hi=hi,
        block_ends=[b.hi for b in blocks],
        block_values=[b.value for b in blocks],
        f_values=[f_at(b.lo) for b in blocks],
        pinned_positions=set(anchors.keys()),
        original_ends=original_ends,
        original_values=original_values,
    )
