"""지느러미형(물고기 · 고래 · 올챙이) 몸 마스크를 만들어 내는 합성기 (2026-11-27). synth_quad.py · synth_wing.py 와 같은 쓰임.

몸 가운데 선(등뼈 선)을 먼저 긋고 그 둘레에 몸을 붙인다. 그래야 정답 관절이 그린 몸과 어긋나지 않는다.
  몸 꼴      방추형(보통 물고기) · 둥근 몸(복어 · 금붕어) · 긴 몸(고래 · 상어) · 올챙이(큰 머리 + 가는 꼬리)
  꼬리       갈라진 꼬리 · 부채 꼬리 · 둥근 꼬리 · 고래 꼬리(위아래로 넓게) · 없음(올챙이는 선으로 끝남)
  지느러미   등 · 배 · 가슴지느러미를 0 ~ 3개. 몸 축에서 벗어난 것이라 관절은 놓지 않는다(헷갈리게 하는 것)
  그 밖에    몸을 살짝 휘고(헤엄치는 꼴), 15% 는 속이 빈 선 그림, 머리는 늘 오른쪽(뒤집기 · 돌리기는 학습 때 늘리기가 한다)

관절 약속은 서비스 규칙(drawtale-ai chain.py find_joints, 형태 정의 forms/finned.json)과 같게 놓는다.
  - head = 몸 가운데 선의 머리 쪽 끝(주둥이), tail = 꼬리지느러미 끝
  - b1 · b2 · b3 = 그 사이를 선 길이로 4등분한 자리
  - 꼬리가 갈라졌으면 tail 은 갈라진 두 끝의 한가운데(가운데 선을 그대로 늘인 자리)

    python train/synth_fin.py [장 수=24]   → work/synth_fin_look.jpg (눈으로 보기)
"""

import math
import sys
from pathlib import Path

import cv2
import numpy as np

ORDER = ["head", "b1", "b2", "b3", "tail"]          # 서비스 관절 이름 · 순서 그대로 (줄이거나 되돌릴 것이 없다)
S = 448


def _poly(m: np.ndarray, pts) -> None:  # noqa: ANN001
    cv2.fillPoly(m, [np.round(np.array(pts, float)).astype(np.int32)], 255)


def _spine(rng: np.random.Generator, length: float) -> np.ndarray:
    """머리(오른쪽)에서 꼬리 끝(왼쪽)까지 가운데 선 60점. 살짝 휘고 기울어 있다"""
    u = rng.uniform
    t = np.linspace(0, 1, 60)
    bend = u(-0.16, 0.16) * length if rng.random() < 0.7 else 0.0           # 활처럼 휘기
    wag = u(-0.07, 0.07) * length if rng.random() < 0.4 else 0.0            # 꼬리 쪽만 한 번 더
    x = length / 2 - t * length
    y = bend * np.sin(math.pi * t) + wag * np.sin(2 * math.pi * t) * t
    a = math.radians(u(-22, 22))
    co, si = math.cos(a), math.sin(a)
    c = np.array([S / 2 + u(-20, 20), S / 2 + u(-20, 20)])
    return np.c_[c[0] + x * co - y * si, c[1] + x * si + y * co]


def _normals(line: np.ndarray) -> np.ndarray:
    d = np.gradient(line, axis=0)
    d /= np.maximum(np.hypot(*d.T), 1e-6)[:, None]
    return np.c_[-d[:, 1], d[:, 0]]


def _at(line: np.ndarray, frac: float) -> np.ndarray:
    """선 길이의 frac 자리"""
    seg = np.r_[0, np.cumsum(np.hypot(*np.diff(line, axis=0).T))]
    return np.array([np.interp(frac * seg[-1], seg, line[:, 0]), np.interp(frac * seg[-1], seg, line[:, 1])])


def generate(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """(마스크 bool SxS, 관절 5x2: ORDER 순서)"""
    u = rng.uniform
    kind = rng.choice(["spindle", "round", "long", "tadpole"], p=[0.5, 0.2, 0.2, 0.1])
    length = u(240, 330) if kind != "round" else u(190, 270)
    line = _spine(rng, length)
    nor = _normals(line)
    t = np.linspace(0, 1, len(line))
    tb = {"spindle": u(0.68, 0.8), "round": u(0.6, 0.72), "long": u(0.78, 0.88), "tadpole": u(0.3, 0.42)}[kind]      # 몸통이 끝나는 자리
    wide = length * {"spindle": u(0.13, 0.22), "round": u(0.26, 0.38), "long": u(0.07, 0.13), "tadpole": u(0.14, 0.2)}[kind]
    peak = u(0.3, 0.5)                                                       # 가장 굵은 자리
    s = np.clip(t / tb, 0, 1)
    prof = np.where(s < peak, np.sin(math.pi / 2 * np.clip(s / peak, 0, 1)) ** u(0.5, 0.9), np.cos(math.pi / 2 * np.clip((s - peak) / (1 - peak), 0, 1)) ** u(0.6, 1.2)) * wide
    neck = wide * (u(0.1, 0.22) if kind != "tadpole" else u(0.05, 0.1))      # 꼬리자루 굵기
    half = np.maximum(prof, neck * (t > 0.02))
    half[t > tb] = neck
    m = np.zeros((S, S), np.uint8)
    body_end = int(np.searchsorted(t, tb))
    lean = u(0.8, 1.2)                                                       # 등과 배가 꼭 같지는 않다
    _poly(m, np.r_[line[:body_end + 1] + nor[:body_end + 1] * half[:body_end + 1, None] * lean,
                   (line[:body_end + 1] - nor[:body_end + 1] * half[:body_end + 1, None] * (2 - lean))[::-1]])
    # 꼬리: 꼬리자루에서 끝까지
    p0, p1, n1 = line[body_end], line[-1], nor[-1]
    tail = "none" if kind == "tadpole" else rng.choice(["fork", "fan", "round", "fluke"], p=[0.45, 0.25, 0.15, 0.15])
    spread = wide * (u(0.7, 1.4) if tail != "fluke" else u(1.2, 2.0))
    if tail == "none":
        cv2.polylines(m, [np.round(line[body_end - 1:]).astype(np.int32)], False, 255, max(3, int(neck * 2)), cv2.LINE_AA)
    elif tail == "fork":
        notch = p0 + (p1 - p0) * u(0.45, 0.8)
        _poly(m, [p0 + nor[body_end] * neck, p1 + n1 * spread, notch, p1 - n1 * spread, p0 - nor[body_end] * neck])
    elif tail == "fluke":
        mid = p0 + (p1 - p0) * 0.6
        _poly(m, [p0 + nor[body_end] * neck, mid + n1 * neck, p1 + n1 * spread, p1 + (p0 - p1) * 0.12, p1 - n1 * spread, mid - n1 * neck, p0 - nor[body_end] * neck])
    else:
        k = 9
        arc = [p1 + n1 * spread * math.sin(a) + (p0 - p1) * (1 - math.cos(a)) * (0.5 if tail == "round" else 0.12) for a in np.linspace(math.pi / 2, -math.pi / 2, k)]
        _poly(m, [p0 + nor[body_end] * neck, *arc, p0 - nor[body_end] * neck])
    # 등 · 배 · 가슴지느러미 (관절 없음)
    for side, lo, hi, chance in ((1, 0.25, 0.6, 0.65), (-1, 0.3, 0.65, 0.5), (-1, 0.15, 0.3, 0.35)):
        if kind == "tadpole" or rng.random() > chance:
            continue
        a0, a1 = sorted((u(lo, hi) * tb, u(lo, hi) * tb))
        if a1 - a0 < 0.12:
            a1 = a0 + 0.14
        i0, i1 = int(a0 * (len(line) - 1)), int(a1 * (len(line) - 1))
        base0, base1 = line[i0] - side * nor[i0] * half[i0] * 0.8, line[i1] - side * nor[i1] * half[i1] * 0.8
        tip = (base0 + base1) / 2 - side * nor[(i0 + i1) // 2] * (half[(i0 + i1) // 2] * 0.8 + wide * u(0.25, 0.7)) + (line[-1] - line[0]) / length * wide * u(0.0, 0.5)
        _poly(m, [base0, tip, base1])
    mask = m > 127
    if rng.random() < 0.15:                                                  # 속이 빈 선 그림
        k = int(u(4, 9))
        inner = cv2.erode(mask.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1)))
        mask = mask & ~(inner > 0)
    pts = np.array([_at(line, f) for f in (0, 0.25, 0.5, 0.75, 1.0)])
    return mask, pts


if __name__ == "__main__":
    count = int(sys.argv[1]) if len(sys.argv) > 1 else 24
    rng = np.random.default_rng(1127)
    cols = 6
    sheet = np.full((-(-count // cols) * 300, cols * 300, 3), 255, np.uint8)
    for i in range(count):
        mask, pts = generate(rng)
        im = cv2.cvtColor(mask.astype(np.uint8) * 255, cv2.COLOR_GRAY2BGR)
        cv2.polylines(im, [np.round(pts).astype(np.int32)], False, (255, 160, 40), 3, cv2.LINE_AA)
        for k, (x, y) in zip(ORDER, pts):
            c = (0, 140, 255) if k == "head" else (50, 40, 210) if k == "tail" else (60, 170, 0)
            cv2.circle(im, (int(x), int(y)), 9 if k in ("head", "tail") else 6, c, -1)
        sheet[(i // cols) * 300:(i // cols) * 300 + 300, (i % cols) * 300:(i % cols) * 300 + 300] = cv2.resize(im, (300, 300), interpolation=cv2.INTER_AREA)
    out = Path(__file__).resolve().parent.parent / "work/synth_fin_look.jpg"
    cv2.imwrite(str(out), sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(out)
