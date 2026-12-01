"""사슬형(뱀 · 지렁이 · 애벌레) 몸 마스크를 만들어 내는 합성기 (2026-11-30). 네 발의 synth_quad.py 와 같은 쓰임.

몸 가운데 선을 먼저 긋고(방향이 물결치며 조금씩 휘는 선), 그 선을 따라 굵기를 바꿔 가며 몸을 칠한다.
  뱀        머리 쪽이 살짝 불룩하고 꼬리로 갈수록 가늘다. 가끔 혀(가는 선), 머리를 든 자세
  지렁이    굵기가 거의 같다. 머리 쪽만 조금 굵다
  애벌레    마디마다 올록볼록, 가끔 짧은 다리 · 더듬이
머리는 늘 오른쪽에서 시작한다(뒤집기 · 돌리기는 학습 때 늘리기가 한다).

관절 약속은 서비스 규칙(drawtale-ai chain.py find_joints)과 형태 정의(forms/chain.json)와 같게 놓는다.
  - 관절 8개: head · b1 ~ b6 · tail. 머리 끝에서 꼬리 끝까지 몸 가운데 선을 **같은 간격**으로 나눈 자리
  - 양 끝은 몸 끝(마스크 가장자리)까지 간다. 규칙이 뼈대 끝을 마스크 끝까지 늘이기 때문
  - 혀 · 더듬이 · 다리는 몸 가운데 선에 넣지 않는다
  - 마스크만 보고 머리 쪽을 알아야 하므로 머리 쪽이 꼬리 쪽보다 굵게 그린다 (규칙도 눈이 없으면 굵은 끝이 머리)
  - 똬리(몸이 겹치는 그림)는 그리지 않는다. 서비스 안내도 길게 펴서 그리게 한다

    python train/synth_chain.py [장 수=24]   → work/synth_chain_look.jpg (눈으로 보기)
"""

import math
import sys
from pathlib import Path

import cv2
import numpy as np

JOINTS = int(sys.argv[sys.argv.index("--chain-joints") + 1]) if "--chain-joints" in sys.argv else 8      # 관절 수. 서비스는 8. 16 · 24 는 꼬인 그림 실험(2026-12-01, tools/chain_joints.py)
ORDER = ["head"] + [f"b{i}" for i in range(1, JOINTS - 1)] + ["tail"]
S = 448
N = 160          # 가운데 선을 나누는 점 수


def _line(m: np.ndarray, pts, w: float) -> None:  # noqa: ANN001
    cv2.polylines(m, [np.round(np.array(pts, float) * 4).astype(np.int32)], False, 255, max(1, int(round(w))), cv2.LINE_AA, shift=2)


def _centre_line(rng: np.random.Generator) -> np.ndarray:
    """머리(오른쪽)에서 꼬리로 가는 가운데 선 Nx2. 칸 안에 들어오게 맞춘 것"""
    u = rng.uniform
    t = np.linspace(0, 1, N)
    kind = rng.random()
    amp = u(0.0, 0.25) if kind < 0.25 else u(0.35, 1.0)          # 물결 세기 (라디안)
    freq = u(0.6, 2.6)
    arch = u(-1.3, 1.3) if rng.random() < 0.6 else 0.0           # 전체가 한쪽으로 휘는 정도
    th = math.pi + math.radians(u(-25, 25)) + amp * np.sin(2 * math.pi * freq * t + u(0, 2 * math.pi)) + arch * (t - 0.5)
    if rng.random() < 0.2:                                        # 머리를 든 자세: 앞쪽만 위로 꺾는다
        th = th + u(0.6, 1.4) * np.clip(1 - t / u(0.12, 0.25), 0, 1)
    step = np.c_[np.cos(th), np.sin(th)]
    p = np.cumsum(step, axis=0)
    lo, hi = p.min(axis=0), p.max(axis=0)
    s = S * u(0.6, 0.82) / max(hi - lo)
    return (p - (lo + hi) / 2) * s + [S / 2 + u(-12, 12), S / 2 + u(-12, 12)]


def generate(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """(마스크 bool SxS, 관절 8x2: ORDER 순서)"""
    u = rng.uniform
    p = _centre_line(rng)
    t = np.linspace(0, 1, N)
    seg = np.hypot(*np.diff(p, axis=0).T)
    length = float(seg.sum())
    kind = rng.random()
    worm, bug = kind < 0.25, kind > 0.8
    r0 = length * (u(0.018, 0.05) if not bug else u(0.035, 0.075))
    r = np.full(N, r0)
    if worm:
        r *= np.interp(t, [0, 1], [u(1.1, 1.35), u(0.75, 0.95)])
    else:
        start = u(0.35, 0.85)                                     # 여기부터 꼬리로 가늘어진다
        r *= np.interp(t, [0, start, 1], [1, 1, u(0.08, 0.45) if not bug else u(0.45, 0.8)])
        r *= 1 + u(0.15, 0.9) * np.exp(-((t - u(0.02, 0.07)) / u(0.03, 0.06)) ** 2)      # 머리 불룩
    if bug:
        r *= 1 + u(0.1, 0.25) * np.abs(np.cos(math.pi * rng.integers(5, 12) * t))        # 마디
    q = N // 4
    if r[:q].mean() < 1.12 * r[-q:].mean():                       # 머리 쪽이 꼬리 쪽보다 굵어야 한다
        r[:q] *= 1.12 * r[-q:].mean() / r[:q].mean() * np.linspace(1.15, 1.0, q)
    r = np.maximum(r, 1.5)
    m = np.zeros((S, S), np.uint8)
    for (x, y), rad in zip(p, r):
        cv2.circle(m, (int(round(x)), int(round(y))), int(round(rad)), 255, -1)
    # 몸 가운데 선에 넣지 않는 것: 혀 · 더듬이 · 다리
    fwd = p[0] - p[4]
    fwd = fwd / (np.hypot(*fwd) or 1.0)
    side = np.array([-fwd[1], fwd[0]])
    if not worm and not bug and rng.random() < 0.25:              # 혀
        a = p[0] + fwd * r[0] * 0.8
        b = a + fwd * u(12, 34)
        _line(m, [a, b], u(2, 4))
        if rng.random() < 0.6:
            for s in (-1, 1):
                _line(m, [b, b + fwd * u(5, 12) + side * s * u(4, 9)], u(2, 3))
    if bug:
        if rng.random() < 0.6:                                    # 더듬이
            for s in (-1, 1):
                _line(m, [p[2], p[2] + fwd * u(0.5, 1.5) * r[0] + side * s * u(1.2, 2.6) * r[0]], u(2, 4))
        if rng.random() < 0.6:                                    # 짧은 다리 (아래쪽)
            for i in range(10, N - 10, int(u(9, 18))):
                _line(m, [p[i], p[i] + [u(-0.2, 0.2) * r[i], r[i] * u(1.4, 2.0)]], u(2, 5))
    mask = m > 127
    if rng.random() < 0.15:                                       # 속이 빈 선 그림
        k = int(u(3, 7))
        inner = cv2.erode(mask.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1)))
        mask = mask & ~(inner > 0)
    # 관절: 양 끝을 몸 끝까지 늘인 가운데 선을 같은 간격으로
    tail_dir = p[-1] - p[-5]
    tail_dir = tail_dir / (np.hypot(*tail_dir) or 1.0)
    line = np.r_[[p[0] + fwd * r[0]], p, [p[-1] + tail_dir * r[-1]]]
    acc = np.r_[0, np.cumsum(np.hypot(*np.diff(line, axis=0).T))]
    at = np.linspace(0, acc[-1], len(ORDER))
    pts = np.c_[np.interp(at, acc, line[:, 0]), np.interp(at, acc, line[:, 1])]
    return mask, pts


if __name__ == "__main__":
    count = int(sys.argv[1]) if len(sys.argv) > 1 else 24
    rng = np.random.default_rng(1130)
    cols = 6
    sheet = np.full((-(-count // cols) * 300, cols * 300, 3), 255, np.uint8)
    for i in range(count):
        mask, pts = generate(rng)
        im = cv2.cvtColor(mask.astype(np.uint8) * 255, cv2.COLOR_GRAY2BGR)
        for k, (x, y) in zip(ORDER, pts):
            c = (0, 140, 255) if k == "head" else (50, 40, 210) if k == "tail" else (60, 170, 0)
            cv2.circle(im, (int(x), int(y)), 8 if k in ("head", "tail") else 5, c, -1)
        sheet[(i // cols) * 300:(i // cols) * 300 + 300, (i % cols) * 300:(i % cols) * 300 + 300] = cv2.resize(im, (300, 300), interpolation=cv2.INTER_AREA)
    out = Path(__file__).resolve().parent.parent / "work/synth_chain_look.jpg"
    cv2.imwrite(str(out), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])
    print(out)
