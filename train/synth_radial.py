"""여러 다리형(문어 · 해파리 · 불가사리) 몸 마스크를 만들어 내는 합성기 (2026-11-30). 네 발의 synth_quad.py 와 같은 쓰임.

세 가지 꼴을 그린다.
  문어        둥근 머리(몸통) + 아래로 부채처럼 뻗은 다리 3 ~ 8개. 다리는 끝으로 갈수록 가늘고 휘어 있다
  해파리      반달 갓(몸통) + 아래로 늘어진 가는 다리 3 ~ 8개
  불가사리    가운데 몸 + 둘레로 고르게 뻗은 굵은 팔 4 ~ 6개 (끝이 뾰족)

관절 약속은 서비스 규칙(drawtale-ai radial.py find_joints)과 형태 정의(forms/radial.json)와 같게 놓는다.
  - 관절 25개: body + 다리 8개 x (뿌리 · 가운데 · 끝). body = 가장 두꺼운 곳(거리 변환 최댓값)
  - 뿌리 = 다리가 몸통에서 나오는 자리, 끝 = 다리 끝, 가운데 = 다리 길을 따라 한가운데
  - 다리 번호는 **몸통 둘레 각도 순서**: 규칙의 정렬 키 atan2(끝.y - 몸.y, 몸.x - 끝.x) 가 작은 것부터
    (오른쪽 위 → 위 → 왼쪽 → 아래 → 오른쪽). 문어 · 해파리처럼 다리가 아래에만 있으면 왼쪽 다리가 1번
  - 다리가 8개보다 적으면 남는 다리 점은 모두 몸통에 겹친다 (형태 정의의 안내 그대로)
  - 번호는 뒤집기 · 돌리기를 한 뒤의 그림에서 매긴다(order_legs). 그래야 각도 순서가 늘 맞는다
  - 규칙과 다른 점 하나: 규칙은 몸통보다 위로 난 끝을 머리 꼭대기로 보고 버려 불가사리의 위쪽 팔을 놓친다.
    여기서는 위쪽 팔도 다리로 센다

    python train/synth_radial.py [장 수=24]   → work/synth_radial_look.jpg (눈으로 보기)
"""

import math
import sys
from pathlib import Path

import cv2
import numpy as np

LEGS = 8
ORDER = ["body"] + [f"leg{i}_{p}" for i in range(1, LEGS + 1) for p in ("root", "mid", "tip")]
S = 448


def order_legs(pts: np.ndarray) -> np.ndarray:
    """몸통 + 다리 후보(뿌리 · 가운데 · 끝)들 → 각도 순서로 번호를 매긴 25점. 몸통에 겹친 것(없는 다리)은 뒤로"""
    body = pts[0]
    legs = pts[1:].reshape(-1, 3, 2)
    real = [L for L in legs if np.hypot(*(L[2] - body)) > 1.0]
    real.sort(key=lambda L: math.atan2(L[2][1] - body[1], body[0] - L[2][0]))
    real = real[:LEGS]
    out = [body] + [p for L in real for p in L] + [body] * (3 * (LEGS - len(real)))
    return np.array(out, float)


def _leg(m: np.ndarray, start: np.ndarray, ang: float, length: float, w0: float, w1: float, curl: float, wob: float, rng: np.random.Generator):  # noqa: ANN202
    """start 에서 ang 방향으로 뻗는 다리를 칠하고 (뿌리, 가운데, 끝)을 돌려준다. curl = 끝까지 가며 도는 각, wob = 물결"""
    n = 40
    t = np.linspace(0, 1, n)
    th = ang + curl * t + wob * np.sin(2 * math.pi * rng.uniform(0.7, 1.8) * t + rng.uniform(0, 6.28)) * t
    p = start + np.cumsum(np.c_[np.cos(th), np.sin(th)], axis=0) * (length / n)
    for (x, y), rad in zip(p, np.interp(t, [0, 1], [w0, w1])):
        cv2.circle(m, (int(round(x)), int(round(y))), max(1, int(round(rad))), 255, -1)
    return start, p[n // 2], p[-1]


def _octopus(rng: np.random.Generator):  # noqa: ANN202
    u = rng.uniform
    m = np.zeros((S, S), np.uint8)
    cx, cy = S / 2 + u(-20, 20), S * u(0.3, 0.42)
    a = u(45, 85)
    b = a * u(0.8, 1.4)
    cv2.ellipse(m, (int(cx), int(cy)), (int(a), int(b)), 0, 0, 360, 255, -1)
    k = int(rng.choice([3, 4, 5, 6, 7, 8], p=[0.08, 0.2, 0.17, 0.2, 0.1, 0.25]))
    lo, hi = u(15, 45), u(135, 165)                              # 다리가 퍼지는 각 (아래 = 90도)
    w0 = min(u(6, 16), a * 2.2 / k)
    legs = []
    for i in range(k):
        deg = lo + (hi - lo) * (i + 0.5) / k + u(-0.25, 0.25) * (hi - lo) / k
        d = np.array([math.cos(math.radians(deg)), math.sin(math.radians(deg))])
        start = np.array([cx + d[0] * a * 0.92, cy + d[1] * b * 0.92])
        out = (deg - 90) / 75                                     # 바깥쪽 다리는 바깥으로 말린다
        legs.append(_leg(m, start, math.radians(deg + u(-10, 10)), a * u(1.0, 2.3), w0, w0 * u(0.35, 0.9),
                         -out * u(0.0, 1.2), u(0.0, 0.5), rng))
    return m, legs


def _jelly(rng: np.random.Generator):  # noqa: ANN202
    u = rng.uniform
    m = np.zeros((S, S), np.uint8)
    cx, cy = S / 2 + u(-20, 20), S * u(0.34, 0.46)
    a = u(60, 115)
    b = a * u(0.6, 1.05)
    cv2.ellipse(m, (int(cx), int(cy)), (int(a), int(b)), 0, 180, 360, 255, -1)       # 갓: 위쪽 반
    if rng.random() < 0.5:                                        # 갓 아래 물결
        for x in np.linspace(cx - a, cx + a, int(u(4, 8)), endpoint=False):
            cv2.circle(m, (int(x + a / 6), int(cy)), int(a / u(5, 8)), 255, -1)
    k = int(rng.choice([3, 4, 5, 6, 7, 8], p=[0.15, 0.25, 0.2, 0.2, 0.1, 0.1]))
    w0 = min(u(3, 10), a * 1.2 / k)
    legs = []
    for i in range(k):
        x = cx - a * 0.8 + 1.6 * a * (i + 0.5) / k + u(-0.2, 0.2) * a / k
        start = np.array([x, cy - 2.0])
        legs.append(_leg(m, start, math.radians(90 + u(-15, 15)), a * u(0.9, 2.4), w0, w0 * u(0.5, 1.0), u(-0.5, 0.5), u(0.1, 0.8), rng))
    return m, legs


def _star(rng: np.random.Generator):  # noqa: ANN202
    u = rng.uniform
    m = np.zeros((S, S), np.uint8)
    cx, cy = S / 2 + u(-15, 15), S / 2 + u(-15, 15)
    r = u(22, 42)
    cv2.circle(m, (int(cx), int(cy)), int(r), 255, -1)
    k = int(rng.choice([4, 5, 6], p=[0.15, 0.7, 0.15]))
    off = u(0, 360)
    ln, w0, w1 = r * u(2.4, 4.6), r * u(0.6, 0.95), r * u(0.08, 0.3)
    legs = []
    for i in range(k):
        deg = off + 360 * i / k + u(-8, 8)
        d = np.array([math.cos(math.radians(deg)), math.sin(math.radians(deg))])
        start = np.array([cx, cy]) + d * r * 0.9
        legs.append(_leg(m, start, math.radians(deg), ln * u(0.85, 1.15), w0, w1, u(-0.35, 0.35), 0.0, rng))
    return m, legs


def generate(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """(마스크 bool SxS, 관절 25x2: 몸통 + 다리 후보 8개. 번호 매기기는 order_legs)"""
    kind = rng.random()
    m, legs = (_octopus if kind < 0.5 else _jelly if kind < 0.75 else _star)(rng)
    dt = cv2.distanceTransform((m > 127).astype(np.uint8), cv2.DIST_L2, 5)
    by, bx = np.unravel_index(int(np.argmax(dt)), dt.shape)
    body = np.array([bx, by], float)
    mask = m > 127
    if rng.random() < 0.15:                                       # 속이 빈 선 그림
        k = int(rng.uniform(3, 7))
        inner = cv2.erode(mask.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1)))
        mask = mask & ~(inner > 0)
    pts = [body] + [q for L in legs for q in L] + [body] * (3 * (LEGS - len(legs)))
    return mask, np.array(pts, float)


if __name__ == "__main__":
    count = int(sys.argv[1]) if len(sys.argv) > 1 else 24
    rng = np.random.default_rng(1130)
    cols = 6
    sheet = np.full((-(-count // cols) * 300, cols * 300, 3), 255, np.uint8)
    for i in range(count):
        mask, pts = generate(rng)
        pts = order_legs(pts)
        im = cv2.cvtColor(mask.astype(np.uint8) * 255, cv2.COLOR_GRAY2BGR)
        cv2.circle(im, (int(pts[0][0]), int(pts[0][1])), 9, (60, 170, 0), -1)
        for k in range(LEGS):
            r_, m_, t_ = pts[1 + 3 * k:4 + 3 * k]
            if np.hypot(*(t_ - pts[0])) < 1.0:
                continue
            cv2.circle(im, (int(r_[0]), int(r_[1])), 6, (0, 140, 255), -1)
            cv2.circle(im, (int(m_[0]), int(m_[1])), 4, (200, 120, 0), -1)
            cv2.circle(im, (int(t_[0]), int(t_[1])), 6, (50, 40, 210), -1)
            cv2.putText(im, str(k + 1), (int(t_[0]) + 8, int(t_[1]) + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (50, 40, 210), 2)
        sheet[(i // cols) * 300:(i // cols) * 300 + 300, (i % cols) * 300:(i % cols) * 300 + 300] = cv2.resize(im, (300, 300), interpolation=cv2.INTER_AREA)
    out = Path(__file__).resolve().parent.parent / "work/synth_radial_look.jpg"
    cv2.imwrite(str(out), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])
    print(out)
