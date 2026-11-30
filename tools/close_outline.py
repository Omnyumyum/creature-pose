"""안 닫힌 윤곽 메우기 (2026-11-30). 몸을 두 줄 윤곽으로 그리고 한쪽 끝을 안 닫은 그림을 닫아서 채운다.

왜: 사슬형 낙서 150장에서 규칙이 몸을 못 따라간 42장 가운데 32장이 「선으로 닫힌 칸이 없는」 그림이었다.
몸이 채워지지 않고 선만 남아, 관절이 한쪽 윤곽선을 따라 올라갔다가 반대쪽 선으로 내려온다.
실제 서비스 분석(/analyze, form=chain)에 넣어도 똑같이 나오고 서버는 「찾음」으로 통과시킨다. 규칙도 모델도 못 푸는, 마스크 단계의 문제.

하는 일 (close_outline):
  1. 뼈대 선의 끝점을 찾는다 (선이 끊긴 자리)
  2. 끝점 둘이 가깝고(그림 긴 변의 GAP 안), 선을 따라가면 멀리 돌아가야 하면(곧은 거리의 DETOUR 배 넘게) 「닫다 만 자리」로 보고 잇는다
     - 한 줄로 그린 뱀은 두 끝이 멀어 잇지 않는다. 혀 · 잔가지는 선을 따라간 거리가 짧아 잇지 않는다
  3. 이은 뒤 선으로 닫힌 안쪽을 채운다
skimage 가 필요해 AI 서버 컨테이너 안에서 돈다(tools/rule_in_container.py 가 부른다). 서비스 코드에는 아직 넣지 않았다.
"""

from collections import deque

import cv2
import numpy as np

GAP = 0.22        # 이을 수 있는 틈: 그림(마스크 상자) 긴 변의 이만큼까지
DETOUR = 4.0      # 선을 따라간 거리가 곧은 거리의 이 배를 넘어야 「닫다 만 자리」


def _dist_from(skel: np.ndarray, start: tuple[int, int]) -> dict:
    """뼈대 위 너비 우선 거리 (칸 수)"""
    d = {start: 0}
    q = deque([start])
    H, W = skel.shape
    while q:
        p = q.popleft()
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                n = (p[0] + dy, p[1] + dx)
                if n not in d and 0 <= n[0] < H and 0 <= n[1] < W and skel[n]:
                    d[n] = d[p] + 1
                    q.append(n)
    return d


def fill_holes(m: np.ndarray) -> np.ndarray:
    m = m.astype(np.uint8)
    h, w = m.shape
    flood = cv2.copyMakeBorder(m, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    cv2.floodFill(flood, np.zeros((h + 4, w + 4), np.uint8), (0, 0), 1)
    return (m | (1 - flood[1:-1, 1:-1])) > 0


def close_outline(mask: np.ndarray) -> tuple[np.ndarray, int]:
    """(닫아서 채운 마스크, 이은 자리 수). 이을 자리가 없으면 마스크 그대로와 0"""
    from skimage.morphology import skeletonize

    m = mask.astype(np.uint8)
    ys, xs = np.nonzero(m)
    if not len(xs):
        return mask, 0
    side = max(np.ptp(xs), np.ptp(ys), 1)
    skel = skeletonize(m > 0)
    nb = cv2.filter2D(skel.astype(np.uint8), -1, np.ones((3, 3), np.float32)) - skel.astype(np.uint8)
    ends = [tuple(p) for p in np.argwhere(skel & (nb == 1))]
    if len(ends) < 2 or len(ends) > 12:                    # 끝점이 너무 많으면 털 · 가시가 많은 그림: 건드리지 않는다
        return mask, 0
    width = max(3, int(round(2 * np.median(cv2.distanceTransform(m, cv2.DIST_L2, 5)[skel]))))
    pairs = []
    for i, a in enumerate(ends):
        along = _dist_from(skel, a)
        for b in ends[i + 1:]:
            gap = float(np.hypot(a[0] - b[0], a[1] - b[1]))
            if gap <= GAP * side and along.get(b, 10 ** 9) > DETOUR * max(gap, 4):
                pairs.append((gap, a, b))
    out, used, n = m.copy(), set(), 0
    for _gap, a, b in sorted(pairs):                       # 가까운 것부터, 끝점 하나는 한 번만
        if a in used or b in used:
            continue
        used |= {a, b}
        cv2.line(out, (int(a[1]), int(a[0])), (int(b[1]), int(b[0])), 1, width)
        n += 1
    if not n:
        return mask, 0
    return fill_holes(out), n
