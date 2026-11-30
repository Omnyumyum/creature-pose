"""서비스 규칙(chain.py · radial.py)을 AI 서버 컨테이너 안에서 그대로 부른다 (2026-11-30). compare_rule.py 가 쓴다.

컨테이너 안에서 도는 파일이라 ai_server 를 바로 읽는다. 마스크는 밖에서 만든 것을 그대로 받는다
(모델과 같은 마스크에서 관절 찾기만 견주려고. 서비스의 그림 오려내기 cut_out 은 거치지 않는다).

    python rule_in_container.py /tmp/cmp      → /tmp/cmp/rule.json
    /tmp/cmp/model.json 이 있으면(compare_rule.py report 가 만든다) 합친 방식도 돌려 hybrid.json 을 낸다:
    여러 다리형에서 **다리 끝은 모델이 찾은 자리, 뿌리 · 가운데는 규칙처럼 끝에서 몸통까지 뼈대 선을 따라가며** 놓는다
"""

import json
import sys
from pathlib import Path

import cv2
import numpy as np

from ai_server import chain, forms, radial



def hybrid_radial(mask: np.ndarray, tips: list) -> list:
    """모델이 찾은 다리 끝 → 규칙(radial.find_joints)의 따라가기로 뿌리 · 가운데. 몸통도 규칙 자리(가장 두꺼운 곳)"""
    from skimage.morphology import skeletonize

    m = mask.astype(np.uint8)
    h, w = m.shape
    flood = m.copy()
    cv2.floodFill(flood, np.zeros((h + 2, w + 2), np.uint8), (0, 0), 1)
    m = m | (1 - flood)
    dt = cv2.distanceTransform(m, cv2.DIST_L2, 5)
    cy, cx = np.unravel_index(int(np.argmax(dt)), dt.shape)
    R = float(dt[cy, cx])
    body = (float(cx), float(cy))
    skel = skeletonize(m > 0)
    pts = np.argwhere(skel)
    legs = []
    if len(pts):
        start = tuple(pts[int(np.argmin(np.hypot(pts[:, 0] - cy, pts[:, 1] - cx)))])
        prev = radial._paths_from(skel, start)
        reach = np.array(list(prev))                                   # 몸통과 이어진 뼈대 점 (y, x)
        nb = cv2.filter2D(skel.astype(np.uint8), -1, np.ones((3, 3), np.float32)) - skel.astype(np.uint8)
        ends = np.array([p for p in np.argwhere(skel & (nb == 1)) if tuple(p) in prev] or [start])
        used = set()
        for tx, ty in tips:
            d = np.hypot(ends[:, 0] - ty, ends[:, 1] - tx)             # 가까운 뼈대 끝점이 있으면 그것, 없으면 가장 가까운 뼈대 점
            if d.min() < 0.12 * max(h, w):
                e = tuple(ends[int(np.argmin(d))])
            else:
                e = tuple(reach[int(np.argmin(np.hypot(reach[:, 0] - ty, reach[:, 1] - tx)))])
            if e in used or np.hypot(e[0] - cy, e[1] - cx) < 1.3 * R:  # 뼈대 선에 이 다리의 가지가 없다(같은 끝점 · 몸통 안)
                far = float(np.hypot(tx - cx, ty - cy))
                if far > 1.6 * R:                                       # 그래도 모델 끝이 몸통 밖이면 곧은 선으로: 뿌리 = 몸통 가장자리 쪽
                    k = R / far
                    rt = (cx + (tx - cx) * k, cy + (ty - cy) * k)
                    legs.append((rt, ((rt[0] + tx) / 2, (rt[1] + ty) / 2), (tx, ty)))
                continue
            used.add(e)
            path = [e]
            while prev[path[-1]] is not None:
                path.append(prev[path[-1]])
            th = np.array([dt[p] for p in path])
            leg_w = float(np.median(th[:max(3, len(th) // 3)]))
            root_i = next((i for i, t in enumerate(th) if t > 2.0 * max(leg_w, 1.5)), len(path) - 1)
            tip, rt, mid = path[0], path[root_i], path[root_i // 2]
            legs.append(((rt[1], rt[0]), (mid[1], mid[0]), (tip[1], tip[0])))
    legs.sort(key=lambda L: np.arctan2(L[2][1] - cy, cx - L[2][0]))
    legs = legs[:radial.LEGS]
    out = [body]
    for i in range(radial.LEGS):
        out += list(legs[i]) if i < len(legs) else [body, body, body]
    return [[float(x), float(y)] for x, y in out]


root = Path(sys.argv[1])
names = [j["name"] for j in forms.get("chain")["joints"]]
out = {}
for form in ("chain", "radial"):
    for f in sorted((root / form).glob("*_mask.png")):
        key = f.name[:-9]
        mask = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE) > 127
        img = cv2.imread(str(root / form / f"{key}.png"))
        try:
            if form == "chain":
                j, found = chain.find_joints(mask, img, names, False, None)
                order = names
            else:
                j, found = radial.find_joints(mask)
                order = radial.NAMES
            out[f"{form}/{key}"] = {"found": bool(found), "joints": [[float(j[n][0]), float(j[n][1])] for n in order]}
        except Exception as e:  # noqa: BLE001
            out[f"{form}/{key}"] = {"found": False, "joints": None, "error": repr(e)[:120]}
json.dump(out, open(root / "rule.json", "w"))
print(len(out), "rows")

if (root / "model.json").exists():
    model = json.load(open(root / "model.json"))
    hyb = {}
    for key, tips in model["radial_tips"].items():
        mask = cv2.imread(str(root / "radial" / f"{key}_mask.png"), cv2.IMREAD_GRAYSCALE) > 127
        try:
            hyb[f"radial/{key}"] = hybrid_radial(mask, tips)
        except Exception as e:  # noqa: BLE001
            hyb[f"radial/{key}"] = None
            print(key, repr(e)[:100])
    json.dump(hyb, open(root / "hybrid.json", "w"))
    print(len(hyb), "hybrid rows")
