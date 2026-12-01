"""Creative Birds 낙서 → 날개형 학습 정답 (2026-12-01). 사람이 다시 찍지 않고, 그린 사람이 단계마다 고른 부위 이름에서 관절을 뽑는다.

자료: Creative Birds (Ge 외, "Creative Sketch Generation", ICLR 2021, Meta). 새 낙서 10,100장. 그린 사람이 부위를 하나씩 그리며
      그 단계의 부위 이름(body · head · wings · beak · legs · tail · eye · mouth · details)을 골랐다. raw_data.zip 의 creative_birds_json.txt
      이용 조건: 코드 저장소는 MIT, 데이터 자체의 조건은 따로 적혀 있지 않다. 지금은 비상업 실험으로 쓴다. 자료 · 뽑은 정답 · 그것으로 학습한 가중치는 이 저장소에 올리지 않는다
      (docs/references.md)

뽑는 법 (날개형 약속, 합성기 train/synth_wing.py 와 같은 기준)
  몸 마스크   모든 획을 굵은 선으로 그려 틈을 메우고 닫힌 안쪽을 채운다 (Quick, Draw! 낙서 마스크와 같은 방식)
  body        body 획이 감싼 영역의 무게중심
  head        head 획이 감싼 영역의 무게중심
  날개        wings 획이 감싼 영역 가운데 「날개가 아닌 몸」 밖으로 나온 부분. 덩어리마다 날개 하나(큰 것부터 둘까지)
              뿌리 = 그 부분에서 몸에 닿는 자리의 가운데, 끝 = 뿌리에서 가장 먼 곳, 가운데 = 둘의 한가운데 (synth_wing._wing_points 그대로)
              몸 밖으로 거의 안 나왔으면 날개 없음(세 점을 몸통에 겹친다)
  관절은 날개 하나(5점)로 줄여 저장한다: 날개가 둘이면 더 긴 쪽, 비슷하면 끝이 왼쪽인 쪽
  날개를 그렸다고 했는데 몸 밖에서 못 찾은 그림은 날개 세 점의 가중치를 0 으로 둔다(몸통 · 머리만 배운다). 눈으로 보면 날개 자리는 맞는 것과 틀린 것이 섞여 있고,
  몸통 · 머리 자리는 대체로 맞다
버리는 것: 믿을 만하지 않다고 표시된 그림(good_sample 아님), body 나 head 를 안 그린 그림, 머리가 몸 마스크 밖에 놓이는 그림

    python tools/creative_birds.py [--zip data/creative/raw_data.zip] [--name wing_cb1] [--limit 0]   → trainset/<name>/labels.json + masks/, work/creative_birds_look.jpg
    학습: python train/multi_model.py train --forms wing --synth 5000 --junk 0.35 --wings 2 --real wing_cb1 --tag w3_s1
"""

import json
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "train"))
_argv, sys.argv = sys.argv, sys.argv[:1]
import synth_wing  # noqa: E402

sys.argv = _argv
S, FIT, WIDTH = synth_wing.S, 0.72, 8


def arg(name: str, default: str) -> str:
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


def filled(strokes: list, close: int = 13) -> np.ndarray:
    """획들을 굵은 선으로 그려 틈을 메우고 닫힌 안쪽까지 (uint8 0 · 255)"""
    ink = np.zeros((S, S), np.uint8)
    for st in strokes:
        if len(st) > 1:
            cv2.polylines(ink, [np.round(st * 4).astype(np.int32)], False, 255, WIDTH, cv2.LINE_AA, shift=2)
        elif len(st) == 1:
            cv2.circle(ink, (int(st[0][0]), int(st[0][1])), WIDTH // 2, 255, -1)
    closed = cv2.morphologyEx((ink > 60).astype(np.uint8), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close, close)))
    pad = cv2.copyMakeBorder(closed, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    cv2.floodFill(pad, None, (0, 0), 2)
    return (((pad[1:-1, 1:-1] != 2) | (ink > 60)) * 255).astype(np.uint8)


def centre(m: np.ndarray) -> np.ndarray | None:
    ys, xs = np.nonzero(m)
    return np.array([xs.mean(), ys.mean()]) if len(xs) else None


def convert(rec: dict):  # noqa: ANN201
    """그림 하나 → (마스크 bool, 후보 관절 8x2) 또는 None"""
    steps = []
    for part, step in zip(rec["partsUsed"], rec["all_strokes"]):
        strokes = [np.array([s[0][:2]] + [p[2:4] for p in s], float) for s in step if len(s)]
        if strokes:
            steps.append((part, strokes))
    parts = {p for p, _ in steps}
    if "body" not in parts or "head" not in parts:
        return None
    pts = np.concatenate([s for _, ss in steps for s in ss])
    lo, hi = pts.min(0), pts.max(0)
    k = FIT * S / max(1.0, float((hi - lo).max()))
    off = S / 2 - k * (lo + hi) / 2
    steps = [(p, [s * k + off for s in ss]) for p, ss in steps]
    of = lambda *names: [s for p, ss in steps if p in names for s in ss]  # noqa: E731
    mask = filled([s for _, ss in steps for s in ss])
    body, head = centre(filled(of("body"))), centre(filled(of("head")))
    if body is None or head is None or not mask[int(head[1]), int(head[0])] or not mask[int(body[1]), int(body[0])]:
        return None
    solid = filled([s for p, ss in steps if p != "wings" for s in ss])
    wings = []
    if "wings" in parts:
        only = ((filled(of("wings")) > 127) & ~(solid > 127)).astype(np.uint8)
        n, lab, stats, _ = cv2.connectedComponentsWithStats(only, connectivity=8)
        for i in sorted(range(1, n), key=lambda i: -stats[i, cv2.CC_STAT_AREA])[:2]:
            w = synth_wing._wing_points(((lab == i) * 255).astype(np.uint8), solid)
            if w is not None:
                wings.append(w)
    wings.sort(key=lambda w: w[2][0])                      # 끝이 왼쪽인 것이 날개 1 (합성기와 같은 순서)
    if not wings:
        wings = [(body, body, body)]
    if len(wings) == 1:
        wings = wings * 2
    return mask > 127, np.array([body, head] + [p for w in wings for p in w], float), "wings" in parts


def main() -> None:
    name, limit = arg("--name", "wing_cb1"), int(arg("--limit", "0"))
    data = json.loads(zipfile.ZipFile(ROOT / arg("--zip", "data/creative/raw_data.zip")).read("raw_data_clean/creative_birds_json.txt"))
    out = ROOT / "trainset" / name
    (out / "masks").mkdir(parents=True, exist_ok=True)
    items, look, stat = [], [], {"전체": len(data), "믿을 만하지 않음": 0, "몸 · 머리 없음 또는 어긋남": 0, "날개 없음": 0, "날개 하나": 0, "날개 둘": 0}
    for i, rec in enumerate(data):
        if limit and len(items) >= limit:
            break
        if not rec.get("good_sample", True):
            stat["믿을 만하지 않음"] += 1
            continue
        got = convert(rec)
        if got is None:
            stat["몸 · 머리 없음 또는 어긋남"] += 1
            continue
        mask, pts, drew_wings = got
        none = np.allclose(pts[4], pts[0])
        two = not np.allclose(pts[2:5], pts[5:8])
        stat["날개 없음" if none else "날개 둘" if two else "날개 하나"] += 1
        fn = f"cb_{i:05d}.png"
        cv2.imwrite(str(out / "masks" / fn), mask.astype(np.uint8) * 255)
        # 날개 하나(5점)로 줄여 저장한다: 더 긴 쪽, 비슷하면 끝이 왼쪽인 쪽. 날개를 그렸다고 했는데 몸 밖에서 못 찾은 그림은
        # 「날개 없음」이 맞는지 알 수 없어(다른 단계에 섞어 그렸거나 몸 안에 그림) 날개 세 점을 학습에서 뺀다(가중치 0). 몸통 · 머리는 쓴다
        one = synth_wing.pick_one(pts)
        ww = 0.0 if (none and drew_wings) else 1.0
        items.append({"set": name, "name": fn, "how": "parts", "mask": f"masks/{fn}", "joints": np.round(one, 1).tolist(), "weights": [1.0, 1.0, ww, ww, ww]})
        if len(look) < 48:
            im = cv2.cvtColor(mask.astype(np.uint8) * 255, cv2.COLOR_GRAY2BGR)
            one = synth_wing.pick_one(pts)
            if not none:
                cv2.line(im, tuple(map(int, one[2])), tuple(map(int, one[4])), (40, 170, 245), 3, cv2.LINE_AA)
            for q, c in zip(one, ((60, 170, 0), (40, 40, 220), (255, 140, 40), (0, 200, 255), (200, 60, 200))):
                cv2.circle(im, (int(q[0]), int(q[1])), 8, c, -1)
            look.append(cv2.resize(im, (224, 224), interpolation=cv2.INTER_AREA))
    json.dump({"order": synth_wing.ORDER, "note": "Creative Birds (Ge 외, ICLR 2021) 낙서의 부위 이름에서 뽑은 날개형 정답 (tools/creative_birds.py). 사람이 확인하지 않았다. 저장소에 올리지 않는다",
               "items": items}, open(out / "labels.json", "w", encoding="utf-8"), ensure_ascii=False)
    (ROOT / "work").mkdir(exist_ok=True)
    while len(look) % 8:
        look.append(np.zeros((224, 224, 3), np.uint8))
    cv2.imwrite(str(ROOT / "work/creative_birds_look.jpg"), np.vstack([np.hstack(look[r:r + 8]) for r in range(0, len(look), 8)]), [cv2.IMWRITE_JPEG_QUALITY, 85])
    print(stat)
    print(f"{len(items)}장 → trainset/{name}/ · 눈으로 보기 work/creative_birds_look.jpg")


if __name__ == "__main__":
    main()
