"""AP-10K(실제 동물 사진의 관절 정답)를 네 발 학습 그림으로 바꾸기 (2026-11-30). 사진을 배우는 것이 아니라 **몸 모양(마스크)과 관절 자리**만 빌린다.

AP-10K: 포유류 54종 사진 10,015장, 관절 17점, COCO 꼴 json. 이용 조건은 CC-BY-4.0 (저장소 README · LICENSE, 2026-11-30 확인).
  https://github.com/AlexTheBad/AP-10K   (Yu 외, NeurIPS 2021 Datasets and Benchmarks)
11/20 에는 이 자료로 학습된 가중치에서 시작해 봤고(v3 계열) 합성 그림과 겹치면 이득이 없었다. 이번에는 정답을 학습 그림으로 쓴다.

하는 일
  1. (fetch) 받아서 data/ap10k/ 에 푼다 (gdown 필요)
  2. 사진마다 Mask R-CNN(torchvision, COCO 가중치)으로 몸 영역을 뽑고, 정답 상자와 가장 많이 겹치는 것을 그 동물의 마스크로 쓴다
  3. 관절 17점 → 서비스 네 발 18점 (synth_quad.ORDER). 서비스 규칙의 약속에 맞춘다
       다리 뿌리 = 팔꿈치 · 무릎(실제 동물에서 다리가 몸에서 나오는 높이),  발 = 발,  무릎 = 뿌리와 발의 한가운데 (규칙이 그렇게 놓는다)
       다리 번호 = 몸 가운데 쪽이 right(1).  한쪽에 하나만 보이면 두 칸을 겹친다
       몸통 세 점(엉덩이 · 몸통 · 목) = 다리 뿌리와 마스크에서 계산 (tools/body_rule.py 와 같은 식)
       꼬리 = 꼬리 뿌리만 있다. 꼬리 가운데 · 끝은 가중치 0 (학습에서 뺌)
  4. 옆모습으로 서 있는 것만 남긴다: 앞 · 뒤 다리가 하나씩은 다 보이고, 발이 뿌리보다 아래, 앞뒤 다리 사이가 충분히 벌어진 것
아이 그림과는 모양이 멀다(다리가 가려지고 비스듬하다). 도움이 되는지는 시험 세트 29장으로만 판단한다.

    python tools/ap10k_set.py fetch
    python tools/ap10k_set.py build [--name quad_ap1] [--limit 0]   → trainset/<name>/labels.json + masks/, work/ap10k_look.jpg
    학습: python train/quad_model.py train --synth 5000 --junk 0.35 --extra quad_ap1 --tag v6
"""

import json
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "train")]
DATA = ROOT / "data/ap10k"
FILE_ID = "1-FNNGcdtAQRehYYkGY1y4wzFNg4iWNad"
# AP-10K 관절 번호 (0부터): 눈 둘, 코, 목, 꼬리 뿌리, 앞다리(어깨 · 팔꿈치 · 발) 왼 · 오른, 뒷다리(엉덩이 · 무릎 · 발) 왼 · 오른
NOSE, TAILROOT = 2, 4
FRONT, BACK = ((5, 6, 7), (8, 9, 10)), ((11, 12, 13), (14, 15, 16))      # (어깨 · 엉덩이, 팔꿈치 · 무릎, 발)


def fetch() -> None:
    import gdown

    DATA.mkdir(parents=True, exist_ok=True)
    z = DATA / "ap-10k.zip"
    if not z.exists():
        gdown.download(id=FILE_ID, output=str(z), quiet=False)
    with zipfile.ZipFile(z) as f:
        f.extractall(DATA)
    print("푼 곳:", DATA, [p.name for p in DATA.iterdir()])


def find(name: str) -> Path:
    hit = [p for p in DATA.rglob(name)]
    if not hit:
        sys.exit(f"{name} 을 data/ap10k 아래에서 못 찾음 (먼저 fetch)")
    return hit[0]


def to_ours(kp: np.ndarray, mask: np.ndarray):  # noqa: ANN201
    """AP-10K 17점(x, y, 보임) + 마스크 → (우리 18점, 가중치 18) 또는 None"""
    legs = {}
    for side, pairs in (("f", FRONT), ("b", BACK)):
        got = [(kp[a, :2], kp[b, :2], kp[c, :2]) for a, b, c in pairs if kp[a, 2] > 0 and kp[b, 2] > 0 and kp[c, 2] > 0]
        if not got:
            return None
        legs[side] = got
    ys, xs = np.nonzero(mask)
    bw, bh = np.ptp(xs) + 1, np.ptp(ys) + 1
    # 배 높이: 앞뒤 다리 사이에서 몸 아래 가장자리. 서비스 규칙은 다리 뿌리를 이 높이(다리가 몸에서 나오는 곳)에 놓는다.
    # AP-10K 의 팔꿈치 · 무릎은 다리 중간에 찍혀 있어 그대로 뿌리로 쓰면 너무 낮다
    lo, hi = sorted((np.mean([e[0] for _, e, _ in legs["f"]]), np.mean([e[0] for _, e, _ in legs["b"]])))
    cols = [int(c) for c in np.linspace(lo + 0.25 * (hi - lo), hi - 0.25 * (hi - lo), 9) if 0 <= int(c) < mask.shape[1] and mask[:, int(c)].any()]
    if not cols:
        return None
    belly_line = float(np.median([np.nonzero(mask[:, c])[0].max() for c in cols]))

    def root(top, mid, foot):  # noqa: ANN001, ANN202
        """어깨 → 팔꿈치 → 발 선이 배 높이를 지나는 자리"""
        for a, b in ((top, mid), (mid, foot)):
            if min(a[1], b[1]) <= belly_line <= max(a[1], b[1]) and abs(b[1] - a[1]) > 1e-6:
                t = (belly_line - a[1]) / (b[1] - a[1])
                return np.array([a[0] + t * (b[0] - a[0]), belly_line])
        return np.array([mid[0], belly_line]) if belly_line < foot[1] else None

    for side in "fb":
        new = [(root(*L), L[2]) for L in legs[side]]
        if any(r is None for r, _ in new):
            return None
        legs[side] = new
    for side in "fb":
        if any(foot[1] < top[1] + 0.08 * bh for top, foot in legs[side]):       # 발이 뿌리보다 아래여야 (누운 것 · 뛰는 것 빼기)
            return None
    fx, bx = np.mean([t[0] for t, _ in legs["f"]]), np.mean([t[0] for t, _ in legs["b"]])
    span = abs(fx - bx)
    if span < 0.25 * bw:                                                         # 앞에서 본 것 · 뒤에서 본 것
        return None
    toward = 1 if fx >= bx else -1
    if kp[NOSE, 2] > 0 and (kp[NOSE, 0] - (fx + bx) / 2) * toward < 0:           # 코가 뒷다리 쪽: 고개를 돌렸거나 정답이 이상
        return None
    belly = float(np.median([t[1] for s in "fb" for t, _ in legs[s]]))
    H, W = mask.shape
    first = float(ys.min())

    def at(x: float, up_by: float) -> list:
        col = mask[:, min(max(int(round(x)), 0), W - 1)]
        top = float(np.argmax(col)) if col.any() else first
        return [x, belly - max(belly - top, 0.0) * up_by]

    j = {"hip": at(bx + toward * span * 0.25, 0.15), "torso": at(fx, 0.55), "neck": at(fx + toward * span * 0.08, 0.65)}
    for side in "fb":
        # 몸 가운데 쪽이 right(1): 뒷다리는 머리에 가까운 것, 앞다리는 꼬리에 가까운 것
        order = sorted(legs[side], key=lambda L: L[0][0] * toward, reverse=(side == "b"))
        order = order * 2 if len(order) == 1 else order
        for name, (top, foot) in zip(("right", "left"), order):
            j[f"{name}_hip_{side}"], j[f"{name}_foot_{side}"] = list(top), list(foot)
            j[f"{name}_knee_{side}"] = [(top[0] + foot[0]) / 2, (top[1] + foot[1]) / 2]
    tail = kp[TAILROOT, 2] > 0
    for k in ("tail", "tail_mid", "tail_tip"):
        j[k] = list(kp[TAILROOT, :2]) if tail else j["hip"]
    import synth_quad

    pts = np.array([j[k] for k in synth_quad.ORDER], float)
    w = np.array([0.0 if k in ("tail_mid", "tail_tip") or (k == "tail" and not tail) else 1.0 for k in synth_quad.ORDER])
    # 마스크가 몸의 일부만 잡았으면(가려짐 · 다른 동물과 섞임) 관절이 마스크 밖에 놓인다: 그런 그림은 버린다
    k = max(3, int(0.03 * max(bw, bh)))
    near = cv2.dilate(mask.astype(np.uint8), np.ones((2 * k + 1, 2 * k + 1), np.uint8)) > 0
    use = pts[w > 0]
    xi, yi = np.clip(np.round(use[:, 0]).astype(int), 0, W - 1), np.clip(np.round(use[:, 1]).astype(int), 0, H - 1)
    if near[yi, xi].mean() < 0.9:
        return None
    return pts, w


def build() -> None:
    import torch
    import torchvision
    import quad_model as Q
    import synth_quad

    name, limit = str(Q.arg("--name", "quad_ap1")), Q.arg("--limit", 0)
    ann = json.load(open(find("ap10k-train-split1.json"), encoding="utf-8"))
    cats = {c["id"]: c["name"] for c in ann["categories"]}
    images = {im["id"]: im for im in ann["images"]}
    by_img = {}
    for a in ann["annotations"]:
        if a.get("num_keypoints", 17) >= 8 and not a.get("iscrowd", 0):
            by_img.setdefault(a["image_id"], []).append(a)
    img_dir = find(images[next(iter(by_img))]["file_name"]).parent
    net = torchvision.models.detection.maskrcnn_resnet50_fpn_v2(weights="DEFAULT").to(Q.DEV).eval()
    out = ROOT / "trainset" / name
    (out / "masks").mkdir(parents=True, exist_ok=True)
    items, look, why = [], [], {"no_mask": 0, "pose": 0}
    ids = sorted(by_img)[: limit or None]
    for n, iid in enumerate(ids):
        img = cv2.imread(str(img_dir / images[iid]["file_name"]))
        if img is None:
            continue
        x = torch.from_numpy(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)).permute(2, 0, 1).float().div(255).to(Q.DEV)
        with torch.no_grad():
            det = net([x])[0]
        boxes, masks = det["boxes"].cpu().numpy(), det["masks"]
        for a in by_img[iid]:
            bx, by, bw, bh = a["bbox"]
            g = np.array([bx, by, bx + bw, by + bh])
            best, iou_best = -1, 0.6
            for k, b in enumerate(boxes):
                iw, ih = min(g[2], b[2]) - max(g[0], b[0]), min(g[3], b[3]) - max(g[1], b[1])
                inter = max(iw, 0) * max(ih, 0)
                iou = inter / (bw * bh + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-6)
                if iou > iou_best:
                    best, iou_best = k, iou
            if best < 0:
                why["no_mask"] += 1
                continue
            mask = (masks[best, 0] > 0.5).cpu().numpy()
            if mask.sum() < 900:
                why["no_mask"] += 1
                continue
            got = to_ours(np.array(a["keypoints"], float).reshape(-1, 3), mask)
            if got is None:
                why["pose"] += 1
                continue
            pts, w = got
            fn = f"ap_{a['id']}.png"
            cv2.imwrite(str(out / "masks" / fn), mask.astype(np.uint8) * 255)
            items.append({"set": name, "name": fn, "cat": cats.get(a["category_id"], "?"), "how": "ap10k", "mask": f"../{name}/masks/{fn}",
                          "key": str(a["id"]), "joints": np.round(pts, 1).tolist(), "weights": w.tolist()})
            if len(look) < 54 and len(items) % 9 == 1:
                ys, xs = np.nonzero(mask)
                x0, x1, y0, y1 = max(xs.min() - 20, 0), xs.max() + 20, max(ys.min() - 20, 0), ys.max() + 20
                cell = cv2.cvtColor(mask.astype(np.uint8) * 255, cv2.COLOR_GRAY2BGR)
                s = max(1, int(max(x1 - x0, y1 - y0) / 60))
                for (px, py), ww, k in zip(pts, w, synth_quad.ORDER):
                    c = (160, 160, 160) if not ww else (60, 170, 0) if k in ("hip", "torso", "neck") else (50, 40, 210) if "tail" in k else (0, 140, 255)
                    cv2.circle(cell, (int(px), int(py)), 2 * s, c, -1, cv2.LINE_AA)
                look.append(cv2.resize(cell[y0:y1, x0:x1], (200, 200), interpolation=cv2.INTER_AREA))
        if n % 500 == 0:
            print(f"{n}/{len(ids)} 사진 · 채택 {len(items)}", flush=True)
    json.dump({"order": synth_quad.ORDER, "note": "AP-10K (CC-BY-4.0, https://github.com/AlexTheBad/AP-10K) 의 관절 정답을 서비스 네 발 18점으로 옮기고 Mask R-CNN 으로 몸 마스크를 뽑은 것",
               "items": items}, open(out / "labels.json", "w", encoding="utf-8"), ensure_ascii=False)
    if look:
        look += [np.full((200, 200, 3), 255, np.uint8)] * (-len(look) % 9)
        (ROOT / "work").mkdir(exist_ok=True)
        cv2.imwrite(str(ROOT / "work/ap10k_look.jpg"), np.vstack([np.hstack(look[i:i + 9]) for i in range(0, len(look), 9)]), [cv2.IMWRITE_JPEG_QUALITY, 85])
    print(f"채택 {len(items)}장 (마스크를 못 맞춘 것 {why['no_mask']}, 자세로 거른 것 {why['pose']}) → trainset/{name}/, 눈으로 보기 work/ap10k_look.jpg")


if __name__ == "__main__":
    {"fetch": fetch, "build": build}.get(sys.argv[1] if len(sys.argv) > 1 else "", lambda: sys.exit(__doc__))()
