"""Quick, Draw! 낙서를 여러 다리형 학습에 쓰기: 합친 방식의 답을 자동 정답으로 (2026-11-30).

여러 다리형 모델은 합성 그림만으로 배웠다. 낙서에서 다리 끝은 잘 찾지만 다리 안 마디가 엉켜, 끝은 모델 · 다리 안은 규칙의 뼈대 따라가기로 합쳤다
(tools/radial_hybrid.py). 그 합친 답을 사람이 그린 모양의 학습 정답으로 되먹인다.
  1. 문어 · 별 낙서를 굵은 선으로 그려 몸 마스크를 만든다
  2. 따로 학습한 모델 둘(기본 r1_s1 · r1_s2)의 다리 끝이 수도 같고 자리도 가까운(몸 크기의 AGREE 안) 그림만 남긴다
  3. 두 답의 평균 끝에서 뼈대를 따라가 뿌리 · 가운데를 놓는다. 다리가 빠지거나, 다리 선이 몸 밖을 지나면 버린다
정답이 없는 자기 되먹임이라, 효과는 같은 낙서 300장의 규칙 · 모델 · 합침 비교(tools/compare_rule.py)로 본다. 그 300장은 여기서 뺀다.

    python tools/qd_pseudo_radial.py [--per 1500] [--a r1_s1] [--b r1_s2] [--name radial_qd1]   → trainset/<name>/labels.json + masks/
    학습: python train/multi_model.py train --forms radial --synth 5000 --junk 0.35 --real radial_qd1 --tag r2
"""

import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "train"), str(ROOT / "quad_pseudo"), str(ROOT / "tools")]
import quad_model as Q  # noqa: E402
import qd  # noqa: E402
import synth_radial  # noqa: E402
from build_wingset import fetch  # noqa: E402
from compare_rule import legs_of, on_body  # noqa: E402
from export_onnx import load  # noqa: E402
from look_cr import doodle_mask  # noqa: E402
from radial_hybrid import trace  # noqa: E402

AGREE, MIN_SCORE, MIN_LINES = 0.08, 0.3, 0.95
CATS = ["octopus", "star"]


def held_out() -> set:
    """비교에 쓰는 낙서 300장(tools/compare_rule.py prep 과 같은 고르기)의 key"""
    rng, keys = random.Random(1130), set()
    for cat in ["snake"] + CATS:                           # prep 이 뱀 → 문어 → 별 순서로 같은 난수를 쓴다
        fetch(cat)
        ds = qd.load(cat, 4000)
        rng.shuffle(ds)
        n = 0
        for d in ds:
            img, _ = qd.render(d, "thick")
            if doodle_mask(img).sum() < 400:
                continue
            keys.add(str(d["key"]))
            n += 1
            if n >= 150:
                break
    return keys


def main() -> None:
    per, name = Q.arg("--per", 1500), str(Q.arg("--name", "radial_qd1"))
    nets = [load("radial", str(Q.arg("--a", "r1_s1")))[0].to(Q.DEV), load("radial", str(Q.arg("--b", "r1_s2")))[0].to(Q.DEV)]
    out = ROOT / "trainset" / name
    (out / "masks").mkdir(parents=True, exist_ok=True)
    skip, rng, items = held_out(), random.Random(20261130), []
    t = np.linspace(0, 1, 9)[:, None]
    for cat in CATS:
        ds = qd.load(cat, 100000)
        rng.shuffle(ds)
        got = tried = 0
        for d in ds:
            if got >= per:
                break
            if str(d["key"]) in skip:
                continue
            img, _ = qd.render(d, "thick")
            mask = doodle_mask(img)
            if mask.sum() < 400:
                continue
            tried += 1
            M = Q.base_matrix(mask)
            x = torch.from_numpy(Q.warp(mask, M)[None, None].astype(np.float32)).to(Q.DEV)
            with torch.no_grad():
                (ja, sa), (jb, sb) = (n(x) for n in nets)
            if float((sa.mean() + sb.mean()) / 2) < MIN_SCORE:
                continue
            inv = np.linalg.inv(M)
            pa, pb = (Q.apply(inv, j[0].cpu().numpy().astype(float) * Q.IN) for j in (ja, jb))
            size = max(mask.shape)
            ta, tb = legs_of(pa, size)[:, 2], legs_of(pb, size)[:, 2]
            if len(ta) != len(tb) or len(ta) < 3:
                continue
            ys, xs = np.nonzero(mask)
            side = max(np.ptp(xs), np.ptp(ys), 1)
            dist = np.hypot(ta[:, None, 0] - tb[None, :, 0], ta[:, None, 1] - tb[None, :, 1])
            match = dist.argmin(axis=1)
            if len(set(match.tolist())) != len(ta) or dist.min(axis=1).max() > AGREE * side:
                continue
            tips = (ta + tb[match]) / 2
            pts = trace(mask, [tuple(p) for p in tips])
            legs = legs_of(pts, size)
            if len(legs) != len(tips):
                continue
            along = [np.r_[L[0] + t * (L[1] - L[0]), L[1] + t * (L[2] - L[1])] for L in legs]
            if float(np.mean([on_body(mask, a).mean() for a in along])) < MIN_LINES:
                continue
            fn = f"qd_{cat}_{d['key']}.png"
            cv2.imwrite(str(out / "masks" / fn), mask.astype(np.uint8) * 255)
            items.append({"set": name, "name": fn, "cat": cat, "how": "pseudo", "mask": f"masks/{fn}", "key": str(d["key"]),
                          "joints": np.round(pts, 1).tolist(), "weights": [1.0] * len(pts), "legs": int(len(legs))})
            got += 1
        print(f"{cat}: {tried}장 중 {got}장 채택", flush=True)
    json.dump({"order": synth_radial.ORDER, "note": "Quick, Draw! (Google, CC BY 4.0) 낙서에 합친 방식(끝은 모델 둘의 일치한 답, 다리 안은 뼈대 따라가기)의 답을 단 자동 정답. 사람이 확인하지 않았다",
               "items": items}, open(out / "labels.json", "w", encoding="utf-8"), ensure_ascii=False)
    print(f"모두 {len(items)}장 채택 → trainset/{name}/")


if __name__ == "__main__":
    main()
