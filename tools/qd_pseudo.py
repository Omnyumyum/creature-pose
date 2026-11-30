"""Quick, Draw! 낙서를 네 발 학습에 더 쓰기: 모델 둘이 같은 답을 낸 그림만 자동 정답으로 (2026-11-30, 사용자: Quick, Draw 데이터셋도 활용하자).

전에(11/17) 서비스 규칙의 답을 그대로 정답으로 쓰려다 그만뒀다(거른 뒤에도 맞는 것이 48.8%). 지금은 규칙보다 나은 모델이 있다.
  1. 네 발 17종류 낙서에서 「몸 전체 옆모습」(quad_pseudo/pick_rule.py)을 통과한 그림을 굵은 선으로 그려 몸 마스크를 만든다
  2. 따로 학습한 모델 둘(기본 v4_s1 · v4_s2)에 넣는다
  3. 두 답이 관절마다 가깝고(몸 크기의 AGREE 안) 점수가 높은 그림만 남긴다. 정답은 두 답의 평균
     - 관절 18개 가운데 OK_JOINTS 개 넘게 맞아야 그림을 쓰고, 안 맞은 관절은 가중치 0 (학습에서 뺌)
  사람 정답 · 시험 세트에 이미 들어간 낙서는 뺀다.
자기 답으로 다시 배우는 것이라 틀린 버릇이 굳을 수 있다. 효과는 정답이 있는 시험 세트 29장으로만 판단한다.

    work/venv/Scripts/python tools/qd_pseudo.py [--per 400] [--a v4_s1] [--b v4_s2] [--name quad_qd1]
    → trainset/<name>/labels.json + masks/ (Quick, Draw! 유래만, Google, CC BY 4.0), work/qd_pseudo_look.jpg (고른 것 눈으로 보기)
    학습: python train/quad_model.py train --synth 5000 --junk 0.35 --extra quad_qd1 --tag v5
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
import features  # noqa: E402
import qd  # noqa: E402
import synth_quad  # noqa: E402
from build_wingset import fetch  # noqa: E402
from export_onnx import load  # noqa: E402
from look_cr import doodle_mask  # noqa: E402
from pick_rule import body_side  # noqa: E402

AGREE = 0.06       # 두 모델의 답이 이 안이면 같은 답 (마스크를 감싼 상자 긴 변 대비)
OK_JOINTS = 16     # 18개 가운데 이만큼은 같아야 그림을 쓴다
MIN_SCORE = 0.45   # 두 모델의 점수 평균이 이보다 높아야


def used_keys() -> set:
    """사람 정답 · 표시 묶음 · 시험 세트에 이미 있는 낙서"""
    keys = set()
    for f in list(ROOT.glob("data/*/auto.json")) + list(ROOT.glob("data/testset/*/auto.json")):
        keys |= {str(a.get("key")) for a in json.load(open(f, encoding="utf-8")).values() if isinstance(a, dict)}
    for it in json.load(open(ROOT / "trainset/quad_v1/labels.json", encoding="utf-8"))["items"]:
        keys.add(str(it.get("key")))
    return keys


def main() -> None:
    per, name = Q.arg("--per", 400), str(Q.arg("--name", "quad_qd1"))
    nets = [load("quad", str(Q.arg("--a", "v4_s1")))[0].to(Q.DEV), load("quad", str(Q.arg("--b", "v4_s2")))[0].to(Q.DEV)]
    out = ROOT / "trainset" / name
    (out / "masks").mkdir(parents=True, exist_ok=True)
    used, rng = used_keys(), random.Random(1130)
    items, seen, look = [], 0, []
    for cat in qd.CATS:
        fetch(cat)
        ds = qd.load(cat, 100000)
        rng.shuffle(ds)
        got = tried = 0
        for d in ds:
            if got >= per:
                break
            if str(d["key"]) in used or not body_side(features.feats(d)):
                continue
            tried += 1
            img, _ = qd.render(d, "thick")
            mask = doodle_mask(img)
            M = Q.base_matrix(mask)
            x = torch.from_numpy(Q.warp(mask, M)[None, None].astype(np.float32)).to(Q.DEV)
            with torch.no_grad():
                (ja, sa), (jb, sb) = (n(x) for n in nets)
            ja, jb, sa, sb = ja[0].cpu().numpy(), jb[0].cpu().numpy(), sa.cpu(), sb.cpu()                     # 입력 칸 기준 0 ~ 1. 입력 칸 = 마스크 상자 x 1.25
            same = np.hypot(*(ja - jb).T) * Q.PAD < AGREE
            score = float((sa.mean() + sb.mean()) / 2)
            if same.sum() < OK_JOINTS or score < MIN_SCORE:
                continue
            pts = Q.apply(np.linalg.inv(M), (ja + jb) / 2 * Q.IN)
            fn = f"qd_{cat}_{d['key']}.png"
            cv2.imwrite(str(out / "masks" / fn), mask.astype(np.uint8) * 255)
            items.append({"set": name, "name": fn, "cat": cat, "how": "pseudo", "mask": f"../{name}/masks/{fn}", "key": str(d["key"]),
                          "joints": np.round(pts, 1).tolist(), "weights": same.astype(float).tolist(), "score": round(score, 3)})
            got += 1
            if got <= 3:
                cell = cv2.addWeighted(img, 0.5, np.full_like(img, 255), 0.5, 0)
                for (px, py), ok in zip(pts, same):
                    cv2.circle(cell, (int(px), int(py)), 9, (60, 170, 0) if ok else (160, 160, 160), -1, cv2.LINE_AA)
                look.append(cv2.resize(cell, (200, 200), interpolation=cv2.INTER_AREA))
        seen += tried
        print(f"{cat}: 옆모습 통과 {tried}장 중 {got}장 채택", flush=True)
    json.dump({"order": synth_quad.ORDER, "note": "Quick, Draw! (Google, CC BY 4.0) 낙서에 모델 둘의 일치한 답을 단 자동 정답. 사람이 확인하지 않았다",
               "items": items}, open(out / "labels.json", "w", encoding="utf-8"), ensure_ascii=False)
    cols = 9
    look += [np.full((200, 200, 3), 255, np.uint8)] * (-len(look) % cols)
    cv2.imwrite(str(ROOT / "work/qd_pseudo_look.jpg"), np.vstack([np.hstack(look[i:i + cols]) for i in range(0, len(look), cols)]), [cv2.IMWRITE_JPEG_QUALITY, 85])
    print(f"모두 {len(items)}장 채택 (옆모습 통과 {seen}장 중 {len(items) / max(seen, 1):.0%}) → trainset/{name}/, 눈으로 보기 work/qd_pseudo_look.jpg")


if __name__ == "__main__":
    main()
