"""사슬형 · 여러 다리형 모델을 공개 낙서에 돌려 눈으로 보기 (2026-11-30). 채점이 아니다(정답 표시가 아직 없다).

Quick, Draw! (Google, CC BY 4.0) 낙서를 굵은 선으로 그려 몸 마스크를 만들고, ONNX 로 나갈 때와 같은 계산
(tools/export_onnx.py 의 Export: 뒤집어 보기 평균 + 좌표 뽑기)으로 관절을 받는다.
합성 그림으로만 배운 모델이 사람이 그린 낙서에서도 되는지 보는 첫 확인.

    work/venv/Scripts/python tools/look_cr.py [--ctag c1_s1] [--rtag r1_s1] [--per 12]   → work/look_chain_<tag>.png, work/look_radial_<tag>.png
"""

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
from build_wingset import fetch  # noqa: E402
from export_onnx import load  # noqa: E402

CATS = {"chain": ["snake"], "radial": ["octopus", "star"]}


def doodle_mask(img: np.ndarray) -> np.ndarray:
    """굵은 선 낙서 → 몸 마스크: 작은 틈을 메우고 선으로 닫힌 안쪽까지"""
    ink = (img.min(axis=2) < 128).astype(np.uint8)
    closed = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)))
    pad = cv2.copyMakeBorder(closed, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    cv2.floodFill(pad, None, (0, 0), 2)
    return (pad[1:-1, 1:-1] != 2) | (ink > 0)


def find(ex, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:  # noqa: ANN001
    M = Q.base_matrix(mask)
    with torch.no_grad():
        joints, scores = ex(torch.from_numpy(Q.warp(mask, M)[None, None].astype(np.float32)))
    return Q.apply(np.linalg.inv(M), joints[0].numpy().astype(float) * Q.IN), scores[0].numpy()


def draw(form: str, cell: np.ndarray, p: np.ndarray, s: np.ndarray) -> None:
    def dot(q, c, r=10) -> None:  # noqa: ANN001
        cv2.circle(cell, (int(q[0]), int(q[1])), r, c, -1, cv2.LINE_AA)
        cv2.circle(cell, (int(q[0]), int(q[1])), r, (255, 255, 255), 2, cv2.LINE_AA)

    if form == "chain":
        for a, b in zip(p[:-1], p[1:]):
            cv2.line(cell, tuple(map(int, a)), tuple(map(int, b)), (255, 160, 40), 5, cv2.LINE_AA)
        for i, q in enumerate(p):
            dot(q, (0, 140, 255) if i == 0 else (50, 40, 210) if i == len(p) - 1 else (60, 170, 0), 12 if i in (0, len(p) - 1) else 8)
        return
    body = p[0]
    for k in range(8):
        r_, m_, t_ = p[1 + 3 * k:4 + 3 * k]
        if np.hypot(*(t_ - body)) < 0.06 * max(cell.shape[:2]):      # 몸통에 겹친 것 = 없는 다리
            continue
        for a, b in ((r_, m_), (m_, t_)):
            cv2.line(cell, tuple(map(int, a)), tuple(map(int, b)), (255, 160, 40), 5, cv2.LINE_AA)
        dot(r_, (0, 140, 255), 8)
        dot(t_, (50, 40, 210), 9)
        cv2.putText(cell, str(k + 1), (int(t_[0]) + 10, int(t_[1]) + 8), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (50, 40, 210), 3, cv2.LINE_AA)
    dot(body, (60, 170, 0), 13)


def main() -> None:
    per = Q.arg("--per", 12)
    tags = {"chain": str(Q.arg("--ctag", "c1_s1")), "radial": str(Q.arg("--rtag", "r1_s1"))}
    rng = random.Random(1130)
    for form, cats in CATS.items():
        if not (ROOT / f"models/{form}_{tags[form]}.pth").exists():
            print(f"{form}: models/{form}_{tags[form]}.pth 가 없어 건너뜀")
            continue
        ex, _ = load(form, tags[form])
        cells, low = [], 0
        for cat in cats:
            fetch(cat)
            ds = qd.load(cat, 2000)
            rng.shuffle(ds)
            for d in ds[:per]:
                img, _ = qd.render(d, "thick")
                p, s = find(ex, doodle_mask(img))
                cell = cv2.addWeighted(img, 0.55, np.full_like(img, 255), 0.45, 0)
                draw(form, cell, p, s)
                low += float(s.mean()) < 0.3
                cv2.putText(cell, f"{s.mean():.2f}", (14, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (90, 90, 90), 2, cv2.LINE_AA)
                cells.append(cv2.resize(cell, (256, 256), interpolation=cv2.INTER_AREA))
        cols = 6
        while len(cells) % cols:
            cells.append(np.full((256, 256, 3), 255, np.uint8))
        out = ROOT / f"work/look_{form}_{tags[form]}.png"
        cv2.imwrite(str(out), np.vstack([np.hstack(cells[i:i + cols]) for i in range(0, len(cells), cols)]))
        print(f"{form}: {len(cells)}장, 점수 평균이 0.3 아래(서버라면 규칙으로 돌아감) {low}장 → {out}")


if __name__ == "__main__":
    main()
