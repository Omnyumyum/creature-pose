"""사슬형: 관절 수를 8 · 16 · 24 로 바꿔 학습한 모델을 사람 정답으로 견주기 (2026-12-01).

꼬인 그림일수록 관절 8개를 이은 선이 몸에서 벗어난다(정답 선으로 재면 34장 가운데 9장이 몸 길이의 4% 넘게).
관절을 늘리면 선은 잘 맞지만 이웃 관절이 히트맵에서 붙어, 모델이 구분하지 못할 수 있다. 그것을 잰다.
서비스는 관절 8개라 서버를 거치지 않고 잰다. 몸 마스크는 그림에서 바탕과 다른 곳을 잡아 틈을 메우고 안쪽을 채운 것.
정답은 표시할 때 찍은 몸 가운데 선(data/testset/chain/labels.json 의 state.line)이라 관절 수와 상관없이 쓴다.

재는 것 (모두 머리 · 꼬리 뒤바뀜은 봐준다. 길이는 정답 선의 길이로 나눈다)
  관절이 선에서 벗어남   예측 관절에서 정답 선까지의 거리. 몸을 따라 앞뒤로 미끄러진 것은 세지 않는다 (움직임에 영향이 없다)
  선이 몸에서 벗어남     정답 선 위의 점에서 「예측 관절을 이은 선」까지의 가장 먼 거리. 관절 수가 모자라 못 따라간 것 + 모델이 틀린 것
  순서가 엇갈린 그림     예측 관절을 정답 선에 내려 본 자리가 머리에서 꼬리로 차례대로가 아닌 그림 (선이 접힌다)
  PCK@0.2               같은 수로 나눈 정답 관절과의 거리(몸을 감싼 상자의 대각선 기준). 관절이 촘촘할수록 미끄러짐에 엄격해져 불리하다

    work/venv/Scripts/python tools/chain_joints.py c1_s1 c16_s1 c24_s1 ...      (models/chain_<이름>.pth, 관절 수는 가중치에서 읽는다)
"""

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "train"), str(ROOT / "tools")]
_argv, sys.argv = sys.argv, sys.argv[:1]
import quad_model as Q  # noqa: E402

sys.argv = _argv
SET = ROOT / "data" / (sys.argv[sys.argv.index("--set") + 1] if "--set" in sys.argv else "testset") / "chain"


def body_mask(img: np.ndarray) -> np.ndarray:
    """바탕(가장자리 색)과 다른 곳 → 틈을 메우고 닫힌 안쪽을 채운다"""
    edge = np.r_[img[0], img[-1], img[:, 0], img[:, -1]].astype(float)
    bg = np.median(edge, axis=0)
    ink = (np.abs(img.astype(float) - bg).max(axis=2) > 45).astype(np.uint8)
    k = max(5, int(0.025 * max(img.shape[:2])) | 1)
    closed = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    pad = cv2.copyMakeBorder(closed, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    cv2.floodFill(pad, None, (0, 0), 2)
    return (pad[1:-1, 1:-1] != 2) | (ink > 0)


def resample(L, n: int) -> np.ndarray:  # noqa: ANN001
    L = np.array(L, float)
    acc = np.r_[0, np.cumsum(np.hypot(*np.diff(L, axis=0).T))]
    t = np.linspace(0, acc[-1], n)
    return np.c_[np.interp(t, acc, L[:, 0]), np.interp(t, acc, L[:, 1])]


def project(P: np.ndarray, Q_: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """점들 P → 꺾은선 Q_ 까지의 거리와, 가장 가까운 자리의 선 위 위치(0 ~ 길이)"""
    a, b = Q_[:-1], Q_[1:]
    ab = b - a
    seg = np.hypot(*ab.T)
    start = np.r_[0, np.cumsum(seg)][:-1]
    dist, pos = [], []
    for p in P:
        t = np.clip(((p - a) * ab).sum(1) / np.maximum(seg ** 2, 1e-9), 0, 1)
        d = np.hypot(*(a + t[:, None] * ab - p).T)
        i = int(np.argmin(d))
        dist.append(d[i])
        pos.append(start[i] + t[i] * seg[i])
    return np.array(dist), np.array(pos)


def main() -> None:
    tags = [a for a in sys.argv[1:] if not a.startswith("--") and a not in ("testset", "holdout")]
    labels = json.loads((SET / "labels.json").read_text(encoding="utf-8"))
    items = [(n, r["state"]["line"]) for n, r in labels.items() if r.get("use") and r.get("done")]
    print(f"그림 {len(items)}장 ({SET.parent.name})")
    print(f"{'모델':10s} {'관절':>4s}  {'관절이 선에서 벗어남':>18s}  {'선이 몸에서 벗어남(가운데 · 가장 나쁨)':>30s}  {'4% 넘는 그림':>10s}  {'순서 엇갈림':>8s}  {'뒤바뀜':>6s}  {'PCK@0.2':>8s}  {'정답 선으로만 쟀을 때':>16s}")
    for tag in tags:
        sd = torch.load(Q.MODELS / f"chain_{tag}.pth", map_location=Q.DEV, weights_only=True)
        n = sd["out.weight"].shape[0]
        net = Q.Net(n, pretrained=False).to(Q.DEV)
        net.load_state_dict(sd)
        net.eval()
        off, far, cross, rev, hit, ideal = [], [], 0, 0, [], []
        for name, line in items:
            mask = body_mask(cv2.imread(str(SET / name)))
            pts = Q.predict(net, mask)
            dense = resample(line, 300)
            length = float(np.hypot(*np.diff(dense, axis=0).T).sum())
            gt = resample(line, n)
            size = float(np.hypot(*(gt.max(0) - gt.min(0)))) or 1.0
            e = [np.hypot(*(p - gt).T) / size for p in (pts, pts[::-1])]
            back = e[1].sum() < e[0].sum()
            rev += back
            use = pts[::-1] if back else pts
            hit.append(float((min(e, key=np.sum) <= 0.2).mean()))
            d, pos = project(use, dense)
            off.append(float(d.mean()) / length)
            cross += bool((np.diff(pos) < -0.02 * length).any())
            far.append(float(project(dense, use)[0].max()) / length)
            ideal.append(float(project(dense, gt)[0].max()) / length)
        far = np.array(far)
        print(f"{tag:10s} {n:>4d}  {np.mean(off):>17.1%}  {np.median(far):>14.1%} · {far.max():>6.1%}{'':>8s}  {int((far > 0.04).sum()):>9d}장  {cross:>7d}장  {rev:>5d}장  {np.mean(hit):>8.1%}  {np.median(ideal):>8.1%} · {np.max(ideal):.1%}")


if __name__ == "__main__":
    main()
