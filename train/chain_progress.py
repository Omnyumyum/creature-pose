"""사슬형: 몸의 각 자리가 「머리에서 꼬리까지 몇 번째인지」를 내는 모델 (2026-11-30). 똬리 · 몸이 닿거나 겹친 그림용.

왜: 규칙(chain.py)은 뼈대 선의 가장 긴 길을 몸 가운데 선으로 본다. 몸이 서로 닿거나 감기면 뼈대가 붙어 지름길로 건너뛴다.
관절 8개를 히트맵으로 바로 내는 모델(multi_model 의 chain)도 굽은 그림에서 마디 순서가 건너뛰었다.
합성 그림은 몸을 머리부터 꼬리까지 순서를 알고 그리므로, 칸마다 그 순서(0 = 머리 끝, 1 = 꼬리 끝)를 정답으로 줄 수 있다.

  입력   몸 마스크 [1, 1, 256, 256] (quad_model 과 같은 맞춤)
  출력   순서 지도 [1, 1, 64, 64] (0 ~ 1). 몸 칸에서만 뜻이 있다
  관절   순서가 k/7 (k = 0 ~ 7) 근처인 몸 칸들의 가운데 (joints_from)
  합성   synth_chain 의 가운데 선에 감기(나선) · 크게 굽기 · 몸끼리 닿기를 더한 것. 겹치는 곳은 머리 쪽이 위
         낙서 마스크는 선으로 닫힌 칸을 모두 채우므로(몸 사이 빈 곳도), 학습 그림도 절반은 그렇게 채운다

    python train/chain_progress.py train --tag p1 [--epochs 60] [--synth 5000] [--seed 1]     → models/chainprog_<tag>.pth
    python train/chain_progress.py train --dry
    python train/chain_progress.py sheet [장 수]                                             → work/synth_coil_look.jpg (합성 그림 눈으로 보기)
    python train/chain_progress.py look --tag p1 [--dir work/cmp/chain_closed]                 → work/look_chainprog_<tag>.png (낙서 마스크에 돌려 보기)
"""

import math
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "train"))
import quad_model as Q  # noqa: E402

IN, HM, DEV, arg = Q.IN, Q.HM, Q.DEV, Q.arg
S, N, K = 448, 220, 8


def generate(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """(마스크 bool SxS, 순서 지도 float SxS: 몸 칸은 0 ~ 1, 몸 밖은 -1)"""
    u = rng.uniform
    t = np.linspace(0, 1, N)
    kind = rng.random()
    th = math.pi + math.radians(u(-180, 180)) + u(0.0, 0.8) * np.sin(2 * math.pi * u(0.6, 2.6) * t + u(0, 6.28))
    if kind < 0.45:                                        # 감긴 몸: 한쪽으로 계속 돈다 (안으로 감기거나 밖으로 풀리거나)
        turns = u(0.8, 2.6) * (1 if rng.random() < 0.5 else -1)
        th = th + 2 * math.pi * turns * t ** u(0.6, 1.8)
    elif kind < 0.8:                                       # 크게 굽은 몸: S · U · 지그재그
        th = th + u(0.9, 1.9) * np.sin(2 * math.pi * u(0.8, 2.2) * t + u(0, 6.28)) + u(-2.5, 2.5) * (t - 0.5)
    p = np.cumsum(np.c_[np.cos(th), np.sin(th)], axis=0)
    lo, hi = p.min(axis=0), p.max(axis=0)
    p = (p - (lo + hi) / 2) * (S * u(0.6, 0.82) / max(hi - lo)) + [S / 2 + u(-12, 12), S / 2 + u(-12, 12)]
    length = float(np.hypot(*np.diff(p, axis=0).T).sum())
    r = np.full(N, length * u(0.012, 0.04))
    r *= np.interp(t, [0, u(0.35, 0.85), 1], [1, 1, u(0.15, 0.9)])
    r *= 1 + u(0.1, 0.9) * np.exp(-((t - u(0.02, 0.06)) / u(0.03, 0.06)) ** 2)
    r = np.maximum(r, 1.5)
    prog = np.full((S, S), -1.0, np.float32)
    for i in range(N - 1, -1, -1):                         # 꼬리부터 그려 머리 쪽이 위에 온다
        cv2.circle(prog, (int(round(p[i, 0])), int(round(p[i, 1]))), int(round(r[i])), float(t[i]), -1)
    mask = prog >= 0
    if rng.random() < 0.15:                                # 속이 빈 선 그림
        k = int(u(3, 6))
        inner = cv2.erode(mask.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1)))
        mask = mask & ~(inner > 0)
        prog[~mask] = -1
    if rng.random() < 0.5:                                 # 선으로 닫힌 칸 채우기 (낙서 마스크처럼). 채운 칸은 몸이 아니라 정답이 없다
        flood = cv2.copyMakeBorder(mask.astype(np.uint8), 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
        cv2.floodFill(flood, np.zeros((S + 4, S + 4), np.uint8), (0, 0), 1)
        mask = mask | (flood[1:-1, 1:-1] == 0)
    return mask, prog


def sample(rng_np: np.random.Generator, rng: random.Random | None):  # noqa: ANN201
    for _ in range(5):
        mask, prog = generate(rng_np)
        if mask.any():
            break
    M = Q.base_matrix(mask)
    if rng:
        M = Q.jitter_matrix(rng) @ M
    m = Q.warp(mask, M)
    known = cv2.warpAffine((prog >= 0).astype(np.float32), M[:2], (IN, IN), flags=cv2.INTER_NEAREST)
    value = cv2.warpAffine(np.maximum(prog, 0), M[:2], (IN, IN), flags=cv2.INTER_NEAREST)
    if rng:
        m = Q.roughen(m, rng)
    w = cv2.resize(known, (HM, HM), interpolation=cv2.INTER_AREA)
    y = cv2.resize(value * known, (HM, HM), interpolation=cv2.INTER_AREA) / np.maximum(w, 1e-6)
    return torch.from_numpy(m[None].astype(np.float32)), torch.from_numpy(y[None].astype(np.float32)), torch.from_numpy((w > 0.3)[None].astype(np.float32))


class Synth(torch.utils.data.Dataset):
    def __init__(self, n: int, seed: int | None = None) -> None:
        self.n, self.seed, self.rng, self.np_rng = n, seed, None, None

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, i: int):  # noqa: ANN204
        if self.seed is not None:
            return sample(np.random.default_rng(self.seed + i), None)
        if self.rng is None:
            self.np_rng = np.random.default_rng()
            self.rng = random.Random(int(self.np_rng.integers(1 << 30)))
        return sample(self.np_rng, self.rng)


def joints_from(prog: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """순서 지도(256 x 256) + 몸 마스크 → 관절 8x2 (입력 칸 좌표). 순서가 k/7 근처인 몸 칸들 가운데 가장 큰 덩어리의 한가운데"""
    ys, xs = np.nonzero(mask)
    v = prog[ys, xs]
    out = np.zeros((K, 2))
    for k in range(K):
        t = k / (K - 1)
        t = min(max(t, v.min() + 0.02), v.max() - 0.02)    # 양 끝은 지도에 있는 가장 앞 · 가장 뒤로
        near = np.abs(v - t) < 0.04
        if near.sum() < 3:
            near = np.abs(v - t) <= np.sort(np.abs(v - t))[min(len(v) - 1, 8)]
        band = np.zeros(mask.shape, np.uint8)
        band[ys[near], xs[near]] = 1
        n, lab, st, cen = cv2.connectedComponentsWithStats(band)
        big = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
        cy, cx = np.nonzero(lab == big)
        c = np.array([cx.mean(), cy.mean()])
        j = int(np.argmin(np.hypot(cx - c[0], cy - c[1])))  # 덩어리 안의 점으로 (굽은 띠의 가운데가 몸 밖일 수 있다)
        out[k] = (cx[j], cy[j])
    return out


def predict(net: Q.Net, mask: np.ndarray) -> np.ndarray:
    """마스크(원래 크기) → 관절 8x2 (마스크 좌표)"""
    M = Q.base_matrix(mask)
    m = Q.warp(mask, M)
    with torch.no_grad():
        y = torch.sigmoid(net(torch.from_numpy(m[None, None].astype(np.float32)).to(DEV)))[0, 0].cpu().numpy()
    prog = cv2.resize(y, (IN, IN), interpolation=cv2.INTER_LINEAR)
    return Q.apply(np.linalg.inv(M), joints_from(prog, m > 0))


def train() -> None:
    dry = "--dry" in sys.argv
    tag, epochs = arg("--tag", "dry" if dry else "p1"), 1 if dry else arg("--epochs", 60)
    synth, lr, seed = (8 if dry else arg("--synth", 5000)), arg("--lr", 1e-3), arg("--seed", 0)
    workers = 0 if dry else arg("--workers", 6 if DEV == "cuda" else 0)
    torch.manual_seed(seed)
    dl = torch.utils.data.DataLoader(Synth(synth), batch_size=4 if dry else 64, shuffle=True, drop_last=True, num_workers=workers, persistent_workers=bool(workers))
    val = torch.utils.data.DataLoader(Synth(8 if dry else 300, seed=20261130), batch_size=32)
    net = Q.Net(1).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * len(dl), pct_start=0.1)
    (ROOT / "models").mkdir(exist_ok=True)
    best = 9.0
    print(f"합성 에폭마다 {synth}장 · 확인 {len(val.dataset)}장 · 장치 {DEV}", flush=True)
    for ep in range(epochs):
        net.train()
        t0, tot = time.time(), 0.0
        for x, y, w in dl:
            x, y, w = x.to(DEV), y.to(DEV), w.to(DEV)
            loss = ((torch.sigmoid(net(x)) - y).abs() * w).sum() / w.sum().clamp(min=1)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += float(loss.detach())
        net.eval()
        err = n = 0.0
        with torch.no_grad():
            for x, y, w in val:
                x, y, w = x.to(DEV), y.to(DEV), w.to(DEV)
                err += float(((torch.sigmoid(net(x)) - y).abs() * w).sum())
                n += float(w.sum())
        e = err / max(n, 1)
        print(f"에폭 {ep + 1:>3}  loss {tot / len(dl):.4f}  확인 순서 오차 {e:.4f}  {time.time() - t0:.0f}초", flush=True)
        if e <= best:
            best = e
            torch.save(net.state_dict(), ROOT / f"models/chainprog_{tag}.pth")
    print(f"저장: models/chainprog_{tag}.pth (확인 순서 오차 {best:.4f})")


def load(tag: str) -> Q.Net:
    net = Q.Net(1, pretrained=False)
    net.load_state_dict(torch.load(ROOT / f"models/chainprog_{tag}.pth", map_location="cpu"))
    return net.to(DEV).eval()


def paint(cell: np.ndarray, p: np.ndarray) -> None:
    for a, b in zip(p[:-1], p[1:]):
        cv2.line(cell, tuple(map(int, a)), tuple(map(int, b)), (255, 160, 40), 4, cv2.LINE_AA)
    for i, q in enumerate(p):
        cv2.circle(cell, tuple(map(int, q)), 10 if i in (0, K - 1) else 6, (0, 140, 255) if i == 0 else (50, 40, 210) if i == K - 1 else (60, 170, 0), -1, cv2.LINE_AA)


def sheet() -> None:
    count = int(sys.argv[2]) if len(sys.argv) > 2 else 24
    rng = np.random.default_rng(1130)
    cells = []
    for _ in range(count):
        mask, prog = generate(rng)
        im = cv2.applyColorMap((np.clip(prog, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
        im[prog < 0] = (255, 255, 255) if True else 0
        im[mask & (prog < 0)] = (200, 200, 200)
        paint(im, joints_from(np.where(prog >= 0, prog, 0), prog >= 0))
        cells.append(cv2.resize(im, (300, 300), interpolation=cv2.INTER_AREA))
    out = ROOT / "work/synth_coil_look.jpg"
    cv2.imwrite(str(out), np.vstack([np.hstack(cells[i:i + 6]) for i in range(0, count, 6)]), [cv2.IMWRITE_JPEG_QUALITY, 85])
    print(out)


def look() -> None:
    tag = str(arg("--tag", "p1"))
    folder = ROOT / str(arg("--dir", "work/cmp/chain_closed"))
    net = load(tag)
    cells = []
    for f in sorted(folder.glob("*_mask.png"))[: arg("--n", 60)]:
        mask = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE) > 127
        src = ROOT / "work/cmp/chain" / f.name.replace("_mask", "")
        img = cv2.imread(str(src)) if src.exists() else cv2.cvtColor((~mask).astype(np.uint8) * 255, cv2.COLOR_GRAY2BGR)
        cell = cv2.addWeighted(img, 0.5, np.full_like(img, 255), 0.5, 0)
        paint(cell, predict(net, mask))
        cells.append(cv2.resize(cell, (224, 224), interpolation=cv2.INTER_AREA))
    while len(cells) % 10:
        cells.append(np.full((224, 224, 3), 255, np.uint8))
    out = ROOT / f"work/look_chainprog_{tag}.png"
    cv2.imwrite(str(out), np.vstack([np.hstack(cells[i:i + 10]) for i in range(0, len(cells), 10)]))
    print(out)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    {"train": train, "sheet": sheet, "look": look}.get(cmd, lambda: sys.exit(__doc__))()
