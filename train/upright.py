"""네 발: 그림이 어느 쪽으로 누웠는지 맞히는 작은 모델 (2026-11-30).

관절 모델은 세운 그림에서 84.4%, 받은 그대로는 77.6% 다. 방향만 맞히면 86.1% 까지 간다(tools/boost_quad.py 의 「상한」).
관절 모델의 점수 · 몸 안 여부 · 두 모델의 일치로는 방향을 못 골랐다. 돌리기를 넓혀 학습하는 것도 안 됐다(11/20, ±180도).
그래서 방향만 따로 맞힌다: 몸 마스크 → 0 · 90 · 180 · 270도 가운데 하나(ResNet-18 분류).
  학습 그림  세운 그림(합성 + 사람 정답 + 자동 정답 묶음)을 관절 모델과 같은 늘리기로 흔든 뒤 90도 x k 돌린다. 정답은 k
  쓰는 법    k 를 맞혀 거꾸로 돌린 뒤 관절 모델에 넣고, 나온 관절을 다시 돌려 놓는다. 확신(확률)이 낮으면 돌리지 않는다

    python train/upright.py train --tag u1 --synth 4000 --junk 0.35 [--extra quad_qd1] [--seed 1]     (집 PC)
    python train/upright.py test --tag u1 [--pose v5_s1]                                              (시험 세트가 있는 노트북)
"""

import json
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torchvision

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "train"), str(ROOT / "tools")]
import quad_model as Q  # noqa: E402


class Net(nn.Module):
    def __init__(self, pretrained: bool = True) -> None:
        super().__init__()
        try:
            self.r = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.DEFAULT if pretrained else None)
        except Exception as e:  # noqa: BLE001
            print("ImageNet 가중치를 못 받아 처음부터 학습:", str(e)[:80])
            self.r = torchvision.models.resnet18(weights=None)
        self.r.fc = nn.Linear(512, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.r(x.repeat(1, 3, 1, 1) * 2 - 1)


class Turned(torch.utils.data.Dataset):
    """세운 그림 묶음(Q.Synth · Q.Data 꼴)을 감싸, 90도 x k 돌린 입력과 k 를 낸다"""

    def __init__(self, base, train: bool) -> None:  # noqa: ANN001
        self.base, self.train = base, train

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, i: int):  # noqa: ANN204
        x = self.base[i][0]
        k = random.randrange(4) if self.train else i % 4
        return torch.rot90(x, k, dims=[1, 2]), k


class Masks(Q.Data):
    """Q.Data 와 같지만 마스크를 다른 묶음 폴더에서도 읽는다"""

    def __init__(self, folder: Path, items: list, train: bool, repeat: int = 1) -> None:
        self.items, self.train, self.repeat, self.rng = items, train, repeat, None
        self.masks = [np.array(cv2.imread(str(folder / it["mask"]), cv2.IMREAD_GRAYSCALE)) > 127 for it in items]


def probs(net: Net, x: torch.Tensor) -> np.ndarray:
    """입력 (1, 1, IN, IN) → 방향 넷의 확률. 좌우로 뒤집어 한 번 더 본다(뒤집으면 90 · 270도가 서로 바뀐다)"""
    with torch.no_grad():
        a = torch.softmax(net(x), 1)[0]
        b = torch.softmax(net(torch.flip(x, dims=[3])), 1)[0][[0, 3, 2, 1]]
    return ((a + b) / 2).cpu().numpy()


def train() -> None:
    tag, epochs, synth, seed = str(Q.arg("--tag", "u1")), Q.arg("--epochs", 30), Q.arg("--synth", 4000), Q.arg("--seed", 0)
    extra = str(Q.arg("--extra", ""))
    items = json.load(open(Q.TRAIN / "labels.json", encoding="utf-8"))["items"]
    random.Random(1117).shuffle(items)                    # 관절 모델과 같은 나누기
    n_val = max(8, round(len(items) * 0.15))
    val, tr = items[:n_val], items[n_val:]
    ex = json.load(open(ROOT / "trainset" / extra / "labels.json", encoding="utf-8"))["items"] if extra else []
    torch.manual_seed(seed)
    random.seed(seed)
    parts = [Masks(Q.TRAIN, tr, True, max(1, round(960 / len(tr)))), Q.Synth(synth)] + ([Masks(ROOT / "trainset" / extra, ex, True)] if ex else [])
    workers = Q.arg("--workers", 6 if Q.DEV == "cuda" else 0)
    dl = torch.utils.data.DataLoader(Turned(torch.utils.data.ConcatDataset(parts), True), batch_size=64, shuffle=True, drop_last=True,
                                     num_workers=workers, persistent_workers=bool(workers))
    dv = torch.utils.data.DataLoader(Turned(Masks(Q.TRAIN, val, False, 4), False), batch_size=32)
    print(f"학습 {len(tr)}장 + 합성 에폭마다 {synth}장" + (f" + 자동 정답 {len(ex)}장({extra})" if ex else "") + f" · 확인 {len(val)}장 x 4방향 · 장치 {Q.DEV}", flush=True)
    net = Net().to(Q.DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=epochs * len(dl), pct_start=0.1)
    loss_fn, best, log = nn.CrossEntropyLoss(label_smoothing=0.05), -1.0, []
    Q.MODELS.mkdir(parents=True, exist_ok=True)
    for ep in range(epochs):
        net.train()
        t0, tot = time.time(), 0.0
        for x, k in dl:
            loss = loss_fn(net(x.to(Q.DEV)), k.to(Q.DEV))
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += float(loss.detach())
        net.eval()
        ok = n = 0
        with torch.no_grad():
            for x, k in dv:
                ok += int((net(x.to(Q.DEV)).argmax(1).cpu() == k).sum())
                n += len(k)
        acc = ok / max(1, n)
        log.append({"epoch": ep + 1, "loss": round(tot / len(dl), 4), "val_acc": round(acc, 4)})
        print(f"에폭 {ep + 1:>3}  loss {tot / len(dl):.3f}  확인 정확도 {acc:.1%}  {time.time() - t0:.0f}초", flush=True)
        if acc >= best:
            best = acc
            torch.save(net.state_dict(), Q.MODELS / f"upright_{tag}.pth")
    (ROOT / "out").mkdir(exist_ok=True)
    json.dump({"tag": tag, "seed": seed, "synth_per_epoch": synth, "extra": extra, "junk": Q.JUNK, "epochs": epochs, "best_val_acc": round(best, 4), "log": log},
              open(ROOT / f"out/upright_{tag}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)


def test() -> None:
    """시험 세트(받은 그대로): 방향 정확도 + 방향을 세운 뒤 관절 모델에 넣은 PCK@0.2. 방향 모델을 여럿 주면 확률을 평균한다"""
    from body_rule import get_mask
    from boost_quad import SET, heat, load
    from PIL import Image
    from score_rule import errors

    tags, pose = str(Q.arg("--tag", "u1")).split(","), str(Q.arg("--pose", "v5_s1")).split(",")
    ups = []
    for t in tags:
        u = Net(pretrained=False).to(Q.DEV)
        u.load_state_dict(torch.load(Q.MODELS / f"upright_{t}.pth", map_location=Q.DEV, weights_only=True))
        ups.append(u.eval())
    nets = [load(t) for t in pose]
    labels = json.load(open(SET / "labels.json", encoding="utf-8"))
    order = json.load(open(Q.TRAIN / "labels.json", encoding="utf-8"))["order"]
    used = {n: r for n, r in labels.items() if r.get("use")}
    rec = {}
    for name, r in used.items():
        mask = get_mask(SET, name, 0.0)
        if mask is None or not mask.any():
            continue
        w, h = Image.open(SET / name).size
        H, W = mask.shape
        M = Q.base_matrix(mask)
        x = torch.from_numpy(Q.warp(mask, M)[None, None].astype(np.float32)).to(Q.DEV)
        p = np.mean([probs(u, x) for u in ups], axis=0)
        es = []
        for k in range(4):                                  # k = 그림이 세운 것에서 90도 x k 돌아가 있다고 보고 거꾸로 돌려 넣는다
            pts = Q.apply(np.linalg.inv(M), Q.decode(heat(nets, x, (-k) % 4))[0].astype(float))
            es.append(errors(r["joints"], {j: [w / 2 + (px - W / 2), h / 2 + (py - H / 2)] for j, (px, py) in zip(order, pts)}))
        rec[name] = {"p": p, "true": int(round(float(r.get("rotate") or 0) / 90)) % 4, "e": es}
    names = list(rec)
    groups = {"전체": names, "아이 그림": [n for n in names if n.startswith("kids_")], "공개 낙서": [n for n in names if n.startswith("qr_")]}

    def pck(pick) -> str:  # noqa: ANN001
        out = []
        for g, ns in groups.items():
            e = [v for n in ns for v in rec[n]["e"][pick(rec[n])].values()]
            out.append(f"{g} {sum(v <= 0.2 for v in e) / max(1, len(e)):5.1%}")
        return "   ".join(out)

    print(f"방향 모델 {tags} · 관절 모델 {pose} · 그림 {len(names)}장 (받은 그대로, PCK@0.2)")
    print(f"  돌리지 않음            {pck(lambda d: 0)}")
    print(f"  정답 방향(사람이 알려 줌)  {pck(lambda d: d['true'])}")
    for th in (0.0, 0.5, 0.7, 0.9):
        def pick(d: dict, th: float = th) -> int:
            k = int(np.argmax(d["p"]))
            return k if d["p"][k] >= th else 0
        right = sum(pick(rec[n]) == rec[n]["true"] for n in names)
        print(f"  방향 모델, 확신 {th:.1f} 이상만  {pck(pick)}   방향 맞힘 {right}/{len(names)}")
    print("  방향이 틀렸거나 돌린 그림 (확률은 0 · 90 · 180 · 270도 순서)")
    for n in names:
        d = rec[n]
        k = int(np.argmax(d["p"]))
        if k != d["true"] or k != 0:
            print(f"    {n:<14} 정답 {d['true'] * 90:>3}도  모델 {k * 90:>3}도  확률 {[round(float(v), 2) for v in d['p']]}  방향별 PCK {[round(sum(v <= 0.2 for v in e.values()) / len(e), 2) for e in d['e']]}")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "train":
        train()
    else:
        test()
