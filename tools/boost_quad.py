"""네 발: 학습 없이 성능을 올릴 수 있는지 재기 (2026-11-30).

시험 세트(정답 있는 그림)에서, 같은 가중치로 추론 방법만 바꿔 PCK@0.2 를 견준다.
  기본     좌우 뒤집어 평균 (지금 방식)
  고르기   입력을 0 · 90 · 180 · 270도로 돌려 넣고 점수(관절 히트맵 최댓값의 평균)가 가장 높은 방향의 답
  평균     네 방향의 히트맵을 제자리로 되돌려 평균
  상한     네 방향 가운데 정답에 가장 가까운 것 (정답을 봐야 하므로 쓸 수 없는 값, 고르기가 닿을 수 있는 끝)
모델을 여럿 주면 히트맵을 평균한다(합치기). 관절별 표는 기본 방식과 규칙(auto.json)을 나란히 보여 준다.

    work/venv/Scripts/python tools/boost_quad.py v5_s1 [v5_s2 ...]      → 표, out/boost_quad_<이름들>.json
"""

import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "train"), str(ROOT / "tools")]
import quad_model as Q  # noqa: E402
from body_rule import get_mask  # noqa: E402
from score_rule import GROUPS, errors  # noqa: E402

SET = ROOT / "data/testset/quadruped"
KS = (0, 1, 2, 3)


def load(tag: str) -> Q.Net:
    sd = torch.load(Q.MODELS / f"quad_{tag}.pth", map_location=Q.DEV, weights_only=True)
    net = Q.Net(sd["out.weight"].shape[0], pretrained=False, arch="r50" if sd["up.0.weight"].shape[0] == 2048 else "r18").to(Q.DEV)
    net.load_state_dict(sd)
    return net.eval()


def heat(nets: list, x: torch.Tensor, k: int) -> torch.Tensor:
    """입력을 90도 x k 돌려 넣고, 히트맵을 제자리로 되돌린다. 모델 여럿 · 좌우 뒤집기는 평균"""
    xr = torch.rot90(x, k, dims=[2, 3])
    with torch.no_grad():
        hm = sum(n(xr) + torch.flip(n(torch.flip(xr, dims=[3])), dims=[3]) for n in nets) / (2 * len(nets))
    return torch.rot90(hm, -k, dims=[2, 3])


def main() -> None:
    tags = [a for a in sys.argv[1:] if not a.startswith("--")]
    nets = [load(t) for t in tags]
    labels = json.load(open(SET / "labels.json", encoding="utf-8"))
    order = json.load(open(Q.TRAIN / "labels.json", encoding="utf-8"))["order"]
    used = {n: r for n, r in labels.items() if r.get("use")}
    from PIL import Image
    out = {}
    for cond in ("그대로", "세워서"):
        rows = {m: {} for m in ("기본", "고르기", "평균", "상한")}
        picked = []
        for name, r in used.items():
            deg = float(r.get("rotate") or 0) if cond == "세워서" else 0.0
            mask = get_mask(SET, name, deg)
            if mask is None or not mask.any():
                continue
            w, h = Image.open(SET / name).size
            H, W = mask.shape
            co, si = math.cos(math.radians(deg)), math.sin(math.radians(deg))
            M = Q.base_matrix(mask)
            x = torch.from_numpy(Q.warp(mask, M)[None, None].astype(np.float32)).to(Q.DEV)
            hms = [heat(nets, x, k) for k in KS]
            score = [float(hm.amax(dim=(2, 3)).mean()) for hm in hms]

            def err(hm: torch.Tensor) -> dict:
                pts = Q.apply(np.linalg.inv(M), Q.decode(hm)[0].astype(float))
                pred = {k: [w / 2 + (px - W / 2) * co + (py - H / 2) * si, h / 2 - (px - W / 2) * si + (py - H / 2) * co] for k, (px, py) in zip(order, pts)}
                return errors(r["joints"], pred)

            es = [err(hm) for hm in hms]
            best = int(np.argmax(score))
            rows["기본"][name] = es[0]
            rows["고르기"][name] = es[best]
            rows["평균"][name] = err(sum(hms) / len(hms))
            rows["상한"][name] = max(es, key=lambda e: sum(v <= 0.2 for v in e.values()))
            picked.append((name, best, [round(s, 2) for s in score], [round(sum(v <= 0.2 for v in e.values()) / len(e), 2) for e in es]))
        sets = {"전체": list(rows["기본"]), "아이 그림": [n for n in rows["기본"] if n.startswith("kids_")], "공개 낙서": [n for n in rows["기본"] if n.startswith("qr_")]}
        print(f"\n[{cond}] {' + '.join(tags)}   PCK@0.2")
        out[cond] = {}
        for title, names in sets.items():
            cell = {}
            for m, rr in rows.items():
                e = [v for n in names for v in rr[n].values()]
                cell[m] = round(sum(v <= 0.2 for v in e) / max(1, len(e)), 4)
            print(f"  {title:<8} {len(names):>2}장   " + "   ".join(f"{m} {v:5.1%}" for m, v in cell.items()))
            out[cond][title] = cell
        moved = [p for p in picked if p[1] != 0]
        print(f"  고르기가 0도 말고 다른 방향을 고른 그림 {len(moved)}장")
        for name, best, sc, pk in moved:
            print(f"    {name:<14} 고른 방향 {best * 90:>3}도   점수 {sc}   방향별 PCK {pk}")
        out[cond]["picked"] = picked
        if cond == "그대로":
            rule = json.load(open(SET / "auto.json", encoding="utf-8"))
            re_ = {n: errors(used[n]["joints"], rule.get(n, {}).get("joints", {})) for n in rows["기본"]}
            print("  관절별 PCK@0.2 (기본 방식 · 규칙)  좌우 다리는 합쳐서")
            joints = {}
            for g, keys in GROUPS.items():
                for k in keys:
                    short = k.replace("right_", "").replace("left_", "")
                    a = joints.setdefault(short, [[], []])
                    a[0] += [e[k] for e in rows["기본"].values() if k in e]
                    a[1] += [e[k] for e in re_.values() if k in e]
            for k, (a, b) in joints.items():
                print(f"    {k:<10} 관절 {len(a):>3}   모델 {sum(v <= 0.2 for v in a) / max(1, len(a)):5.1%}   규칙 {sum(v <= 0.2 for v in b) / max(1, len(b)):5.1%}")
            out[cond]["joints"] = {k: [round(sum(v <= 0.2 for v in a) / max(1, len(a)), 4), round(sum(v <= 0.2 for v in b) / max(1, len(b)), 4)] for k, (a, b) in joints.items()}
    (ROOT / "out").mkdir(exist_ok=True)
    json.dump(out, open(ROOT / f"out/boost_quad_{'+'.join(tags)}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
