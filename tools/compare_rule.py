"""사슬형 · 여러 다리형: 지금 서비스 규칙과 학습한 모델을 같은 낙서에 돌려 견주기 (2026-11-30). 정답 표시 없이 재는 것.

정답이 없으므로 「맞았다」를 재지 못한다. 대신 두 쪽에 똑같이 적용되는 것만 잰다.
  되돌아감      규칙: 관절을 못 찾아 기본 뼈대(found=False).  모델: 점수 평균이 0.3 아래(서버라면 규칙으로 돌아감)
  사슬형        몸 안 = 관절 8개 가운데 몸(마스크) 위에 놓인 비율
                덮음 = 관절을 이은 선이 몸을 얼마나 따라가나 (몸 칸 가운데 그 선에서 몸 굵기 안쪽에 있는 비율)
  여러 다리형   다리 수 = 몸통에서 떨어진 다리 끝의 수,  끝이 몸 안 = 그 다리 끝이 몸(마스크) 위에 놓인 비율
그리고 같은 그림을 나란히 놓은 그림(왼쪽 규칙 · 오른쪽 모델)을 눈으로 본다. 머리 쪽이 맞는지는 눈으로만 알 수 있다.

그림: Quick, Draw! (Google, CC BY 4.0) 뱀 · 문어 · 별. 굵은 선으로 그려 몸 마스크를 만든다(tools/look_cr.py 와 같은 식).
규칙은 로컬 AI 서버 컨테이너 안에서 서비스 코드 그대로 부른다(tools/rule_in_container.py). 두 쪽 모두 같은 마스크를 받는다.

    work/venv/Scripts/python tools/compare_rule.py prep [--per 150]          → work/cmp/ 에 그림과 마스크
    docker cp work/cmp <AI 컨테이너>:/tmp/cmp  →  컨테이너에서 python rule_in_container.py /tmp/cmp  →  rule.json 을 work/cmp/ 로
    work/venv/Scripts/python tools/compare_rule.py report --ctag c1_s1 --rtag r1_s1   → 표 + work/cmp_chain_<tag>.png · work/cmp_radial_<tag>.png · out/compare_rule.json
"""

import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "train"), str(ROOT / "quad_pseudo"), str(ROOT / "tools")]
import quad_model as Q  # noqa: E402

CMP = ROOT / "work/cmp"
CATS = {"chain": ["snake"], "radial": ["octopus", "star"]}
MIN_SCORE = 0.3


def prep() -> None:
    import qd
    from build_wingset import fetch
    from look_cr import doodle_mask

    per = Q.arg("--per", 150)
    rng = random.Random(1130)
    for form, cats in CATS.items():
        (CMP / form).mkdir(parents=True, exist_ok=True)
        for cat in cats:
            fetch(cat)
            ds = qd.load(cat, 4000)
            rng.shuffle(ds)
            n = 0
            for d in ds:
                img, _ = qd.render(d, "thick")
                mask = doodle_mask(img)
                if mask.sum() < 400:
                    continue
                cv2.imwrite(str(CMP / form / f"{cat}_{d['key']}.png"), img)
                cv2.imwrite(str(CMP / form / f"{cat}_{d['key']}_mask.png"), mask.astype(np.uint8) * 255)
                n += 1
                if n >= per:
                    break
            print(form, cat, n, "장")


def on_body(mask: np.ndarray, p: np.ndarray) -> np.ndarray:
    """점마다 몸 위(조금 넉넉히)에 있나"""
    k = max(3, int(0.02 * max(mask.shape)))
    near = cv2.dilate(mask.astype(np.uint8), np.ones((2 * k + 1, 2 * k + 1), np.uint8)) > 0
    x = np.clip(np.round(p[:, 0]).astype(int), 0, mask.shape[1] - 1)
    y = np.clip(np.round(p[:, 1]).astype(int), 0, mask.shape[0] - 1)
    inside = (p[:, 0] >= 0) & (p[:, 0] < mask.shape[1]) & (p[:, 1] >= 0) & (p[:, 1] < mask.shape[0])
    return near[y, x] & inside


def cover(mask: np.ndarray, p: np.ndarray) -> float:
    """관절을 이은 선이 몸을 따라가는 정도: 몸 칸 가운데, 선에서 「몸에서 가장 굵은 곳의 반 굵기 x 1.5」 안에 있는 비율"""
    line = np.zeros(mask.shape, np.uint8)
    cv2.polylines(line, [np.round(p).astype(np.int32)], False, 1, 1)
    far = cv2.distanceTransform(1 - line, cv2.DIST_L2, 5)
    half = float(cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5).max())
    return float((far[mask] <= 1.5 * half + 2).mean())


def legs_of(p: np.ndarray, size: int) -> np.ndarray:
    """(다리 수, 3, 2): 끝이 몸통에서 떨어진 다리만"""
    legs = p[1:].reshape(-1, 3, 2)
    return legs[np.hypot(*(legs[:, 2] - p[0]).T) > 0.06 * size]


def measure(form: str, mask: np.ndarray, p: np.ndarray) -> dict:
    if form == "chain":
        return {"in_body": float(on_body(mask, p).mean()), "cover": cover(mask, p)}
    legs = legs_of(p, max(mask.shape))
    # 다리 선이 몸 안: 뿌리 → 가운데 → 끝을 이은 선 위의 점이 몸(마스크) 위에 놓인 비율. 다른 다리와 엉키면 선이 몸 밖을 가로질러 낮아진다
    t = np.linspace(0, 1, 9)[:, None]
    along = [np.r_[L[0] + t * (L[1] - L[0]), L[1] + t * (L[2] - L[1])] for L in legs]
    return {"legs": int(len(legs)), "tips_in": float(on_body(mask, legs[:, 2]).mean()) if len(legs) else None,
            "lines_in": float(np.mean([on_body(mask, a).mean() for a in along])) if len(legs) else None}


def draw(form: str, img: np.ndarray, p: np.ndarray, note: str, bad: bool) -> np.ndarray:
    from look_cr import draw as draw_joints

    cell = cv2.addWeighted(img, 0.55, np.full_like(img, 255), 0.45, 0)
    draw_joints(form, cell, p, np.ones(len(p)))
    cv2.putText(cell, note, (14, 42), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (40, 40, 200) if bad else (90, 90, 90), 3, cv2.LINE_AA)
    return cv2.resize(cell, (224, 224), interpolation=cv2.INTER_AREA)


def report() -> None:
    import torch
    from export_onnx import load

    tags = {"chain": str(Q.arg("--ctag", "c1_s1")), "radial": str(Q.arg("--rtag", "r1_s1"))}
    rule = json.load(open(CMP / "rule.json"))
    hyb = json.load(open(CMP / "hybrid.json")) if (CMP / "hybrid.json").exists() else {}      # 합친 방식 (rule_in_container.py)
    result, tips = {}, {}
    for form, cats in CATS.items():
        ex, path = load(form, tags[form])
        rows, cells = [], []
        for f in sorted((CMP / form).glob("*_mask.png")):
            key = f.name[:-9]
            mask = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE) > 127
            M = Q.base_matrix(mask)
            with torch.no_grad():
                joints, scores = ex(torch.from_numpy(Q.warp(mask, M)[None, None].astype(np.float32)))
            mp = Q.apply(np.linalg.inv(M), joints[0].numpy().astype(float) * Q.IN)
            score = float(scores[0].mean())
            r = rule[f"{form}/{key}"]
            rp = np.array(r["joints"], float) if r["joints"] else None
            row = {"key": key, "cat": key.split("_")[0], "rule_fallback": not r["found"], "model_fallback": score < MIN_SCORE, "model_score": round(score, 3),
                   "rule": measure(form, mask, rp) if rp is not None else None, "model": measure(form, mask, mp)}
            hp = np.array(hyb[f"{form}/{key}"], float) if hyb.get(f"{form}/{key}") else None
            row["hybrid"] = measure(form, mask, hp) if hp is not None else None
            if form == "radial":
                tips[key] = [[float(x), float(y)] for x, y in legs_of(mp, max(mask.shape))[:, 2]]
            rows.append(row)
            if len(cells) < 60 and len([c for c in rows if c["cat"] == row["cat"]]) <= 60 // len(cats):
                img = cv2.imread(str(CMP / form / f"{key}.png"))
                left = draw(form, img, rp, "rule" + (" X" if row["rule_fallback"] else ""), row["rule_fallback"])
                right = draw(form, img, mp, f"model {score:.2f}", row["model_fallback"])
                third = [draw(form, img, hp, "model + rule", False)] if hp is not None else []
                cells.append(np.hstack([left, right, *third, np.full((224, 8, 3), 200, np.uint8)]))
        cols = 3 if hyb and form == "radial" else 4
        blank = np.full_like(cells[0], 255)
        cells += [blank] * (-len(cells) % cols)
        sheet = ROOT / f"work/cmp_{form}_{tags[form]}.png"
        cv2.imwrite(str(sheet), np.vstack([np.hstack(cells[i:i + cols]) for i in range(0, len(cells), cols)]))
        result[form] = {"weights": path.name, "rows": rows}
        print(f"\n[{form}] 모델 {path.name} · {len(rows)}장 · 나란히 보기 {sheet.name}")
        for cat in cats + (["전체"] if len(cats) > 1 else []):
            rs = [r for r in rows if cat == "전체" or r["cat"] == cat]

            def avg(side: str, k: str) -> float:
                v = [r[side][k] for r in rs if r[side] and r[side][k] is not None]
                return float(np.mean(v)) if v else float("nan")

            rf, mf = sum(r["rule_fallback"] for r in rs), sum(r["model_fallback"] for r in rs)
            print(f"  {cat} {len(rs)}장")
            print(f"    되돌아감        규칙 {rf}장 ({rf / len(rs):.1%})   모델 {mf}장 ({mf / len(rs):.1%})")
            if form == "chain":
                print(f"    관절이 몸 안    규칙 {avg('rule', 'in_body'):.1%}   모델 {avg('model', 'in_body'):.1%}")
                print(f"    몸을 덮음       규칙 {avg('rule', 'cover'):.1%}   모델 {avg('model', 'cover'):.1%}")
                ok_r = sum(not r["rule_fallback"] and r["rule"]["cover"] >= 0.9 for r in rs)
                ok_m = sum(not r["model_fallback"] and r["model"]["cover"] >= 0.9 for r in rs)
                print(f"    몸을 90% 넘게 따라간 그림(되돌아간 것 빼고)   규칙 {ok_r}장   모델 {ok_m}장")
            else:
                print(f"    다리 수 평균    규칙 {avg('rule', 'legs'):.2f}   모델 {avg('model', 'legs'):.2f}")
                print(f"    다리 끝이 몸 안  규칙 {avg('rule', 'tips_in'):.1%}   모델 {avg('model', 'tips_in'):.1%}")
                print(f"    다리 선이 몸 안  규칙 {avg('rule', 'lines_in'):.1%}   모델 {avg('model', 'lines_in'):.1%}")
                if any(r["hybrid"] for r in rs):
                    few = sum(r["hybrid"]["legs"] < 3 for r in rs if r["hybrid"])
                    print(f"    합친 방식(끝은 모델, 다리 안은 규칙)  다리 수 평균 {avg('hybrid', 'legs'):.2f} · 다리 선이 몸 안 {avg('hybrid', 'lines_in'):.1%} · 다리 셋 미만 {few}장")
                for side, name in (("rule", "규칙"), ("model", "모델"), ("hybrid", "합침")):
                    if not any(r[side] for r in rs):
                        continue
                    hist = np.bincount([r[side]["legs"] for r in rs if r[side]], minlength=9)
                    print(f"    다리 수 나눔 {name}  " + "  ".join(f"{i}개 {n}" for i, n in enumerate(hist)))
    json.dump({"radial_tips": tips}, open(CMP / "model.json", "w"))                           # 합친 방식이 쓸 모델의 다리 끝
    (ROOT / "out").mkdir(exist_ok=True)
    json.dump(result, open(ROOT / "out/compare_rule.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "prep":
        prep()
    elif cmd == "report":
        report()
    else:
        sys.exit(__doc__)
