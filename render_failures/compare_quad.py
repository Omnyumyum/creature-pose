"""네 발: 지금 서비스 규칙과 관절 모델을 실제 분석 → 렌더로 견주기 (2026-11-30).

같은 AI 서버 코드(drawtale-ai 브랜치 feat/quad-form-model)를 스위치만 달리해 셋 띄우고, 같은 그림을 /analyze → /render(걷기)에 넣는다.
  rule  스위치 끔 (지금 서비스 방식)          v4 · v5  FORM_MODEL_QUADRUPED=quadruped_v4 · quadruped_v5 (ONNX)
잰 것: 관절을 어디서 얻었나(pose_source), 기본 뼈대로 떨어진 장 수, 렌더 판정(report.py 의 기준 그대로), 정답이 있는 그림의 PCK@0.2.
그림은 collect.py 의 네 발 묶음(시험 세트 + animal-monster 그림). 아이 그림이 섞여 있어 결과 그림은 out/ 에만 둔다(커밋 금지).

    work/venv/Scripts/python render_failures/compare_quad.py run rule 8011      (v4 8012, v5 8013 도)
    work/venv/Scripts/python render_failures/compare_quad.py report            → 표 + render_failures/out/cmp_quad/sheet_*.png
"""
from __future__ import annotations

import base64
import io
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).parent
REPO = HERE.parent
OUT = HERE / "out" / "cmp_quad"
NAMES = ["rule", "v4", "v5"]


def run(name: str, port: str) -> None:
    os.environ["AI_URL"] = f"http://127.0.0.1:{port}"
    sys.path.insert(0, str(HERE))
    import collect as C
    from PIL import Image

    out = OUT / name
    out.mkdir(parents=True, exist_ok=True)
    rp = out / "results.json"
    results = json.loads(rp.read_text(encoding="utf-8")) if rp.exists() else {}
    for p in C.SETS["quadruped"]:
        key = p.stem
        if key in results:
            continue
        res: dict = {"file": p.name, "size": list(Image.open(p).size)}
        try:
            t = time.time()
            a = C.post("/analyze", {"form": "quadruped"}, {"file": (p.name, p.read_bytes())})
            res.update(analyze_s=round(time.time() - t, 1), ok=bool(a.get("success")), joints_found=a.get("joints_found"), confidence=a.get("confidence"),
                       message=a.get("message"), bbox=a.get("bbox"), pose_source=a.get("pose_source"))
            if a.get("success"):
                res["joints"] = {j["name"]: [j["x"], j["y"]] for j in a["joints"]}
                sc = [j["score"] for j in a["joints"] if j.get("score") is not None]
                res["score"] = round(sum(sc) / len(sc), 3) if sc else None
                r = C.post("/render", {"request_id": a["request_id"], "joints": json.dumps(a["joints"]), "motion": C.MOTION, "sprite": "true"})
                if "sprite" in r:
                    fr = C.frames(Image.open(io.BytesIO(base64.b64decode(r["sprite"]))).convert("RGBA"), r["sprite_cell"], r["sprite_frames"])
                    res["render"] = C.measure(fr)
                    C.overlay(fr).save(out / f"{key}_move.png")
                else:
                    res["render_error"] = r.get("message")
        except Exception as e:  # noqa: BLE001
            res.update(ok=False, message=repr(e)[:160])
        results[key] = res
        rp.write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
        print(name, key, res.get("pose_source"), res.get("joints_found"), flush=True)


def report() -> None:
    sys.path[:0] = [str(HERE), str(REPO / "tools")]
    import cv2
    import numpy as np
    import collect as C
    from report import flags
    from score_rule import errors

    want = sys.argv[2:] or NAMES                          # report rule v4 v5 v4m v5m 처럼 견줄 서버를 고를 수 있다
    res = {n: json.loads((OUT / n / "results.json").read_text(encoding="utf-8")) for n in want if (OUT / n / "results.json").exists()}
    names = list(res)
    labels = json.load(open(REPO / "data/testset/quadruped/labels.json", encoding="utf-8"))
    keys = [p.stem for p in C.SETS["quadruped"] if all(p.stem in res[n] for n in names)]
    print(f"그림 {len(keys)}장 · 서버 {names}\n")
    kinds = ["분석 실패", "기본 뼈대", "렌더 실패", "칸 가장자리 닿음", "넓이 변함", "거의 안 움직임"]
    print(f"{'':22s}" + "".join(f"{n:>10s}" for n in names))
    print(f"{'모델이 관절을 낸 그림':16s}" + "".join(f"{sum(str(res[n][k].get('pose_source', '')).startswith('model') for k in keys):>10d}" for n in names))
    for kind in kinds:
        print(f"{kind:20s}" + "".join(f"{sum(kind in flags(res[n][k]) for k in keys):>10d}" for n in names))
    clean = {n: sum(not [f for f in flags(res[n][k]) if f in kinds] for k in keys) for n in names}
    print(f"{'위 여섯에 안 걸린 그림':16s}" + "".join(f"{clean[n]:>10d}" for n in names))
    # 정답이 있는 그림: 받은 그대로 PCK@0.2 (tools/score_rule.py 의 거리 · 다리 번호 바꿔 보기 그대로)
    print()
    for group, pick in (("정답 있는 그림 전체", lambda k: True), ("아이 그림", lambda k: k.startswith("kids")), ("공개 낙서 사진", lambda k: k.startswith("qr")),
                        ("직접 그린 것 · 합성", lambda k: not k.startswith(("kids", "qr")))):
        gk = [k for k in keys if labels.get(k + ".png", {}).get("use") and pick(k)]
        if not gk:
            continue
        row = []
        for n in names:
            ok = tot = 0
            for k in gk:
                e = errors(labels[k + ".png"]["joints"], res[n][k].get("joints") or {})
                ok, tot = ok + sum(v <= 0.2 for v in e.values()), tot + len(e)
            row.append(ok / max(tot, 1))
        print(f"PCK@0.2 {group} {len(gk)}장:  " + "  ".join(f"{n} {v:.1%}" for n, v in zip(names, row)))
    # 나란히 보기: 그림마다 서버별로 (관절 얹은 원본 | 걷기 겹쳐 보기)
    src = {p.stem: p for p in C.SETS["quadruped"]}
    rows = []
    for k in keys:
        cells = []
        for n in names:
            r = res[n][k]
            img = cv2.imread(str(src[k]))
            f = 240 / max(img.shape[:2])
            c = np.full((240, 240, 3), 255, np.uint8)
            small = cv2.resize(img, None, fx=f, fy=f)
            c[:small.shape[0], :small.shape[1]] = cv2.addWeighted(small, 0.6, np.full_like(small, 255), 0.4, 0)
            J = r.get("joints") or {}
            for a, b in (("hip", "torso"), ("torso", "neck"), ("hip", "tail"), ("tail", "tail_mid"), ("tail_mid", "tail_tip")) + tuple(
                    (f"{s}_{x}_{fb}", f"{s}_{y}_{fb}") for s in ("right", "left") for fb in "fb" for x, y in (("hip", "knee"), ("knee", "foot"))):
                if a in J and b in J:
                    cv2.line(c, (int(J[a][0] * f), int(J[a][1] * f)), (int(J[b][0] * f), int(J[b][1] * f)),
                             (255, 160, 40) if "_f" in a else (60, 170, 0) if "_b" in a else (50, 40, 210), 2, cv2.LINE_AA)
            for q in J.values():
                cv2.circle(c, (int(q[0] * f), int(q[1] * f)), 3, (40, 40, 40), -1, cv2.LINE_AA)
            bad = [x for x in flags(r) if x in kinds]
            tag = f"{n} " + ("model" if str(r.get("pose_source", "")).startswith("model") else "rule") + (f" {r['score']:.2f}" if r.get("score") else "")
            cv2.putText(c, tag, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (40, 40, 200) if bad else (70, 70, 70), 1, cv2.LINE_AA)
            mv = OUT / n / f"{k}_move.png"
            m = cv2.resize(cv2.imread(str(mv)), (240, 240)) if mv.exists() else np.full((240, 240, 3), 235, np.uint8)
            if bad:
                cv2.putText(m, "!" + str(len(bad)), (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (40, 40, 200), 2, cv2.LINE_AA)
            cells += [c, m, np.full((240, 6, 3), 200, np.uint8)]
        rows.append(np.hstack(cells))
    for i in range(0, len(rows), 8):
        cv2.imwrite(str(OUT / f"sheet_{i // 8:02d}.png"), np.vstack(rows[i:i + 8]))
    print(f"\n나란히 보기: {OUT}/sheet_*.png ({-(-len(rows) // 8)}장, 한 줄에 {' · '.join(names)} 순서로 [관절 | 걷기 겹쳐 보기])")


if __name__ == "__main__":
    if len(sys.argv) > 3 and sys.argv[1] == "run":
        run(sys.argv[2], sys.argv[3])
    elif len(sys.argv) > 1 and sys.argv[1] == "report":
        report()
    else:
        sys.exit(__doc__)
