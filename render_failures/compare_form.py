"""날개형 · 지느러미형: 지금 서비스 규칙과 관절 모델을 실제 분석 → 렌더로 견주기 (2026-11-30). 네 발은 compare_quad.py.

같은 AI 서버 코드를 스위치만 달리해 띄우고(FORM_MODEL_WINGED · FORM_MODEL_FINNED), 같은 그림을 /analyze → /render(걷기)에 넣는다.
정답 표시가 없어 PCK 는 못 잰다. 재는 것: 관절을 어디서 얻었나(pose_source), 기본 뼈대로 떨어진 장 수, 렌더 판정(report.py 기준),
관절 · 뼈 선이 몸(그림의 진한 부분과 그 안쪽) 안에 있는 비율. 나머지는 나란히 보기 그림을 눈으로 본다.
그림: 날개형은 collect.py 의 날개 묶음, 지느러미형은 data/testset/finned(tools/build_finset.py) + animal-monster 의 물고기.
아이 그림이 섞일 수 있어 결과 그림은 out/ 에만 둔다(커밋 금지).

    work/venv/Scripts/python render_failures/compare_form.py run winged rule 8021        (model 8022 도, 지느러미형은 finned)
    work/venv/Scripts/python render_failures/compare_form.py report winged rule model    → 표 + render_failures/out/cmp_winged/sheet_*.png
    안 보는 시험 세트(data/holdout, tools/build_holdout.py)로 잴 때는 앞에 CMP_SET=holdout 을 붙인다. 결과는 out/cmp_<형태>_holdout/ 에 따로 쌓인다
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
BONES = {"winged": [("body", "head"), ("body", "wing1_root"), ("wing1_root", "wing1_mid"), ("wing1_mid", "wing1_tip"),
                    ("body", "wing2_root"), ("wing2_root", "wing2_mid"), ("wing2_mid", "wing2_tip")],
         "finned": [("head", "b1"), ("b1", "b2"), ("b2", "b3"), ("b3", "tail")],
         "chain": [("head", "b1"), ("b1", "b2"), ("b2", "b3"), ("b3", "b4"), ("b4", "b5"), ("b5", "b6"), ("b6", "tail")]}
BONES["radial"] = [(a, b) for i in range(1, 9) for a, b in (("body", f"leg{i}_root"), (f"leg{i}_root", f"leg{i}_mid"), (f"leg{i}_mid", f"leg{i}_tip"))]
SET = os.environ.get("CMP_SET", "testset")               # testset = 고치는 용도, holdout = 안 보는 용도(최종 점수만). 결과 폴더도 따로
TAG = "" if SET == "testset" else f"_{SET}"
KINDS = ["분석 실패", "기본 뼈대", "렌더 실패", "칸 가장자리 닿음", "넓이 변함", "거의 안 움직임"]


def images(form: str) -> list[Path]:
    if str(HERE) not in sys.path:
        sys.path.insert(0, str(HERE))
    import collect as C
    if SET != "testset" or form in ("finned", "chain", "radial"):      # 시험 세트 폴더에 직접 그린 그림(own_NN)도 들어 있다
        return sorted((REPO / "data" / SET / form).glob("*.png"))
    return list(C.SETS[form])


def run(form: str, name: str, port: str) -> None:
    os.environ["AI_URL"] = f"http://127.0.0.1:{port}"
    paths = images(form)
    import collect as C
    from PIL import Image

    out = HERE / "out" / f"cmp_{form}{TAG}" / name
    out.mkdir(parents=True, exist_ok=True)
    rp = out / "results.json"
    results = json.loads(rp.read_text(encoding="utf-8")) if rp.exists() else {}
    for p in paths:
        key = p.stem
        if key in results:
            continue
        res: dict = {"file": p.name, "size": list(Image.open(p).size)}
        try:
            t = time.time()
            a = C.post("/analyze", {"form": form}, {"file": (p.name, p.read_bytes())})
            res.update(analyze_s=round(time.time() - t, 1), ok=bool(a.get("success")), joints_found=a.get("joints_found"), confidence=a.get("confidence"),
                       message=a.get("message"), bbox=a.get("bbox"), pose_source=a.get("pose_source"))
            if a.get("success"):
                res["joints"] = {j["name"]: [j["x"], j["y"]] for j in a["joints"]}
                sc = [j["score"] for j in a["joints"] if j.get("score") is not None]
                res["score"] = round(sum(sc) / len(sc), 3) if sc else None
                # CMP_NO_RENDER=1 이면 분석만 받는다(관절 점수만 잴 때. 렌더는 그림에 따라 몇 분씩 걸린다)
                r = {"message": "렌더하지 않음(분석만)"} if os.environ.get("CMP_NO_RENDER") else C.post(
                    "/render", {"request_id": a["request_id"], "joints": json.dumps(a["joints"]), "motion": C.MOTION, "sprite": "true"})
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


def report(form: str, want: list[str]) -> None:
    paths = images(form)
    import cv2
    import numpy as np
    from report import flags

    out = HERE / "out" / f"cmp_{form}{TAG}"
    res = {n: json.loads((out / n / "results.json").read_text(encoding="utf-8")) for n in want if (out / n / "results.json").exists()}
    names = list(res)
    src = {p.stem: p for p in paths}
    keys = [k for k in src if all(k in res[n] for n in names)]

    def bones_of(J: dict) -> list:
        if form != "chain":
            return BONES[form]
        order = ["head"] + sorted((n for n in J if n.startswith("b")), key=lambda n: int(n[1:])) + ["tail"]
        return list(zip(order, order[1:]))

    def in_body(k: str, J: dict) -> tuple[float, float]:
        """관절 · 뼈 선 위 점이 몸(진한 부분에서 긴 변의 4% 안, 그리고 닫힌 선의 안쪽) 안에 있는 비율"""
        g = cv2.imread(str(src[k]), cv2.IMREAD_GRAYSCALE)
        r = max(3, int(0.04 * max(g.shape)))
        near = cv2.dilate((g < 200).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
        flood = cv2.copyMakeBorder(near, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
        cv2.floodFill(flood, None, (0, 0), 2)
        body = flood[1:-1, 1:-1] != 2

        def inside(p) -> bool:  # noqa: ANN001
            x, y = int(round(p[0])), int(round(p[1]))
            return 0 <= y < body.shape[0] and 0 <= x < body.shape[1] and bool(body[y, x])
        pts = [inside(p) for p in J.values()]
        line = [inside((J[a][0] + s * (J[b][0] - J[a][0]), J[a][1] + s * (J[b][1] - J[a][1]))) for a, b in bones_of(J) if a in J and b in J for s in np.linspace(0, 1, 9)]
        return (float(np.mean(pts)) if pts else 0.0), (float(np.mean(line)) if line else 0.0)

    print(f"{form} 그림 {len(keys)}장 · 서버 {names}\n")
    print(f"{'':22s}" + "".join(f"{n:>10s}" for n in names))
    print(f"{'모델이 관절을 낸 그림':16s}" + "".join(f"{sum(str(res[n][k].get('pose_source', '')).startswith('model') for k in keys):>10d}" for n in names))
    for kind in KINDS:
        print(f"{kind:20s}" + "".join(f"{sum(kind in flags(res[n][k]) for k in keys):>10d}" for n in names))
    print(f"{'위 여섯에 안 걸린 그림':16s}" + "".join(f"{sum(not [f for f in flags(res[n][k]) if f in KINDS] for k in keys):>10d}" for n in names))
    ink = {n: [in_body(k, res[n][k].get("joints") or {}) for k in keys] for n in names}
    print(f"{'관절이 몸 안':19s}" + "".join(f"{np.mean([a for a, _ in ink[n]]):>10.1%}" for n in names))
    print(f"{'뼈 선이 몸 안':19s}" + "".join(f"{np.mean([b for _, b in ink[n]]):>10.1%}" for n in names))
    # 정답이 있는 그림(tools/form_labeler.py 로 표시한 data/testset/<형태>/labels.json): PCK@0.2. 거리 / 정답 관절을 감싼 상자의 대각선
    lp = REPO / "data" / SET / form / "labels.json"
    labels = {k[:-4]: v for k, v in json.loads(lp.read_text(encoding="utf-8")).items() if v.get("use") and v.get("joints")} if lp.exists() else {}
    gk = [k for k in keys if k in labels]
    if gk and form == "radial":
        # 여러 다리형: 다리 번호는 뜻이 없으므로 정답 다리와 예측 다리를 끝 자리로 짝지은 뒤 센다. 짝 없는 정답 다리는 틀린 것
        def legs_of(J: dict) -> list:
            b = J.get("body")
            L = [[J[f"leg{i}_{part}"] for part in ("root", "mid", "tip")] for i in range(1, 9) if f"leg{i}_tip" in J]
            return [x for x in L if b and np.hypot(x[2][0] - b[0], x[2][1] - b[1]) > 2.0]
        for n in names:
            ok = tot = bok = lg = lp = same = 0
            for k in gk:
                G, J = labels[k]["joints"], res[n][k].get("joints") or {}
                xs, ys = [q[0] for q in G.values()], [q[1] for q in G.values()]
                size = float(np.hypot(max(xs) - min(xs), max(ys) - min(ys))) or 1.0
                gl, pl = legs_of(G), legs_of(J)
                bok += bool(J.get("body")) and float(np.hypot(J["body"][0] - G["body"][0], J["body"][1] - G["body"][1])) / size <= 0.2
                free = list(range(len(pl)))
                pairs = sorted(((float(np.hypot(g[2][0] - pl[j][2][0], g[2][1] - pl[j][2][1])), i, j) for i, g in enumerate(gl) for j in free))
                used_g, used_p = set(), set()
                for dist, i, j in pairs:                     # 가까운 짝부터 차례로
                    if i in used_g or j in used_p:
                        continue
                    used_g.add(i)
                    used_p.add(j)
                    ok += sum(float(np.hypot(a[0] - b[0], a[1] - b[1])) / size <= 0.2 for a, b in zip(gl[i], pl[j]))
                tot += 3 * len(gl)
                lg, lp, same = lg + len(gl), lp + len(pl), same + (len(gl) == len(pl))
            print(f"   {n}: PCK@0.2 다리 관절 {ok / max(tot, 1):.1%} · 몸통 {bok / len(gk):.1%} · 전체 {(ok + bok) / max(tot + len(gk), 1):.1%}   다리 수 정답 {lg} / 예측 {lp}, 다리 수가 같은 그림 {same}/{len(gk)}")
    elif gk:
        alias = {"wing_root": "wing1_root", "wing_mid": "wing1_mid", "wing_tip": "wing1_tip"}      # 정답은 날개 하나, 서비스는 날개 1 · 2 (같은 값)
        row = []
        for n in names:
            ok = tot = 0
            for k in gk:
                G, J = labels[k]["joints"], res[n][k].get("joints") or {}
                xs, ys = [p[0] for p in G.values()], [p[1] for p in G.values()]
                size = float(np.hypot(max(xs) - min(xs), max(ys) - min(ys))) or 1.0
                def hit(g, p) -> bool:  # noqa: ANN001
                    return bool(p) and float(np.hypot(p[0] - g[0], p[1] - g[1])) / size <= 0.2
                best = [hit(g, J.get(alias.get(jn, jn))) for jn, g in G.items()]
                # 날개를 둘 표시한 그림: 서비스의 날개 1 이 어느 쪽이든 맞은 것으로 본다(둘 중 더 잘 맞는 쪽으로 센다)
                for w in (labels[k].get("wings") or []) if form == "winged" else []:
                    alt = [hit(G[jn], J.get(jn)) for jn in ("body", "head")] + [hit(g, J.get(f"wing1_{part}")) for g, part in zip(w, ("root", "mid", "tip"))]
                    best = max(best, alt, key=sum)
                ok, tot = ok + sum(best), tot + len(best)
            row.append(ok / max(tot, 1))
        print(f"PCK@0.2 정답 있는 그림 {len(gk)}장:  " + "  ".join(f"{n} {v:.1%}" for n, v in zip(names, row)))
        if form in ("finned", "chain"):                    # 몸 가운데 선 형태: 머리 · 꼬리를 뒤바꾼 그림 수와, 뒤바뀜을 봐줬을 때의 점수
            for n in names:
                ok = tot = rev = 0
                for k in gk:
                    G, J = labels[k]["joints"], res[n][k].get("joints") or {}
                    order = [a for a, _ in bones_of(J)] + ["tail"]
                    line = (labels[k].get("state") or {}).get("line")
                    if form == "chain" and line and len(order) != len(G):      # 관절 수가 다르면 찍어 둔 선을 그 수로 다시 나눈다
                        P = np.array(line, float)
                        acc = np.r_[0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]
                        t = np.linspace(0, acc[-1], len(order))
                        G = {o: [float(np.interp(v, acc, P[:, 0])), float(np.interp(v, acc, P[:, 1]))] for o, v in zip(order, t)}
                    size = float(np.hypot(max(p[0] for p in G.values()) - min(p[0] for p in G.values()), max(p[1] for p in G.values()) - min(p[1] for p in G.values()))) or 1.0
                    e = [[float(np.hypot(J[b][0] - G[a][0], J[b][1] - G[a][1])) / size if b in J else 9.0 for a, b in zip(order, o)] for o in (order, order[::-1])]
                    rev += sum(e[1]) < sum(e[0])
                    best = min(e, key=sum)
                    ok, tot = ok + sum(v <= 0.2 for v in best), tot + len(best)
                print(f"   {n}: 머리 · 꼬리가 뒤바뀐 그림 {rev}/{len(gk)}, 뒤바뀜을 봐줬을 때 PCK@0.2 {ok / max(tot, 1):.1%}")
    else:
        print("정답 있는 그림이 없어 PCK 는 재지 않았다 (tools/form_labeler.py --form " + form + ")")
    if form == "winged":
        def folded(r: dict) -> bool:
            J = r.get("joints") or {}
            return "wing1_tip" not in J or np.hypot(J["wing1_tip"][0] - J["wing1_root"][0], J["wing1_tip"][1] - J["wing1_root"][1]) < 0.05 * max(r["size"])
        print(f"{'날개가 접힌 그림':17s}" + "".join(f"{sum(folded(res[n][k]) for k in keys):>10d}" for n in names) + "   (날개 뿌리 ~ 끝이 긴 변의 5% 미만)")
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
            for a, b in bones_of(J):
                if a in J and b in J:
                    cv2.line(c, (int(J[a][0] * f), int(J[a][1] * f)), (int(J[b][0] * f), int(J[b][1] * f)), (60, 170, 0) if "wing2" in b else (255, 160, 40), 2, cv2.LINE_AA)
            for jn, q in J.items():
                cv2.circle(c, (int(q[0] * f), int(q[1] * f)), 4, (50, 40, 210) if jn == "head" else (40, 40, 40), -1, cv2.LINE_AA)
            bad = [x for x in flags(r) if x in KINDS]
            tag = f"{n} " + ("model" if str(r.get("pose_source", "")).startswith("model") else "rule") + (f" {r['score']:.2f}" if r.get("score") else "")
            cv2.putText(c, tag, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (40, 40, 200) if bad else (70, 70, 70), 1, cv2.LINE_AA)
            mv = out / n / f"{k}_move.png"
            m = cv2.resize(cv2.imread(str(mv)), (240, 240)) if mv.exists() else np.full((240, 240, 3), 235, np.uint8)
            if bad:
                cv2.putText(m, "!" + str(len(bad)), (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (40, 40, 200), 2, cv2.LINE_AA)
            cells += [c, m, np.full((240, 6, 3), 200, np.uint8)]
        rows.append(np.hstack(cells))
    for i in range(0, len(rows), 8):
        cv2.imwrite(str(out / f"sheet_{i // 8:02d}.png"), np.vstack(rows[i:i + 8]))
    print(f"\n나란히 보기: {out}/sheet_*.png ({-(-len(rows) // 8)}장, 한 줄에 {' · '.join(names)} 순서로 [관절(머리는 빨강) | 걷기 겹쳐 보기])")


if __name__ == "__main__":
    if len(sys.argv) > 4 and sys.argv[1] == "run":
        run(sys.argv[2], sys.argv[3], sys.argv[4])
    elif len(sys.argv) > 3 and sys.argv[1] == "report":
        report(sys.argv[2], sys.argv[3:])
    else:
        sys.exit(__doc__)
