"""사람이 찍은 정답으로 실제 동작을 재생해 보기 (2026-12-10). 정답 자리에서 그림이 깨지는지 눈으로 확인하는 용도.

표시 도구(tools/form_labeler.py)의 labels.json 에서 쓸 수 있는 그림을 골라, AI 서버 /analyze 로 몸 마스크를 받고
/render 에는 서버가 찾은 관절 대신 사람이 찍은 관절을 넣는다. 견줄 수 있게 서버가 찾은 관절(지금 서비스 규칙) 그대로도 한 번 더 렌더한다.
서버는 형태 모델 스위치(FORM_MODEL_*)를 끈 것을 쓴다(시험 컨테이너 ai-wf-rule, 8021). 그래야 오른쪽 칸이 규칙이다.
결과는 render_failures/out/play_<형태>_<묶음>/index.html (움직이는 그림 두 칸씩). 다시 돌리면 새로 찍은 그림만 더한다.
정답 묶음을 새로 만들 때마다 돌려서 본다. out/ 은 커밋하지 않는다: 아이 그림 · 이용 조건이 안 적힌 바깥 낙서(Creative Birds · Creatures)가
섞여 있어서다. 저장소에는 이 도구와 README 기록만 올린다.

    work/venv/Scripts/python render_failures/play_labels.py winged data/pool/winged/cb 8021 [--n 10] [--motion walk]
    work/venv/Scripts/python render_failures/play_labels.py finned data/hard/finned 8021
날개형은 정답의 날개 하나 → 서비스의 날개 1 · 2 에 같은 값, 둘을 찍었으면 하나씩. 나머지 형태는 정답의 관절 이름이 서비스와 같다.
"""
from __future__ import annotations

import base64
import io
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).parent
REPO = HERE.parent


def arg(name: str, default: str | None = None) -> str | None:
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


def winged_joints(lab: dict) -> dict:
    J = lab["joints"]
    out = {"body": J["body"], "head": J["head"]}
    one = [J["wing_root"], J["wing_mid"], J["wing_tip"]]
    wings = lab.get("wings") or []
    w1 = wings[0] if wings else one
    w2 = wings[1] if len(wings) > 1 else w1
    for n, w in (("wing1", w1), ("wing2", w2)):
        for part, p in zip(("root", "mid", "tip"), w):
            out[f"{n}_{part}"] = p
    return out


def label_joints(form: str, lab: dict) -> dict:
    if form == "winged":
        return winged_joints(lab)
    return {n: p for n, p in lab["joints"].items() if p}


def bones(form: str, names: list[str]) -> list[tuple[str, str]]:
    if form == "winged":
        return [("body", "head")] + [(x, y) for n in ("wing1", "wing2") for x, y in (("body", f"{n}_root"), (f"{n}_root", f"{n}_mid"), (f"{n}_mid", f"{n}_tip"))]
    if form == "radial":
        return [(a, b) for i in range(1, 9) for a, b in (("body", f"leg{i}_root"), (f"leg{i}_root", f"leg{i}_mid"), (f"leg{i}_mid", f"leg{i}_tip"))]
    return list(zip(names, names[1:]))                 # 지느러미형 · 사슬형: 머리에서 꼬리까지 한 줄


def main() -> None:
    form, folder, port = sys.argv[1], REPO / sys.argv[2], sys.argv[3]
    os.environ["AI_URL"] = f"http://127.0.0.1:{port}"
    sys.path.insert(0, str(HERE))
    import collect as C
    from PIL import Image, ImageDraw

    motion = arg("--motion", C.MOTION)
    labels = json.loads((folder / "labels.json").read_text(encoding="utf-8"))
    keys = [k for k, v in labels.items() if v.get("use") and v.get("done") and v.get("joints")][: int(arg("--n", "999"))]
    out = HERE / "out" / f"play_{form}_{folder.name}"
    out.mkdir(parents=True, exist_ok=True)
    rp = out / "results.json"
    results = json.loads(rp.read_text(encoding="utf-8")) if rp.exists() else {}

    def render(key: str, a: dict, joints: list, tag: str) -> dict:
        r = C.post("/render", {"request_id": a["request_id"], "joints": json.dumps(joints), "motion": motion, "sprite": "true"})
        if "sprite" not in r:
            return {"error": r.get("message")}
        fr = C.frames(Image.open(io.BytesIO(base64.b64decode(r["sprite"]))).convert("RGBA"), r["sprite_cell"], r["sprite_frames"])
        ims = []
        for f in fr:                                   # 흰 바탕에 올려 움직이는 그림으로
            im = Image.fromarray(f)
            bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
            bg.alpha_composite(im)
            ims.append(bg.convert("RGB"))
        ims[0].save(out / f"{Path(key).stem}_{tag}.webp", save_all=True, append_images=ims[1:], duration=int(1000 / (r.get("fps") or 12)), loop=0)
        return {"measure": C.measure(fr), "frames": len(fr), "keys": sorted(k for k in r if k != "sprite")}

    def still(key: str, J: dict, tag: str) -> None:     # 원본 위에 관절 · 뼈 선
        im = Image.open(folder / key).convert("RGB")
        d = ImageDraw.Draw(im)
        for a_, b_ in bones(form, list(J)):
            if a_ in J and b_ in J:
                d.line([tuple(J[a_]), tuple(J[b_])], fill=(40, 160, 255) if "wing2" not in b_ else (60, 170, 0), width=4)
        for n, p in J.items():
            d.ellipse([p[0] - 7, p[1] - 7, p[0] + 7, p[1] + 7], fill=(230, 40, 40) if n == "head" else (255, 150, 0))
        im.save(out / f"{Path(key).stem}_{tag}.png")

    for which in ("label", "server"):                  # 사람 정답을 먼저 다 돌리고, 서버 관절은 그 뒤에
        for key in keys:
            res = results.setdefault(key, {})
            if which in res:
                continue
            try:
                a = C.post("/analyze", {"form": form}, {"file": (key, (folder / key).read_bytes())})
                if not a.get("success"):
                    res[which] = {"error": "분석 실패: " + str(a.get("message"))}
                else:
                    joints = [dict(j) for j in a["joints"]]
                    if which == "label":               # 사람 정답으로 통째로 바꾼다(여러 다리형은 다리 수도 정답대로)
                        joints = [{"name": n, "x": float(p[0]), "y": float(p[1]), "score": 1.0} for n, p in label_joints(form, labels[key]).items()]
                    still(key, {j["name"]: [j["x"], j["y"]] for j in joints}, which)
                    res[which] = render(key, a, joints, which)
                    res[which]["pose_source"] = a.get("pose_source")
                    res["names"] = [j["name"] for j in joints]
            except Exception as e:  # noqa: BLE001
                res[which] = {"error": repr(e)[:200]}
            rp.write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
            print(which, key, res[which].get("error") or "ok", flush=True)
            page(out, keys, results, motion)


def page(out: Path, keys: list[str], results: dict, motion: str) -> None:
    def cell(key: str, tag: str, title: str) -> str:
        s, r = Path(key).stem, results.get(key, {}).get(tag)
        if r is None:
            return f"<td class=wait>{title}<br>아직</td>"
        if r.get("error"):
            return f"<td class=err>{title}<br>{r['error']}</td>"
        return f"<td><div class=t>{title}</div><img src='{s}_{tag}.png'><img src='{s}_{tag}.webp'></td>"

    rows = "".join(f"<tr><th>{Path(k).stem}</th>{cell(k, 'label', '내가 찍은 관절')}{cell(k, 'server', '지금 서비스 규칙이 찾은 관절')}</tr>" for k in keys)
    (out / "index.html").write_text(
        "<!doctype html><html lang=ko><meta charset=utf-8><title>정답으로 재생</title><style>"
        "body{font:14px 'Malgun Gothic',sans-serif;background:#f4f4f1;margin:16px}table{border-collapse:collapse}"
        "td,th{border:1px solid #ccc;background:#fff;padding:6px;vertical-align:top}img{width:300px;height:300px;object-fit:contain}"
        ".t{color:#555;margin-bottom:4px}.err{color:#b23}.wait{color:#aaa}</style>"
        f"<h3>사람이 찍은 관절로 재생 (동작: {motion})</h3><p>왼쪽 그림은 관절 자리(빨강 = 머리), 오른쪽이 실제 재생.</p>"
        f"<table>{rows}</table></html>", encoding="utf-8")


if __name__ == "__main__":
    main()
