"""데이터셋에 직접 표시한 정답 → 학습 묶음 (2026-11-30). 네 발은 export_train.py.

tools/form_labeler.py --qd 로 표시한 data/label_<형태>/labels.json 을 trainset/<형태 앞 이름>_h1/ (labels.json + masks/) 로 바꾼다.
마스크는 낙서를 굵은 선으로 그려 틈을 메우고 안쪽을 채운 것(tools/look_cr.py doodle_mask, 자동 정답 묶음과 같은 방식).
여러 다리형의 다리 번호는 여기서 몸통 둘레 각도 순서로 다시 매긴다(합성기 · 서비스 규칙과 같은 순서).
들어가는 것은 Quick, Draw! (Google, CC BY 4.0) 낙서에서 만든 마스크와 관절뿐이다.

    work/venv/Scripts/python tools/export_form_train.py --form finned [--name fin_h1]
    work/venv/Scripts/python tools/export_form_train.py --form winged --with-pool        (바깥 낙서에 표시한 것도 넣어 wing_h1_ext 로. 저장소에 올리지 않는다)
    학습(집 PC): python train/multi_model.py train --forms fin --synth 5000 --junk 0.35 --real fin_h1 --tag f2_s1
"""

import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "quad_pseudo"), str(ROOT / "tools"), str(ROOT / "train")]
import qd  # noqa: E402
import synth_radial  # noqa: E402
from build_wingset import fetch  # noqa: E402
from form_labeler import FORMS, arg, heldout  # noqa: E402
from look_cr import doodle_mask  # noqa: E402


def main() -> None:
    form = arg("--form")
    if form not in FORMS:
        sys.exit(f"--form 에 형태를 준다: {', '.join(FORMS)}")
    order, prefix = FORMS[form][1], FORMS[form][2]
    name = arg("--name", f"{prefix}_h1" + ("_ext" if "--with-pool" in sys.argv else ""))      # _ext 가 붙은 묶음은 .gitignore 가 막는다
    labels = {}                                            # labels.json(내가 표시) + labels_*.json(다른 사람이 표시해 보내 준 것). 같은 그림은 labels.json 이 이긴다
    for f in sorted((ROOT / f"data/label_{form}").glob("labels_*.json")) + [ROOT / f"data/label_{form}/labels.json"]:
        if f.exists():
            labels.update(json.loads(f.read_text(encoding="utf-8")))
    out = ROOT / "trainset" / name
    (out / "masks").mkdir(parents=True, exist_ok=True)
    cache, items = {}, []
    skip, dropped = heldout(form), 0                       # 시험 세트(고치는 것 · 안 보는 것)의 낙서는 학습에 넣지 않는다
    for key, rec in labels.items():
        if not (rec.get("done") and rec.get("use") and rec.get("joints") and rec.get("cat")):
            continue
        if rec["key"] in skip:
            dropped += 1
            continue
        cat = rec["cat"]
        if cat not in cache:
            fetch(cat)
            cache[cat] = {str(d["key"]): d for d in qd.load(cat, 4000)}
        d = cache[cat].get(rec["key"])
        if d is None:
            continue
        mask = doodle_mask(qd.render(d, "thick")[0])
        pts = np.array([rec["joints"][n] for n in order], float)
        if form == "radial":
            pts = synth_radial.order_legs(pts)
        cv2.imwrite(str(out / "masks" / f"{key}.png"), mask.astype(np.uint8) * 255)
        items.append({"set": name, "name": f"{key}.png", "cat": cat, "key": rec["key"], "how": "human" if not rec.get("draft") else f"human, draft {rec['draft']}",
                      "mask": f"masks/{key}.png", "joints": np.round(pts, 1).tolist(), "weights": [1.0] * len(order)})
    n_qd = len(items)
    if "--with-pool" in sys.argv:                          # 바깥 낙서(data/pool/<형태>/<모음>)에 표시한 정답도 넣는다. 이용 조건 때문에 이 묶음은 저장소에 올리지 않는다
        for lf in sorted((ROOT / "data/pool" / form).glob("*/labels.json")):
            for fn, rec in json.loads(lf.read_text(encoding="utf-8")).items():
                if not (rec.get("done") and rec.get("use") and rec.get("joints")):
                    continue
                mask = doodle_mask(cv2.imread(str(lf.parent / fn)))
                pts = np.array([rec["joints"][n] for n in order], float)
                if form == "radial":
                    pts = synth_radial.order_legs(pts)
                key = f"pool_{lf.parent.name}_{Path(fn).stem}"
                cv2.imwrite(str(out / "masks" / f"{key}.png"), mask.astype(np.uint8) * 255)
                items.append({"set": name, "name": f"{key}.png", "pool": lf.parent.name, "how": "human" if not rec.get("draft") else f"human, draft {rec['draft']}",
                              "mask": f"masks/{key}.png", "joints": np.round(pts, 1).tolist(), "weights": [1.0] * len(order)})
        print(f"바깥 낙서 {len(items) - n_qd}장 더함")
    json.dump({"order": order, "note": "Quick, Draw! (Google, CC BY 4.0) 낙서에 사람이 표시한 정답 (tools/form_labeler.py)" + (" + 바깥 낙서(data/pool). 저장소에 올리지 않는다" if "--with-pool" in sys.argv else ""), "items": items},
              open(out / "labels.json", "w", encoding="utf-8"), ensure_ascii=False)
    print(f"{len(items)}장 → trainset/{name}/" + (f"  (시험 세트와 겹쳐 뺀 그림 {dropped}장)" if dropped else ""))


if __name__ == "__main__":
    main()
