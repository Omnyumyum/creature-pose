"""한 번도 안 본 시험 세트 만들기 (2026-12-01): Quick, Draw! (Google, CC BY 4.0) 에서 형태마다 새 낙서를 뽑는다.

왜: 지금 시험 세트(data/testset)는 틀린 그림을 보고 합성 그림 · 기준을 고치는 데 써 버렸다. 같은 그림으로 다시 잰 점수는 실제보다 좋게 나온다.
그래서 시험 세트를 둘로 나눈다.
  data/testset/<형태>   고치는 용도. 어디가 약한지 들여다보고 고친다
  data/holdout/<형태>   안 보는 용도. 그림을 들여다보지 않고, 최종 후보의 점수를 잴 때만 쓴다
둘 다 학습에 들어가면 안 된다. 그래서 두 세트의 낙서 번호를 docs/heldout_keys.json 에 적어 저장소에 올린다(번호뿐, 그림은 올리지 않는다).
표시 도구(tools/form_labeler.py --qd)와 학습 묶음 내보내기(tools/export_form_train.py)가 이 번호를 뺀다. 다른 PC 에서 표시하는 사람도 같은 번호가 빠진다.

    work/venv/Scripts/python tools/build_holdout.py [형태마다 장 수=40]   → data/holdout/<형태>/*.png, docs/heldout_keys.json
    표시: work/venv/Scripts/python tools/form_labeler.py --form finned --set holdout
"""

import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "quad_pseudo"), str(ROOT / "tools")]

import cv2  # noqa: E402
import qd  # noqa: E402
from build_wingset import fetch  # noqa: E402

CATS = {
    "finned": ["fish", "whale", "shark", "dolphin"],
    "chain": ["snake"],
    "winged": ["bird", "duck", "owl", "parrot", "butterfly", "mosquito", "bee"],
    "radial": ["octopus", "star", "spider", "crab"],
}
KEYS = ROOT / "docs/heldout_keys.json"


def keys_in(folder: Path) -> list[str]:
    return sorted(p.stem.split("_")[-1] for p in folder.glob("qd_*.png"))


def main() -> None:
    total = int(sys.argv[-1]) if sys.argv[-1].isdigit() else 40
    rng = random.Random(20261201)
    out_keys = {}
    for form, cats in CATS.items():
        test = set(keys_in(ROOT / "data/testset" / form))
        out = ROOT / "data/holdout" / form
        out.mkdir(parents=True, exist_ok=True)
        have = set(keys_in(out))
        per = -(-total // len(cats))
        for cat in cats:
            fetch(cat)
            ds = [d for d in qd.load(cat, 4000) if str(d["key"]) not in test]
            rng.shuffle(ds)
            got = sum(1 for p in out.glob(f"qd_{cat}_*.png"))
            for d in ds:
                if got >= per:
                    break
                if str(d["key"]) in have:
                    continue
                cv2.imwrite(str(out / f"qd_{cat}_{d['key']}.png"), qd.render(d, "thick")[0])
                got += 1
        out_keys[form] = {"test": sorted(test), "holdout": keys_in(out)}
        print(form, "고치는 세트", len(test), "· 안 보는 세트", len(out_keys[form]["holdout"]), flush=True)
    KEYS.write_text(json.dumps({"note": "학습에 넣으면 안 되는 Quick, Draw! 낙서 번호(key_id). test = 고치는 용도 시험 세트, holdout = 안 보는 시험 세트 (tools/build_holdout.py)",
                                "forms": out_keys}, ensure_ascii=False, indent=1), encoding="utf-8")
    print("→", KEYS)


if __name__ == "__main__":
    main()
