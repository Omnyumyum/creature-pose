"""형태별 시험 그림 후보 모으기 (2026-11-30): 지느러미형 · 사슬형 · 여러 다리형. 날개형은 build_wingset.py, 네 발은 build_testset.py.

  qd      Quick, Draw! (Google, CC BY 4.0) 에서 형태에 맞는 종류를 고르게, 굵은 선으로 그림
  own     직접 그린 그림 (experiments/animal-monster/drawings)
  kids    실제 아이 그림은 여기서 모으지 않는다. 있으면 data/testset/<형태>/ 에 kids_NN.png 로 넣는다(로컬만)
정답은 tools/form_labeler.py --form <형태> 로 표시한다. 그림은 data/ 아래라 커밋되지 않는다.

    work/venv/Scripts/python tools/build_formset.py [종류마다 장 수=10]   → data/testset/finned · chain · radial
"""

import random
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "quad_pseudo"), str(ROOT / "tools")]

import cv2  # noqa: E402
import qd  # noqa: E402
from build_wingset import fetch  # noqa: E402

AM = ROOT.parent / "animal-monster/drawings"
SETS = {
    "finned": (["fish", "whale", "shark", "dolphin"], ["animal_fish.png"], 1),
    "chain": (["snake"], ["snake_coil.png", "snake_line.png", "snake_s.png", "worm.png"], 3),
    "radial": (["octopus", "star", "spider", "crab"], ["monster_octopus.png", "monster_spiky.png", "monster_eyestalks.png", "monster_blob.png", "monster_2heads.png", "real_garlic.png"], 1),
}


def main() -> None:
    per = int(sys.argv[-1]) if sys.argv[-1].isdigit() else 10
    for form, (cats, own, times) in SETS.items():
        out = ROOT / "data/testset" / form
        out.mkdir(parents=True, exist_ok=True)
        rng = random.Random(1130)
        for cat in cats:
            fetch(cat)
            ds = qd.load(cat, 4000)
            rng.shuffle(ds)
            for d in ds[:per * times]:
                img, _ = qd.render(d, "thick")
                cv2.imwrite(str(out / f"qd_{cat}_{d['key']}.png"), img)
        for i, name in enumerate(own):
            if (AM / name).exists():
                shutil.copyfile(AM / name, out / f"own_{i:02d}.png")
        print(form, len(list(out.glob("*.png"))), "장 →", out, flush=True)


if __name__ == "__main__":
    main()
