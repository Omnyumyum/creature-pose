"""지느러미형 시험 그림 후보 모으기 (2026-11-30): Quick, Draw! (Google, CC BY 4.0) 의 물고기 · 고래 · 상어 · 돌고래를 굵은 선으로 그려 data/testset/finned/ 로.
정답 표시는 아직 없다. 규칙과 모델을 실제 분석 → 렌더로 견줄 때 넣는 그림이다(render_failures/compare_form.py). 그림은 data/ 아래라 커밋되지 않는다.

    work/venv/Scripts/python tools/build_finset.py [종류마다 장 수=10]
"""

import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "quad_pseudo"), str(ROOT / "tools")]

import cv2  # noqa: E402
import qd  # noqa: E402
from build_wingset import fetch  # noqa: E402

OUT = ROOT / "data/testset/finned"
CATS = ["fish", "whale", "shark", "dolphin"]


def main() -> None:
    per = int(sys.argv[-1]) if sys.argv[-1].isdigit() else 10
    OUT.mkdir(parents=True, exist_ok=True)
    rng = random.Random(1130)
    for cat in CATS:
        fetch(cat)
        ds = qd.load(cat, 4000)
        rng.shuffle(ds)
        for d in ds[:per]:
            img, _ = qd.render(d, "thick")
            cv2.imwrite(str(OUT / f"qd_{cat}_{d['key']}.png"), img)
        print(cat, per, flush=True)


if __name__ == "__main__":
    main()
