"""서비스 규칙(chain.py · radial.py)을 AI 서버 컨테이너 안에서 그대로 부른다 (2026-11-30). compare_rule.py 가 쓴다.

컨테이너 안에서 도는 파일이라 ai_server 를 바로 읽는다. 마스크는 밖에서 만든 것을 그대로 받는다
(모델과 같은 마스크에서 관절 찾기만 견주려고. 서비스의 그림 오려내기 cut_out 은 거치지 않는다).

    python rule_in_container.py /tmp/cmp      → /tmp/cmp/rule.json
"""

import json
import sys
from pathlib import Path

import cv2

from ai_server import chain, forms, radial

root = Path(sys.argv[1])
names = [j["name"] for j in forms.get("chain")["joints"]]
out = {}
for form in ("chain", "radial"):
    for f in sorted((root / form).glob("*_mask.png")):
        key = f.name[:-9]
        mask = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE) > 127
        img = cv2.imread(str(root / form / f"{key}.png"))
        try:
            if form == "chain":
                j, found = chain.find_joints(mask, img, names, False, None)
                order = names
            else:
                j, found = radial.find_joints(mask)
                order = radial.NAMES
            out[f"{form}/{key}"] = {"found": bool(found), "joints": [[float(j[n][0]), float(j[n][1])] for n in order]}
        except Exception as e:  # noqa: BLE001
            out[f"{form}/{key}"] = {"found": False, "joints": None, "error": repr(e)[:120]}
json.dump(out, open(root / "rule.json", "w"))
print(len(out), "rows")
