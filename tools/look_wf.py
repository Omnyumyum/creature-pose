"""날개형 · 지느러미형 모델을 공개 낙서에 돌려 눈으로 보기 (2026-11-27). 채점이 아니다(정답 표시가 아직 없다).

Quick, Draw! (Google, CC BY 4.0) 낙서를 굵은 선으로 그려 몸 마스크를 만들고, 서버의 형태 모델 실행부
(drawtale-ai runtime/ai_server/form_model.py)를 그대로 거쳐 관절을 받는다. ONNX 로 바꾸기 전이라
실행부 자리에 PyTorch 가중치를 끼운다(TorchRunner). 그래서 전처리 · 이름 맞춤 · 좌표 되돌리기는 서버 코드 그대로 지난다.

    work/venv/Scripts/python tools/look_wf.py [--tag wf_cpu] [--per 4]   → work/look_wing_<tag>.png, work/look_fin_<tag>.png, work/look_wf_<tag>.json
"""

import json
import os
import random
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
AI = ROOT.parent.parent / "drawtale-ai-git/runtime"
sys.path[:0] = [str(ROOT / "train"), str(ROOT / "quad_pseudo"), str(ROOT / "tools"), str(AI)]
_argv, sys.argv = sys.argv, sys.argv[:1]
import quad_model as Q  # noqa: E402
import qd  # noqa: E402
import synth_fin  # noqa: E402
import synth_wing  # noqa: E402
from build_wingset import fetch  # noqa: E402
from ai_server import form_model as FM  # noqa: E402

sys.argv = _argv
SETS = {"winged": ("wing", synth_wing.ORDER, ["bird", "duck", "owl", "parrot", "butterfly", "bee"]),
        "finned": ("fin", synth_fin.ORDER, ["fish", "whale", "shark", "dolphin"])}
BONES = {"winged": [("body", "head"), ("body", "wing1_root"), ("wing1_root", "wing1_mid"), ("wing1_mid", "wing1_tip")],
         "finned": [("head", "b1"), ("b1", "b2"), ("b2", "b3"), ("b3", "tail")]}
COLOR = {"head": (0, 140, 255), "body": (60, 170, 0), "tail": (50, 40, 210)}


class TorchRunner:
    """form_model.Runner 와 같은 꼴(joints · size · pad · run). ONNX 대신 PyTorch 가중치로. 히트맵 → 좌표, 좌우 뒤집기 평균을 안에서 한다"""

    def __init__(self, name: str, weights: Path, joints: list[str]) -> None:
        sd = torch.load(weights, map_location="cpu", weights_only=True)
        self.net = Q.Net(len(joints), pretrained=False, arch="r18")
        self.net.load_state_dict(sd)
        self.net.eval()
        self.name, self.joints, self.size, self.pad = name, joints, Q.IN, Q.PAD

    def run(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        t = torch.from_numpy(x)
        with torch.no_grad():
            hm = (self.net(t) + torch.flip(self.net(torch.flip(t, dims=[3])), dims=[3])) / 2
        pts = Q.decode(hm)[0]
        return ((pts + 0.5) / self.size).astype(np.float32), hm.reshape(hm.shape[1], -1).max(1).values.clamp(0, 1).numpy()


def doodle_mask(img: np.ndarray) -> np.ndarray:
    """굵은 선 낙서 → 몸 마스크: 작은 틈을 메우고 선으로 닫힌 안쪽까지"""
    ink = (img.min(axis=2) < 128).astype(np.uint8)
    closed = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)))
    pad = cv2.copyMakeBorder(closed, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    cv2.floodFill(pad, None, (0, 0), 2)
    return (pad[1:-1, 1:-1] != 2) | (ink > 0)


def main() -> None:
    tag = Q.arg("--tag", "wf_cpu")
    per = Q.arg("--per", 4)
    runners, report = {}, {}
    for form, (short, order, _cats) in SETS.items():
        name = f"{form}_{tag}"
        runners[name] = TorchRunner(name, ROOT / f"models/{short}_{tag}.pth", order)
        os.environ[f"FORM_MODEL_{form.upper()}"] = name                 # 서버 스위치를 켠다
    FM.runner = lambda name: runners[name]
    os.environ["FORM_MODEL_MIN_SCORE"] = str(Q.arg("--min", 0.3))
    rng = random.Random(1127)
    for form, (short, _order, cats) in SETS.items():
        cells, rows = [], []
        for cat in cats:
            fetch(cat)
            ds = qd.load(cat, 2000)
            rng.shuffle(ds)
            for d in ds[:per]:
                img, _ = qd.render(d, "thick")
                mask = doodle_mask(img)
                got = FM.find(form, mask)
                rows.append({"cat": cat, "key": d["key"], "pose_source": FM.source(got[2]) if got else FM.RULE,
                             "score": round(float(np.mean(list(got[1].values()))), 3) if got else None})
                cell = cv2.addWeighted(img, 0.55, np.full_like(img, 255), 0.45, 0)
                if got:
                    j = got[0]
                    for a, b in BONES[form]:
                        cv2.line(cell, tuple(map(int, j[a])), tuple(map(int, j[b])), (255, 160, 40), 5, cv2.LINE_AA)
                    for n in dict.fromkeys(x for bone in BONES[form] for x in bone):
                        cv2.circle(cell, tuple(map(int, j[n])), 11, COLOR.get(n, (60, 170, 0) if form == "finned" else (50, 40, 210)), -1, cv2.LINE_AA)
                        cv2.circle(cell, tuple(map(int, j[n])), 11, (255, 255, 255), 2, cv2.LINE_AA)
                else:
                    cv2.putText(cell, "rule", (16, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (120, 120, 120), 2, cv2.LINE_AA)
                cells.append(cv2.resize(cell, (256, 256), interpolation=cv2.INTER_AREA))
        cols = per * 2 if len(cats) <= 4 else per * 3
        while len(cells) % cols:
            cells.append(np.full((256, 256, 3), 255, np.uint8))
        sheet = np.vstack([np.hstack(cells[i:i + cols]) for i in range(0, len(cells), cols)])
        cv2.imwrite(str(ROOT / f"work/look_{short}_{tag}.png"), sheet)
        report[form] = rows
        used = sum(r["pose_source"] != "rule" for r in rows)
        print(f"{form}: {len(rows)}장, 모델이 낸 것 {used}장 · 점수가 낮아 규칙으로 돌아간 것 {len(rows) - used}장 → work/look_{short}_{tag}.png")
    json.dump(report, open(ROOT / f"work/look_wf_{tag}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
