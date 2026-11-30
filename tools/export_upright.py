"""방향 모델(models/upright_*.pth)을 서버가 읽는 ONNX 로 바꾼다 (2026-11-30).

서버 실행부(drawtale-ai runtime/ai_server/form_model.py)와 맞춘 약속:
  입력   "input"  float32 [1, 1, 256, 256]  관절 모델과 같은 몸 마스크(0 또는 1)
  출력   "probs"  float32 [1, 4]  그림이 세운 것에서 반시계로 90도 x k 돌아가 있을 확률 (k = 0 · 1 · 2 · 3, numpy rot90 의 방향)
  ONNX 안에서 하는 일: 가중치 여럿의 확률 평균, 좌우로 뒤집어 한 번 더 보기(뒤집으면 k = 1 과 3 이 서로 바뀐다)
  서버는 가장 높은 확률이 기준(0.9) 이상일 때만 np.rot90(입력, -k) 로 세워 관절 모델에 넣고, 나온 좌표를 되돌린다

    python tools/export_upright.py --tags u1_s1,u2_s1,u2_s2 --name quadruped_upright_v1     → out/onnx/<이름>.onnx · <이름>.upright.json
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "train"))
import quad_model as Q  # noqa: E402
import synth_quad  # noqa: E402
import upright as U  # noqa: E402


class Export(nn.Module):
    def __init__(self, nets: list) -> None:
        super().__init__()
        self.nets = nn.ModuleList(nets)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = torch.flip(x, dims=[3])
        p = 0
        for n in self.nets:
            b = torch.softmax(n(xf), 1)
            p = p + torch.softmax(n(x), 1) + torch.stack([b[:, 0], b[:, 3], b[:, 2], b[:, 1]], dim=1)
        return p / (2 * len(self.nets))


def main() -> None:
    tags, name = str(Q.arg("--tags", "u1_s1,u2_s1,u2_s2")).split(","), str(Q.arg("--name", "quadruped_upright_v1"))
    nets = []
    for t in tags:
        n = U.Net(pretrained=False)
        n.load_state_dict(torch.load(Q.MODELS / f"upright_{t}.pth", map_location="cpu", weights_only=True))
        nets.append(n.eval())
    ex = Export(nets).eval()
    out = ROOT / "out/onnx"
    out.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(ex, torch.zeros(1, 1, Q.IN, Q.IN), str(out / f"{name}.onnx"), input_names=["input"], output_names=["probs"], opset_version=17, dynamo=False)
    rows = []
    for seed in range(1130, 1134):
        mask, _ = synth_quad.generate(np.random.default_rng(seed))
        k = seed % 4
        x = np.ascontiguousarray(np.rot90(Q.warp(mask, Q.base_matrix(mask))[None, None].astype(np.float32), k, axes=(2, 3)))
        with torch.no_grad():
            p = ex(torch.from_numpy(x))[0].numpy()
        rows.append({"seed": seed, "k": k, "probs": [round(float(v), 3) for v in p], "x": x})
    json.dump({"input": Q.IN, "pad": Q.PAD, "form": "quadruped", "angles": [0, 90, 180, 270], "from": [f"upright_{t}.pth" for t in tags],
               "note": "probs[k] = 그림이 세운 것에서 반시계로 90도 x k 돌아가 있을 확률. 확인: synth_quad.generate(default_rng(seed)) 마스크를 to_input 으로 옮긴 뒤 np.rot90(k) 해 넣으면 아래 확률",
               "samples": [{k: v for k, v in r.items() if k != "x"} for r in rows]}, open(out / f"{name}.upright.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"저장: out/onnx/{name}.onnx · {name}.upright.json")
    for r in rows:
        print(f"  합성 {r['seed']}  돌린 k {r['k']}  확률 {r['probs']}")
    try:
        import onnxruntime as ort
    except ImportError:
        print("onnxruntime 이 없어 ONNX 를 돌려 견주지는 못했다")
        return
    sess = ort.InferenceSession(str(out / f"{name}.onnx"), providers=["CPUExecutionProvider"])
    worst = max(float(np.abs(sess.run(["probs"], {"input": r["x"]})[0][0] - np.array(r["probs"])).max()) for r in rows)
    print(f"ONNX 와 PyTorch 확률 차이 최대 {worst:.4f}")


if __name__ == "__main__":
    main()
