"""학습한 관절 모델(models/*.pth)을 서버가 읽는 ONNX 로 바꾼다 (2026-11-30).

서버 실행부(drawtale-ai runtime/ai_server/form_model.py)와 맞춘 약속:
  입력   "input"  float32 [1, 1, 256, 256]  몸 마스크(0 또는 1). 마스크를 감싼 정사각형(긴 변 x 1.25)을 256 x 256 으로 옮긴 것
  출력   "joints" float32 [1, K, 2]  입력 칸 기준 0 ~ 1 (x, y)
         "scores" float32 [1, K]     관절마다 히트맵의 가장 높은 값 (학습 정답의 봉우리가 1)
  ONNX 안에서 하는 일: 0 ~ 1 → -1 ~ 1, 좌우로 뒤집어 한 번 더 보고 히트맵 평균, 가장 높은 칸 + 옆 칸 쪽 1/4 칸 → 좌표
  (quad_model.predict · decode 와 같은 계산. 서버는 좌표만 받는다)
  함께 나오는 파일: <이름>.joints.json = {"joints": [...], "input": 256, "pad": 1.25, "form": 서비스 형태 이름, "from": 가중치 파일}
                    <이름>.check.json  = 확인용 합성 마스크 3장(씨앗)과 그때 나와야 하는 좌표 · 점수

    python tools/export_onnx.py check  --form quad --tag v4_s2                      (PyTorch 만으로: 감싼 모듈이 predict 와 같은 좌표를 내는지. onnx 없이 됨)
    python tools/export_onnx.py export --form quad --tag v4_s2 --name quadruped_v4  (out/onnx/ 에 파일 셋. onnx 패키지가 있어야 함. onnxruntime 도 있으면 값까지 견줌)
    형태: quad(네 발) · wing(날개 하나, 관절 5) · fin(지느러미) · chain(사슬) · radial(여러 다리)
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
import synth_chain  # noqa: E402
import synth_fin  # noqa: E402
import synth_quad  # noqa: E402
import synth_radial  # noqa: E402
import synth_wing  # noqa: E402

# 형태 → (가중치 파일 앞 이름, 서비스 형태 이름, 관절 순서, 합성기)
FORMS = {
    "quad": ("quad", "quadruped", synth_quad.ORDER, synth_quad.generate),
    "wing": ("wing", "winged", synth_wing.ORDER, synth_wing.generate),
    "chain": ("chain", "chain", synth_chain.ORDER, synth_chain.generate),
    "fin": ("fin", "finned", synth_fin.ORDER, synth_fin.generate),
    "radial": ("radial", "radial", synth_radial.ORDER, synth_radial.generate),
}


class Export(nn.Module):
    """마스크 → (좌표 0 ~ 1, 점수). 뒤집어 보기 평균과 좌표 뽑기를 안에 넣은 것"""

    def __init__(self, net: Q.Net) -> None:
        super().__init__()
        self.net = net

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        hm = (self.net(x) + torch.flip(self.net(torch.flip(x, dims=[3])), dims=[3])) / 2
        n, k, h, w = hm.shape
        flat = hm.reshape(n, k, h * w)
        score, idx = flat.max(dim=2)
        ys, xs = torch.div(idx, w, rounding_mode="floor"), idx % w
        right = flat.gather(2, (ys * w + torch.clamp(xs + 1, max=w - 1)).unsqueeze(2)).squeeze(2)
        left = flat.gather(2, (ys * w + torch.clamp(xs - 1, min=0)).unsqueeze(2)).squeeze(2)
        down = flat.gather(2, (torch.clamp(ys + 1, max=h - 1) * w + xs).unsqueeze(2)).squeeze(2)
        up = flat.gather(2, (torch.clamp(ys - 1, min=0) * w + xs).unsqueeze(2)).squeeze(2)
        size = float(x.shape[3])
        px = (xs.float() + torch.sign(right - left) * 0.25 + 0.5) * (size / w) - 0.5
        py = (ys.float() + torch.sign(down - up) * 0.25 + 0.5) * (size / h) - 0.5
        return torch.stack([px, py], dim=2) / size, score.clamp(0, 1)


def load(form: str, tag: str) -> tuple[Export, Path]:
    path = ROOT / f"models/{FORMS[form][0]}_{tag}.pth"
    sd = torch.load(path, map_location="cpu")
    net = Q.Net(sd["out.weight"].shape[0], pretrained=False, arch="r50" if sd["out.weight"].shape[1] == 256 else "r18")
    net.load_state_dict(sd)
    if sd["out.weight"].shape[0] != len(FORMS[form][2]):
        sys.exit(f"{path.name} 의 관절 수 {sd['out.weight'].shape[0]} 가 형태 {form} 의 {len(FORMS[form][2])} 와 다르다")
    return Export(net).eval(), path


def samples(form: str, n: int = 3) -> list[tuple[int, np.ndarray]]:
    """확인용 합성 마스크 (씨앗, 입력 [1, 1, 256, 256]). 서버 to_input 과 같은 식으로 옮긴다"""
    out = []
    for seed in range(1130, 1130 + n):
        mask, _ = FORMS[form][3](np.random.default_rng(seed))
        out.append((seed, Q.warp(mask, Q.base_matrix(mask))[None, None].astype(np.float32)))
    return out


def check(form: str, tag: str) -> None:
    """감싼 모듈의 좌표가 quad_model 의 계산(뒤집어 보기 평균 + decode)과 같은지"""
    ex, path = load(form, tag)
    worst = 0.0
    for seed, x in samples(form, 20):
        t = torch.from_numpy(x)
        with torch.no_grad():
            joints, _ = ex(t)
            hm = (ex.net(t) + torch.flip(ex.net(torch.flip(t, dims=[3])), dims=[3])) / 2
        worst = max(worst, float(np.abs(joints[0].numpy() * Q.IN - Q.decode(hm)[0]).max()))
    print(f"{path.name}: 합성 20장에서 감싼 모듈과 quad_model 좌표 차이 최대 {worst:.4f} 칸 (256 칸 기준)")
    if worst > 0.01:
        sys.exit("좌표가 다르다")


def export(form: str, tag: str, name: str) -> None:
    try:
        import onnx  # noqa: F401
    except ImportError:
        sys.exit("onnx 패키지가 없다: pip install onnx onnxruntime (바꾸는 PC 한 곳에만 있으면 된다)")
    ex, path = load(form, tag)
    out = ROOT / "out/onnx"
    out.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(ex, torch.zeros(1, 1, Q.IN, Q.IN), str(out / f"{name}.onnx"), input_names=["input"], output_names=["joints", "scores"],
                      opset_version=17, dynamo=False)
    spec = {"joints": FORMS[form][2], "input": Q.IN, "pad": Q.PAD, "form": FORMS[form][1], "from": path.name}
    json.dump(spec, open(out / f"{name}.joints.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    rows = []
    for seed, x in samples(form):
        with torch.no_grad():
            joints, scores = ex(torch.from_numpy(x))
        rows.append({"seed": seed, "joints": np.round(joints[0].numpy(), 4).tolist(), "scores": np.round(scores[0].numpy(), 3).tolist()})
    note = (f"확인: train/synth_{FORMS[form][0]}.py 의 generate(np.random.default_rng(seed)) 마스크를 서버 to_input(mask, 256, 1.25) 로 옮겨 넣으면 "
            "이 좌표(입력 칸 0 ~ 1)와 점수가 나와야 한다")
    json.dump({"note": note, "samples": rows}, open(out / f"{name}.check.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"저장: out/onnx/{name}.onnx · {name}.joints.json · {name}.check.json")
    try:
        import onnxruntime as ort
    except ImportError:
        print("onnxruntime 이 없어 ONNX 를 돌려 견주지는 못했다")
        return
    sess = ort.InferenceSession(str(out / f"{name}.onnx"), providers=["CPUExecutionProvider"])
    worst = 0.0
    for (seed, x), row in zip(samples(form), rows):
        joints, _ = sess.run(["joints", "scores"], {"input": x})
        worst = max(worst, float(np.abs(joints[0] - np.array(row["joints"])).max()) * Q.IN)
    print(f"ONNX 와 PyTorch 좌표 차이 최대 {worst:.3f} 칸 (256 칸 기준)")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    form, tag = Q.arg("--form", "quad"), str(Q.arg("--tag", "v4_s2"))
    if form not in FORMS:
        sys.exit(f"모르는 형태: {form} (있는 것: {', '.join(FORMS)})")
    if cmd == "check":
        check(form, tag)
    elif cmd == "export":
        export(form, tag, str(Q.arg("--name", f"{FORMS[form][1]}_{tag}")))
    else:
        sys.exit(__doc__)
