"""형태별 정답 표시 도구 (2026-11-30): 날개형 · 지느러미형 · 사슬형 · 여러 다리형. 네 발은 make_labeler.py + label_server.py.

그림을 어디서 가져오느냐에 따라 두 가지로 쓴다. 화면과 표시 방법은 같다.
  시험 세트    data/testset/<형태>/*.png 에 표시 → 그 폴더의 labels.json          (채점용. 초안은 늘 고정 자리: 모델 초안을 고쳐 만든 정답은 모델에 유리해진다)
  데이터셋     Quick, Draw! (Google, CC BY 4.0) 낙서를 종류만 골라 바로 띄워 표시 → data/label_<형태>/labels.json   (학습용. --draft 로 모델의 답을 초안으로 깔 수 있다)
               그림 파일을 미리 만들지 않는다. 시험 세트에 들어간 낙서는 빼고 띄운다. 끝나면 tools/export_form_train.py 로 학습 묶음을 만든다.

    work/venv/Scripts/python tools/form_labeler.py --form finned                                              (시험 세트)
    work/venv/Scripts/python tools/form_labeler.py --form finned --set holdout                                (안 보는 시험 세트 data/holdout: 최종 점수를 잴 때만 쓴다)
    work/venv/Scripts/python tools/form_labeler.py --form winged --set hard                                   (어려운 그림 시험 세트 data/hard: 전형에서 벗어난 낙서. 날개형은 Creative Birds 40장)
    work/venv/Scripts/python tools/form_labeler.py --form finned --qd fish,whale,shark,dolphin --per 60       (데이터셋, 종류마다 60장)
    work/venv/Scripts/python tools/form_labeler.py --form finned --qd fish --per 60 --draft f1_s1             (모델 models/fin_f1_s1.pth 의 답을 초안으로)
    work/venv/Scripts/python tools/form_labeler.py --form finned --qd fish,whale --per 60 --skip 60           (여럿이 나눠 표시: 종류마다 앞의 60장을 건너뛰고 다음 60장)
    work/venv/Scripts/python tools/form_labeler.py --form winged --pool cb --draft w2_s2                      (폴더 data/pool/winged/cb 의 그림에 학습용 정답. Quick, Draw! 가 아닌 바깥 낙서)
    나눠 표시하는 법은 docs/labeling.md
    → http://127.0.0.1:<포트>/   (포트는 형태와 쓰임마다 다르다. 시작할 때 찍어 준다)

사람이 놓는 점과 저장하는 관절 (서비스 규칙 · 합성기와 같은 약속)
  지느러미형   몸 가운데 선을 주둥이에서 꼬리지느러미 끝까지 차례로 찍는다(둘 이상). 관절 5 = 그 선을 길이로 4등분 (head · b1 · b2 · b3 · tail)
  사슬형       몸 가운데 선을 머리에서 꼬리 끝까지. 관절 8 = 7등분 (head · b1 ~ b6 · tail)
  날개형       몸통 → 머리 → 날개 뿌리 → 날개 끝. 가운데는 자동. 솟은 날개가 없으면 「날개 없음」(날개 점이 몸통에 겹친다)
               따로 보이는 날개가 둘이면 둘째 날개도 뿌리 → 끝을 찍는다(둘 다 wings 에 저장). 겹쳐서 한 덩어리로 보이면 하나로 찍는다
               관절 5개(joints)에는 하나만 들어간다: 더 긴 쪽, 비슷하면 끝이 더 왼쪽인 쪽 (합성기 pick_one 과 같은 규칙, 도구가 고른다)
  여러 다리형  몸통을 찍고, 다리마다 뿌리에서 끝까지 다리를 따라가며 찍는다(끝에서 두 번 누르기 · Space 로 마침). 다리는 8개까지
               꼬불꼬불한 다리도 선 그대로 남는다(state.legs). 관절은 지금 서비스대로 다리마다 셋: 뿌리 · 선을 길이로 반 나눈 자리 · 끝
               (서비스 규칙도 가운데를 뼈대 길의 한가운데에 놓는다). 번호는 내보낼 때 몸통 둘레 각도 순서로 매긴다
조작: 누르면 점 추가, 끌면 옮김, 오른쪽 누르면 지움. S 저장하고 다음 · X 못 씀 · R 다시 · ← → 이동
"""

import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "quad_pseudo"), str(ROOT / "tools"), str(ROOT / "train")]

# 형태 → (표시 방식, 관절 이름, 모델 가중치 앞 이름, 포트, 화면 이름, 쓸 만한 Quick, Draw! 종류)
FORMS = {
    "finned": ("line", ["head", "b1", "b2", "b3", "tail"], "fin", 8771, "지느러미형", ["fish", "whale", "shark", "dolphin"]),
    "chain": ("line", ["head", "b1", "b2", "b3", "b4", "b5", "b6", "tail"], "chain", 8772, "사슬형", ["snake"]),
    "winged": ("wing", ["body", "head", "wing_root", "wing_mid", "wing_tip"], "wing", 8773, "날개형",
               ["bird", "duck", "owl", "parrot", "butterfly", "mosquito", "bee", "swan", "flamingo", "bat", "dragon"]),
    "radial": ("legs", ["body"] + [f"leg{i}_{p}" for i in range(1, 9) for p in ("root", "mid", "tip")], "radial", 8774, "여러 다리형",
               ["octopus", "star", "spider", "crab", "scorpion"]),
}
HELP = {
    "line": "몸 가운데 선을 <b>머리(주둥이)에서 꼬리 끝까지</b> 차례로 누른다. 휘어진 곳마다 하나씩. 빨간 점이 머리. 작은 고리가 저장되는 관절(선을 같은 길이로 나눈 자리).",
    "wing": "<b>몸통 → 머리 → 날개 뿌리 → 날개 끝</b> 순서로 누른다. 몸 밖으로 솟은 날개만 날개다. <b>따로 보이는 날개가 둘이면 이어서 둘째 날개 뿌리 → 끝</b>도 누른다. 겹쳐서 한 덩어리로 보이면 하나로 찍는다. 솟은 날개가 없으면 「날개 없음」.",
    "legs": "<b>몸통</b>을 먼저 누르고, 다리마다 <b>뿌리에서 끝까지 다리를 따라가며</b> 누른다(곧은 다리는 뿌리 · 끝 둘이면 된다, 꼬불꼬불하면 휘는 곳마다). <b>끝에서 두 번 누르거나 Space</b> 로 그 다리를 마친다. 고리가 저장되는 가운데 관절. 다리는 8개까지, 순서는 상관없다.",
}

PAGE = r"""<!doctype html>
<html lang="ko"><head><meta charset="utf-8"><title>__TITLE__</title>
<style>
  body { margin: 0; font: 14px "Malgun Gothic", sans-serif; display: flex; height: 100vh; background: #f4f4f1; }
  #list { width: 230px; overflow: auto; border-right: 1px solid #ccc; background: #fff; }
  #list div { padding: 4px 10px; cursor: pointer; border-bottom: 1px solid #eee; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  #list div.on { background: #dfe9ff; }
  #list div.done { color: #1a8f3c; }
  #list div.skip { color: #aaa; text-decoration: line-through; }
  #main { flex: 1; display: flex; flex-direction: column; min-width: 0; }
  #bar { padding: 8px 12px; background: #fff; border-bottom: 1px solid #ccc; display: flex; gap: 10px; align-items: center; flex-wrap: wrap; }
  #help { padding: 6px 12px; background: #fff; border-bottom: 1px solid #ccc; color: #555; font-size: 12.5px; line-height: 1.5; }
  button { font: inherit; padding: 5px 12px; cursor: pointer; }
  #wrap { flex: 1; display: flex; align-items: center; justify-content: center; min-height: 0; }
  canvas { background: #fff; box-shadow: 0 0 0 1px #ccc; cursor: crosshair; }
  #count { margin-left: auto; color: #555; }
  #msg { color: #b23; }
</style></head><body>
<div id="list"></div>
<div id="main">
  <div id="bar">
    <b>__TITLE__</b>
    <button id="save">저장하고 다음 (S)</button>
    <button id="skip">못 씀 (X)</button>
    <button id="reset">다시 (R)</button>
    <button id="flip" style="display:none">머리 · 꼬리 바꾸기 (F)</button>
    <label id="nowingL" style="display:none"><input type="checkbox" id="nowing"> 날개 없음 (N)</label>
    <span id="msg"></span><span id="count"></span>
  </div>
  <div id="help">__HELP__ &nbsp; 누르면 추가 · 끌면 옮김 · 오른쪽 누르면 지움 · ← → 이동</div>
  <div id="wrap"><canvas id="cv"></canvas></div>
</div>
<script>
const MODE = "__MODE__", ORDER = __ORDER__;
let items = [], cur = -1, img = new Image(), scale = 1, st = null, drag = null, dirty = false;
const cv = document.getElementById("cv"), ctx = cv.getContext("2d");
const $ = id => document.getElementById(id);
if (MODE === "line") $("flip").style.display = "";
if (MODE === "wing") $("nowingL").style.display = "";

function blank() { return MODE === "line" ? {line: []} : MODE === "wing" ? {pts: [], nowing: false} : {body: null, legs: [], cur: null}; }
function endLeg() {                    // 찍던 다리를 끝낸다 (두 번 누르기로 끝내면 같은 자리에 점이 둘 생기므로 하나를 뺀다)
  if (MODE !== "legs" || !st || !st.cur) return;
  const c = st.cur, n = c.length;
  if (n > 1 && Math.hypot(c[n - 1][0] - c[n - 2][0], c[n - 1][1] - c[n - 2][1]) < 4 / scale) c.pop();
  if (c.length >= 2) st.legs.push(c);
  st.cur = null; dirty = true; draw();
}

function resample(line, n) {           // 꺾은선을 길이로 n - 1 등분한 n 점
  if (line.length < 2) return [];
  const acc = [0];
  for (let i = 1; i < line.length; i++) acc.push(acc[i - 1] + Math.hypot(line[i][0] - line[i - 1][0], line[i][1] - line[i - 1][1]));
  const out = [];
  for (let k = 0; k < n; k++) {
    const t = acc[acc.length - 1] * k / (n - 1);
    let i = 1;
    while (i < acc.length - 1 && acc[i] < t) i++;
    const u = acc[i] === acc[i - 1] ? 0 : (t - acc[i - 1]) / (acc[i] - acc[i - 1]);
    out.push([line[i - 1][0] + u * (line[i][0] - line[i - 1][0]), line[i - 1][1] + u * (line[i][1] - line[i - 1][1])]);
  }
  return out;
}

function joints() {                    // 지금 표시 → 저장할 관절. 아직 모자라면 null
  const r = p => [Math.round(p[0] * 10) / 10, Math.round(p[1] * 10) / 10], J = {};
  if (MODE === "line") {
    const pts = resample(st.line, ORDER.length);
    if (!pts.length) return null;
    ORDER.forEach((n, i) => J[n] = r(pts[i]));
  } else if (MODE === "wing") {
    const p = st.pts;
    if (p.length < 2 || (!st.nowing && (p.length < 4 || p.length === 5))) return null;
    let root = st.nowing ? p[0] : p[2], tip = st.nowing ? p[0] : p[3];
    if (!st.nowing && p.length >= 6) {             // 날개 둘: 더 긴 쪽, 비슷하면(10% 안) 끝이 더 왼쪽인 쪽 (train/synth_wing.py pick_one 과 같은 규칙)
      const a = Math.hypot(p[3][0] - p[2][0], p[3][1] - p[2][1]), b = Math.hypot(p[5][0] - p[4][0], p[5][1] - p[4][1]);
      const first = Math.abs(a - b) <= 0.1 * Math.max(a, b, 1e-6) ? p[3][0] <= p[5][0] : a > b;
      if (!first) { root = p[4]; tip = p[5]; }
    }
    J.body = r(p[0]); J.head = r(p[1]); J.wing_root = r(root); J.wing_mid = r([(root[0] + tip[0]) / 2, (root[1] + tip[1]) / 2]); J.wing_tip = r(tip);
  } else {
    if (st.cur) endLeg();
    if (!st.body) return null;
    J.body = r(st.body);
    for (let i = 0; i < 8; i++) {               // 다리 선 → 뿌리 · 가운데(선을 길이로 반 나눈 자리) · 끝
      const three = i < st.legs.length ? resample(st.legs[i], 3) : [st.body, st.body, st.body];
      ["root", "mid", "tip"].forEach((n, k) => J["leg" + (i + 1) + "_" + n] = r(three[k]));
    }
  }
  return J;
}

function handles() {                   // 끌 수 있는 점 [점, 지울 때 할 일]
  const h = [];
  if (MODE === "line") st.line.forEach((p, i) => h.push([p, () => st.line.splice(i, 1)]));
  else if (MODE === "wing") st.pts.forEach((p, i) => h.push([p, () => st.pts.splice(i)]));
  else {
    if (st.body) h.push([st.body, () => { st.body = null; st.legs = []; st.cur = null; }]);
    st.legs.forEach((L, i) => L.forEach((p, k) => h.push([p, () => { L.splice(k, 1); if (L.length < 2) st.legs.splice(i, 1); }])));
    if (st.cur) st.cur.forEach((p, k) => h.push([p, () => { st.cur.splice(k, 1); if (!st.cur.length) st.cur = null; }]));
  }
  return h;
}

function dot(p, color, r) { ctx.beginPath(); ctx.arc(p[0] * scale, p[1] * scale, r || 6, 0, 7); ctx.fillStyle = color; ctx.fill(); ctx.lineWidth = 1.5; ctx.strokeStyle = "#fff"; ctx.stroke(); }
function seg(a, b, color) { ctx.beginPath(); ctx.moveTo(a[0] * scale, a[1] * scale); ctx.lineTo(b[0] * scale, b[1] * scale); ctx.strokeStyle = color; ctx.lineWidth = 2.5; ctx.stroke(); }
function ring(p) { ctx.beginPath(); ctx.arc(p[0] * scale, p[1] * scale, 9, 0, 7); ctx.strokeStyle = "#111"; ctx.lineWidth = 1.5; ctx.stroke(); }
function label(p, t) { ctx.font = "12px sans-serif"; ctx.fillStyle = "#111"; ctx.fillText(t, p[0] * scale + 9, p[1] * scale - 8); }

function draw() {
  ctx.clearRect(0, 0, cv.width, cv.height);
  ctx.globalAlpha = 0.75; ctx.drawImage(img, 0, 0, cv.width, cv.height); ctx.globalAlpha = 1;
  if (!st) return;
  if (MODE === "line") {
    for (let i = 1; i < st.line.length; i++) seg(st.line[i - 1], st.line[i], "#2a8cff");
    resample(st.line, ORDER.length).forEach(ring);
    st.line.forEach((p, i) => dot(p, i === 0 ? "#e0352b" : i === st.line.length - 1 ? "#1a8f3c" : "#2a8cff", i === 0 ? 7 : 5));
    if (st.line.length) label(st.line[0], "머리");
    if (st.line.length > 1) label(st.line[st.line.length - 1], "꼬리");
  } else if (MODE === "wing") {
    const p = st.pts, names = ["몸통", "머리", "날개 뿌리", "날개 끝", "둘째 날개 뿌리", "둘째 날개 끝"], col = ["#1a8f3c", "#e0352b", "#2a8cff", "#2a8cff", "#f5a623", "#f5a623"];
    if (p.length > 1) seg(p[0], p[1], "#e0352b");
    if (!st.nowing && p.length > 2) seg(p[0], p[2], "#999");
    if (!st.nowing && p.length > 3) { seg(p[2], p[3], "#2a8cff"); ring([(p[2][0] + p[3][0]) / 2, (p[2][1] + p[3][1]) / 2]); }
    if (!st.nowing && p.length > 4) seg(p[0], p[4], "#999");
    if (!st.nowing && p.length > 5) { seg(p[4], p[5], "#f5a623"); ring([(p[4][0] + p[5][0]) / 2, (p[4][1] + p[5][1]) / 2]); }
    p.forEach((q, i) => { if (!(st.nowing && i > 1)) { dot(q, col[i]); label(q, names[i]); } });
  } else {
    const leg = (L, color) => {
      seg(st.body, L[0], "#999");
      for (let k = 1; k < L.length; k++) seg(L[k - 1], L[k], color);
      L.forEach((q, k) => dot(q, k === 0 ? "#2a8cff" : k === L.length - 1 ? "#e0352b" : color, k === 0 || k === L.length - 1 ? 5 : 3.5));
    };
    st.legs.forEach((L, i) => { leg(L, "#2a8cff"); ring(resample(L, 3)[1]); label(L[L.length - 1], String(i + 1)); });
    if (st.cur) { leg(st.cur, "#f5a623"); label(st.cur[st.cur.length - 1], "찍는 중"); }
    if (st.body) { dot(st.body, "#1a8f3c", 8); label(st.body, "몸통"); }
  }
  const next = MODE === "wing" ? ["몸통을", "머리를", "날개 뿌리를", "날개 끝을", "(날개가 둘이면) 둘째 날개 뿌리를", "둘째 날개 끝을"][st.nowing ? 6 : st.pts.length] : null;
  $("msg").textContent = MODE === "wing" && next && !(st.nowing && st.pts.length >= 2) ? next + " 누르세요" : MODE === "legs" && !st.body ? "몸통을 누르세요" : "";
}

function pos(e) { const b = cv.getBoundingClientRect(); return [(e.clientX - b.left) / scale, (e.clientY - b.top) / scale]; }
function near(p) { let best = null, bd = 12 / scale; for (const h of handles()) { const d = Math.hypot(h[0][0] - p[0], h[0][1] - p[1]); if (d < bd) { bd = d; best = h; } } return best; }

cv.addEventListener("contextmenu", e => { e.preventDefault(); const h = near(pos(e)); if (h) { h[1](); dirty = true; draw(); } });
cv.addEventListener("mousedown", e => {
  if (e.button !== 0 || !st) return;
  const p = pos(e), h = near(p);
  if (h) { drag = h[0]; return; }
  dirty = true;
  if (MODE === "line") {
    // 선 가까이를 누르면 그 사이에 끼워 넣고, 아니면 꼬리 쪽에 잇는다
    let at = st.line.length;
    for (let i = 1; i < st.line.length; i++) {
      const a = st.line[i - 1], b = st.line[i], L = Math.hypot(b[0] - a[0], b[1] - a[1]) || 1;
      const t = ((p[0] - a[0]) * (b[0] - a[0]) + (p[1] - a[1]) * (b[1] - a[1])) / (L * L);
      if (t > 0 && t < 1 && Math.hypot(a[0] + t * (b[0] - a[0]) - p[0], a[1] + t * (b[1] - a[1]) - p[1]) < 8 / scale) { at = i; break; }
    }
    st.line.splice(at, 0, p);
  } else if (MODE === "wing") {
    if (st.pts.length < (st.nowing ? 2 : 6)) st.pts.push(p);
  } else if (!st.body) st.body = p;
  else if (st.cur) st.cur.push(p);
  else if (st.legs.length < 8) st.cur = [p];
  draw();
});
cv.addEventListener("dblclick", e => { e.preventDefault(); endLeg(); });
window.addEventListener("mousemove", e => { if (drag) { const p = pos(e); drag[0] = p[0]; drag[1] = p[1]; dirty = true; draw(); } });
window.addEventListener("mouseup", () => drag = null);

function fit() {
  const w = $("wrap");
  scale = Math.min((w.clientWidth - 20) / img.width, (w.clientHeight - 20) / img.height);
  cv.width = Math.round(img.width * scale); cv.height = Math.round(img.height * scale);
  draw();
}
window.addEventListener("resize", fit);

function renderList() {
  const el = $("list"); el.innerHTML = "";
  items.forEach((it, i) => {
    const d = document.createElement("div");
    d.textContent = (it.done ? "✓ " : it.use === false ? "✗ " : "· ") + it.id;
    d.className = (i === cur ? "on " : "") + (it.use === false ? "skip" : it.done ? "done" : "");
    d.onclick = () => open(i);
    el.appendChild(d);
  });
  const n = items.filter(it => it.done && it.use !== false).length, x = items.filter(it => it.use === false).length;
  $("count").textContent = `표시 ${n} · 못 씀 ${x} · 남음 ${items.length - n - x} / ${items.length}`;
  const on = el.querySelector(".on"); if (on) on.scrollIntoView({block: "nearest"});
}

async function open(i) {
  if (i < 0 || i >= items.length) return;
  cur = i; st = null; dirty = false;
  const it = items[i];
  const r = await (await fetch("/state?id=" + encodeURIComponent(it.id))).json();
  st = r.state || blank();
  if (MODE === "legs") { delete st.pend; if (st.cur === undefined) st.cur = null; }
  if (MODE === "wing") $("nowing").checked = !!st.nowing;
  img = new Image();
  img.onload = fit;
  img.src = "/img?id=" + encodeURIComponent(it.id);
  renderList();
}

async function save(use) {
  if (cur < 0) return;
  const J = use ? joints() : null;
  if (use && !J) { $("msg").textContent = "아직 다 놓지 않았습니다"; return; }
  const body = {id: items[cur].id, use, done: use, state: st, joints: J, width: img.width, height: img.height};
  if (use && MODE === "wing") body.wings = st.nowing ? [] : [[st.pts[2], st.pts[3]], st.pts.length >= 6 ? [st.pts[4], st.pts[5]] : null].filter(Boolean)
    .map(w => [w[0], [(w[0][0] + w[1][0]) / 2, (w[0][1] + w[1][1]) / 2], w[1]]);
  const r = await (await fetch("/save", {method: "POST", body: JSON.stringify(body)})).json();
  if (!r.ok) { $("msg").textContent = "저장 실패"; return; }
  items[cur].done = use; items[cur].use = use;
  let n = items.findIndex((it, k) => k > cur && !it.done && it.use !== false);
  if (n < 0) n = Math.min(cur + 1, items.length - 1);
  open(n);
}

$("save").onclick = () => save(true);
$("skip").onclick = () => save(false);
$("reset").onclick = () => { st = blank(); if (MODE === "wing") $("nowing").checked = false; dirty = true; draw(); };
$("flip").onclick = () => { st.line.reverse(); dirty = true; draw(); };
$("nowing").onchange = e => { st.nowing = e.target.checked; if (st.nowing) st.pts = st.pts.slice(0, 2); dirty = true; draw(); };
window.addEventListener("keydown", e => {
  const k = e.key.toLowerCase();
  if (e.key === " " || e.key === "Enter") { e.preventDefault(); endLeg(); return; }
  if (k === "s") $("save").click(); else if (k === "x") $("skip").click(); else if (k === "r") $("reset").click();
  else if (k === "f" && MODE === "line") $("flip").click();
  else if (k === "n" && MODE === "wing") { $("nowing").checked = !$("nowing").checked; $("nowing").onchange({target: $("nowing")}); }
  else if (e.key === "ArrowRight") open(cur + 1); else if (e.key === "ArrowLeft") open(cur - 1);
});

(async () => {
  items = await (await fetch("/items")).json();
  const first = items.findIndex(it => !it.done && it.use !== false);
  open(first < 0 ? 0 : first);
})();
</script></body></html>
"""


def arg(name: str, default: str = "") -> str:
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


def heldout(form: str) -> set:
    """학습에 넣으면 안 되는 낙서 번호: docs/heldout_keys.json(저장소에 있어 어느 PC 에서나 같다) + 이 PC 의 시험 세트 폴더"""
    keys = set()
    f = ROOT / "docs/heldout_keys.json"
    if f.exists():
        for part in (json.loads(f.read_text(encoding="utf-8"))["forms"].get(form) or {}).values():
            keys |= set(part)
    for which in ("testset", "holdout"):
        keys |= {q.stem.split("_")[-1] for q in (ROOT / "data" / which / form).glob("qd_*.png")}
    return keys


class Source:
    """그림 목록 · 그림 한 장 · 정답 파일. 시험 세트(폴더)와 데이터셋(Quick, Draw!)이 같은 꼴로 보이게 한다"""

    def __init__(self, form: str) -> None:
        self.form = form
        self.mode, self.order, self.prefix = FORMS[form][0], FORMS[form][1], FORMS[form][2]
        cats = [c for c in arg("--qd").split(",") if c]
        self.qd = {}
        which = arg("--set", "testset")                    # testset = 고치는 용도, holdout = 안 보는 용도 (tools/build_holdout.py)
        if which not in ("testset", "holdout", "hard"):
            sys.exit("--set 은 testset · holdout · hard")
        self.which = which
        test = ROOT / "data" / which / form
        if cats:
            import random

            import qd
            from build_wingset import fetch
            held = heldout(form)                             # 시험 세트 둘(고치는 것 · 안 보는 것)에 들어간 낙서는 뺀다
            per, skip, rng = int(arg("--per", "60")), int(arg("--skip", "0")), random.Random(1130)
            for c in cats:
                fetch(c)
                ds = qd.load(c, 4000)
                rng.shuffle(ds)
                for d in [d for d in ds if str(d["key"]) not in held][skip:skip + per]:
                    self.qd[f"qd_{c}_{d['key']}"] = d
            self.folder = ROOT / f"data/label_{form}"
            self.ids = list(self.qd)
            done = set()                                   # 다른 사람이 표시해 보내 준 파일(labels_*.json)에 있는 그림은 다시 띄우지 않는다
            for f in self.folder.glob("labels_*.json"):
                done |= {k for k, v in json.loads(f.read_text(encoding="utf-8")).items() if v.get("done") or v.get("use") is False}
            self.ids = [k for k in self.ids if k not in done]
        elif arg("--pool"):                                # 폴더에 모아 둔 그림에 학습용 정답을 표시한다 (Quick, Draw! 가 아닌 바깥 낙서)
            self.which, self.pool = "pool", arg("--pool")
            self.folder = ROOT / "data/pool" / form / self.pool
            self.ids = sorted(p.name for p in self.folder.glob("*.png"))
        else:
            self.folder = test
            self.ids = sorted(p.name for p in test.glob("*.png"))
        self.folder.mkdir(parents=True, exist_ok=True)
        self.path = self.folder / "labels.json"
        self.labels = json.loads(self.path.read_text(encoding="utf-8")) if self.path.exists() else {}
        self.draft_tag, self.net = arg("--draft"), None
        if self.draft_tag and not cats and self.which != "pool":
            sys.exit("--draft 는 데이터셋 표시(--qd)에만 쓴다. 시험 세트는 모델 초안 없이 표시한다")

    def image(self, i: str) -> bytes:
        if i in self.qd:
            import cv2
            import qd
            img, _ = qd.render(self.qd[i], "thick")
            return cv2.imencode(".png", img)[1].tobytes()
        return (self.folder / i).read_bytes()

    def state(self, i: str) -> dict | None:
        rec = self.labels.get(i) or {}
        if rec.get("state"):
            return rec["state"]
        J = rec.get("joints")
        if J and self.mode == "wing":                      # 옛 날개형 도구(wing_labeler.py)로 표시한 것
            same = J["wing_root"] == J["body"] and J["wing_tip"] == J["body"]
            return {"pts": [J["body"], J["head"]] + ([] if same else [J["wing_root"], J["wing_tip"]]), "nowing": same}
        return self.draft(i) if (i in self.qd or self.which == "pool") and self.draft_tag else None

    def draft(self, i: str) -> dict | None:
        """모델의 답을 표시 꼴로. 사람이 고쳐서 저장한다"""
        import numpy as np
        import quad_model as Q
        import torch
        from look_cr import doodle_mask
        import qd
        if self.net is None:
            sd = torch.load(ROOT / f"models/{self.prefix}_{self.draft_tag}.pth", map_location="cpu", weights_only=True)
            self.net = Q.Net(sd["out.weight"].shape[0], pretrained=False).eval()
            self.net.load_state_dict(sd)
        if i in self.qd:
            mask = doodle_mask(qd.render(self.qd[i], "thick")[0])
        else:
            import cv2
            mask = doodle_mask(cv2.imread(str(self.folder / i)))
        if mask.sum() < 400:
            return None
        M = Q.base_matrix(mask)
        x = torch.from_numpy(Q.warp(mask, M)[None, None].astype(np.float32))
        with torch.no_grad():
            hm = (self.net(x) + torch.flip(self.net(torch.flip(x, dims=[3])), dims=[3])) / 2
        p = np.round(Q.apply(np.linalg.inv(M), Q.decode(hm)[0].astype(float)), 1).tolist()
        if self.mode == "line":
            return {"line": p}
        if self.mode == "wing":
            folded = np.hypot(p[4][0] - p[2][0], p[4][1] - p[2][1]) < 0.05 * max(mask.shape)
            return {"pts": [p[0], p[1]] + ([] if folded else [p[2], p[4]]), "nowing": bool(folded)}
        legs = [[p[1 + 3 * k], p[2 + 3 * k], p[3 + 3 * k]] for k in range(8)]
        return {"body": p[0], "pend": None, "legs": [L for L in legs if np.hypot(L[2][0] - p[0][0], L[2][1] - p[0][1]) > 0.08 * max(mask.shape)]}

    def save(self, body: dict) -> None:
        rec = {"use": bool(body["use"]), "done": bool(body["done"]), "state": body.get("state"), "joints": body.get("joints"),
               "width": body.get("width"), "height": body.get("height")}
        if body.get("wings") is not None:                  # 날개형: 표시한 날개 전부(둘까지). joints 에는 그중 하나만 들어간다
            rec["wings"] = body["wings"]
        if body["id"] in self.qd:
            d = self.qd[body["id"]]
            rec.update(cat=d["cat"], key=str(d["key"]), source="Quick, Draw! (Google, CC BY 4.0)", draft=self.draft_tag or None)
        if self.which == "pool":
            rec.update(pool=self.pool, draft=self.draft_tag or None)
        self.labels[body["id"]] = rec
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.labels, ensure_ascii=False, indent=1), encoding="utf-8")
        tmp.replace(self.path)


def main() -> None:
    form = arg("--form")
    if form not in FORMS:
        sys.exit(f"--form 에 형태를 준다: {', '.join(FORMS)}\n\n{__doc__}")
    src = Source(form)
    if not src.ids:
        sys.exit(f"그림이 없다: {src.folder} (시험 세트는 tools/build_formset.py 로 모은다. 데이터셋은 --qd 종류, 쓸 만한 것: {', '.join(FORMS[form][5])})")
    title = f"{FORMS[form][4]} 정답 표시 · " + ("데이터셋(Quick, Draw!)" if src.qd else f"학습용 그림 모음({src.pool})" if src.which == "pool" else "안 보는 시험 세트" if src.which == "holdout" else "어려운 그림 시험 세트" if src.which == "hard" else "시험 세트")
    page = (PAGE.replace("__TITLE__", title).replace("__HELP__", HELP[src.mode]).replace("__MODE__", src.mode)
            .replace("__ORDER__", json.dumps(src.order))).encode("utf-8")

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a) -> None:  # noqa: ANN002
            pass

        def send(self, data: bytes, kind: str) -> None:
            self.send_response(200)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:  # noqa: N802
            u = urlparse(self.path)
            i = (parse_qs(u.query).get("id") or [""])[0]
            if u.path == "/":
                self.send(page, "text/html; charset=utf-8")
            elif u.path == "/items":
                rows = [{"id": k, "done": bool((src.labels.get(k) or {}).get("done")), "use": (src.labels.get(k) or {}).get("use")} for k in src.ids]
                self.send(json.dumps(rows).encode(), "application/json")
            elif u.path == "/img" and i in src.ids:
                self.send(src.image(i), "image/png")
            elif u.path == "/state" and i in src.ids:
                self.send(json.dumps({"state": src.state(i)}).encode(), "application/json")
            else:
                self.send_error(404)

        def do_POST(self) -> None:  # noqa: N802
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)))
            if self.path == "/save" and body.get("id") in src.ids:
                src.save(body)
                self.send(b'{"ok": true}', "application/json")
            else:
                self.send_error(404)

    port = FORMS[form][3] + (10 if src.qd else 20 if src.which == "holdout" else 30 if src.which == "hard" else 40 if src.which == "pool" else 0)
    print(f"{title}: 그림 {len(src.ids)}장 · 이미 표시 {sum(1 for k in src.ids if (src.labels.get(k) or {}).get('done'))}장 → {src.path}", flush=True)
    print(f"http://127.0.0.1:{port}/", flush=True)
    ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()


if __name__ == "__main__":
    main()
