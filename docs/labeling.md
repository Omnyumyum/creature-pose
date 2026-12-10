# 정답 표시를 여럿이 나눠 하기

Quick, Draw! (Google, CC BY 4.0) 낙서에 관절 정답을 찍어 학습 정답을 모은다. 도구는 `tools/form_labeler.py` 하나다.
시험 세트(`data/testset/` · `data/holdout/`)는 나눠 주지 않는다. 나눠 하는 것은 데이터셋 표시뿐이다. 시험 세트에 들어간 낙서는 `docs/heldout_keys.json` 에 번호가 적혀 있어 표시 도구가 알아서 빼고 띄운다. **표시를 시작하기 전에 `git pull` 로 이 파일을 받아 둔다**(안 받으면 시험 그림이 섞여 나온다. 섞여 찍혔어도 학습 묶음을 만들 때 다시 걸러진다).

## 준비 (한 번)

```
git clone https://github.com/Omnyumyum/creature-pose
cd creature-pose
pip install opencv-python numpy pillow
```

낙서 데이터는 도구가 처음 실행할 때 종류마다 약 6MB 씩 받아 둔다.

## 표시

```
python tools/form_labeler.py --form finned --qd fish,whale,shark,dolphin --per 60 --skip 60
```

- `--form`: finned(지느러미형) · chain(사슬형) · winged(날개형) · radial(여러 다리형)
- `--qd`: 낙서 종류. 형태별로 쓸 만한 것은 도구 파일 위쪽 `FORMS` 에 있다
- `--per`: 종류마다 장 수, `--skip`: 종류마다 앞에서 건너뛸 장 수
- 찍힌 주소(예: http://127.0.0.1:8781/)를 브라우저로 연다. 찍는 법은 화면 위 안내 줄과 도구 파일 머리말에 있다
- 정답으로 쓰기 어려운 그림(형태가 아니거나 알아볼 수 없음)은 「못 씀」

## 겹치지 않게 나누기

그림 순서는 누구에게나 같다. 그래서 `--skip` 으로 구간을 나눈다.

| 사람 | 옵션 | 종류마다 맡는 그림 |
|---|---|---|
| 첫째 | `--per 60` | 1 ~ 60번째 |
| 둘째 | `--per 60 --skip 60` | 61 ~ 120번째 |
| 셋째 | `--per 60 --skip 120` | 121 ~ 180번째 |

## 돌려주기 · 합치기

- 표시한 사람: `data/label_<형태>/labels.json` 파일 하나를 보낸다(이 폴더는 git 에 올라가지 않는다)
- 받는 사람: 받은 파일을 `data/label_<형태>/labels_<아무 이름>.json` 으로 넣는다. 도구는 그 안의 그림을 다시 띄우지 않고, `tools/export_form_train.py --form <형태>` 가 모두 합쳐 학습 묶음(`trainset/<형태>_h1`)을 만든다

## 모델 초안 (선택)

`--draft <가중치 이름>` 을 주면 모델의 답이 깔려 있어 틀린 점만 고치면 된다. PyTorch · torchvision 과 가중치 파일(`models/<형태>_<이름>.pth`, 저장소에 없으니 따로 받는다)이 필요하다. 없으면 빼고 쓴다.

## 찍은 정답으로 재생해 보기 (받는 쪽)

찍은 관절 자리에서 그림이 실제로 어떻게 움직이는지, 지금 서비스 규칙과 나란히 본다. 로컬 AI 서버(형태 모델 스위치를 끈 것)가 떠 있어야 한다.

```
python render_failures/play_labels.py winged data/pool/winged/cb 8021
```

`render_failures/out/play_<형태>_<묶음>/index.html` 을 브라우저로 연다. 왼쪽 칸이 찍은 관절, 오른쪽 칸이 규칙이 찾은 관절이다. 정답 묶음을 새로 만들 때마다 돌린다.
