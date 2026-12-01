# 참고 자료

형태별 관절 모델을 만들 때 참고할 바깥 자료. 여기에는 링크와 요약만 둔다(자료 자체는 이 저장소에 올리지 않는다).
쓰기 전에 이용 조건을 원문에서 확인한다. 이 저장소는 공개라서, 그 자료로 학습한 가중치를 올릴 수 있는지도 함께 본다.

## Animal Kingdom

- 저장소: https://github.com/sutdcv/Animal-Kingdom (데이터셋 사이트 https://sutdcv.github.io/Animal-Kingdom)
- 논문: Animal Kingdom: A Large and Diverse Dataset for Animal Behavior Understanding (Ng 외, SUTD, CVPR 2022, arXiv 2204.08129)
- 무엇: 야생 동물 영상에서 만든 데이터. 과제는 행동 인식 · 포즈 추정 · video grounding. 전체 850종, 여섯 큰 분류. 포즈 추정용 프레임은 약 3.3만 장
- 우리와의 관계: **포유류 말고도 조류 · 파충류 · 양서류 · 어류가 들어 있다.** 날개형 · 지느러미형 · 사슬형(뱀)처럼 네 발이 아닌 형태에 실제 동물의 관절 자리를 참고할 수 있는 드문 자료. 여러 다리형(문어 · 해파리 · 불가사리)에 해당하는 분류는 저장소 설명에 없다

### 포즈 라벨

- 관절 23개 (순서대로): Head_Mid_Top, Eye_Left, Eye_Right, Mouth_Front_Top, Mouth_Back_Left, Mouth_Back_Right, Mouth_Front_Bottom, Shoulder_Left, Shoulder_Right, Elbow_Left, Elbow_Right, Wrist_Left, Wrist_Right, Torso_Mid_Back, Hip_Left, Hip_Right, Knee_Left, Knee_Right, Ankle_Left, Ankle_Right, Tail_Top_Back, Tail_Mid_Back, Tail_End_Back
- 형식: MPII 꼴의 json. 필드는 image, animal, animal_parent_class, animal_class, animal_subclass, joints(640 x 360 기준 좌표, 안 보이면 [-1, -1]), joints_vis, scale, center
- **몸 영역(마스크)은 없다.** 상자도 따로 없고 scale · center 로만 나타낸다
- 평가 방식 셋: 전체(Protocol 1), 일부 종을 빼고 학습(Protocol 2, leave-k-out), 분류별(Protocol 3: 포유류 · 양서류 · 파충류 · 조류 · 어류)
- 저장소가 적어 둔 기준 성능(PCK@0.05, HRNet / HRNet-DARK): 전체 66.06 / 66.57, 일부 종 빼기 39.30 / 40.28, 포유류 61.59 / 62.50, 양서류 56.74 / 57.85, 파충류 56.06 / 57.06, 조류 77.35 / 77.41, 어류 68.25 / 69.96
- 코드: HRNet · HRNet-DARK 기반, MMPose 설정도 있다. 사전학습 가중치를 준다는 설명은 없다

### 우리 관절과의 대응 (쓸 때의 생각거리)

| 우리 형태 | 대응 | 걸리는 점 |
|---|---|---|
| 네 발 (18점) | 어깨 · 팔꿈치 · 손목 → 앞다리 뿌리 · 무릎 · 발, 엉덩이 · 무릎 · 발목 → 뒷다리, Torso_Mid_Back → 몸통, 꼬리 셋 → tail · tail_mid · tail_tip | 왼 · 오른 이름을 우리의 「몸 안쪽이 1번」 약속으로 다시 매겨야 한다. 목 점은 없다 |
| 날개형 (날개 하나, 5점) | 머리, 몸통, 어깨 · 팔꿈치 · 손목 → 날개 뿌리 · 가운데 · 끝 | 접은 날개가 많다. 서비스 약속은 「몸 밖으로 솟은 날개만 날개」 |
| 지느러미형 · 사슬형 | 머리 → 몸통 → 꼬리 셋으로 몸 가운데 선의 일부 | 점이 적어 같은 간격 마디(사슬 8점)를 바로 만들 수는 없다 |

공통으로 걸리는 점
- 우리 모델의 입력은 사진이 아니라 **몸 마스크**다. 이 자료에는 마스크가 없어, 쓰려면 사진에서 몸 영역을 따로 뽑아야 한다
- 야생 영상 프레임이라 비스듬한 각도 · 가려진 다리가 많다. 아이 그림(옆모습, 다리를 다 그림)과 모양이 멀다

### 받는 법 · 이용 조건

- 저장소 README 의 신청 양식을 내고 받는다. 전체 약 80GB, 포즈 부분은 그림 2.3GB + 라벨 약 260MB
- **이용 조건 문구는 저장소에서 찾지 못했다**(LICENSE 파일 없음, README 에 라이선스 · 비상업 여부 · 재배포 조건 없음, 2026-11-30 확인). 신청 양식과 데이터셋 사이트에서 직접 확인한 뒤 쓴다

## 함께 살펴본 것 (2026-11-30)

| 자료 | 무엇 | 우리 쪽 판단 |
|---|---|---|
| AP-10K (https://github.com/AlexTheBad/AP-10K, CC-BY-4.0) | 포유류 54종 사진 약 1만 장, 관절 17점 | **네 발에 써 봤고 접었다.** 11/20 이 자료로 학습된 가중치에서 시작: 합성 그림과 겹치면 이득 없음. 11/30 관절 정답과 몸 모양을 학습 그림으로(1,032장): 기준보다 낮고 아이 그림에서 특히 떨어짐(README 기록 표). 실제 동물의 몸 모양이 아이 그림과 멀다 |
| Animal Pose Dataset | 개 · 고양이 · 소 · 말 · 양, 관절 20점 | 아이들이 자주 그리는 동물과 겹친다. AP-10K 결과를 본 뒤 |
| AwA Pose | 네 발 35종 약 1만 장, 관절 39점 | AP-10K 와 역할이 겹쳐 지금은 보류 |
| AI Hub 가축 행동 영상 (dataSetSn=145) | 축사의 소 · 돼지 · 닭 사진, 소 · 돼지만 관절 | 닭은 관절이 없어 날개형에 못 쓴다. 네 발도 축사 카메라 각도라 기대가 작다. 내국인만 신청 |

## 낙서 데이터셋 (2026-12-01)

동물 낙서에 관절 정답까지 붙은 데이터셋은 찾지 못했다(동물 관절 데이터셋은 모두 사진). 낙서 자체와 부위 표시를 가져다 관절 정답을 만든다.

| 자료 | 무엇 | 이용 조건 | 우리 쪽 |
|---|---|---|---|
| Quick, Draw! (Google) | 345종류, 5천만 장 | CC BY 4.0 | 시험 세트 · 표시 도구 · 자동 정답에 쓰는 중 |
| Creative Birds · Creative Creatures (Ge 외, "Creative Sketch Generation", ICLR 2021, https://github.com/facebookresearch/DoodlerGAN) | 새 낙서 10,100장 · 상상 동물 낙서 10,000장. 그린 사람이 단계마다 고른 부위 이름(body · head · wings · beak · legs · tail …)이 획에 붙어 있다. 저장소 README 의 Google Drive 에 raw_data.zip(652MB) | 코드는 MIT. **데이터 자체의 조건은 적혀 있지 않다**(README · 자료 안 ReadMe.txt, 2026-12-01 확인) | **비상업 실험으로 쓴다.** 부위 이름에서 날개형 학습 정답을 뽑는다(`tools/creative_birds.py`). 자료 · 뽑은 묶음(`trainset/wing_cb*`) · 그것으로 학습한 가중치는 이 저장소에 올리지 않는다. 운영에 올리기 전에 조건을 다시 확인한다 |
| TU-Berlin (Eitz 외, 2012, https://cybertron.cg.tu-berlin.de/eitz/projects/classifysketch/) | 250종류 x 80장 = 2만 장. Quick, Draw! 보다 공들여 그린 낙서 | CC BY 4.0 | 아직 받지 못했다(2026-12-01 공식 페이지 · 미러 응답 없음). 다른 출처의 시험 그림으로 쓸 만하다 |
