# LaserMission · 강화학습 기말 프로젝트

Unity로 만든 레이저 미션에서 **정책 하나가 1~10단계를 순서대로 완주할 수 있는지** 실험했다. PPO·Double DQN·이산 SAC를 비교한 뒤, 단계별 PPO 교사의 행동과 10단계의 탐색 시범을 DAgger 학생 하나에 학습시켰다.

**최종 결과.** 단계마다 미리 정해 둔 배치에서는 DAgger **600/600회**, Behavior Cloning(BC) **600/600회**를 첫 시도에 완주했다. 방법마다 독립 학습 시드 3개와 모델당 200회로 집계했다. 최종 시연에서는 1단계부터 10단계까지 같은 DAgger 체크포인트를 사용한다. 새 배치를 생성한 평가에서는 두 방식 합계 **0/600회**였다. 새 배치의 시범으로 별도로 학습한 BC는 단계별 성공률 평균이 17.4%였고 순차 완주는 0/300회였다. [일반화 실험과 재현 명령](docs/corrected_retraining.md#절차-생성-배치의-별도-평가)

[실험 요약](docs/project_summary.md) · [상세 실험 결과](docs/results.md)

## 실패에서 완주까지

1. **단일 정책은 여러 단계의 성능을 유지하기 어려웠다.** 초기 PPO는 1~4단계를 대부분 통과했지만, 5단계 성공률은 63%, 6단계 11%, 7단계 0%였고 순차 완주는 0/600회였다. 반면 6단계 전용 PPO는 자기 단계에서 100%에 도달하면서도 5단계에서는 0%를 기록했다.
2. **단계별 교사의 행동을 학생 하나에 모았다.** BC는 교사가 방문한 상태에서 교사의 행동을 학습한다. DAgger는 학생이 방문한 상태에도 교사의 행동을 정답으로 붙여 학습한다. 첫 학생은 교사의 약점도 물려받아 5·6·7·10단계에서 실패했다. 이 단계의 교사를 재학습한 뒤 학생은 1~9단계에서 100%에 도달했다.
3. **10단계의 마지막 배치를 학습용 시범으로 해결했다.** 집중 PPO 학습으로도 성공하지 못한 배치에 빔 탐색으로 찾은 117개 행동을 시범으로 추가했다. 시범은 학습 전에 생성했다. 학생은 실행 중 66차원 관측을 받아 27개 행동 중 하나를 선택한다.
4. **단계별 교사와 시범으로 최종 학생을 학습했다.** LaserMission에서 검증한 성공 경로 40개와 단계별 PPO 교사 10개를 이용해 BC·DAgger 학생 6개를 학습했다. [학습 조건과 결과](docs/corrected_retraining.md)

![단계별 교사 개선과 모방 학습 결과](docs/figures/laser_imitation.png)

위 그림은 초기 실험이다.

## 배치 방식과 평가

| 방식 | 한 판의 배치 | 평가 목적 |
| --- | --- | --- |
| 정해진 배치(고정 템플릿) | 단계별로 미리 정해 둔 네 가지 중 하나를 선택한다. | 같은 배치에서 10단계 완주를 재현한다. |
| 새 배치(절차 생성) | 같은 단계 규칙으로 레이저 위치와 움직임을 난수로 정한다. | 처음 보는 배치에서도 정책이 통하는지 확인한다. |

직접 플레이는 새 배치가 기본이다. DAgger 자동 플레이는 정해진 배치로 시작한다. 정해진 배치의 평가용 난수 시드는 학습 시드와 분리했고, 배치 자체는 학습에 쓰인 네 가지를 사용했다.

## Windows에서 실행하기

~~~powershell
git clone https://github.com/changxeokSong/LaserMission.git
cd LaserMission
~~~

| 목적 | 배포 파일 | 실행 경로 |
| --- | --- | --- |
| 직접 플레이 | [LaserMission Windows 실행 파일](https://github.com/changxeokSong/LaserMission/releases/download/v3.0/laser_windows_current.zip) | `runs\laser_current_release\LaserMission.exe` |
| DAgger 자동 플레이 | [LaserMission Windows 실행 파일](https://github.com/changxeokSong/LaserMission/releases/download/v3.0/laser_windows_current.zip)와 [BC·DAgger 모델 및 결과](https://github.com/changxeokSong/LaserMission/releases/download/v4.0/laser_corrected_imitation_models.zip) | 아래 자동 플레이 명령 |

ZIP을 저장소 루트에 풀어 `runs/` 폴더를 합친다. 직접 플레이는 **WASD** 이동, **Space** 점프, **C** 슬라이딩, **R** 재도전, **Enter** 다음 단계다.

가로로 놓인 회전 레이저는 양쪽 벽까지 닿는다. 6단계에는 반대 방향으로 움직이는 이중 통로와 타이밍을 맞춰 통과하는 좁은 통로가 있다.

### DAgger 자동 플레이

Python **3.10.11**을 설치하고 저장소 루트에서 실행한다.

~~~powershell
py -3.10 -m venv .venv-unity
.venv-unity\Scripts\python -m pip install -r requirements-unity.txt --extra-index-url https://download.pytorch.org/whl/cpu
.venv-unity\Scripts\python -m laser.watch runs/laser/corrected_imitation/dagger_seed0/model.pt --campaign --build runs/laser_current_release/LaserMission.exe --view chase
~~~

Unity 창에서 성공한 단계 다음으로 넘어가며, 마지막 단계 성공 후 터미널에 `MISSION COMPLETE`가 출력된다. 관전 모드는 실패한 단계를 다시 시도할 수 있다. 첫 시도 완주율은 아래 평가로 확인한다.

### 첫 시도 완주 재평가

같은 고정 템플릿에서 DAgger 시드 0 모델을 10개 방 × 20회, 단계당 한 번만 시도해 평가한다.

~~~powershell
@'
import torch
from algos.common import load_policy
from laser.campaign_eval import evaluate_campaign
from laser.env import LaserEnv

torch.set_num_threads(1)
policy = load_policy("runs/laser/corrected_imitation/dagger_seed0/model.pt", greedy=True)
env = LaserEnv(n_areas=10, seed=271000, worker_id=1035, level=1,
               campaign_layouts=True, build="runs/laser_current_release/LaserMission.exe")
try:
    score = evaluate_campaign(env, policy, range(1, 11), rounds=20, max_attempts=1)
    print(f"{score['completed']}/{score['campaigns']}")
finally:
    env.close()
'@ | .venv-unity\Scripts\python -
~~~

모델 ZIP의 `runs/results/laser/corrected_imitation/final_evaluation.json`에 시드별 고정 템플릿 및 절차 생성 결과와 단계별 통과 수가 들어 있다.

## Unity 소스 빌드와 실험 코드

Unity Hub에서 **Unity 6000.0.85f2**와 Windows Build Support를 설치한다. 아래 명령은 `unity/LaserMission/Build/LaserMission.exe`를 생성한 뒤 성공·충돌·시간 초과를 검사한다.

~~~powershell
$unity = "C:\Program Files\Unity\Hub\Editor\6000.0.85f2\Editor\Unity.exe"
& $unity -batchmode -quit -projectPath (Resolve-Path unity/LaserMission).Path -executeMethod LaserBuild.All
.venv-unity\Scripts\python -m tests.check_laser
~~~

- [환경·관측·보상 설계와 실험 설정](docs/laser.md)
- [PPO·Double DQN·이산 SAC 구현](algos) 및 [학습 실험 실행기](laser/experiments.py)
- [단계별 교사 선택](laser/select_teachers.py), [BC·DAgger 학습](laser/imitation.py), [10단계 학습 시범](laser/data/campaign_demos.csv)
- [학습·평가 명령과 원시 기록](docs/corrected_retraining.md)

알고리즘은 PPO(Schulman et al., 2017), Double DQN(van Hasselt et al., 2016), 이산 SAC(Christodoulou, 2019), DAgger(Ross et al., 2011)를 참고해 직접 구현했다. Unity ML-Agents는 Unity와 Python 사이의 통신에만 사용했다. 코드와 문서 작성에 AI 코딩 도구(Claude Code, Codex)를 사용했다.
