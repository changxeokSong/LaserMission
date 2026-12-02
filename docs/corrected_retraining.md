# LaserMission 학습과 평가

최종 실험에는 LaserMission 기본 환경을 사용했다. 가로로 놓인 회전 레이저는 양쪽 벽까지 닿고, 6단계는 설정값 2를 사용한다. [초기 체크포인트 호환성 기록](player_compatibility.md)에는 각 평가에 사용한 실행 파일과 배치 조건을 기록했다.

## 학습 흐름

1. 현재 환경의 단계별 고정 템플릿 4개에서 빔 탐색으로 성공 경로 40개를 생성했다. 실제 Unity Player에서 전 경로를 재생해 40/40 성공과 관측·행동 2,564쌍을 확인했다.
2. 새 시범으로 PPO actor의 초기 가중치를 학습하고, 각 단계 교사 10개를 해당 단계에서 각각 131,072 전이씩 PPO로 훈련했다. 학습 시드는 2001~2010이다. 단계별 검증에서 가장 많이 통과한 PPO 체크포인트를 골랐다.
3. 초기 은닉 폭 256의 학생은 일부 고정 배치에서 실패했다. 은닉 폭 512의 새 학생을 학습했고, 교사가 실패하는 템플릿에는 성공 시범을 우선 사용했다. BC는 교사 방문 데이터, DAgger는 학생이 방문한 상태에 붙인 교사 라벨도 사용했다. 최종 출력층은 검증된 시범 행동이 다른 행동보다 높은 점수를 갖도록 추가 학습했다.
4. 방법별 학습 시드 4000~4002를 사용했다. 최종 DAgger 모델 각각은 독립적으로 학생 방문 상태가 포함된 네 번째 회차 이후 체크포인트에서 선택됐다. 실행 중에는 정책 하나가 관측으로 다음 행동을 선택한다.

선택된 단계별 PPO 교사의 고정 템플릿 통과 수는 1~4단계 각각 4/4, 5단계 2/4, 6~9단계 각각 1/4, 10단계 0/4였다. 10단계 단독 PPO의 한계는 새 탐색 시범으로 보완했다.

## 기본 환경 최종 평가

| 새 학생 정책 | 독립 학습 시드 | 고정 템플릿 | 절차 생성 배치 |
| --- | --- | ---: | ---: |
| Behavior Cloning | 4000~4002 | 600/600 | 0/300 |
| DAgger | 4000~4002 | 600/600 | 0/300 |
| 합계 | 모델 6개 | **1,200/1,200** | **0/600** |

단계당 시도는 한 번이다. 학습 환경과 다른 평가 난수 시드 271000~271002로 모델마다 고정 템플릿 200회와 절차 생성 배치 100회를 평가했다. 고정 템플릿의 네 가지 기하는 학습과 같다. 두 모방 학습 방식은 고정 템플릿에서 동률이었다. 절차 생성 배치에서 완주한 학생은 없었다.

[LaserMission Windows 실행 파일](https://github.com/changxeokSong/LaserMission/releases/download/v3.0/laser_windows_current.zip)와 [재학습 체크포인트 및 원시 기록](https://github.com/changxeokSong/LaserMission/releases/tag/v4.0)은 각각 내려받을 수 있다. 실제 화면을 띄운 DAgger 시드 4000의 Unity 시연에서도 1~10단계 전부를 통과해 `MISSION COMPLETE`가 출력됐다. 명령은 [README](../README.md#dagger-자동-플레이)에 있다.

## 새 강화학습 비교군

PPO·Double DQN·이산 SAC를 기본 환경에서 처음부터 학습했다. 알고리즘마다 학습 시드 3·4·5와 시드당 1,048,576 환경 전이를 사용했다. 학습은 6단계 설계 2를 적용한 절차 생성 환경에서 진행했다.

평가에서는 학습 시드별로 같은 환경 시드를 사용했다. 단계 평균은 단계마다 50회를 독립적으로 평가해 1~10단계의 성공률을 평균한 값이다. ±는 세 학습 시드 사이의 표본 표준편차다. 순차 평가는 모델당 100회, 단계당 한 번만 시도했다.

| 알고리즘 | 고정 템플릿 단계 평균 | 고정 템플릿 완주 | 절차 생성 단계 평균 | 절차 생성 완주 |
| --- | ---: | ---: | ---: | ---: |
| PPO | 2.9% ± 0.6%p | 0/300 | 6.5% ± 0.3%p | 0/300 |
| Double DQN | 2.7% ± 2.6%p | 0/300 | 3.9% ± 1.6%p | 0/300 |
| Discrete SAC | 6.3% ± 5.9%p | 0/300 | 9.2% ± 4.8%p | 0/300 |

교사·시범을 사용하는 학생 학습과 순수 강화학습 비교군은 학습 데이터와 학습 예산이 다르다. 이 비교군은 같은 환경 전이 예산 아래 세 알고리즘을 비교하는 데 사용한다.

[체크포인트·학습 곡선 데이터·독립 평가 JSON](https://github.com/changxeokSong/LaserMission/releases/download/v4.0/laser_corrected_baseline_results.zip)

~~~powershell
.venv-unity\Scripts\python -m laser.experiments refactor --seeds 3 4 5 --parallel 3 --build runs/laser_current_release/LaserMission.exe --root runs/corrected_baselines_replay
~~~

## 절차 생성 배치 훈련 명령

기본 환경에서 생성한 관측·행동 시범으로 BC를 실험할 수 있다. `-demoStage 0`은 1~10단계 전부의 시범을 생성한다. 같은 명령에서 단계 번호를 지정하면 한 단계만 다시 만들 수 있다. 시범을 생성하는 Unity 에디터 프로젝트와 학생을 학습시키는 Player의 6단계 설정은 같아야 한다.

~~~powershell
$unity = "C:\Program Files\Unity\Hub\Editor\6000.0.85f2\Editor\Unity.exe"
$demos = Join-Path (Get-Location).Path "runs/procedural_demos"
$project = (Resolve-Path unity/LaserMission).Path

# 실험에 사용한 배치 수와 초기 빔 폭으로 단계별 생성
foreach ($stage in 1..10) {
    $layouts = if ($stage -le 3) { 72 } else { 48 }
    $beam = if ($stage -le 3) { 128 } else { 48 }
    & $unity -batchmode -nographics -quit -projectPath $project -executeMethod LaserRandomDemoProbe.Run `
        -demoStage $stage -demoLayouts $layouts -demoBeamSize $beam -demoRecoveries 1 `
        -demoLevel6Design 2 -demoOutputDir $demos
}

$csv = @(Get-ChildItem -LiteralPath $demos -Filter 'random_demos_l*.csv' |
    Sort-Object { [int]($_.BaseName -replace '^random_demos_l','') } |
    Select-Object -ExpandProperty FullName)
$player = "runs/laser_current_release/LaserMission.exe"
.venv-unity\Scripts\python -m laser.imitation --mode bc --demo-only --random-layouts `
    --build $player --level6-design 2 --seed 0 --iterations 5 --epochs 8 --obs-demo-repeat 1 `
    --out runs/procedural_bc_seed0 --obs-demos @csv
.venv-unity\Scripts\python -m laser.generalization --build $player --level6-design 2 `
    --checkpoints runs/procedural_bc_seed0/model.pt runs/laser/corrected_imitation/dagger_seed0/model.pt `
    --seed 309000 --rounds 10 --campaign-rounds 10 --out runs/procedural_holdout_seed0.json
~~~

### 절차 생성 배치의 별도 평가

기본 환경의 생성 배치 552개 중 525개에서 성공 경로를 찾았다. 성공과 회복 시범에서 관측·행동 48,153쌍을 모아 BC 모델을 시드 0·1·2에서 학습했다. 이 실험의 교사 데이터는 빔 탐색 시범으로 구성했다.

학습에 쓰지 않은 환경 시드 309000~309002를 사용했다. 방법별 모델 3개를 각각 단계당 100회씩 따로 평가하고, 별도로 단계당 한 번만 시도하는 100회 순차 캠페인을 실행했다.

| 런타임 정책 | 1~10단계 단독 성공률 평균 | 첫 시도 순차 완주 |
| --- | ---: | ---: |
| 고정 템플릿 DAgger | 5.7% | 0/300 |
| 절차 생성 시범 BC | 17.4% | 0/300 |

단계 평균 차이는 +11.7%p였다. 절차 생성 시범만으로 10단계 순차 완주는 달성하지 못했다. 고정 템플릿 DAgger를 최종 시연 모델로 유지했다.

![절차 생성 배치 단계별 성공률](figures/procedural_stage_success.png)

[절차 생성 BC 모델·시범·학습 로그·원시 평가](https://github.com/changxeokSong/LaserMission/releases/download/v4.0/laser_procedural_bc_experiment.zip)
