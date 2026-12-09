# AnnotRepair-Bench 실행 가이드

## 설치

Python ≥ 3.10 (CI: 3.11·3.12, 개발 venv: 3.12). `pip` 대신 `uv pip`를 써도 된다.

```bash
# CPU core: 테스트와 fixture
pip install -e '.[test]'

# Optional local session dashboard
uv pip install -e '.[dashboard]'

# Source collection (500 images by default)
uv pip install -e '.[collector]'

# GPU (DatasetDoctor VLM): CUDA 13.0 wheel을 먼저 설치한다 (RTX 50xx는 sm_120 kernel 필요)
pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu130
pip install -e '.[vlm,test]'
```

| extra | 내용 |
|---|---|
| (core) | `Pillow==13.0.0`(정확 pin: replay가 PNG 바이트를 비교), numpy, scipy, jsonschema |
| `test` | pytest, PyYAML. CPU core 테스트는 torch 없이 실행하며, 실제 tensor·generation 테스트는 `vlm` extra가 있을 때 실행한다 |
| `collector` | `collect` 설정에 필요한 PyYAML |
| `dashboard` | NiceGUI local session dashboard (`nicegui>=3.18,<4`) |
| `vlm` | torch 2.14.1, torchvision 0.29.1(Qwen image/video processor가 사용), transformers 5.22.1, huggingface-hub, accelerate, flash-linear-attention 0.6.0 |

### (선택) causal-conv1d

Qwen3.5의 linear-attention layer는 `flash-linear-attention`(`vlm`에 포함)과 `causal-conv1d`가 있으면 fused kernel을, 없으면 느린 PyTorch reference 경로를 쓴다. `causal-conv1d`는 extras에 없는 선택 설치(빌드 필요)다. 실제 사용 경로는 `run_manifest.json`의 `agent.model.kernels`에 기록된다(`torch_reference` = fallback).

PyPI wheel이 없어 소스 빌드한다(sm_120). CUDA 13.0 툴체인 pip 패키지의 버전을 서로 맞춰야 한다(nvvm·crt가 13.0보다 새로우면 `ptxas`가 PTX version 오류를 낸다).

```bash
pip install "nvidia-cuda-nvcc==13.0.*" "nvidia-nvvm==13.0.*" "nvidia-cuda-crt==13.0.*" "nvidia-cuda-cccl==13.0.*" \
            ninja packaging wheel setuptools
NV=$(python -c "import nvidia, pathlib; print(pathlib.Path(nvidia.__path__[0]) / 'cu13')")
ln -sf libcudart.so.13 "$NV/lib/libcudart.so" && ln -sfn lib "$NV/lib64"   # 링크 단계가 찾는 이름
CUDA_HOME="$NV" TORCH_CUDA_ARCH_LIST=12.0 MAX_JOBS=16 pip install --no-build-isolation causal-conv1d==1.7.0
```

## 빠른 시작

```bash
. .venv/bin/activate
python -m pytest -q                                              # CPU 테스트
annotrepair build-fixture --output /tmp/fx                       # 절차적 fixture (--episodes 8, --seed, --force)
annotrepair validate --dataset /tmp/fx                           # 파일·좌표·binding·검수 상태·split 누수 확인
python scripts/smoke.py --dataset /tmp/fx --output /tmp/smoke    # CPU software integration checks (--output은 새 디렉터리)
```

`smoke.py`는 fixture episode를 DatasetDoctor scripted backend로 실행하고, 고정된 기하 예시로 다섯 도구·revert·clean-state 종료 경계를 확인한다. `smoke_checks.json`은 소프트웨어 연결 검증이며 모델 성능이 아니다.

## 데이터셋

| 명령 | 내용 |
|---|---|
| `build-fixture` | 절차적 도형 fixture(480×360 이미지, 이미지당 도형 3–5개, `synthetic_by_construction`). CPU 테스트·smoke 전용이며 모델 성능 데이터가 아니다. `--episodes`(8) `--seed` `--force` |
| `collect` | 설정된 원천과 각 원천의 공식 split에서 raw snapshot을 수집하고, 파일·annotation·catalog·필수 보조 자료를 자동 검증한다. `--config` `--output` `--only` `--total-images` `--offline` |
| `build` | 검증된 raw snapshot에서 `input/`, `ground_truth/`, `build_metadata/`를 포함한 test-only benchmark를 만든다. `--episodes N|all`로 유효 episode 수를 정한다. `--snapshot` `--output` `--episodes` `--seed` |
| `prepare-benchmark` | 원천 수집과 candidate QA·보충을 연결해 정확히 `--episodes`개의 QA 통과 benchmark episode를 만든다 (기본 60). `--config` `--snapshot` `--output` `--episodes` `--seed` `--offline` |
| `extract-baseline` | 검증된 후보 데이터셋에서 원천별 5개씩 공식 기준셋 60개를 추출한다. `--from-dataset` `--snapshot` `--output` |
| `export-public` | 검증된 benchmark에서 추론에 참조되는 입력 파일과 실행 설정을 새 디렉터리로 내보낸다. `--dataset` `--output` |
| `validate` | 파일·좌표·binding·검수 상태·split 누수 검사. 구조 검증이며 annotation 검수가 아니다. `--dataset` |

독립 `collect`에서 `configs/collection.yaml`의 `total_images` 기본값 500은 선택된 원천 전체에서 수집할 raw image 수다. 이 수는 benchmark episode 수와 별개다. 정확한 benchmark 크기를 준비하려면 아래 `prepare-benchmark`를 사용한다. 이 명령은 설정된 각 원천에 episode quota를 균등하게 배분하고, source annotation으로 후보 episode를 build·QA한 뒤 `BuildConflict`, `SourcePolicyUndefined`, `InvalidVerifiedCoverage`로 분류된 후보는 제외하고 해당 원천 quota를 채운다. 기본 후보 순서는 collection seed 42로 결정적이며, builder seed 기본값은 20261031이다. `--offline`을 지정하면 네트워크 다운로드 없이 로컬 source fixture·캐시를 사용하여 수집 및 준비를 수행한다. 후보 QA가 실패해도 수집된 원천 record와 annotation은 `data/raw`에 보존하고, `selection_receipts`에 선택·제외 이유를 남긴다. raw snapshot은 목표 episode 수보다 커질 수 있다. 숨겨진 원천 annotation partition은 benchmark target에 넣지 않고 최소 한 원본 이미지를 `raw_only`로 보존한다. 독립 `build --episodes all`은 snapshot의 모든 build-eligible record를 대상으로 하고 strict하게 동작한다. 선택한 record에 build 제약 conflict가 있으면 해당 conflict에서 빌드를 실패시키며 record를 건너뛰지 않는다.

각 partition의 후보는 설정 seed(기본 42)로 정렬해 시도한다. `max_candidate_attempts` 기본 한도는 200이며, 원격 HTTP 404/410 또는 확인된 현재 라이선스 정책 거절만 다음 후보로 넘어간다. `selection_receipts`는 후보 순위와 수락·거절 상태를 기록하고, 거절 receipt에는 사유, URL 및 원천 응답 상태도 남긴다. 그 밖의 오류는 수집을 실패시킨다. 유한하고 양의 크기지만 이미지 경계를 벗어난 native box는 자르거나 버리지 않고 원천 좌표와 함께 보존하며, 해당 record 전체를 build에서 제외한다. 유한하지 않은 box와 0 이하의 너비·높이는 수집 오류다. 자세한 규칙은 [docs/DATASET_CARD.md](DATASET_CARD.md)를 참조한다.

원천 이미지 bytes는 변환 없이 보존하고, 원천 filename과 실제 encoded format을 기록한다. 지원되는 이미지 format과 filename 확장자가 다를 수 있으며, 일치 여부는 collection record의 `filename_matches_encoded_format`에 남는다. EXIF orientation `0`은 미지정 값으로 보존하고 암묵적으로 회전하지 않는다. YOLO 반올림 경계, source-specific 좌표 규칙, attribution 제한은 [docs/DATASET_CARD.md](DATASET_CARD.md)에 정의한다.

```bash
uv pip install -e '.[collector]'
annotrepair prepare-benchmark --config configs/collection.yaml --snapshot data/raw \
    --output data/AnnotRepair --episodes 60
```

`prepare-benchmark`는 raw snapshot과 benchmark output을 서로 다른 새 경로로 요구한다. 목표 수를 채우지 못하거나 수집·QA 중 예상하지 못한 오류가 나면 benchmark 생성은 완료되지 않는다. 원천별로 partition당 최대 200개 후보를 시도한다. 원천 선택이나 독립 raw 수집만 필요하면 `annotrepair collect --config configs/collection.yaml --output data/raw --total-images N`을 사용한다. `collect`는 `data/.collector_cache`를 사용하고, 검증이 모두 통과한 경우에만 `data/raw/collection_manifest.json`을 ready snapshot으로 발행한다. 원천 선택은 `--only source_a,source_b`, 총량 변경은 `--total-images N`으로 지정할 수 있다. `annotrepair build --snapshot data/raw --output data/AnnotRepair --episodes N|all`은 선택한 record를 strict하게 빌드하며 제약 충돌을 건너뛰지 않는다. 생성된 모든 benchmark episode에는 `split=test`가 기록된다. 빌더는 episode마다 한 번의 편집으로 복구할 수 있는 오류를 주입하며, 허용 클래스 수와 객체 밀도·박스 크기에 따라 오류 유형과 좌표 변형 폭을 정한다. 원천 group은 외곽 box 하나를 복원 단위로 평가하며, crowd/ignore와 coverage는 원천 profile을 따른다. 빌더는 원천 채점과 box codec을 사용해 초기 오류와 역연산의 복구 결과를 검증한다.

데이터 경로와 source-relative 평가 한계는 [docs/DATASET_CARD.md](DATASET_CARD.md), 수집·검증·agent 접근 경계는 [docs/ARCHITECTURE.md](ARCHITECTURE.md#2-데이터셋-레이아웃)를 참조한다.

### 공식 기준셋 추출

```bash
annotrepair extract-baseline --from-dataset data/candidates --snapshot data/raw --output data/AnnotRepair
```

공식 기준셋은 12개 원천에서 각각 5개씩 총 60개다. 원천마다 객체 수와 이미지 대비 박스 크기로 후보를 정렬하고 다섯 구간에서 하나씩 선택한다. 선택 조합은 원천의 오류 유형 비율에 가깝게 맞춘다. 이미지, 초기 annotation, 정답 파일의 해시를 후보 데이터셋과 대조한다.

Qwen3.5-4B의 제작 목표는 전체 60개 기준 **Episode Success 15~30%**, 즉 9~18개 성공이다. `build_metadata/baseline_selection.json`에 목표와 선택 ID를 기록한다. 모델 성능은 실행과 독립 replay를 거쳐 측정한다.

### 추론 입력 배포본

```bash
annotrepair export-public --dataset data/AnnotRepair --output data/AnnotRepair_public
```

`--output`은 새 디렉터리다. 배포본에는 `benchmark.json`, `input/episodes.json`, 에피소드별 입력 JSON 및 그 입력이 참조하는 이미지 파일만 들어간다. 파일 바이트는 공식 benchmark의 해시와 대조한다. 채점에는 운영자의 `data/AnnotRepair/`를 사용하고, 제출용 스키마는 `configs/schemas/submission.schema.json`에서 제공한다.

### Collection API

Python Collector API도 사용할 수 있다. 다운로드 의존성은 `collector` extra로 분리되며 실행·평가 경로는 collector 모듈을 import하지 않는다.

```python
from annotrepair.collection import collect, load_collection
from annotrepair.prepare_benchmark import prepare_benchmark

# Raw 수집
manifest = collect("configs/collection.yaml", "data/raw", total=500)
records = load_collection("data/raw")["records"]

# 또는 수집 + QA/보충 + 벤치마크 생성 통합 실행
result = prepare_benchmark("configs/collection.yaml", "data/raw", "data/AnnotRepair", episodes=60)
```

`collect`는 수집과 자동 검증을 한 번에 수행한다. `load_collection`은 ready manifest와 snapshot 전체 hash를 다시 확인한 뒤에만 정규화된 record를 반환한다. Collection output은 새 디렉터리여야 한다. 수집된 데이터와 benchmark는 `data/` 아래에 두며 git에는 포함하지 않는다.

## 실행

### 1. 준비 (episode timer 밖, 네트워크 필요)

```bash
annotrepair prepare-model                 # Qwen/Qwen3.5-4B → HF cache (--model-id, --model-revision)
```

`run`은 기본적으로 다운로드하지 않는다(VLM은 `local_files_only`). `--allow-download`를 주면 준비 단계에서만 다운로드를 허용하고, 그 시간은 `preparation_time_s`로 episode wall-clock과 분리해 기록한다.

### 2. run

```bash
CUDA_VISIBLE_DEVICES=1 annotrepair run --dataset data/AnnotRepair --output <output dir> \
    --device cuda:0 --split test --limit 3
```

| flag | 기본 | 설명 |
|---|---|---|
| `--output` | `runs` | run 산출물 디렉터리. 지정하지 않거나 기존 `runs/`가 비어있지 않으면 `runs/run_<YYYY-MM-DD>_<HH-MM-SS>/` 자동 생성 |
| `--split` / `--limit` | `all` / — | 선택된 split에서 manifest 순서의 앞 N개. 수집 benchmark에는 `test`만 있다 |
| `--allow-unreviewed` | off | source-relative reference에는 필요하지 않다. 다른 미검수 reference의 exploratory 진단만 허용하며 review status를 바꾸지 않는다 |
| `--no-evaluate` | off | reference를 읽지 않고 public 데이터만으로 실행. 나중에 `evaluate` |
| `--max-tool-calls` / `--max-wall-time-s` | 30 / 500 | fixture run의 frozen config에서 예산 override. AnnotRepair benchmark는 데이터셋에 기록된 예산을 유지한다 |
| `--model-id` `--model-revision` `--dtype` `--attn-implementation` `--device` | `Qwen/Qwen3.5-4B` · — · `bfloat16` · `sdpa` · `cuda:0` | [docs/MODELS.md](MODELS.md) |
| `--min-pixels` `--max-pixels` | 65536 · 1003520 | 이미지 pixel **면적** 범위 |
| `--max-input-tokens` `--max-new-tokens` | 32768 · 1024 | 입력 token 한도 / 호출당 **답** token 한도(thinking 1024 token은 별도). `1024 + 1 + max_new_tokens`가 `max_input_tokens`보다 작아야 한다 |
| `--allow-download` | off | 준비 단계 다운로드 허용 |
| `--key-file` | — | operator 전용 raw HMAC key(≥32 bytes). artifact에 복사되지 않는다 |
| `--shard I/N` | — | 고정된 pool 중 위치 `p % N == I`인 episode만 실행 → [분할 실행](#3-분할-실행-shard) |

규칙: `--output`은 새/빈 디렉터리여야 한다. `--no-evaluate`가 아니면 선택된 모든 reference를 첫 episode 실행 **전에** 한 번 preflight(리뷰 게이트·metadata·초기 counts)하며, 실패하면 어떤 episode도 실행하지 않는다. 종료 코드: 0 정상, 2 오류·무효 outcome·중단(`--no-evaluate` 중단은 130).

### 3. 분할 실행 (shard)

긴 run은 `--shard I/N`으로 나눠 여러 GPU·job에서 실행하고 `aggregate`로 단일 run과 똑같이 채점되는 하나의 결과로 합친다.

```bash
# test split을 6 shard로 (shard마다 새 출력 디렉터리, 나머지 flag는 모두 동일)
CUDA_VISIBLE_DEVICES=0 annotrepair run --dataset data/AnnotRepair --output <shard dir 0> \
    --device cuda:0 --split test --shard 0/6
CUDA_VISIBLE_DEVICES=1 annotrepair run --dataset data/AnnotRepair --output <shard dir 1> \
    --device cuda:0 --split test --shard 1/6
# ... shard 2/6 – 5/6
annotrepair aggregate --run <shard dir 0> --run <shard dir 1> ... --run <shard dir 5> \
    --output <merged dir> [--dataset data/AnnotRepair] [--key-file operator.key]
annotrepair compare --run <run dir> --run <merged dir> --dataset data/AnnotRepair
```

- `--shard I/N` (0 ≤ I < N): `--split`/`--limit`로 고정한 pool에서 위치 `p % N == I`인 episode만 실행한다(round-robin). shard의 `benchmark.json`은 전체 pool run과 같고, `run_manifest.json`에 전체 pool(`pool{fingerprint, episodes}`)과 `shard{index, count, episode_ids}`가 남는다. shard의 `summary.json`은 그 shard만 집계하며 `shard{…, full_pool_result: false}`가 붙고 순위에서 제외된다. 빈 shard(N > pool 크기)는 오류.
- `aggregate`: 모든 shard가 같은 run의 완료된(평가 포함) 조각인지 확인하고, 하나라도 어긋나면 해당 필드를 밝혀 거절하며 출력 디렉터리를 만들지 않는다(조건은 [ARCHITECTURE](ARCHITECTURE.md#shard-집계-계약)). `--dataset`을 주면 모든 episode를 replay·재채점해 저장된 `evaluation.json`과 다르면 거절한다(attested shard는 `--key-file` 필요). 없으면 binding 확인 뒤 저장된 평가를 그대로 쓴다.
- 결과는 일반 run 디렉터리다. episode 디렉터리는 shard 파일의 **hard link**(같은 파일시스템 필요, 추가 디스크 없음, shard를 지워도 유지), `summary.*`·`index.html`은 단일 run과 같은 경로로 pool 순서에서 계산되고 `run_manifest.json`에 `aggregation`(shard 디렉터리·manifest sha256, 재검증 여부)이 남는다. 그래서 `evaluate`·`compare`가 그대로 동작하며, `evaluate`는 파일을 교체하므로 shard 파일을 바꾸지 않는다. 종료 코드는 `run`과 같다.

## DatasetDoctor agent

DatasetDoctor는 매 turn 한 JSON action을 제안한다. Runner는 각 turn 전에 현재 annotation overlay를 자동 생성해 이미지 한 장과 함께 전달한다. agent는 Runner를 거쳐서만 상태를 바꾼다.

| 도구 | 인자 | 동작 |
|---|---|---|
| `create_annotation` | `label`, `bbox` | 한 객체 annotation을 추가한다. ID는 Runner가 발급한다. |
| `edit_annotation` | `annotation_id`, `label` 및/또는 `bbox` | 현재 annotation 하나의 지정 필드를 바꾼다. 적어도 하나는 실제로 달라야 한다. |
| `delete_annotation` | `annotation_id` | 현재 annotation 하나를 삭제한다. |
| `revert` | 이전 활성 `revision` | 해당 revision을 복원하고 그 뒤의 활성 state 및 모델용 history를 버린다. 원본 trajectory와 호출 예산은 그대로 유지된다. |
| `finish` | 빈 객체 | 현재 state로 episode를 마친다. report 인자는 없다. |

환경의 저장 bbox는 원본 이미지 pixel `[x,y,w,h]`이고, 모델은 전체 이미지 기준 0–1000 정수 `[x1,y1,x2,y2]`를 읽고 쓴다. 두 변 중 하나라도 2 grid unit 미만이거나 뒤집힌 box는 거절된다. 모델이 현재 annotation의 box를 그대로 돌려주면 harness가 원래 pixel 좌표를 보존한다.

모델용 USER는 task, 허용 categories와 남은 tool calls를 문장으로 제공하고 `Action History`, `State History`, `Current State`를 분리한다. Action History는 각 action의 성공·실패와 결과를 문장으로 담는다. State History는 현재 branch의 모든 이전 revision과 각 전체 annotation array를, Current State는 현재 revision과 전체 array를 담는다. 입력에는 documents와 남은 wall time이 없다. 각 모델 호출은 같은 SYSTEM 규칙, 이 USER와 현재 이미지 한 장으로 구성되며 전체 history를 보존한다. backend가 정확한 token 계수를 지원하면 출력 예약을 제외한 입력 한도까지 검사하고, 초과하면 history를 버리지 않고 명시적으로 실패한다.

`edit_annotation`이 변화를 만들지 않거나 box가 퇴화하면 agent는 같은 turn에서 한 번 고쳐 응답하도록 요청한다. 두 번째 응답도 실행할 수 없으면 invalid action으로 Runner에 기록되어 한 call을 사용한다. 다른 잘못된 응답도 invalid action으로 기록된다. 연속 8회 action이 새 semantic state를 만들지 못하면 다음 모델 호출 대신 `finish`를 보내며, 남은 call이 1회여도 `finish`를 보낸다. 기본 episode 예산은 30 tool calls 또는 500초다. `finish`는 예산을 모두 쓰기 전에도 즉시 episode를 종료한다. AnnotRepair benchmark run은 데이터셋에 기록된 예산을 유지하며, fixture run만 flag로 override할 수 있다.

## 결과 디렉터리

```text
<output dir>/
  benchmark.json          # 이 run의 frozen config (부분 선택이면 고유 scale.id)
  run_manifest.json       # episode 목록·fingerprint·termination, 패키지/구현 해시, thinking_budget, agent metadata, 상태
  summary.json            # 집계 (아래 채점 참조)
  summary.csv             # episode별 한 행 (op 단위 지표 열 포함)
  index.html              # 오프라인 정적 리포트
  ep_000001/
    input_image           # Runner가 검증한 입력 episode의 원본 이미지 bytes
    session.json          # 세션 시작 시각·public input·agent·config·예산·입력 이미지 binding
    prediction.json       # 최종 revision의 state와 termination
    trajectory.jsonl      # Runner가 쓴 hash-chain 이벤트
    model_turns.jsonl     # model_usage seq에 연결된 모델 응답 기록 (VLM 사용 시)
    resources.json        # wall_time_s, tool_calls, input/output_tokens, peak_vram_mb
    agent_metadata.json   # DatasetDoctor·model metadata와 model_turns[], 실행 환경(python·platform·pillow)
    receipt.json          # 입력·결과·trace 바인딩 (--key-file이면 hmac_sha256 포함)
    evaluation.json       # outcome + process + operations + 판정 (평가한 경우)
    observations/obs_NNNN.png   # Runner가 각 agent turn에 자동 렌더한 현재 overlay PNG
```

`model_turns.jsonl`과 `agent_metadata.json`의 `model_turns[]`에는 모델 응답 텍스트와 backend가 반환한 `thinking_text`가 포함될 수 있다. 세션 reader는 이를 각 `model_usage` 이벤트의 trajectory sequence에 연결한다. [세션 탐색·replay API](DASHBOARD.md)는 run 디렉터리에서 episode를 찾고 선택한 sequence까지의 상태·로그·사용량·이미지 artifact를 읽는다.

`input_image`는 Runner가 검증한 입력 이미지 bytes를 agent 초기화 전에 보존한다. `session.json`은 이를 `image_artifact`와 `image_sha256`으로 가리키며, hash는 trajectory 시작 event의 이미지 hash와 일치한다. 각 `observation` event는 그 turn의 전체 overlay, 현재 state, 전체 active State History와 예산을 기록하고, `delivery` event는 해당 PNG가 agent에 전달됐음을 기록한다.

`--no-evaluate` run에는 `evaluation.json`·`summary.*`·`index.html`이 없다. `evaluation.json`: `outcome`, `process`, `operations`(trajectory가 무효이면 `null`), `integrity`, `episode_success`, `evaluation_mode`, `ranking_eligible`, `assumptions`, fingerprint들. 평가 실패 행은 `outcome=null`과 `evaluation_error`, 초기 counts(`initial`)를 가진다.

## 세션 대시보드

NiceGUI 선택 extra로 저장된 run을 브라우저에서 탐색한다. Init·Current·GT를 항상 함께 표시하여 수리 전 annotation, 선택 event의 state, 평가 reference를 검증된 원본 이미지 위에서 비교한다. Init·GT는 고정되며 event slider·재생·live follow에 따라 Current가 바뀐다. Inspector는 표시한 보기별 annotation을 보여 준다. GT는 `--dataset`으로 지정하며 session의 입력·이미지와 기록된 reference fingerprint를 대조하고 review status를 표시한다. Action/State History와 append-only audit, 모델 응답, diff, 기록 telemetry는 접힌 상세 패널에 있으며 선택 prefix export와 기록 이미지 다운로드를 지원한다. UI는 run 파일과 지정한 dataset을 읽으며 실행 중 agent에 연결하지 않는다.


```bash
uv pip install -e '.[dashboard]'
annotrepair dashboard
# Init·Current·GT 비교
annotrepair dashboard --dataset data/AnnotRepair
```

기본 서버는 `127.0.0.1:8080`에서 대기하고 브라우저를 자동으로 열지 않는다. [대시보드 사용법과 export](DASHBOARD.md)를 참조한다.

## 재평가·비교

```bash
annotrepair evaluate --dataset data/AnnotRepair --run <run dir> [--key-file operator.key]
annotrepair compare --run <run dir A> --run <run dir B> [--dataset data/AnnotRepair]
```

- `evaluate`: 점수화 전에 내장 `dataset_manifest.json`의 전체 benchmark tree와 run binding을 검증하고, trajectory를 독립 replay한 뒤 저장된 prediction을 채점한다. 검증 실패 시 `verification_report.json`에 실패를 기록하고 성공 평가를 유지하지 않는다. 별도 `verify` CLI 명령은 없다.
- `compare`: `--run`을 정확히 두 번(A, B). 같은 frozen config·episode 집합·`original_group`·초기 counts가 필요하다. `B − A`의 `all_episodes_final_q`, `all_episodes_delta_q`, `episode_success`를 `{a, b, difference, ci, b_better_episodes, a_better_episodes}`로 출력한다(CI는 `original_group` bootstrap). 두 run의 파일별 구현 해시는 같지 않아도 되며, 다른 파일을 `implementation{identical, differing_files, sha256}`으로 함께 출력한다.
- 공식 검증에는 `run`과 `evaluate`에 같은 `--key-file`이 필요하다. 키 없이 실행한 run은 unsigned이며 순위에서 제외된다. 키 예: `head -c 32 /dev/urandom > operator.key` (agent가 읽을 수 없는 위치에 보관).

## 학생 제출 채점

```bash
annotrepair evaluate-submission --dataset data/AnnotRepair --submission submission.json
```

제출 파일은 UTF-8 JSON이다. `format`은 `annotrepair-submission-v1`, `dataset_fingerprint`는 운영자가 제출 안내에서 제공하는 공식 `dataset_manifest.json` 파일의 SHA-256이다. `episodes`에 공식 test episode를 각각 한 번씩 넣는다. 현재 공식 데이터는 12개 원천에서 5개씩 총 60개이며, 제출 검증은 지정한 공식 데이터의 episode 수를 사용한다. 각 행에는 `episode_id`, `image_id`, `annotations`, `termination`, `tool_calls`, `wall_time_s`가 들어간다. `annotations`는 고유 `id`, 허용 `label`, 이미지 안의 원본 픽셀 `[x, y, w, h]`로 구성한다.

점수 대상 reference에 클래스 일치·IoU ≥ 0.75로 일대일 매칭한다. 남은 예측과 reference는 각각 FP와 FN이다. 최종 FP=FN=0, `finished`, 1~30회 호출, 500초 이내를 모두 충족하면 해당 episode를 성공으로 집계한다. 종료와 자원은 제출에 기록된 값을 사용한다. 형식·지문·ID·좌표 검증 오류는 명령을 실패시키고, 유효하게 기록한 timeout이나 예산 초과는 해당 episode의 실패로 집계한다. [제출 JSON Schema](../configs/schemas/submission.schema.json)

## 채점

주 평가 지표는 `episode_success_rate = 성공 episode 수 / 전체 episode 수`다. Matching은 episode 안에서 끝내고 TP/FP/FN만 합산한다(이미지 간 매칭 없음).

| 항목 | 규칙 |
|---|---|
| Matching | 원천 profile이 지정한 native label·role로 일대일 최대 매칭한다. Scored instance/group 쌍은 IoU ≥ 0.75를 사용하며 neutral region과 coverage도 원천별 규칙을 따른다. annotation ID·입력 순서·수리 경로와 무관하다 |
| Q, ΔQ | `Q = 2TP / (2TP + FP + FN)` (annotation-set F1, mAP 아님; 둘 다 비면 1). `ΔQ = Q_final − Q_initial` |
| 보조 지표 | IoU 0.5·0.9 재계산(`auxiliary`), 관측 진단(class / localization / joint / duplicate / unsupported_extra / missing — 점수에 영향 없음) |
| Episode Success | 아래 4개를 **모두** 충족: ① 최종 FP=FN=0 (`final_state_correct`, 클래스 일치·IoU ≥ 0.75) ② `valid_trajectory` ③ `finished`(agent가 `finish` 성공) ④ `within_budget`(`finish` 포함 최대 30회 호출·500초). 초기 TP도 최종에 정답으로 매칭되면 충분하며, 초기 대비 IoU 감소·좌표 변경·삭제 후 재생성은 성공을 제한하지 않는다 |
| 보존 진단 ("not made worse") | `clean_content_preservation`은 초기 TP 중 같은 class로 최종 매칭되고 IoU가 초기보다 낮아지지 않은 비율(1e-9 허용)이다. 동일 GT 레코드는 `(label,bbox)` 내용 단위로 교환 가능하게 센다. `clean_episode_preserved`는 초기 FP=FN=0인 episode에서 초기·최종 `(label,bbox)` multiset이 정확히 같은지 나타낸다. `initial_correct_object_retention`은 초기 TP가 최종에도 정답으로 매칭된 비율이며, `new_fn`은 최종에 매칭을 잃은 초기 TP 수다. 이 진단값은 Episode Success의 조건이 아니다 |

Group annotation은 외곽 box 하나를 scored 원천 단위로 삼는다. 외곽 box 안의 개별 객체에 대한 prediction은 group reference를 만족하지 않는다. Instance와 group의 복구·보존 지표는 따로 보고한다. [Dataset Card](DATASET_CARD.md#3-원천-기준-평가)를 참조한다.

**두 가지 view.** top-level `episode_macro`·`micro`·`source_macro_final_q`·`auxiliary`·`diagnostics`는 *trusted-only*(구조가 유효한 상태 + 유효 trajectory)다. `all_episodes`는 실패·untrusted episode를 Q=0(TP=FP=0, FN=초기 TP+FN)으로 채점하며 `trusted_fraction`과 함께 읽는다. `strata`·`by_source`는 층마다 trusted-only 값(`final_q`)과 `all_episodes_*` 값을 함께 담는다. `episode_success_rate`의 분모는 항상 전체 episode다.

**신뢰구간.** `original_group`을 통째로 복원추출하는 percentile bootstrap — 2000 resamples, seed 20261031, 95%. `bootstrap`에 `episode_success_rate`, `episode_macro_final_q`, `all_episodes_macro_final_q`, `all_episodes_macro_delta_q`가 들어가고 정의되지 않은 resample 수는 `undefined_resamples`로 센다.

**op 단위 평가** (`metrics.evaluate_operations`). 검증된 trajectory의 patch·revert를 reference로 분류한다. patch의 각 op을 그 patch 직전 상태에 단독 적용하고(revert는 상태 전체 전이), `E = FP+FN`(class-aware, primary IoU)이 줄면 `beneficial`, 늘거나 같아도 매칭된 reference 객체의 IoU가 낮아지면(보존 규칙) `harmful`, 그 외 `neutral`이다. 종류는 `delete`·`relabel`·`rebox`·`relabel+rebox`·`add`·`identity`(label·box가 그대로인 update)·`revert`다. harmful op은 그 op가 건드린 annotation만 최종 상태에서 되돌렸을 때 오류가 줄거나 IoU가 회복되면 `left_at_final`이다. 무효 trajectory는 `operations=null`이고 집계에서 빠진다.

| 비율 | 정의 |
|---|---|
| `wrong_deletion` | 해로운 delete / delete |
| `harmful_deletions_per_initial_tp` | 해로운 delete / 초기 TP |
| `wrong_modification` | 해로운 update(`relabel`·`rebox`·`relabel+rebox`·`identity`) / update |
| `error_correction` | 유익한 op(revert 포함) / op |
| `invalid_action` | 오류 결과(error code별 `error_codes`) / tool 호출 |
| `harm_left_at_final` | `left_at_final`인 op / 해로운 op |
| `harm_repair` | 해로운 op이 있던 episode 중 그 해로움이 최종 상태에 하나도 남지 않은 비율 |

**순위 eligibility.** episode의 `ranking_eligible`은 유효 trajectory, HMAC 검증, `review_status=human_reviewed`, 완전한 reference를 요구한다. 수집 benchmark는 `evaluation_mode=source_relative`로 점수화되며 원천 annotation만으로 human-reviewed ranking eligibility를 얻지 않는다. Run eligibility도 전체 episode 집합과 동일한 frozen config를 요구한다.

### summary.json 주요 필드

| 필드 | 의미 |
|---|---|
| `num_episodes`, `valid_outcome_episodes`, `trusted_fraction`, `invalid_outcome_episodes`, `untrusted_outcome_episodes` | 분모와 신뢰 가능한 행 |
| `episode_success_rate` | 주 평가 지표. 최종 정답·유효 trajectory·정상 finish·예산 준수를 모두 충족한 episode 비율(분모: 전체 episode) |
| `final_state_correct_rate` | trusted-only episode 중 최종 FP=FN=0인 비율 |
| `episode_macro.{initial_q,final_q,delta_q}`, `micro.{initial,final}`, `source_macro_final_q` | trusted-only 품질 |
| `all_episodes.{episode_macro,micro,source_macro_final_q}` | 실패 = Q 0 view |
| `strata.{initially_clean,initially_corrupted,by_domain,by_source_split,by_density_bin,by_size_bin}`, `by_source` | 원천·native split·객체 수·box 크기별 층화 요약. 각 층은 attempted/scored/failed episode 수를 포함한다 |
| `initial_unmatched_gt_recovery`, `initial_correct_object_retention`, `clean_content_preservation`, `clean_content_damage_rate`, `clean_episode_preservation`, `new_fn` | 복구·보존 |
| `group.{group_reference_units,initial_group_tp/fn,final_group_tp/fn,group_recovery,group_preservation}` | 초기 group unit·TP·FN 분모는 preflight metadata가 있는 실패 episode를 포함한다. 최종 count와 복구·보존 rate는 trajectory가 검증된 outcome만 포함하며 `final_scored_episodes`를 함께 기록한다. denominator가 없으면 rate는 `null` |
| `operations.{scope,method,all,initially_clean,initially_corrupted}` | op 단위 평가(trusted episode): 층마다 `episodes`, `applied_ops`, `tool_calls`, `counts`(kind × verdict), `error_codes`, 위 비율(각각 `{numerator, denominator, rate, episode_macro_rate, eligible_episodes, ci}`), `harm_repair` |
| `finished_rate`, `within_budget_rate`, `timeout_episodes` | 과정 지표 |
| `resources` | wall_time_s(mean·median·p90·total), tool_calls, tokens, peak_vram_mb(max) — 미측정은 `null` |
| `bootstrap`, `ranking`, `ranking_eligible`, `ineligibility_reasons`, `evaluation_modes` | CI·순위·모드 |

`null`은 미측정이거나 분모 0이다. `evaluation_mode`: `synthetic_fixture`(절차적 fixture) · `source_relative`(자동 구조 검증을 통과한 원천 annotation) · `exploratory_unreviewed`(`--allow-unreviewed`) · `reviewed`.

## 도구 계약

모든 도구는 `schemas.py`의 strict JSON Schema로 검증하고, 추가 인자는 허용하지 않는다. 각 모델 응답은 아래 중 action 하나다.

| 도구 | 인자 | 동작과 결과 |
|---|---|---|
| `create_annotation` | `label`, `bbox` | annotation 하나를 만든다. 결과에 새 ID와 적용된 변경을 담는다. |
| `edit_annotation` | `annotation_id`, `label` 및/또는 `bbox` | 현재 annotation 하나를 바꾼다. 지정값은 실제로 달라야 한다. |
| `delete_annotation` | `annotation_id` | 현재 annotation 하나를 제거한다. |
| `revert` | 이전 활성 `revision` | 그 revision으로 되돌리고 뒤의 active state와 model-visible Action History를 버린다. 결과에는 폐기한 action이 포함된다. |
| `finish` | `{}` | 현재 revision에서 episode를 끝낸다. 별도 report는 받지 않는다. |

agent가 읽고 쓰는 bbox는 전체 이미지 기준 0–1000 정수 `[x1,y1,x2,y2]`다. Runner와 저장 state에서는 원본 pixel `[x,y,w,h]`로 변환된다. label은 episode `categories` 중 하나여야 하고, 새 annotation ID는 Runner가 발급한다.

Runner에 전달된 모든 action 시도는 오류를 포함해 tool-call 예산을 하나 사용한다. 거절된 action은 state와 revision을 바꾸지 않는다. 기본 config는 episode당 30 calls와 500초를 허용한다. `finish`는 남은 예산과 무관하게 episode를 종료한다. AnnotRepair benchmark run은 데이터셋에 기록된 예산을 유지하며, fixture run은 `--max-tool-calls`·`--max-wall-time-s`로 override할 수 있다.

`annotrepair schemas --output DIR`는 `input.schema.json`, `state.schema.json`, `submission.schema.json`, `tools.json`을 내보낸다. `configs/schemas/`는 해당 runtime schema의 추적 사본이다.

## 코드 안내

| 파일 | 책임 |
|---|---|
| `src/annotrepair/schemas.py` | 단일 JSON Schema 계약, strict 검증, `parse_action`, config·입력 검증 |
| `environment.py` | `EpisodeEnvironment`(revision·원자적 patch·revert·예산·append-only 로그), 렌더링, pixel 전달 |
| `runner.py` | policy-neutral episode 루프, deadline, model usage 수집, 산출물 기록 |
| `observability.py` | run 산출물의 세션 검색, hash-chain 확인, read-only 상태 snapshot과 artifact 경로 확인 |
| `dashboard.py` | `SessionStore` 기반의 선택 설치 NiceGUI UI와 세션별 replay controller |
| `dashboard_reference.py` | 지정한 dataset과 session의 입력·이미지·reference binding을 확인하는 대시보드 전용 GT reader |
| `integrity.py` | trajectory 독립 replay, 자동 관측 렌더 검증, Pillow 버전·receipt 검증 |
| `matching.py` | ID 독립 최대 매칭과 관측 진단 |
| `metrics.py` | outcome 평가, op 단위 평가, 집계, bootstrap, paired 비교 |
| `source_semantics.py` | 원천별 class matching, group envelope 복원 단위, neutral region(crowd·ignore)과 coverage 처리 |
| `evaluation.py` | source-relative reference validation, preflight, Episode Success·ranking eligibility |
| `submission.py` | 공식 데이터와 학생 제출 JSON의 binding·최종 상태·실행 기록 검증 및 채점 |
| `agents.py`, `prompts.py` | DatasetDoctor 정책, 박스 codec, action 파서와 SYSTEM prompt |
| `models.py` | Qwen VLM backend(thinking budget forcing)와 test double |
| `collection/` | 12개 configured source adapter, split discovery, source catalog, collection validation |
| `collected_data.py` | 검증된 collection snapshot에서 self-contained test-only benchmark 생성·QA |
| `baseline.py` | 원천별 층화 기준셋 추출과 제작 목표 기록 |
| `prepare_benchmark.py` | 원천 수집, 후보 episode 사전 QA·보충, 정확한 크기의 benchmark 준비 |
| `dataset_verification.py` / `path_contract.py` | benchmark tree 해시 무결성 검증 및 contained dataset 경로 격리 |
| `data.py` | CPU 절차적 fixture 생성, 공용 annotation corruption 엔진 및 builder 헬퍼 |
| `cli.py` | `collect`·`prepare-benchmark`·`build`·`build-fixture`·`extract-baseline`·`export-public`·`validate`·`run`·`evaluate`·`compare`·`aggregate`·`dashboard`·`schemas`·`prepare-model`, frozen run manifest |
| `common.py` | canonical JSON·digest·`ProtocolError`·경로 격리 |
| `scripts/smoke.py` | CPU end-to-end smoke |
| `tests/` | 환경·replay·매칭·채점·agent·backend·CLI·데이터 테스트 |
| `configs/schemas/` | `annotrepair schemas` export 사본 |
