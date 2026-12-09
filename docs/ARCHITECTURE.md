# Architecture

구현 구조와 불변 조건. 사용법은 [README](../README.md), 세션 reader는 [DASHBOARD.md](DASHBOARD.md), 모델 계층은 [MODELS.md](MODELS.md), 데이터셋 내용은 [DATASET_CARD.md](DATASET_CARD.md).

## 1. 모듈 지도와 데이터 흐름

```text
data/AnnotRepair/input/ ─► Runner ◄──► DatasetDoctorAgent ──► ModelBackend
              │  EpisodeEnvironment: 상태 · 도구 · 예산 · hash chain
              ▼
  input_image · session.json · trajectory.jsonl · model_turns.jsonl · prediction.json · resources.json · receipt.json · observations/*.png
              │
              ├─► integrity.verify_trajectory ─────────────────────┐ (process)
              ├─► observability.SessionStore ─► ReplaySession.snapshot ─► dashboard.ReplayController ─► NiceGUI browser
              │                                                    │
              └─► metrics.evaluate_operations ◄─ ground_truth ─────┤ (operations; 검증된 trajectory만)
data/AnnotRepair/ground_truth/ ─► metrics.evaluate_outcome ─────────┤ (outcome)
                                                                   ▼
                         evaluation.evaluate_episode ─► metrics.aggregate_results ─► summary.json · csv · html
data/AnnotRepair/dataset_manifest.json ─► dataset_verification.verify_dataset ─► run/evaluate preflight
data/raw/ ◄─ prepare_benchmark.prepare_benchmark ─ collection.collect + candidate QA/refill
                              └─► collected_data.build ─► data/AnnotRepair/
```

| 모듈 | 책임 | 내부 의존 |
|---|---|---|
| `common.py` | canonical JSON·SHA-256 `digest`, `ProtocolError`, `PROTOCOL_VERSION`, 경로 격리(`contained_path`), semantic multiset·diff | — |
| `schemas.py` | 단일 JSON Schema 계약(strict integer), `parse_action`, config·input·annotation 검증, 도구 schema | common |
| `environment.py` | `EpisodeEnvironment`, `apply_operations`, `render_observation` | common, schemas |
| `runner.py` | `run_episode` 루프·deadline·산출물 | environment, schemas, common |
| `observability.py` | episode 산출물 검색, hash-chain 확인, read-only 상태 snapshot, 기록된 artifact 경로 확인 | common |
| `dashboard.py` | 세션 검색·selected-prefix replay UI, Init·GT 비교와 export | observability, dashboard_reference, optional NiceGUI |
| `dashboard_reference.py` | 지정한 dataset과 session의 입력·이미지·reference binding 확인, 표시용 GT 읽기 | common, observability, schemas |
| `integrity.py` | `verify_trajectory`(독립 replay) | common, schemas, environment의 순수 함수 2개 |
| `matching.py` / `metrics.py` | 최대 매칭·진단 / outcome·op 단위 평가·집계·bootstrap·paired 비교 | metrics → matching |
| `source_semantics.py` | native class matching, group unit, 원천별 neutral region·coverage 처리 | matching |
| `evaluation.py` | source-relative reference 검증, preflight, Episode Success, eligibility | integrity, metrics |
| `submission.py` | 공식 데이터 지문, episode 목록과 prediction 검증, 제출 성공 집계 | dataset_verification, schemas, matching, source_semantics |
| `agents.py`, `prompts.py` | DatasetDoctorAgent, box codec, action parser / system prompt | agents → models, prompts, schemas |
| `models.py` | Qwen VLM backend(thinking budget forcing, torch는 선택 의존성) | — |
| `collection/` | 원천·split별 수집, 정규화, catalog, collection snapshot 검증 | `collect`·`prepare-benchmark` 명령에서 선택적으로 PyYAML을 불러온다 |
| `collected_data.py` | 검증된 collection snapshot에서 test-only benchmark 생성·QA | collection, data, source semantics |
| `baseline.py` | 검증된 후보 데이터에서 원천별 층화 추출, 선택·목표 바인딩 | collected_data, dataset_verification, source_semantics |
| `prepare_benchmark.py` | 원천 수집, 후보 episode 사전 QA·보충, 정확한 episode 수의 benchmark 준비 | collection, collected_data, source semantics |
| `dataset_verification.py` / `path_contract.py` | benchmark tree hash 검증과 dataset 경로 격리 | common |
| `data.py` | procedural CPU fixture와 공용 annotation corruption engine | common, matching |
| `cli.py` | `collect`·`prepare-benchmark`·`build`·`build-fixture`·`extract-baseline`·`export-public`·`validate`·`run`·`evaluate`·`compare`·`aggregate`·`dashboard`·`schemas`·`prepare-model` 진입점, frozen run manifest, shard 분할·집계, 선택 UI 명령 | collector는 preparation 명령을 선택했을 때만 import |

replay는 `environment.py`에서 순수 함수 `apply_operations`·`render_observation`만 가져오고 환경의 상태 객체는 쓰지 않는다. 패치 의미와 렌더링의 정의가 한 곳에만 있어야 replay와 환경이 갈라지지 않는다.

`dashboard`는 `observability.SessionStore`를 쓰는 read-only 표시 계층이다. `cli.main`은 해당 명령을 선택했을 때만 `dashboard.py`를 import하고, NiceGUI도 `serve_dashboard` 안에서만 불러온다. 따라서 NiceGUI는 `[dashboard]` 선택 extra이고 다른 CLI 명령·기본 import 경로에는 필요하지 않다.

## 2. 데이터셋 레이아웃

`collection.collect`는 고정된 source snapshot을 만들고 자동 검증한다. `collected_data.build`는 검증된 snapshot에서 자체 완결형 test-only benchmark를 만든다. `prepare_benchmark.prepare_benchmark`는 수집 중 source annotation으로 후보 episode를 확인하고, known candidate conflict는 raw provenance와 함께 남긴 뒤 해당 source quota를 보충한다. 데이터 내용과 원천 범위는 [DATASET_CARD](DATASET_CARD.md)에 설명한다.

`extract-baseline`은 검증한 후보의 각 원천에서 객체 밀도와 박스 크기 구간을 만들고 오류 유형 비율을 반영해 5개씩 선택한다. 원래 snapshot에서 같은 seed로 다시 빌드한 입력·참조·이미지를 후보의 해시와 대조한 뒤 결과를 발행한다. 선택 기록과 모델 목표는 전용 `build_metadata` 파일에 저장되며 benchmark manifest의 파일 해시로 결속된다.

`export-public`은 전체 benchmark tree를 검증한 뒤 실행 설정과 public episode 목록을 복사한다. 각 목록 entry가 가리키는 입력 JSON 및 해당 입력의 이미지 path가 나머지 출력 파일을 정한다. 복사본을 manifest hash와 대조하고 새 디렉터리로 발행한다.

```text
data/raw/
  collection_manifest.json        ready 상태, source/split record, 파일 hash, content fingerprint
  collection_validation_report.json
  <source_key>/class_catalog.json  고정된 source release의 전체 native vocabulary
  <source_key>/<source_split>/
    images/                        수집한 원천 이미지 bytes
    annotations/                   공개된 경우 정규화한 원천 annotation
    source_metadata/               partition, provenance, native record, 보조 asset

data/AnnotRepair/
  benchmark.json                   frozen public config (예산, matching, tool 목록)
  dataset_manifest.json            benchmark 파일 전체 hash와 source policy binding
  input/                            ← 실행 경로는 입력과 이미지 asset을 여기서 읽는다
    episodes.json                  {episodes: [{episode_id, input, split: "test"}]}
    episodes/<ep>/input.json       task, image, source catalog label, policy, 오염된 state
    assets/<image>.<ext>           복사한 이미지 bytes
  ground_truth/                     ← evaluator와 dashboard reference reader만 접근
    episodes.json
    episodes/<ep>/reference.json   원천 reference, role, coverage, source provenance
  build_metadata/                   ← builder QA 전용; agent와 scoring input에는 포함하지 않는다
    build_config.json  build_report.json  provenance.json
    generation_logs/<ep>.json
```

- `collect`는 `configs/collection.yaml`을 사용하고 source와 native split identity를 보존하며 전체 source catalog를 기록한다. 원천 이미지 bytes는 그대로 복사하고 원천 filename을 provenance에 보존한다. Record는 decoder가 확인한 `encoded_image_format`과 filename 확장자 일치 여부를 기록하므로, 지원되는 확장자와 실제 encoded format의 불일치도 추적할 수 있다. Ready manifest를 발행하기 전에 staging snapshot을 검증한다. 기본 `total_images: 500`은 전체 원천·공식 partition에 나누어 요청하는 이미지 수이며 benchmark episode 수가 아니다. `--offline`은 로컬 source fixture·캐시를 사용하여 다운로드 없이 수집을 검증한다. 후보는 설정 seed(기본 42) 순서로 시도하고, partition당 기본 200 후보 한도 안에서 HTTP 404/410 또는 확인된 현재 라이선스 정책 거절만 재시도한다. `selection_receipts`는 후보 순위와 수락·거절 상태를 기록하며, 거절 사유·URL·원천 상태도 보존한다. 그 밖의 후보 오류는 수집을 실패시킨다. 설정된 원천은 [DATASET_CARD](DATASET_CARD.md)에 있다.
- 독립 `collect`의 기본 `total_images: 500`은 전체 원천·공식 partition에 나누어 요청하는 raw 이미지 수이며 benchmark episode 수가 아니다. `prepare-benchmark`의 기본 목표는 정확히 60 episode이며, 설정 원천에 균등하게 quota를 배정한다. Source candidate order는 collection seed(42), candidate episode QA와 최종 build는 builder seed(20261031)를 사용한다. `--offline`은 네트워크 다운로드 없이 로컬 fixture로 후보 수집과 benchmark 생성을 수행할 수 있다. QA가 `BuildConflict`, `SourcePolicyUndefined`, `InvalidVerifiedCoverage`를 반환한 후보는 target에서 제외되고, 수집된 image·annotation·metadata와 selection receipt는 raw snapshot에 남는다. 다른 malformed data나 예상하지 못한 오류는 fatal이며 quota가 다 차지 않으면 benchmark를 발행하지 않는다. Partition당 기본 최대 시도 수는 200이다.
- Annotation을 공개하지 않은 native partition은 각 최소 한 raw image를 target 밖에 `raw_only`로 기록한다. Annotation이나 reference를 만들지 않으며 build episode 후보로 쓰지 않는다. 설정된 partition에 접근할 수 없거나 수집·검증이 완결되지 않으면 ready collection manifest를 발행하지 않는다.
- 공개 annotation의 native box가 유한하고 너비·높이가 양수지만 이미지 경계를 벗어나면 box와 원천 좌표를 그대로 보존하고 record에 `build_eligible=false`, `build_exclusion.code=invalid_native_geometry`를 기록한다. 해당 record는 `build --episodes all`에서도 제외된다. Snapshot verifier는 보존된 box에서 벗어난 annotation 목록을 다시 계산해 exclusion metadata가 정확히 일치하는지 검사한다. `raw_only`인 hidden-GT record는 annotation을 갖지 않고 `build_eligible=false`로 별도 표시되며 geometry exclusion으로 취급하지 않는다. 비유한 box나 0 이하의 너비·높이는 수집 오류다.
- EXIF orientation `0`은 `unspecified`로 보존하고 encoded-image axes를 유지한다. Collector는 orientation 값 0–8만 허용하며, YOLO source format이 EXIF-oriented axes를 명시할 때만 orientation 1–8에 맞춰 좌표를 encoded-image axes로 변환한다.
- TACO는 publisher loader가 EXIF Orientation 3, 6, 8에서 사용한 이미지 축을 기준으로 native `xywh` box의 네 모서리를 역변환해 encoded-image axes에 저장한다. 변환은 box를 자르지 않으며, 원본 이미지 bytes와 source 좌표 값은 따로 보존한다. TACO의 Flickr 사진별 attribution/license와 OpenLitterMap native ODbL 공동 크레딧은 dataset release license와 별도 필드로 기록한다.
- Native split의 asset locator는 `split_assets` 설정으로 명시적으로 바꿀 수 있다. Override는 같은 pinned source release의 asset을 가리켜야 하며 effective locator와 확보된 asset identity 정보가 provenance에 기록된다. Range ZIP provenance에는 source URL, archive size, 제공된 ETag와 선택된 member hash가 남고, streamed TAR provenance에는 선택된 member hash가 남는다. 이 경로들은 전체 archive hash를 주장하지 않는다. Mirror 사용은 license 또는 attribution 확인을 대신하지 않는다.
- HTTP range archive read는 요청 range, 전체 크기, source identity를 확인하고 ETag가 제공되면 이를 비교한다. Truncated range는 제한된 횟수만 재시도하며, 잘못된 range나 source mismatch는 수집 실패로 처리한다.
- `prepare-benchmark`는 source별 exact quota를 채운 record ID만 `build`에 전달한다. 준비된 benchmark는 정확히 요청한 수의 `split=test` episode를 갖는다. 목표를 채울 수 없으면 partial benchmark를 발행하지 않는다.
- 독립 `build --episodes N|all`은 검증된 collection snapshot만 받아 `split=test`인 benchmark episode를 만든다. `all`은 build-eligible record 전체를 대상으로 하며 raw-only 및 invalid-native-geometry record는 제외된다. 선택된 레코드에서 다른 build 제약 충돌이 발생하면 부분 benchmark를 발행하지 않고 해당 conflict에서 실패한다. conflict record를 조용히 건너뛰지 않는다. 선택된 이미지 bytes를 `input/assets/`로 복사하고, 오염 상태는 `input/`, reference와 source-semantic role은 `ground_truth/`, 생성 기록은 `build_metadata/`에 쓴다.
- `dataset_manifest.json`은 benchmark tree 전체, source-policy fingerprint, collection fingerprint를 결속한다. Manifest 자체도 run manifest에 결속된다. `evaluate`는 채점 전에 내장 manifest와 파일 hash 전체를 검사한다.
- `data/AnnotRepair/`는 입력 image bytes와 evaluator reference를 자체 포함한다. `run`과 `evaluate`는 이 benchmark만 읽으며 원본 `data/raw/` snapshot이 없어도 된다.
- **오류 주입**: 빌더는 scored reference인 원천 instance와 group envelope에서 오류 한 건을 생성한다. 허용 클래스 수와 채점 대상의 밀도·박스 크기에 따라 오류 후보의 가중치와 좌표 변형 폭을 정한다. Crowd/ignore unit과 source coverage는 source profile을 따른다. 평가와 같은 semantic matcher로 초기 FP·FN과 원본 박스를 유지한 TP를 검증한다.
- **Group semantics**: 원천 group은 외곽 box를 target으로 삼는 reference unit 하나다. 외곽 box 안 객체의 prediction은 group reference를 만족하지 않는다. Instance와 group은 role count를 분리해 보고한다.
- **복구 QA**: 빌더는 환경 연산 한 번으로 정상 상태를 복구할 수 있는지 확인한다. 가능한 편집을 찾지 못하면 `build`가 conflict로 실패한다. 실행 예산은 `finish`를 포함해 30 tool calls 또는 500초다.
- **접근 경계**: agent는 input과 이미지 asset만 받는다. Evaluator는 `ground_truth/` reference를 읽는다. `build_metadata/`는 build QA에만 쓰며 benchmark verification은 파일 bytes만 hash로 확인한다. 성능 점수 산출에는 metadata 내용을 사용하지 않는다. Dashboard reference reader는 별도 표시 경로다.
- **Fixture**: `build-fixture`는 CPU software check용 절차적 dataset을 만든다. 자연 이미지 성능 자료가 아니다.

## 3. Episode 생명주기

환경은 `snapshots`에 활성 branch의 annotation state를 보관한다. Revision 0은 입력 state이며, 성공한 생성·편집·삭제마다 revision이 하나 늘어난다. `history`에는 성공한 변경 action과 resolved operation이 기록된다.

| 도구 | 효과 |
|---|---|
| `create_annotation` | 한 annotation을 추가한다. Runner가 `n_NNNN` ID를 발급하고 전체 candidate state를 검증한 뒤 revision을 늘린다. |
| `edit_annotation` | 현재 annotation 하나의 label 및/또는 bbox를 바꾼다. no-op은 `INVALID_EDIT`이며 상태를 바꾸지 않는다. |
| `delete_annotation` | 현재 annotation 하나를 삭제한다. |
| `revert` | 현재보다 앞선 활성 revision으로 돌아간다. 해당 revision 뒤의 snapshots와 모델용 active history를 제거하고 revision 번호를 재사용한다. |
| `finish` | 빈 인자로 현재 revision에서 episode를 끝낸다. |

Create·edit·delete는 전체 후보 state를 strict schema, 중복 ID, allowed category, 이미지 경계 규칙으로 검사한다. 오류는 state와 ID counter를 바꾸지 않는다. `semantic_changed`는 `(label, bbox)` multiset을 비교하므로 ID 변경만으로 의미상 state가 달라지지 않는다.

Runner는 매 agent turn 전에 현재 state와 모든 이전 active revision을 포함한 observation을 만든다. 전체 입력 이미지를 overlay와 함께 렌더하며 긴 변은 `max_dimension`(기본 1024)을 넘지 않도록 비율을 유지해 축소한다. Overlay에는 annotation box, ID, label이 들어간다. Observation에는 현재 전체 annotation 배열, State History 배열, image metadata와 남은 budget이 포함된다.

모든 Runner action 시도는 성공 여부와 관계없이 tool-call budget을 하나 사용한다. `MALFORMED_JSON`, `INVALID_ARGUMENT`, `UNKNOWN_TOOL`, `INVALID_EDIT`, `TOOL_FAILURE` 등 오류는 state를 바꾸지 않는다. 시간 제한을 넘은 action은 전이를 수행하지 않는다. 마지막 허용 call에서 `finish`하면 정상 종료한다.

종료 상태는 `finished`, `timeout`, `budget_exceeded`, `agent_error`, `interrupted`다. `prediction.json`은 episode·image ID, final revision, 최종 annotation state와 termination을 담는다.

## 4. Runner

`run_episode(public_input, config, asset_root, output_dir, agent, *, attestation_key=None)`가 매 episode의 상태·픽셀·예산·산출물을 소유한다.

1. `EpisodeEnvironment`가 config·input·이미지 크기를 검증하고 원본 이미지 hash와 `start` event를 기록한다. 이미 trajectory가 있는 출력 경로는 거절한다.
2. 검증한 원본 image bytes를 `input_image`에 저장하고, `session.json`에 UTC `started_at`, `public_input`, agent 이름, frozen config와 budget, `image_artifact`, `image_sha256`을 기록한다.
3. `agent.reset(public_input, tool_schemas())`로 episode policy 상태를 초기화한다. 모델 가중치는 episode 사이 유지하고 backend 대화 상태는 초기화한다.
4. 매 turn `env.observe()`가 overlay image와 active history를 만들고 `env.deliver()`가 그 PNG pixels를 agent에 전달한다. Runner는 `agent.act(last_result, pixels, observation=observation)`을 부른 뒤 모델 사용량과 raw model turn을 기록하고 action 하나를 환경에 보낸다.
5. Deadline 초과는 `timeout`, KeyboardInterrupt는 `interrupted`, 그 밖의 agent 예외는 `agent_error`로 기록한다. Deadline 뒤 돌아온 policy의 action은 실행하지 않는다.
6. `agent_metadata.json`에 policy/model metadata, runtime 정보와 config fingerprint를 기록한다.

`model_turns.jsonl`의 각 행은 `model_usage` event의 `seq`에 모델 응답, 파싱 결과, token·시간 및 backend가 반환한 `thinking_text`(있을 경우)를 연결한다. 각 turn의 이미지는 `observations/obs_NNNN.png`에 저장된다.

Deadline은 episode wall-clock budget이다. Runner는 policy reset/inference를 deadline guard로 감싸고, 환경은 상태 전이 직전에 한 번 더 확인한다. Qwen backend는 남은 시간을 generation `max_time`으로 전달한다.

결정적 식별자는 Runner call `c_NNNN`, observation `obs_NNNN`, create로 발급한 annotation `n_NNNN`이다. Trajectory `seq`는 모든 event에 걸쳐 증가하며 revert로 되돌아가지 않는다.

## 5. Trajectory와 무결성

`trajectory.jsonl`은 event당 한 줄이며 공통 필드는 `seq`, `kind`, `episode_id`, `image_id`, `elapsed_s`, `previous_hash`, `event_hash`다. `event_hash`는 이전 hash를 포함한 canonical JSON event의 SHA-256이며, 첫 `previous_hash`는 64개의 0이다.

| kind | 내용 |
|---|---|
| `start` | input·config·image·초기 state hash, protocol version `"3.0"`, renderer metadata |
| `observation` | 현재 revision과 전체 state, 과거 active State History, 예산, 자동 생성 overlay image metadata와 hash |
| `delivery` | agent에 전달한 observation ID, observation hash, revision과 pixels artifact hash·크기 |
| `model_usage` | observation에 binding된 token·latency·VRAM 사용량 |
| `call` | action 시도, call ID, 당시 revision |
| `result` | status와 tool data/error, 사용 후 예산, 결과 state hash와 transition time |
| `abort` / `end` | abort reason/detail, 또는 최종 revision·prediction hash·합산 resources |

`integrity.verify_trajectory`는 episode input과 verified assets로부터 state를 재구성한다. Protocol version과 input/config/image binding, 연속 event sequence, hash chain, observation state history, 실제 PNG bytes, call/result 짝, call budget, 각 tool transition, 종료 state와 resource totals를 검증한다. Create/edit/delete는 `apply_operations`를 통해 한 건씩 재적용하며, revert는 목표 revision 뒤의 활성 state와 history를 자른다. 검증 실패는 `valid_trajectory=false`이며 해당 episode는 trusted-only 품질 집계에서 제외된다.

Renderer PNG bytes를 비교하므로 trajectory 시작 시 기록한 Pillow 버전과 replay 환경 버전이 달라 자동 관측이 포함된 trajectory는 유효하지 않다. Pillow는 정확 pin을 유지한다.

### 세션 검색과 snapshot

`observability.SessionStore`는 run 디렉터리 아래 episode 산출물을 찾고 descriptor를 만든다. `ReplaySession.snapshot(seq)`는 `0..len(events)`의 선택 prefix에서 annotation state, revision, state history, active action history, append-only action audit, events/logs, model usage·turns, resources, budget과 prefix에 기록된 image artifact를 반환한다. 초기 state는 `session.json`의 public input에서 읽는다. 각 성공한 create/edit/delete 결과를 상태로 재적용하고 `state_sha256`를 대조하며, 성공한 `revert`는 대상 checkpoint 뒤의 상태와 actions를 active branch에서 제거하고 revert 결과를 active action history에 남긴다. Event sequence와 audit action은 append-only여서 revert 후 revision 번호가 다시 쓰여도 event와 hash로 구분된다. Reader는 JSONL hash chain, seed와 trajectory 시작의 binding, model turn의 event binding을 확인한다. 시작 event의 protocol이 reader와 다르거나 session seed가 없으면 annotation replay는 unavailable이지만 해당 session의 기록 event와 artifact는 탐색할 수 있다. `safe_artifact_path`는 session에 기록된 경로만 열고 image artifact hash를 다시 확인한다. 이 reader의 replay 검사는 표시용 검증이며 `integrity.verify_trajectory`의 전체 도구 전이·렌더 검증을 대신하지 않는다. API와 필드 설명은 [DASHBOARD.md](DASHBOARD.md)에 있다.

### Dashboard UI

`dashboard.ReplayController`는 브라우저별 선택 session과 event sequence를 관리한다. NiceGUI 화면은 Init·Current·GT를 항상 함께 표시한다. Current는 선택 prefix의 state이고 Init은 snapshot의 고정된 `initial_state`이며 GT는 지정한 dataset의 reference다. 세 보기를 Init·Current·GT 순서로 나란히 표시하고 좁은 화면에서는 세로로 배치한다. 재생 시 Current만 바뀐다. 모든 annotation preview는 검증된 같은 원본 이미지와 좌표 변환을 사용하고 긴 변을 최대 1024px로 줄여 `id | label`을 표시한다. 오른쪽 inspector는 표시한 보기별 class count와 annotation의 pixel xywh를 둔다. Current에서 원본 image를 쓸 수 없거나 state replay가 unavailable이면 선택 prefix의 마지막 기록 observation PNG를 그대로 보여 주고, caption에 그 revision/event와 `Source unavailable` 또는 `Replay unavailable`을 표시한다. Init·GT는 원본 image가 없으면 preview를 표시하지 않는다.

`dashboard --dataset`은 대시보드 전용 `ReferenceStore`를 연결한다. 이 reader는 dataset의 input fingerprint와 이미지 SHA-256을 session에 대조하고 reference의 episode·image binding 및 run에 기록된 reference fingerprint를 확인한다. GT에는 review status·completeness·run reference 대조 여부를 표시하고, 읽을 수 없으면 사유를 해당 보기에 표시한다. Reference는 agent·backend·trajectory·snapshot export에 포함되지 않으며 evaluator 채점이나 `build_metadata` 접근을 수행하지 않는다.

왼쪽 history는 ID·run·episode·task 검색, status 및 KST 날짜 필터와 페이지당 40개 항목을 제공한다. 같은 선택 prefix가 replay controls, Current, telemetry, event detail과 export의 기준이다. `Execution details`에는 active Action History와 State History, append-only tool workflow와 event terminal, model input/response/기록된 thinking text, initial-to-current diff, annotation 및 raw event JSON을 둔다. 기록 값만으로 계산할 수 없는 telemetry는 `not recorded`로 표시한다. `Downloads`는 prefix 기준 `replay.json`, `transcript.json`, replay 가능한 경우 `annotations.json`·`annotations.csv`, 그리고 해당 prefix의 recorded image artifact를 브라우저에 전달한다. timer가 run 파일을 다시 읽고 NiceGUI가 브라우저 화면을 갱신한다. 직접 seek는 live follow를 끄며 Play는 timer tick마다 event 하나씩 이동한다. live follow는 새 기록의 끝을 따라간다. UI는 실행 중 agent에 직접 연결하지 않는다.

`Execution details`의 elapsed·model latency·tokens/s는 선택 prefix의 기록 값에서만 계산한다. 필요한 측정값이 없으면 값을 만들지 않고 unavailable로 표시한다. 완료 이벤트가 없는 세션은 `unfinished`이며, 실행 프로세스가 현재 살아 있는지는 reader가 알 수 없다.

**Receipt**: `receipt.json`은 `{protocol_version, episode_id, image_id, input_sha256, config_sha256, image_sha256, prediction_sha256, trajectory_head, event_count}`이고, `--key-file`이 있으면 `canonical_json(receipt)`의 HMAC-SHA256이 `hmac_sha256`로 붙는다. 검증 쪽이 같은 키를 주면 receipt 재구성·서명 비교 후 `attestation_verified=true`. hash chain은 변조를 *탐지*하지만 작성자를 *인증*하지 않으므로 공식 eligibility에는 operator 키가 필요하다. 로컬 Python 객체는 OS 보안 경계가 아니다 — 신뢰할 수 없는 정책은 별도 프로세스·컨테이너에서 실행해야 한다.

## 6. Agent 입력과 prompt

`DatasetDoctorAgent`는 한 turn에 action 하나를 선택한다. `prompts.SYSTEM`은 annotation 보존 규칙, box 기준, 다섯 도구의 예시, 한 응답에 JSON action 하나를 내라는 형식을 제공한다. 불확실한 annotation은 유지하며 명백한 오류만 고치도록 안내한다.

각 모델 요청은 system prompt와 다음 구획으로 구성된 USER text, 현재 overlay image 한 장으로 새로 만든다.

- task, episode별 allowed categories, 남은 tool-call 수
- `Action History`: 각 시도 action, 성공·실패, 결과/error, revision 변화. Revert는 버린 action 내용을 설명한다.
- `State History`: 현재 active branch의 과거 revision마다 전체 annotation JSON array
- `Current State`: 현재 revision과 전체 annotation JSON array

History는 요약하거나 자르지 않는다. Documents와 남은 wall time은 USER에 넣지 않는다. Backend가 정확한 token counter를 제공하면 agent는 output reserve를 뺀 context limit을 검사하며, 초과 시 명시적 `AgentError`를 낸다.

## 7. 채점 파이프라인

1. **benchmark 검증**: `run`과 `evaluate`는 내장 `dataset_manifest.json`으로 benchmark 전체 파일의 누락·추가·변경을 확인한다. `run`은 선택한 dataset binding을 run manifest에 고정하고, `evaluate`는 run binding이 같은지 확인한다. 실패는 `verification_report.json`에 남기고 성공 평가를 발행하지 않는다.
2. **reference 사전 검사**: 점수화하는 run은 선택한 모든 input/reference binding과 source semantics를 실행 전에 검증한다. `--no-evaluate`는 reference를 읽지 않고 공개 input만 사용한다.
3. **source-relative outcome**: 수집 reference는 원천 annotation 재구성 기준으로 평가한다. `review_status=not_reviewed`와 `complete=false`를 유지하며 `evaluation_mode=source_relative`로 채점한다. 자동 구조 검증은 사람 검수나 완전성을 뜻하지 않는다. 이 경로에는 `--allow-unreviewed`가 필요하지 않다.
4. **semantic matching**: instance와 group envelope를 native label·IoU에 따라 일대일 matching한다. Crowd/ignore region과 부분 주석 coverage는 원천 profile이 결정한다. Outcome, clean-content preservation, operation 분류, builder QA가 같은 semantic matcher를 사용한다.
5. **process**: `integrity.verify_trajectory`는 tool transition, pixel 전달, call 예산, 종료 상태, 자원을 독립 replay한다. 검증에 실패한 trajectory는 trusted-only 품질 집계에 포함하지 않는다.
6. **operation과 성공 판정**: 유효 trajectory의 create/edit/delete와 revert를 reference 기준으로 분류한다. Episode Success는 최종 FP=FN=0(클래스 일치·IoU ≥ 0.75), 유효 trajectory, 정상 finish, 예산 준수를 모두 요구한다. 초기 TP는 최종에 정답으로 매칭되면 충분하며, IoU 변화·정확한 좌표 보존·편집 경로는 성공 조건이 아니다. Clean-content 보존과 operation 분류는 진단 지표다. 주 평가 지표 `episode_success_rate`는 전체 episode를 분모로 한다.
7. **eligibility와 보고**: source-relative 결과는 원천 annotation에 대한 점수다. `ranking_eligible`은 human-reviewed complete reference, 유효 trajectory, 검증된 HMAC을 요구한다. 집계는 trusted-only 및 all-episode view, source별 층화, group bootstrap, operation 지표, 자원을 `summary.json`, `summary.csv`, `index.html`, episode별 `evaluation.json`에 기록한다.
8. **paired comparison**: 두 검증 run의 같은 episode를 짝지어 B−A와 `original_group` bootstrap 신뢰구간을 계산한다.

`evaluate`가 dataset 검증과 trajectory replay를 통합하므로 별도 `verify` CLI 명령은 없다. 성능 점수를 계산할 때 `build_metadata/` 내용을 읽지 않는다. 전체 tree 검증은 해당 파일의 bytes만 hash로 확인한다.

Matching·보존·Episode Success·bootstrap·operation 평가 규칙은 [README의 채점](USAGE.md#채점)을 참조한다.

### 제출 JSON 평가

`evaluate-submission`은 검증된 공식 데이터셋의 manifest 파일 SHA-256과 제출의 `dataset_fingerprint`를 대조한다. 공식 benchmark 설정과 episode 목록을 대조하고 제출이 모든 episode와 image ID를 한 번씩 제공하는지 확인한다. 예측과 선언된 실행 기록도 검사한다. 원천 profile이 정한 채점 대상 reference에 클래스·IoU 기준으로 일대일 매칭한다. 미매칭 예측은 FP에 포함한다. 성공률의 분모는 지정한 공식 데이터의 전체 episode 수이며 현재 공식 데이터에서는 60이다. [학생 제출 계약](USAGE.md#학생-제출-채점)

### Shard 집계 계약

`run --shard I/N`은 `_selected`가 만든 frozen config와 pool을 그대로 쓰고 실행 대상만 `pool[I::N]`으로 줄인다. 그래서 shard의 `config_fingerprint`·`scale_id`·episode별 `evaluation.json`은 전체 pool을 한 번에 돌린 run과 같은 형태이고, manifest의 `pool{fingerprint=digest(episodes), episodes}`가 전체 목록을, `shard{index, count, episode_ids}`가 실행분을 고정한다. `evaluate`는 shard의 `episodes`가 기록된 pool의 round-robin 조각인지 확인한 뒤 그 조각만 채점한다.

`aggregate`는 출력 디렉터리를 만들기 전에 다음을 모두 확인하고, 실패하면 필드나 episode를 밝혀 거절한다.

1. 모든 `--run`이 `format`이 맞는 shard run이고 `status=completed`이며 `benchmark.json`이 `config_fingerprint`와 맞다.
2. manifest에서 shard 한정 필드(`created_utc`·`finished_utc`·`preparation_time_s`·`status`·`completed_episodes`·`episodes`·`shard`·`last_evaluated_utc`와 `agent.model`의 `device`·`model_load_time_s`·`memory`)를 뺀 나머지가 shard 간에 완전히 같다 — source·frozen config fingerprint, dataset 이름, `selection`, `pool`, agent identity, `thinking_budget`, attestation·`allow_unreviewed`, model metadata(model id·resolved revision·dtype·pixel/token 한도·generation config·GPU 모델), 패키지 버전, 파일별 구현 해시, 재평가 기록. 거절 메시지는 다른 경로를 점 표기로 나열한다.
3. `count`가 같고 `index`가 0..N−1을 정확히 한 번씩 덮는다.
4. episode 집합이 서로소이고 합이 pool과 같으며, shard마다 `episodes`가 `pool[index::count]`와 행 단위로 일치한다.
5. 모든 episode에 `evaluation.json`이 있고 `episode_id`·`config_fingerprint`·`input_fingerprint`·`agent`가 manifest와 맞다.
6. `--dataset`이면 source config를 대조하고 `evaluate`와 같은 preflight·replay·채점(`_scored`, 쓰기 없음)을 shard 디렉터리에서 다시 수행해 저장된 평가와 한 필드라도 다르면 거절한다. 채점은 결정적이어서 정상 shard는 같은 값이 나온다.

출력은 일반 run 디렉터리다. episode 디렉터리는 shard 파일을 hard link한 실제 디렉터리이며, `evaluate`는 `evaluation.json`을 임시 파일 + rename(`write_json`)으로 교체한다. manifest는 공통 run field에 pool 순서의 `episodes`, 합산 `preparation_time_s`, shard provenance를 더한다. 최상위 `implementation`은 shard를 실행한 코드, `aggregation.implementation`은 `aggregate`를 실행한 코드의 해시다. 요약은 pool 순서의 episode rows로 계산한다.

## 8. Agent 계층

`BaseAgent`는 Runner가 호출하는 `reset`, `set_deadline`, `pop_model_usage`, `metadata` 인터페이스를 제공한다. `DatasetDoctorAgent`는 반드시 `norm1000_xyxy` box format을 제공하는 backend를 받는다. Agent는 action을 반환할 뿐이며 state·trajectory·prediction을 직접 쓰지 않는다.

**Box codec** (`Norm1000Codec`): 모델 box는 전체 이미지 기준 0–1000 정수 `[x1,y1,x2,y2]`; 환경과 저장 state의 box는 original-pixel `[x,y,w,h]`다. Decode는 이미지 경계 안으로 유지하고, 각 변이 2 grid unit 미만이거나 뒤집힌 bbox를 거절한다. 현재 annotation의 bbox를 그대로 보낸 edit은 원래 pixel bbox를 보존한다. Box 계약은 [MODELS](MODELS.md#box-format)에 설명돼 있다.

**Action 파싱과 검증**: agent는 응답에서 JSON object 하나를 추출해 runtime tool schema로 검증한다. JSON에 여분의 action field, 알 수 없는 tool, 잘못된 인자나 퇴화 box가 있으면 실행하지 않는다. No-op edit와 퇴화 box는 같은 turn에서 한 번 다시 요청한다. 재생성 뒤에도 실행할 수 없으면 invalid action을 Runner에 보내고 해당 tool call을 기록한다. 내부 `model_turns`에는 원문·오류·USER text·usage가 보존된다.

**Budget과 progress guard**: 남은 call이 1이면 모델 호출 없이 `finish`를 반환한다. 8회 연속 Runner action이 새 semantic state를 만들지 못하면 다음 turn에 `finish`한다. 두 guard 모두 실제 `finish` tool call을 사용하며 결과는 일반 trajectory에 남는다.

**Model context**: 각 inference는 SYSTEM + 현재 문장형 USER + current overlay image 한 장이다. State History와 Action History는 active branch를 전부 포함한다. Qwen backend의 정확한 token count가 `max_input_tokens - reserved_output_tokens`를 넘으면 context를 자르지 않고 episode가 명시적으로 실패한다. Backend 생성·thinking 설정은 [MODELS](MODELS.md)에 기술한다.
