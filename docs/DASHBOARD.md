# 세션 대시보드

`annotrepair dashboard`는 저장된 episode run을 검색하고 trajectory event prefix별 state를 보여 주는 선택 설치형 NiceGUI UI다. run 산출물을 읽기만 하며 agent 실행이나 evaluator를 호출하지 않는다.

## 설치와 실행

```bash
uv pip install -e '.[dashboard]'
annotrepair dashboard
# 또는 명시적으로 지정할 때
annotrepair dashboard --runs-root runs
# GT도 표시할 때
annotrepair dashboard --runs-root runs --dataset data/AnnotRepair
```

| 옵션 | 기본값 | 설명 |
|---|---|---|
| `--runs-root` | `runs` | episode run을 재귀 검색할 기존 디렉터리 |
| `--dataset` | 지정하지 않음 | session과 입력·이미지가 일치하는 GT reference를 읽을 dataset |
| `--host` | `127.0.0.1` | HTTP 서버 bind host |
| `--port` | `8080` | HTTP 서버 port (`1..65535`) |
| `--refresh-interval` | `1.0` | 새 기록을 확인하고 재생을 진행하는 간격(초, 양의 유한값) |

서버는 기본 `http://127.0.0.1:8080/`에서 대기하며 브라우저를 자동으로 열지 않는다. NiceGUI는 이 명령에서만 import한다.

## 화면과 event replay

데스크톱 화면은 왼쪽 session history, 가운데 image와 replay controls, 오른쪽 current state inspector로 구성된다. History는 ID·run·episode·task 텍스트 검색, `all`·`running`·`completed`·`failed` status 필터, KST 기준 시작 날짜의 inclusive 범위, 페이지당 40개 항목을 제공한다. Session card에는 episode, task, run, 시작 시각, event 수와 annotation replay 불가 사유를 표시한다. `running`은 UI에서 `Unfinished`로 보이며 process가 현재 살아 있는지는 나타내지 않는다.

가운데 image는 Init·Current·GT 순서로 항상 나란히 표시하고 좁은 화면에서는 세로로 배치한다. Init은 수리 전 초기 annotation, Current는 선택 sequence까지 재생한 state, GT는 지정한 dataset의 reference다. Init과 GT는 고정되며 재생 시 Current만 갱신된다.

모든 annotation은 검증된 `input_image` 위에 그린다. 긴 변이 1024px보다 크면 비율을 유지해 표시용으로 줄이고, 같은 source 좌표 변환을 적용해 pixel xywh box와 `id | label`을 표시한다. 오른쪽 inspector는 표시한 각 보기의 annotation 수, class별 count, label·ID·pixel xywh를 보여 주며 Current에는 revision도 표시한다. Replay가 불가능하면 Current·Init의 state 기반 image·목록·diff 대신 사유를 보여 준다. Current에서 source image를 사용할 수 없지만 prefix에 기록된 observation이 있으면 가장 최근 PNG를 그대로 표시하고 caption으로 해당 image의 revision/event와 `Source unavailable` 또는 `Replay unavailable`을 알린다. Init·GT는 source image가 없으면 image를 표시하지 않으며 다른 state의 observation을 대체 이미지로 쓰지 않는다.

GT caption에는 reference의 review status, completeness, run reference fingerprint 대조 여부를 표시한다. Collected benchmark reference는 `not_reviewed`와 completeness 미확인 상태를 보인다. Dataset 미지정·reference 부재·binding 불일치는 `GT unavailable`과 사유로 표시하고 Current·Init은 계속 탐색할 수 있다. Annotation ID는 보기별 식별자이며 Init·Current와 GT 사이의 객체 대응을 뜻하지 않는다.

Slider, 처음·이전·재생/정지·다음·마지막 버튼으로 `0..event_count` sequence를 이동한다. `0`은 event 전의 초기 state다. Live follow가 기본으로 켜져 새 기록 끝을 따라간다. Slider나 seek로 위치를 바꾸면 follow가 꺼지고, Play는 refresh tick마다 event 하나씩 전진한다. Current와 실행 상세·다운로드는 선택한 같은 prefix를 사용한다.

## 상세와 다운로드

`Execution details`는 선택한 prefix의 다음 내용을 제공한다.

- 측정된 elapsed, 마지막 model latency, 전체 기록이 있을 때의 output tokens/s, 남은 예산과 termination. 기록되지 않은 값은 `not recorded`로 표시하며 추정하지 않는다. Tool-call 사용량에는 실패 호출도 포함된다.
- `Action History`와 `State History`는 현재 active model branch를 보여 준다. 각 state는 revision과 만든 event sequence로 구분한다. Revert는 target checkpoint 뒤의 상태와 actions를 branch에서 제거하고, revert 결과는 active history에 남긴다.
- Sequential tool workflow와 event terminal은 append-only audit로 전체 시도와 결과를 보여 준다. Event sequence는 계속 증가하며 revert로 되돌아가지 않는다.
- 기록된 model input·response·`thinking_text`, initial-to-current annotation diff, 선택 annotation JSON, prefix의 raw event JSON.

`Downloads`는 선택 prefix에서 만든 `replay.json`, `transcript.json`, state replay가 가능한 경우 `annotations.json`·`annotations.csv`를 브라우저로 전달한다. 그 prefix에 기록된 `input_image`와 observation PNG도 각각 다운로드할 수 있다. 다운로드를 run 디렉터리에 저장하지 않는다.

## Run artifact와 접근 경계

| 경로 | 내용 |
|---|---|
| `input_image` | Runner가 검증한 episode 원본 이미지 bytes |
| `session.json` | 시작 시각, public input, agent, config·budget, source image artifact와 SHA-256 |
| `trajectory.jsonl` | sequence와 hash chain을 가진 event log |
| `model_turns.jsonl` | `model_usage` event sequence에 연결된 model input·response 기록 |
| `observations/obs_NNNN.png` | Runner가 각 agent turn 전에 자동 생성한 현재 state overlay |

`SessionStore`는 run root 아래의 session seed, trajectory, model-turn·agent metadata sidecar, 상위 run manifest와 session에 기록된 artifact만 읽는다. `data`, `raw`, `ground_truth`, `build_metadata`, `.git`, `.venv`, `__pycache__` 디렉터리와 symbolic link는 탐색하지 않는다. Dataset reference와 `prediction.json`을 읽지 않으며 evaluator 채점을 수행하지 않는다. Artifact 경로는 session 디렉터리 안으로 제한하고, source와 observation image는 저장된 SHA-256을 다시 확인한다.

`--dataset`을 지정한 경우 별도의 대시보드 전용 reader가 해당 dataset의 `input/episodes/<episode>/input.json`, input 원본 이미지, `ground_truth/episodes/<episode>/reference.json`을 읽는다. 지정한 dataset 밖으로 벗어나는 경로와 symbolic link를 거부하며 `build_metadata`를 읽지 않는다. GT는 agent·backend·trajectory·snapshot export에 전달하지 않고 브라우저 표시용으로만 사용한다.

## Python reader API

NiceGUI 없이 `SessionStore`와 `ReplaySession`을 사용할 수 있다.

```python
from annotrepair.observability import SessionStore

store = SessionStore(".claude/reviews")
sessions = store.list_sessions(query="audit", status="completed")
session = store.load_session(sessions[0]["id"])
snapshot = session.snapshot(len(session.events))
```

`list_sessions(query="", status="all", since=None, until=None)`는 ID·run·episode·task를 대소문자 구분 없이 검색한다. Status는 `all`, `running`, `completed`, `failed` 중 하나이며 종료 event의 termination을 기준으로 한다. 종료 event가 없으면 `running`이다. `since`와 `until`은 `YYYY-MM-DD` 형식의 inclusive 날짜이며 Asia/Seoul 기준으로 비교한다. 목록은 시작·마지막 event만 읽어 descriptor를 만든다.

`snapshot(seq)`는 `0..len(events)`를 받는다. 반환값에는 `state`, 고정된 `initial_state`, `revision`, `current_state`, active `state_history`·`action_history`, append-only `action_audit`, `diff`, prefix `events`·`logs`, `budget`, `resources`, `model_usage`, 연결된 `model_turns`, 기록된 `artifacts`, image 정보, `replay_available`과 `replay_unavailable_reason`이 있다. Annotation state replay에는 `session.json`의 seed가 필요하고, 시작 event가 있으면 그 protocol이 reader와 일치해야 한다. 조건을 만족하지 않아도 세션은 목록에 남고 event와 안전하게 읽을 수 있는 artifact는 탐색할 수 있다.

`session.public_input`은 기록된 입력의 독립 사본이다. 대시보드 전용 `dashboard_reference.ReferenceStore(dataset).load_reference(session)`는 지정한 dataset의 입력 fingerprint와 원본 이미지 SHA-256을 session에 대조하고 episode·image ID와 기록된 reference fingerprint를 확인한다. 반환값은 `annotations`, `review_status`, `complete`, `run_reference_verified`이며, run에 reference fingerprint가 없으면 마지막 값은 `False`다. Collected benchmark의 reference는 source annotation 재구성을 위한 것이며 dashboard reader는 이 상태를 바꾸거나 source annotation의 human review를 주장하지 않는다. Reader는 reference annotation을 검증하지만 evaluator 채점은 수행하지 않는다. Reference는 session snapshot에 포함되지 않는다.

Reader는 complete JSONL 행의 연속 sequence·hash chain, seed와 시작 event의 input·state·image binding, model turn의 event binding을 검사한다. Snapshot replay는 성공한 create/edit/delete 결과를 active state에 적용하고 state hash를 검사하며, revert 뒤 state history와 active actions를 대상 checkpoint로 복원한다. 이는 표시를 위한 replay 검사이며 `integrity.verify_trajectory`의 전체 tool transition·실제 image byte 재검증과 동일한 채점 검증이 아니다. 끝의 개행 없는 JSONL 행은 아직 기록 중인 행으로 무시한다. 새 append를 읽으려면 기존 snapshot을 재사용하지 말고 `store.load_session(session_id)`를 다시 호출한다.
