# Models

VLM backend(`models.py`). 사용법은 [README](../README.md), 구조는 [ARCHITECTURE](ARCHITECTURE.md).

## 모델 프로필

| 항목 | 값 |
|---|---|
| 모델 | `Qwen/Qwen3.5-4B` (`--model-id`). `AutoModelForImageTextToText`, `trust_remote_code=False`. checkpoint의 `architectures`는 정확히 1개이고 로드된 클래스명과 같아야 한다 |
| revision | `--model-revision`(미지정이면 로컬 캐시의 기본 ref). 로드 후 요청값을 `requested_revision`, 실제 snapshot commit을 `resolved_revision`으로 기록 |
| precision | BF16 기본, `--dtype float16` 선택. **양자화 없음**(양자화 모델이면 `ModelError`) |
| device | 단일 CUDA 장치(`device_map={"": device}`). `--device`(기본 `cuda:0`)는 `cuda*`만 허용하며 물리 GPU는 `CUDA_VISIBLE_DEVICES`로 고른다 |
| thinking | 켬(`enable_thinking=True`). 호출마다 thinking 1024 token에서 `</think>`를 강제하고 답만 쓴다 → [Thinking 제어](#thinking-제어) |
| 실패 정책 | CPU, OOM, 양자화, 선언 한도를 넘는 context는 `ModelError`로 중단한다. 정밀도·모델·profile을 조용히 바꾸지 않는다 |
| image processor | `AutoProcessor`가 고르는 Qwen image processor(transformers 5.22.1에서 `Qwen2VLImageProcessor`, torchvision backend)와 video processor는 torchvision을 쓰며 torchvision이 없으면 processor 로드가 실패한다. 그래서 `vlm` extra에 `torchvision==0.29.1`이 들어 있다. 실제 클래스는 metadata `image_processor`에 기록 |
| 다운로드 | backend는 `local_files_only=True`가 기본이고 CLI는 `--allow-download`일 때만 해제한다. `prepare-model`이 명시적 준비 경로이며 `*.json`·`*.safetensors`·`*.model`·`*.txt`·`*.jinja`만 받는다 |

### CLI 기본값 (`annotrepair run`)

| flag | 기본 | 설명 |
|---|---|---|
| `--max-tool-calls` / `--max-wall-time-s` | 30 / 500 | episode 예산. AnnotRepair benchmark는 데이터셋에 기록된 예산을 유지한다. `finish`는 예산 소진 전에도 즉시 종료한다 |
| `--min-pixels` / `--max-pixels` | 65536 / 1003520 | processor `size={"shortest_edge": min, "longest_edge": max}` — 이름과 달리 **pixel 면적** 범위 |
| `--max-input-tokens` | 32768 | prompt(텍스트 + visual token) 한도. 초과하면 `ModelError` |
| `--max-new-tokens` | 1024 | 호출당 **답**(`</think>` 뒤) token 한도. thinking 예산은 별도(`THINKING_BUDGET`=1024)이며 한 호출의 최대 생성은 `reserved_output_tokens = 1024 + 1 + max_new_tokens`다. 이 값이 `max_input_tokens`보다 작아야 한다 |
| `--attn-implementation` | `sdpa` | `sdpa` · `eager` · `flash_attention_2`(`flash-attn` 패키지 필요, extras에 없음) |
| `--dtype` / `--device` | `bfloat16` / `cuda:0` | |

DatasetDoctor의 각 요청은 SYSTEM, 현재 USER text, 현재 overlay image 한 장으로 구성된다. 이전 active revisions와 action 결과는 USER의 history 구획에 전체로 들어가며 요약·삭제하지 않는다. 정확한 token 계수가 한도를 넘으면 agent가 오류로 종료한다 → [ARCHITECTURE §6](ARCHITECTURE.md#6-agent-입력과-prompt).

processor 생성 직후 `_check_pixel_budget`이 processor가 pixel 설정을 그대로 해석했는지와 640×480 probe 이미지가 면적 범위 안으로 resize되는지 확인하고 결과를 `pixel_probe{image_size, grid_thw, patch_size, pixels}`로 기록한다. 어긋나면 `ModelError`.

## Box format

`models.BOX_FORMATS`는 `config.architectures[0]`에서 모델이 읽고 쓰는 박스 규약을 선택한다.

```python
BOX_FORMATS = {
    "Qwen3_5ForConditionalGeneration": "norm1000_xyxy",
}
```

목록에 없는 architecture는 `ModelError`로 거절된다. `box_format`은 backend metadata에 기록되고, `DatasetDoctorAgent`는 `Norm1000Codec`이 지원하는 형식과 다르면 backend를 거절한다.

**`norm1000_xyxy`** — 모델: 전체 이미지 기준 0–1000 정수 `[x1,y1,x2,y2]`. 환경: 원본 pixel `[x,y,w,h]`(W×H 이미지).

| 방향 | 식 |
|---|---|
| 환경 → 모델 (`encode`) | `x1=round(1000·x/W)`, `y1=round(1000·y/H)`, `x2=round(1000·(x+w)/W)`, `y2=round(1000·(y+h)/H)` |
| 모델 → 환경 (`decode`) | `x=round(x1·W/1000, 2)`, `w=round(round(x2·W/1000, 2) − x, 2)`; `y`, `h`는 H로 동일. `x+w > W`면 `w`를 0.01씩 줄여 이미지 안에 둔다 |

`decode`는 네 정수 좌표가 0–1000 범위이고, `x2−x1 ≥ 2`·`y2−y1 ≥ 2`(`MIN_BOX_SIDE`, 0–1000 단위)인지 검사한다. 잘못된 범위·퇴화 box는 action을 거절한다. 인코딩이 각 변을 최대 0.5 단위 반올림하므로 2 단위 미만의 변은 grid 반올림 오차 안에 들고, 이 하한은 데이터셋과 무관하다. 결과는 0.01 px 단위이며 항상 이미지 안에 있다. 현재 annotation의 인코딩된 bbox를 그대로 edit하면 양자화 없이 원래 pixel box를 쓴다.

모든 episode의 policy 문서 `policy_1`(`data.POLICY_TEXT`)과 prompt의 `BOX_RULE`이 같은 규약을 서술한다([DATASET_CARD](DATASET_CARD.md#1-목적과-단위)).

## Thinking 제어

Qwen3.5는 thinking을 켠 채 쓴다. chat template은 thinking을 켜고 끌 수만 있고 길이는 제어하지 못하므로, 호출마다 thinking token 상한을 두는 budget forcing을 쓴다.

| 항목 | 값 |
|---|---|
| template | 모든 `apply_chat_template` 호출(`generate`와 `count_tokens` 공통)에 `CHAT_TEMPLATE_KWARGS = {"enable_thinking": True}`를 넘긴다. generation prompt는 `<think>\n`으로 끝나 think block이 열린 채 시작한다 |
| 검사 | backend 생성 시 `</think>`가 단일 token이고(`THINK_END`) prompt가 `<think>\n`으로 끝나는지 확인한다(`_think_end_token`). 아니면 `ModelError` |
| thinking 예산 | `THINKING_BUDGET` = 1024. 생성 token이 `</think>` 없이 1024개에 이르면 `ThinkingBudgetProcessor`(logits processor)가 `</think>`만 허용해 닫는다. 모델이 그 전에 스스로 닫으면 강제하지 않는다. prompt의 history에 있는 닫힌 think block은 세지 않는다(prompt 길이 이후의 생성 token만 본다) |
| 답 한도 | `AnswerBudgetCriteria`(stopping criterion)가 첫 생성 `</think>` 뒤 `--max-new-tokens`개 token이 나오면 멈춘다 |
| 호출 전체 한도 | `generation_config.max_new_tokens = reserved_output_tokens(max_new_tokens) = THINKING_BUDGET + 1 + max_new_tokens`. EOS가 먼저 오면 거기서 끝난다. DatasetDoctor는 이 값을 입력 context 검사에서 출력 예약으로 뺀다 |
| 분리 | 생성 token을 첫 `</think>`에서 thinking / 답으로 나눈다(`split_thinking_tokens`). `ModelResponse.text`는 답만이다(앞 공백 제거). `</think>` 없이 끝나면(EOS가 thinking 안에서 나온 경우) 답은 빈 문자열이다 |
| history | 매 요청은 SYSTEM과 현재 USER만 사용하므로 과거 assistant turn은 backend conversation history에 없다. Thinking 원문은 `ModelResponse.thinking_text`, `thinking_calls[]`, model-turn audit에 기록될 수 있다 |
| token 계수 | `output_tokens`는 thinking + `</think>` + 답을 모두 센다. 호출별 `thinking_tokens`·`answer_tokens`·`thinking_forced_close`(예산에서 강제로 닫았는가)·`thinking_closed`는 `thinking_calls[]`에 기록된다 |

## 생성 설정

| 항목 | 값 |
|---|---|
| decoding | greedy: `do_sample=False`, `num_beams=1`, `repetition_penalty=1.0`, `use_cache=True` |
| 길이 | `max_new_tokens = reserved_output_tokens`(위), 호출마다 `max_time` = episode 남은 시간 (이미 지났으면 `TimeoutError`) |
| stop token | checkpoint의 `generation_config.eos_token_id` ∪ tokenizer EOS (`stop_token_ids`). Qwen3.5 checkpoint는 `<\|endoftext\|>`만 선언하지만 chat template은 turn을 `<\|im_end\|>`(tokenizer EOS)로 끝내므로, 합집합이 아니면 모델이 다음 turn까지 스스로 쓴다. 둘 다 없으면 `ModelError` |
| pad | tokenizer pad id, 없으면 첫 EOS |
| 입력 | PIL 이미지만 허용(경로·URL 거부), 텍스트·이미지 외 content 거부. 부동소수 텐서는 모델 dtype으로 변환, `torch.inference_mode()` |

실제 적용 값은 `metadata().generation.explicit`, checkpoint 기본값은 `generation.checkpoint_defaults`에 함께 기록된다.

## Linear-attention kernel

Qwen3.5는 linear-attention layer와 full-attention layer를 섞은 구조이며 `layer_types`에 종류별 layer 수가 기록된다. linear-attention layer의 연산은 transformers가 다음 우선순위로 고른다: Hub kernel(요청 시) → 설치된 패키지 → PyTorch reference(느림, 경고만 출력).

| 함수 | fused 구현 패키지 |
|---|---|
| `chunk_gated_delta_rule`, `fused_recurrent_gated_delta_rule` | `flash-linear-attention` (`fla`, extras `vlm`에 포함) |
| `causal_conv1d_fn`, `causal_conv1d_update` | `causal-conv1d` (extras 밖의 선택 설치) |

어느 경로가 실제로 쓰였는지는 `kernel_implementations`가 transformers의 wrapper closure에서 읽어 `metadata().kernels`에 `{함수: "torch_reference" | "<module>.<qualname>"}`로 기록한다. 패키지 누락은 오류 없이 reference 경로로 바뀌므로 실행 전에 이 값을 확인한다. 설치 버전은 `metadata().packages`(`flash-linear-attention`, `causal-conv1d`, `flash-attn` 포함, 없으면 `null`)에 있다.

## 기록되는 메타데이터와 자원 지표

| 위치 | 내용 |
|---|---|
| `run_manifest.json` → 최상위 `thinking_budget` | DatasetDoctor는 `THINKING_BUDGET` |
| `run_manifest.json` → `agent.model` | 로드 직후 backend metadata 전체 — 모델·revision·dtype·device·`gpu`·pixel 설정·`pixel_probe`·attention·`chat_template_kwargs`·`thinking_budget`·`reserved_output_tokens`·`generation`·`layer_types`·`kernels`·`packages`·`model_load_time_s`. `memory` 값은 아직 `null`이고 `thinking_calls`는 비어 있다 |
| `agent_metadata.json` → `model` | 같은 metadata + episode 종료 시점의 `memory`·`thinking_forced_closes`·`thinking_calls[]`(`thinking_closed`·`thinking_tokens`·`thinking_forced_close`·`answer_tokens`·`thinking_text`) |
| `agent_metadata.json` → `model_turns[]` | 호출별 `purpose`·답 원문(`text`)·파싱 여부·`normalizations`·`error`·`thinking_stripped`(thinking을 답에서 분리했는가; Qwen backend는 항상 true)·`input_tokens`·`output_tokens`·`elapsed_s` |
| `resources.json`, trajectory `model_usage` / `end.resources` | `input_tokens`·`output_tokens`(합계), `peak_vram_mb`(episode 내 `torch.cuda.max_memory_allocated` 최대), `wall_time_s`, `tool_calls` |

`memory`는 `peak_allocated_mb` · `peak_reserved_mb`(`max_memory_reserved`) · `peak_device_used_mb`(`mem_get_info`의 `total − free`, 같은 GPU의 다른 프로세스와 CUDA context 포함)이며 episode 시작 시 `torch.cuda.reset_peak_memory_stats`와 함께 초기화되어 episode별이다. reserved·device 값은 `agent_metadata.json`에만 있고 `resources.json`/trajectory/집계의 `peak_vram_mb`는 *allocated*다. 모델 로드 시간은 episode wall-clock에 포함되지 않으며 `model_load_time_s`·`preparation_time_s`로 따로 남는다.

## Backend 인터페이스

필수: `generate(messages) -> ModelResponse`(HF multimodal content, 이미지는 디코딩된 PIL). 그 밖의 타입을 반환하면 `AgentError`다. `DatasetDoctorAgent`는 `box_format`을 요구하며 정확한 context check가 가능한 backend는 `count_tokens`, `max_input_tokens`, `reserved_output_tokens`도 제공한다. `reserved_output_tokens`는 thinking과 답을 포함한 한 호출의 최대 token 수다. 선택 인터페이스는 `set_deadline`, `reset_episode`, `metadata`다. `ModelResponse`는 `text`, `input_tokens`, `output_tokens`, `elapsed_s`, `peak_vram_bytes`, `peak_reserved_bytes`, `device_used_bytes`, `thinking_stripped`, `thinking_tokens`, `thinking_forced_close`, `answer_tokens`, `thinking_text`를 가진다(thinking 관련 필드는 Qwen backend만 채운다). `ScriptedBackend`(응답 목록을 재생하는 CPU test double)는 CLI에서 선택되지 않는다.
