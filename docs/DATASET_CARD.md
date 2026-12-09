# Dataset Card: AnnotRepair

`data/AnnotRepair`는 `data/raw`의 검증된 원천 snapshot에서 만드는 test-only benchmark다. 원천 annotation을 통제된 방식으로 오염한 뒤 복원하는 작업을 평가한다. 원천 annotation이 독립적으로 검수되었거나 완전하다고 주장하지 않는다. 수집 설정, 원천 버전, 사용 조건, 원천 링크는 `configs/collection.yaml`과 collection manifest에 기록한다.

## 1. 목적과 단위

- 한 episode는 이미지 한 장과 그 객체 탐지 annotation으로 구성된다. DatasetDoctor는 이미지, 오염된 annotation, 원천 category catalog, annotation policy 문서를 받는다.
- 빌더는 수리 과제를 만들기 위해 원천 annotation에 오류를 주입한다. 자연 상태의 누락을 찾아내거나 원천 annotation 오류를 고치는 과제는 범위에 포함하지 않는다.
- 원천 label과 native ID를 보존한다. 비슷한 label을 primary matching을 위한 공통 class로 합치지 않는다. 공통 class map은 native catalog와 별도로 관리한다.
- 저장 box는 원본 이미지 pixel `[x, y, w, h]`다. agent는 전체 이미지 기준 정규화 정수 `[x1, y1, x2, y2]`를 사용하며 harness가 두 표현을 변환한다. 자세한 내용은 [MODELS](MODELS.md#box-format)를 참조한다.
- 모든 benchmark episode의 `split=test`다. 원천 partition 이름은 `source_split` provenance에 보존하며 benchmark split으로 쓰지 않는다.

| 항목 | 계약 |
|---|---|
| 원천 adapter | COCO, Open Images, TACO, Oxford-IIIT Pet, KITTI, VisDrone, DFG Traffic Sign, GWHD, DeepFruits, WGISD, Fruits, RDD2022 |
| 독립 collection 기본량 | 설정된 원천과 공식 partition에서 총 500 raw source image |
| 공식 기준셋 | `extract-baseline`으로 12개 원천에서 각 5개씩 총 60개를 추출한다 |
| 기준 모델과 제작 목표 | Qwen/Qwen3.5-4B의 Episode Success 15~30% (9~18/60) |
| 기본 Benchmark 크기 | `annotrepair prepare-benchmark`가 정확히 60 QA 통과 episode를 준비한다 |
| Custom Benchmark 크기 | `prepare-benchmark --episodes N` 또는 raw snapshot을 대상으로 한 `build --episodes N|all` |
| Benchmark split | `test`만 사용 |
| Primary matching | 원천 label 일치 및 일대일 IoU ≥ 0.75 |
| 초기 오류 | episode마다 한 번의 편집으로 복구할 수 있는 오류 한 건 |
| Agent 예산 | 기본 30 tool call 또는 500초. `finish`도 한 call을 사용한다 |
| Reference 검수 | 원천 annotation은 자동 구조 검증만 하며 `not_reviewed`로 표시한다. 사람 검수나 완전성을 뜻하지 않는다 |

## 2. 원천 수집과 provenance

`annotrepair collect`는 `configs/collection.yaml`에 고정한 원천 버전과 설정을 읽는다. 설정의 `splits: all`은 각 adapter가 해당 원천 release의 공식 partition을 열거하도록 한다. 독립 `collect`의 `--total-images`는 선택한 원천 전체에서 수집할 raw source image 수를 정하며 기본값은 500이다. 이 수는 benchmark episode 목표가 아니다.

정확한 크기의 benchmark는 다음 명령으로 준비한다.

```bash
annotrepair prepare-benchmark --config configs/collection.yaml \
    --snapshot data/raw --output data/AnnotRepair --episodes 60
```

`prepare-benchmark`는 target episode 수를 설정된 원천들에 균등하게 배분한다. 각 native partition 안에서 collection seed(기본 42)로 후보 순서를 정해 원천 record를 수집하고, builder seed(기본 20261031)로 각 후보를 episode로 만들 수 있는지 미리 확인한다. `--offline`을 지정하면 네트워크 다운로드 없이 로컬 source fixture·캐시만 사용하여 수집 및 준비를 수행한다. `BuildConflict`, 정의되지 않은 source policy(`SourcePolicyUndefined`), 모순된 verified coverage(`InvalidVerifiedCoverage`)로 QA에 실패한 후보는 해당 원천 quota에 넣지 않고 다음 후보를 시도한다. 이 경우 수집된 원천 image, annotation과 metadata는 raw snapshot에 보존되며 `selection_receipts`에 benchmark 선택 또는 제외 사유가 남는다. 따라서 raw snapshot에는 목표 episode 수보다 많은 record가 있을 수 있다. annotation이 공개되지 않은 각 native partition에서는 benchmark target 밖에 최소 한 image를 `raw_only`로 보존하며 annotation이나 reference를 합성하지 않는다. Partition당 후보 시도 기본 한도는 200이다. 목표 quota를 채우지 못하거나 malformed source data, 예상하지 못한 오류가 발생하면 준비를 실패시키고 benchmark를 발행하지 않는다.

각 partition에서 source 자산 후보는 collection seed(기본 42)를 사용한 결정적 순서로 정렬한다. 기본 `max_candidate_attempts`는 200이며, HTTP 404/410 또는 확인된 현재 라이선스 정책 거절은 raw collection에서 재시도 가능한 후보 거절로 receipt에 남긴다. `selection_receipts`에는 후보 순위와 accepted/rejected 상태가 기록되며, 거절 receipt에는 사유, URL과 원천 상태도 포함된다. 그 밖의 collection 오류는 수집을 실패시킨다. 독립 `annotrepair build --episodes N|all`은 strict하게 동작한다. 선택한 build-eligible record 중 하나라도 build 제약 conflict가 있으면 해당 conflict에서 실패하며 그 record를 건너뛰지 않는다.

Collector는 원천 split과 설정된 subset을 보존한다. 원천 버전, native image·annotation ID, 원본 filename, 원본 label, box 값과 좌표 형식, annotation flags, license evidence, profile revision, 이미지 hash를 기록한다. 이미지 bytes는 재인코딩 없이 보존하며, decoder가 확인한 `encoded_image_format`과 원천 filename 확장자의 일치 여부를 별도 기록한다. 파일 확장자와 encoded format이 달라도 양쪽이 지원되는 형식이면 원천 filename과 bytes를 보존하고, 불일치를 metadata에 남긴다. 선택한 이미지에 우연히 나타나지 않는 class까지 포함한 전체 category catalog를 원천별로 저장한다. annotation을 공개하지 않은 partition은 접근 가능한 이미지와 원천 metadata를 `raw_only`로 보존할 수 있지만 benchmark episode 후보로 쓰지 않는다. 설정된 partition에 접근할 수 없거나 수집·검증이 실패하면 validation 보고서를 남기고 ready snapshot을 발행하지 않는다.

설정된 adapter는 다음과 같다.

| Source key | 원천 |
|---|---|
| `coco` | COCO 2017 |
| `open_images` | Open Images V7 |
| `taco` | TACO |
| `pet` | Oxford-IIIT Pet |
| `kitti` | KITTI Object Detection |
| `visdrone` | VisDrone2019-DET |
| `dfg` | DFG Traffic Sign |
| `gwhd` | Global Wheat Head Dataset 2021 |
| `deepfruits` | DeepFruits |
| `wgisd` | Embrapa WGISD |
| `fruits` | Fruits Dataset |
| `rdd` | RDD2022 |

Ready manifest를 만들기 전에 collector는 이미지 bytes와 decode된 크기, annotation과 box 변환, native class membership, catalog, 필수 보조 자료, source profile, partition 수, snapshot 전체 hash tree를 검증한다. 같은 bytes의 image가 여러 번 나타나는 경우도 report에 남긴다. Builder가 record를 읽을 때 `load_collection`은 snapshot을 다시 검증한다. 이 검사는 파일과 원천 정책의 구조적 일관성을 확인하며 사람의 annotation 검수는 아니다.

Catalog의 `classes`는 원천 vocabulary 전체를 보존하고, `target_agent_labels`는 생성 가능한 객체 class만 담는다. KITTI `DontCare`와 VisDrone의 control class 0·11은 catalog에 남지만 agent 후보에서 제외한다. 해당 annotation의 원문은 reference metadata에, 중립 영역은 source semantics에 보존한다.

수집 설정은 RDD2022의 Czech, DeepFruits의 capsicum, DFG의 비증강 이미지 등 subset 범위를 유지한다. 모든 공식 split을 수집하라는 설정은 이와 별개인 subset 범위를 넓히지 않는다.

### 원천별 수집 규칙

- **EXIF 방향:** Orientation `0`은 명시적인 미지정 값(`unspecified`)으로 보존하며 회전하지 않는다. 원천 형식이 EXIF 방향 좌표를 명시하지 않으면 좌표는 encoded-image 축을 따른다. 0–8 밖의 값은 거부하고, EXIF-oriented YOLO 좌표는 지원하는 방향 값에 따라 encoded-image 축으로 역변환한다.
- **YOLO 소수점 정밀도:** 필드가 5개이고 모든 좌표가 소수점 6자리인 원문 행에는 좌표 축에 따라 `cxcywh_normalized_6dp` 또는 `cxcywh_normalized_exif_6dp`를 기록한다. 중심과 크기의 반올림으로 생기는 경계 불확실성은 정규화 좌표에서 최대 `7.5e-7`이다. 이 범위 안의 이미지 경계 초과만 경계에 맞추며, 더 큰 초과는 native bbox geometry 규칙에 따라 수집하되 빌드에서 제외한다. 원문 행·필드·파싱한 원천 값은 보존한다.
- **COCO 비공개 test 주석:** Test image-info는 `raw_only`이며 annotation을 합성하지 않는다. CC BY를 명시하지만 저자나 Flickr 사진 URL을 제공하지 않는 원천 record는 해당 선언을 보존하고 `author=null`, `attribution_status=unavailable_in_source`, `verification=dataset_declared_license_only`, `rights_clearance=not_established`를 기록한다. CC BY 정책을 사용하는 build-eligible train/validation record는 저자·출처 페이지와 CC BY 2.0 또는 4.0 라이선스를 Flickr oEmbed로 확인한다.
- **Native bbox geometry:** 유한한 좌표와 양의 너비·높이를 가진 native box가 이미지 경계를 벗어나면 clipping이나 box 삭제 없이 원천 annotation 전체를 보존하고 해당 이미지 record를 `build_eligible=false`, `build_exclusion={code: invalid_native_geometry, errors: ...}`로 표시한다. Snapshot verifier는 annotation별 변환 box와 이미지 크기에서 제외 목록을 다시 계산해 metadata와 정확히 일치하는지 확인한다. 이 때문에 `build --episodes all`은 해당 record를 명시적으로 제외한다. Hidden-GT `raw_only` record는 annotation을 합성하지 않고 별도의 비적격 상태로 보존한다. 비유한 좌표나 0 이하의 너비·높이는 잘못된 annotation으로 collection을 실패시킨다. 원본 이미지 bytes와 각 annotation의 원천 좌표 값은 보존한다.
- **TACO EXIF 방향:** publisher loader가 Orientation 3, 6, 8에서 사용하는 축에 맞춰 원천 `xywh` box의 네 모서리를 역변환하여 encoded-image axes로 저장한다. 원본 이미지 bytes와 원천 `xywh` 좌표는 보존한다.
- **TACO 이미지 권리 정보:** Flickr 이미지는 공개 oEmbed의 사진별 저자·라이선스를 기록한다. OpenLitterMap S3 이미지는 원천 record의 ODbL 선언과 `OpenLitterMap & Contributors` 공동 크레딧을 보존한다. 이미지별 원천 선언과 배포본의 라이선스는 별도 필드에 기록하며, 배포본 라이선스로 사진별 정보를 덮어쓰지 않는다.
- **DeepFruits:** Capsicum 목록의 객체별 좌표 4필드와 class ID·confidence를 포함한 6필드를 읽는다. 뒤의 원천 값도 보존하며 record별 class ID를 보편적인 category ID로 만들어 쓰지 않는다. 원천 test 목록이 `TRAIN_RGB/`를 표기하지만 실제 이미지가 `TEST_RGB/`에 있는 경우 목록 경로와 해결된 archive member를 모두 기록한다.
- **GWHD:** 2021의 `image_name` / `BoxesString` CSV 형식을 요구한다. 다른 CSV 형식을 GWHD 2021 주석으로 추정하지 않는다.
- **Open Images:** 첫 행의 `LabelName,DisplayName`은 CSV schema이며 native class가 아니다. 이 헤더를 제외한 원천 vocabulary 전체를 보존한다. 공식 CVDF 이미지는 회전이 적용되지 않은 센서 축을 사용하며 bounding box도 같은 축을 따르므로 `Rotation`을 원천 metadata로 보존하고 이미지와 box를 회전하지 않는다. `Rotation`은 Flickr의 의도된 방향을 복원할 때의 선택 정보다. 로컬 이미지 자산은 원천 축과의 일치를 보장할 수 없으므로 회전이 0이 아닌 경우와 미상인 경우 실패한다.
- **Split 자산 경로:** `split_assets`로 원천 partition의 공개 미러 등 명시적 locator를 지정할 수 있다. 같은 고정 원천 release의 자산이어야 하며 실제 locator와 확보한 자산 identity 근거를 provenance에 보존한다. VisDrone2019-DET의 train, test-dev, test-challenge partition은 설정된 v0.0.0 mirror의 원본 layout ZIP을 사용하며, selected member의 identity와 mirror provenance를 기록한다. 전체 archive hash가 공식 원천과 같다고 주장하지 않는다. Range로 읽은 archive도 전체 archive hash를 주장하지 않는다. 미러나 데이터셋의 라이선스 선언만으로 개별 이미지의 권리·저자 확인을 완료했다고 보지 않는다.

## 3. 원천 기준 평가

생성된 각 reference에는 native annotation role과 matching에 사용할 source semantics profile이 기록된다. 평가는 해당 profile에 따라 수집된 원천 annotation을 기준으로 한다. Reference는 `evaluation_basis=source_annotation_reconstruction`, `automated_validation=passed`, `annotation_coverage=source_declared`, `review_status=not_reviewed`, `complete=false`로 기록한다. 이 값들은 원천 label이 정확하거나 완전하다는 뜻이 아니다.

Primary matcher는 원천 class label과 일대일 최대 matching을 사용하고 IoU 0.75를 기준으로 삼는다. 원천 role에 따라 reference는 scored instance, group envelope, 또는 중립적인 crowd/ignore region이 된다. Open Images coverage는 고정된 verified positive/negative label과 hierarchy를 사용한다. coverage에 포함되지 않은 label을 자동으로 negative 처리하지 않는다. Evaluator와 builder QA는 같은 source-semantic matcher를 사용한다. 이 평가는 원천의 AP 전체나 모든 공식 benchmark 지표를 재현한다고 주장하지 않는다.

DFG의 원본 `ignore=true`는 보존하며, 이 role의 채점 정책이 정의되지 않은 이미지는 빌드를 거부한다. Open Images의 verified positive/negative label이 hierarchy 전파 후 충돌하면 빌드를 거부하며, 원천 label이나 hierarchy를 임의로 고치지 않는다.

`instance`는 원천 객체 하나를 scored unit으로 삼는다. `group_region`은 원천 annotation 하나를 scored unit으로 삼으며 target은 원래 외곽 box다. group 안의 개별 객체를 찾는 것으로 외곽 box 복원을 대신할 수 없다. Group matching은 일대일이다. Group 복구와 보존은 instance 지표와 나누어 보고한다.

요약은 `by_source_split[source][split]`, scored reference unit 수에 따른 `by_density_bin` (`1-4`, `5-15`, `16+`), scored box 면적에 따른 `by_size_bin`을 제공한다. Box 면적은 원본 이미지 pixel의 `width × height`이며 32² 미만은 `small`, 96² 미만은 `medium`, 나머지는 `large`다. 한 episode 안에 여러 크기 구간이 있으면 `mixed`로 분류한다. Group summary의 초기 unit·TP·FN 분모는 preflight metadata가 있는 실패 episode를 포함하고, 최종 count와 recovery/preservation rate는 trajectory가 검증된 outcome만 집계한다. Attempted·scored·failed episode 수를 함께 기록하며, 분모가 0인 rate는 `null`이다.

중립 region 규칙은 원천별로 다르다. COCO crowd region은 같은 class의 prediction-area overlap을 사용한다. KITTI `DontCare`는 Car에 0.7 초과, Pedestrian·Cyclist에 0.5 초과의 prediction-area overlap을 적용한다. KITTI가 임계값을 정의하지 않은 Van·Truck·Tram·Person_sitting·Misc는 이 영역에서 중립화하지 않고 채점하는 DatasetDoctor의 원천 기준 확장 정책을 사용하며, 이는 KITTI 공식 점수가 아니다. VisDrone ignored region은 해당 region-mask 규칙을 사용한다. difficult·occluded·truncated·unverified flag는 보존하며 전부 ignore region으로 재해석하지 않는다.

원천 기준 점수는 human-reviewed reference를 뜻하지 않으며 human-reviewed ranking eligibility를 얻지 않는다. 결과에는 `source_relative` 평가 모드와 원천 annotation의 한계가 남는다.

## 4. 오염과 빌드 제약

Scored source reference unit은 원천의 instance와 group envelope다. 채점 대상이 없으면 `no_scored_units`를 기록한다. 빌더는 episode마다 하나의 오류를 선택한다. 중복은 원본과 동일한 박스를 추가한다. 나머지 오류는 물체가 없는 위치의 잉여 박스, 잘못된 클래스, 잘못된 좌표, 누락이다.

중복·잉여·클래스·좌표·누락의 기본 선택 가중치는 25·25·25·15·10이다. 허용 클래스가 하나면 클래스 가중치를 잉여와 좌표에 15·10으로 배분한다. 허용 클래스가 80개 이상이면 클래스에서 잉여로 가중치 10을 옮긴다. 채점 대상이 16개 이상이거나 이미지 긴 변을 1,024px로 환산한 박스 짧은 변의 중앙값이 32px 미만이면 좌표와 누락에서 각각 5씩 잉여로 옮긴다. 환산 짧은 변 중앙값이 32px 미만이면 중복에서도 15를 잉여로 옮긴다. 좌표와 누락을 적용할 수 있는 박스가 없으면 두 유형의 가중치를 모두 잉여에 배정한다.

좌표 오류와 누락은 환산 짧은 변이 32px 이상이고 box codec으로 복구할 수 있는 박스에 적용한다. 좌표 오류의 원본 대비 IoU는 일반 입력에서 `[0.55, 0.70)`, 객체가 밀집했거나 박스가 작은 위 조건의 입력에서 `[0.60, 0.73)`이다.

오류 유형과 대상 순서는 seed로 정한다. 원천 정책상 채점 오류가 되는 편집인지 확인하고 초기 TP에 원본 박스 좌표를 보존한다. 빌더는 원천 기준으로 초기 FP·FN을 확인한 뒤 수리 연산 한 번의 역연산 QA로 FP=FN=0을 검증한다. 생성 규칙과 QA는 `build_metadata/`, 오염 상태와 이미지는 `input/`, reference와 원천 역할은 `ground_truth/`에 기록한다.

기본 수리 예산은 `finish`를 포함해 30 tool calls다. 유효한 오류를 만들 수 없거나 역연산 QA를 통과하지 못하면 빌더는 constraint conflict를 반환한다.

## 5. 파일과 재현

수집 이미지와 benchmark 데이터는 저장소에 포함하지 않는다. `data/raw/`와 `data/AnnotRepair/`는 git ignore 대상이다. `data/AnnotRepair/`는 입력 image bytes와 evaluator reference를 자체 포함하므로 run과 재평가에는 raw snapshot이 필요하지 않다. 기본 흐름은 다음과 같다.

```bash
annotrepair extract-baseline --from-dataset data/candidates --snapshot data/raw --output data/AnnotRepair
annotrepair run --dataset data/AnnotRepair --output <run-dir> --split test
annotrepair evaluate --dataset data/AnnotRepair --run <run-dir>
```

`extract-baseline`은 검증된 후보 데이터셋과 해당 raw snapshot을 사용한다. 각 원천에서 객체 수, 이미지 긴 변을 1,024px로 환산한 박스 짧은 변 중앙값, episode ID 순으로 정렬하고 동일 수에 가깝게 다섯 구간을 나눈다. 구간마다 1개를 뽑되 원천의 오류 유형 분포와의 절대 편차 합을 최소화하고, 동률이면 구간별 박스 크기 중앙값에 가까운 조합과 episode ID 순서로 결정한다. `build_metadata/baseline_selection.json`은 후보 데이터 지문, 선택 목록과 목표를 기록한다.

새 후보를 수집하면서 benchmark를 준비하는 명령도 사용할 수 있다.

```bash
uv pip install -e '.[collector]'
annotrepair prepare-benchmark --config configs/collection.yaml \
    --snapshot data/raw --output data/AnnotRepair --episodes 60
```

`prepare-benchmark`는 기본 60개의 QA 통과 episode를 정확히 만든다. 공식 test는 12개 원천에서 각각 5개를 사용한다. Build-eligible 후보 가운데 `BuildConflict`, 정의되지 않은 source policy, 모순된 verified coverage만 알려진 builder QA rejection으로 제외하고 해당 원천 quota를 보충한다. 구조상 `raw_only` 또는 `invalid_native_geometry`인 record도 target episode가 될 수 없다. 다른 malformed data나 예상하지 못한 오류는 실패다. 목표 episode quota를 채울 수 없으면 benchmark를 발행하지 않는다. raw snapshot에는 보충에 사용된 후보와 QA rejection record가 포함되어 목표보다 많은 source record가 있을 수 있다. annotation 비공개 native partition마다 최소 한 image는 `raw_only`로 target 밖에 남는다.

독립 `collect`는 기본 500 source image를 요청하고, `build --episodes all`은 collection snapshot의 모든 build-eligible record를 strict하게 처리한다. Raw-only record와 invalid-native-geometry 제외 record는 대상에서 빠지며, 다른 build 제약 충돌이 있으면 일부 record를 건너뛰지 않고 빌드 전체가 실패한다. `--split test`는 완성된 test-only benchmark의 모든 episode를 실행하며 `evaluate`는 해당 run의 전체 episode를 재검증하고 채점한다. `collect`는 원천 수집과 collection validation을 수행한다. `build`는 ready raw snapshot을 요구하고 자체 완결형 benchmark를 만든다. `run`과 `evaluate`는 benchmark 내부 `dataset_manifest.json`으로 파일 전체를 검증한다. `evaluate`는 이어서 run binding과 각 trajectory를 독립 검증한 뒤 점수를 계산한다.

```text
data/raw/
  collection_manifest.json
  collection_validation_report.json
  <source_key>/class_catalog.json
  <source_key>/<source_split>/
    images/
    annotations/          # 원천 annotation이 공개된 경우
    source_metadata/

data/AnnotRepair/
  benchmark.json
  dataset_manifest.json
  input/                   # agent 입력과 이미지 asset
  ground_truth/            # evaluator reference와 source semantics
  build_metadata/          # build 설정, QA, provenance, generation logs
```

[README](USAGE.md#데이터셋), [Architecture](ARCHITECTURE.md#2-데이터셋-레이아웃), [Dashboard](DASHBOARD.md)를 참조한다.
