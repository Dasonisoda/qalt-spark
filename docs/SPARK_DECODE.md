# GX10에서 DeepSeek 1214 디코드 검증

2026-12-16. GB10 한 대, CUDA 13.0, `sm_121a`, 단일 NVMe, DeepSeek-V4.1-Flash-1214 IQ2_XXS-Engram-Q3_K. 기본 측정은 1M 컨텍스트 할당, `fast` 라우팅, `full` 프리필, GPU 풀 100,352MiB, 별도 호스트 풀 0MiB다.

## 실행

최초 설치 때 모델을 패킹하고 `qalt.json`을 설정한 다음 `./build_spark.sh`로 빌드한다. 설정 예시는 [qalt.spark.example.json](../qalt.spark.example.json)에 있다. 빌드한 GX10에서는 아래 한 줄로 시작한다.

```bash
~/work2/qalt-spark/qalt-start.sh
```

Mac에서 SSH 별칭이 `gx10`이면 `ssh gx10 '~/work2/qalt-spark/qalt-start.sh'`로 실행할 수 있다. `gx10-llm.sh`에 연결한 Mac에서는 `gx10-coder` 폴더에서 다음 명령을 쓴다.

```bash
./llm/qalt-start.sh             # 실행
./llm/qalt-start.sh status      # 현재 상태
./llm/qalt-start.sh -- --dry-run  # 서버 실행 옵션 확인
```

[실행 스크립트](../qalt-start.sh)는 서버를 백그라운드로 시작하고 준비 상태를 확인한다. 이미 실행 중인 서버는 재시작하지 않는다. `standby`에서는 첫 요청에 모델이 다시 로드된다. 다른 GPU 서비스는 자동으로 종료하지 않는다.

스크립트는 `server-fast`로 프리필·디코드 최적화를 켜고 1214 IQ2_XXS, `fast`, 1,048,576토큰, 자동 로드, 20분 유휴 해제, 스냅샷 이름 `spark-decode-v1`을 지정한다. GPU·RAM 예산과 Prompt Lookup 설정은 `qalt.json`에서 읽는다. 새 프로세스의 로그와 PID는 저장소 아래 `logs/qalt-ds1214.log`와 `logs/qalt-ds1214.pid`에 기록한다. `server-fast`는 [INT8 텐서 코어를 쓰는 프리필 2차 최적화](SPARK_PREFILL.md#2차-최적화-int8-텐서-코어)도 켠다. 이 문서의 디코드 수치는 그 전 빌드에서 쟀고 디코드 커널은 그대로다.

기존 GX10처럼 `0.0.0.0:8089`에 인증 없이 연결을 받으므로 신뢰하는 네트워크에서만 사용한다. 로컬 연결만 허용하려면 `./qalt-spark.sh server-fast --host 127.0.0.1 --port 8089 --snapshot-namespace spark-decode-v1`로 시작한다. 디코드 최적화 없이 [프리필 최적화](SPARK_PREFILL.md)만 쓰려면 `server-fast` 대신 `server-prefill`로 시작한다.

### 종료

모델을 먼저 내린 다음 서버를 끝낸다. 요청을 처리하는 중이면 첫 명령이 실패하고 서버는 그대로 남는다.

```bash
cd ~/work2/qalt-spark
curl -sf -X POST http://127.0.0.1:8089/api/model/unload && kill "$(cat logs/qalt-ds1214.pid)"
```

- `qalt-start.sh`로 시작한 서버는 SIGINT를 무시한다. 작업 제어가 없는 셸은 `&`로 띄운 프로세스가 SIGINT를 무시하게 만들기 때문이다. `kill -INT`로는 끝나지 않는다.
- 모델이 올라온 상태에서 SIGTERM만 보내면 서버는 끝나도 GPU 워커가 약 108GB를 쥔 채 남는다. GX10에서 확인했다. 이미 그렇게 됐다면 남은 `src/server.py` 프로세스에 SIGTERM을 한 번 더 보낸다.
- 메모리는 종료하고 1~2초 뒤에 돌아온다. 그 전에 다시 시작하면 `insufficient free VRAM for attention and cache`로 실패한다.

## 전체 모델에서 측정한 결과

| 측정 | 직전 프리필 버전 | 디코드 최적화 적용 |
|---|---:|---:|
| 정답 토큰을 한 개씩 넣은 3,068회 디코드 | 17.52 tok/s | 18.37 tok/s |
| 위 디코드의 토큰당 중앙값 | 53.51ms | 50.57ms |
| Python 구간 병합 코드 생성, 506토큰 | 19.10 tok/s | 19.96 tok/s |
| WikiText-2 PPL | 3.367816 | 3.367816 |
| PG-19 PPL | 5.240164 | 5.240164 |
| 중국어 위키 PPL | 26.512791 | 26.512791 |
| C++·CUDA PPL | 2.085957 | 2.085957 |
| 합산 PPL, 3,072개 위치 | 5.589378215287626 | 5.589378215287626 |
| 정답률 | 10/13 | 10/13 |

스트림별 전체 어휘 로짓의 SHA-256과 개별 손실이 일치했다. 총 397,148,160개 점수에서 최고 확률 토큰이 달라진 위치는 0개였다. 문서별 첫 위치는 프리필로 채점하므로 시간 측정에 사용한 디코드 호출 수는 3,068회다.

별도 생성 14건은 종료 사유와 답변이 전부 일치했다. 두 버전 모두 두 가지 산술 문제와 SQL의 NULL 집계 문제를 틀렸다. 코딩 응답의 함수는 원문을 검토한 뒤 정수 끝점의 무작위 구간 1,000건으로 검증했다. 함수는 통과했으나 모델이 작성한 세 번째 assert가 떨어진 두 구간을 하나로 합치도록 잘못 기대했다. 이 표본에서의 일치는 다른 프롬프트, 임의 샘플링, 미양자화 원본 모델과의 동등성을 보장하지 않는다.

### 긴 문맥에서의 반복 검증

WikiText-2의 별도 01 스트림에서 20,480토큰을 프리필한 뒤 다음 256개의 입력을 한 개씩 넣어 채점했다. 같은 KV를 복원하고 전문가 캐시는 유지해 세 번 측정했다. `fast`는 캐시 적중에 따라 선택하는 전문가가 달라져 회차별 PPL이 달라질 수 있다. 같은 회차의 두 빌드를 짝지으면 세 번 모두 전체 어휘 점수 해시와 PPL이 일치한다.

| 회차 | 기준 tok/s | 최적화 tok/s | 증가율 | 양쪽 PPL |
|---|---:|---:|---:|---:|
| 1 | 18.38 | 19.67 | 7.02% | 5.460225 |
| 2 | 19.27 | 20.71 | 7.45% | 5.407672 |
| 3 | 19.33 | 20.71 | 7.13% | 5.438537 |

장문 시험은 같은 입력을 반복한 결과다. 실제 18만 토큰 세션에서의 디코드 속도 향상률은 별도로 측정하지 않았다.

## 줄인 메모리 접근

- **라우터**. 확인한 F32 행렬 40개의 78,643,200개 값 모두 하위 16비트가 0이었다. 각 행렬을 올리기 전에 전수를 검사하고, 정확히 복원 가능한 행렬만 BF16으로 보관한다. 라우터를 한 번씩 읽는 기준으로 314,572,800바이트가 157,286,400바이트로 줄었다. 기존 전문가 슬롯 배치와 모델 파일은 유지했다. 이 수치는 가중치 크기로 계산한 값이다.
- **Q5_K**. Nsight Systems로 구간을 제한해 측정한 짧은 문맥의 16단계에서 Q5_K 밀집 행렬이 GPU 커널 시간의 46.1%를 차지했다. 입력 폭별 커널에서 각 스레드에 필요한 양만 읽고 Q8_1 활성값과 스케일을 별도 배열로 배치했다. 동일한 임시 공간을 쓴다. 40개 레이어와 출력 헤드의 형태별 단일 행 중앙값을 더한 시간은 20.08ms에서 19.47ms가 됐다.
- **어텐션**. KV를 풀면서 같은 타일로 여러 헤드의 점수를 계산하고, 확률과 값을 공유 메모리에서 재사용한다. 640개 행을 참조하는 단일 토큰의 커널 묶음은 한 레이어에서 96.04µs에서 34.80µs로 줄었다. 22개 입력 형태에서 기존 커널과 비트 단위로 일치했다. GPU 메모리 검사에서도 오류가 없었다.
- **긴 문맥**. 16,384개 키를 넘으면 8개씩 묶은 블록의 최댓값으로 후보 2,048개 블록을 고른다. 512개 최상위 키와 마지막 블록을 보존한 상태에서 후보만 순서대로 모은다. 레이어 20이 만든 목록을 이후 재선택 레이어가 재사용한다. 길이 184,118의 합성 인덱서 테스트에서 20·24·28·32·36번 레이어 합계는 4.056ms에서 1.776ms로, 1,048,576에서는 20.582ms에서 6.961ms로 줄었다. 동점과 마지막 부분 블록을 포함해 선택한 키 번호가 일치했다. 이는 인덱서만의 수치다.
- **샘플링**. `top_p < 1`이면 상위 1,024개 후보만으로 경계가 확정되는 경우에 부분 정렬을 사용한다. 동점이나 모호한 경계는 전체 정렬로 돌아간다. 어휘 129,280개를 쓴 합성 시험에서 후보가 225개 남을 때 9.13ms에서 1.42ms로 줄었고, 24,873개가 남아 전체 정렬이 필요한 경우에는 8.95ms에서 9.84ms로 늘었다. `QALT_SPARK_TOP_P=0`으로 끌 수 있다. 온도 0의 속도·품질 비교에는 이 경로가 개입하지 않았다.

## 검증 방법과 범위

기준판은 `bd60f31`이며 비교판은 같은 프리필에 디코드 최적화를 켰다. 평가할 때마다 새 프로세스로 모델을 올리고, 문서별로 KV를 비우되 전문가 캐시는 유지했다. 각 실행은 같은 순서다. 모든 레이어와 129,280개 어휘를 사용했다. 디코드 PPL은 `ninfer-ppl-1m-v1`의 WikiText-2, PG-19, 중국어 위키, NInfer C++·CUDA 스트림에서 각각 첫 769토큰을 사용했다. 첫 토큰을 문맥으로 넣고 다음 768개를 한 토큰씩 정답으로 공급했다. 각 위치의 정답 음의 로그 확률을 float64로 더한 뒤 전체 위치 수로 나누고 지수화했다. 말뭉치 원문은 저장소에 포함하지 않았다.

별도 생성 검사는 한국어 추출, 영문·한글 JSON, 산술, 문자열, Python, SQL, 논리, 7,457토큰 문서 내 세 사실 회수 등 13문항이다. 코딩 속도 측정용 자유 생성 한 건은 정답률에서 제외한다. 실제 서비스의 Prompt Lookup을 사용하고 온도 0, 사고 출력 해제로 실행했다. 짧은 말뭉치의 한 단계 속도는 `qalt_verify` 및 `qalt_accept` 시간만 측정하며, 확률 계산과 해싱은 제외했다.

프리필 최적화 전인 `7886bce` 백업에서는 PPL 5.599046, 13문항 중 10개 정답이었다. 이 백업과 `bd60f31`은 최고 확률 토큰이 3,072개 위치 중 37개에서 달랐다. 두 버전은 전문가 배치가 다르며 `fast` 모드는 캐시에 따라 활성 전문가를 선택한다. 단일 표본의 작은 PPL 차이로 품질 향상을 판단할 수 없다.

## 운영 기록

GX10의 기존 수신 주소와 포트를 유지해 `./qalt-spark.sh server-fast --host 0.0.0.0 --port 8089 --snapshot-namespace spark-decode-v1`로 실행했다. 모델 파일과 `qalt.json`은 그대로다. 이후 같은 명령으로 [프리필 2차 최적화 빌드](SPARK_PREFILL.md#8089-포트에-적용-후-확인한-동작)로 바꿨다.

## 재현

각 체크아웃에서 해당 버전을 빌드한 뒤 아래 Bash 명령으로 평가를 별도 프로세스에서 실행한다. 기준판을 시험할 때는 새 테스트 스크립트를 기준판의 tests 디렉터리에 복사한다. 측정 중 다른 모델 서버는 내린다.

```bash
export QALT_UNIFIED_MEM=1 OPENBLAS_NUM_THREADS=1
export PATH="/usr/local/cuda/bin:$PATH"
export LD_LIBRARY_PATH="/usr/local/cuda/lib64:$PWD/bin:${LD_LIBRARY_PATH:-}"
CORPUS="$HOME/llm/infernix-gb10/eval/corpora/perplexity-1m"
FLAGS=(--spark-router --spark-q5 --spark-compact-index --spark-attn)
mkdir -p runs
.venv/bin/python tests/decode_eval.py "$CORPUS" --output runs/base.json
.venv/bin/python tests/decode_long.py "$CORPUS" >runs/longbase.log
QALT_SPARK_TOP_P=1 .venv/bin/python tests/decode_eval.py "$CORPUS" --output runs/fast.json --flags "${FLAGS[@]}"
.venv/bin/python tests/decode_long.py "$CORPUS" --flags "${FLAGS[@]}" >runs/longfast.log
.venv/bin/python tests/compare_decode.py runs/base.json runs/fast.json
.venv/bin/python tests/compare_decode.py --long runs/longbase.log runs/longfast.log
```

개별 경로는 `server-prefill` 뒤에 `--spark-router`, `--spark-q5`, `--spark-compact-index`, `--spark-attn`을 선택해 시험할 수 있다. `tests/decode_router.cpp`, `tests/decode_q5.cu`, `tests/decode_attention.cu`, `tests/prefill_index.cu`, `tests/decode_sampling.py`는 모델 없이 동작한다.
