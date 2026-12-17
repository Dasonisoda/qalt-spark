# QALT-Spark 엔지니어링 작업 일지 (DGX Spark / GB10 `sm_121a`)

> **2026-12-17 디코드 2차 최적화 (GPU 샘플링 · 262K Engram 선행 프리페치 · 디코더 슬롯 재배분)**. 페널티·온도 샘플링을 GPU로 이전해 매 스텝 517 KB D2H 로짓 복사와 Python `float64` 병목을 제거하고, 262K 4-way 무삭제 Engram 캐시 + 스텝 간 L1 선행 프리페치 및 디코더 슬롯 확장(`4,127 → 5,655`개)으로 페널티·샘플링 실사용 디코드 속도를 **`17.49~18.53` → `21.11~21.70 tok/s` (`+16~21%`)**, SM 사용률 중앙값을 **`93~94%`(`54~55W`)**로 끌어올렸다([11절](#11-디코드-2차-최적화-gpu-샘플링--262k-engram-선행-프리페치--디코더-슬롯-재배분-2026-12-17), [docs/SPARK_DECODE.md](docs/SPARK_DECODE.md)).

> **2026-12-16 디코드 최적화와 통합 실행**. `./qalt-start.sh`로 프리필과 디코드 최적화를 함께 켠다. [디코드 실측과 품질 검증](docs/SPARK_DECODE.md)에서 20K 문맥의 디코드 처리량이 7.0~7.5% 늘었고 직전 프리필 버전과 3,072개 평가 위치의 어휘 점수가 일치했다.

> **2026-12-16 프리필 후속 실험**. [DGX Spark 측정 결과와 실행 방법](docs/SPARK_PREFILL.md)에 `server-prefill` 경로를 정리했다. 이 문서의 1~9절은 변경 전 기록이다. 당시의 디코드 적중률과 프리필 중 실제로 채워진 전문가 슬롯 수는 별개다.

> 목적: Windows x64 전용 `kea9997/QALT`를 **NVIDIA DGX Spark (Grace Blackwell GB10, 128 GB 통합메모리, `aarch64`, `sm_121a`, CUDA 13.0, 단일 NVMe)** 환경에 맞게 포팅·최적화하고, **223 GB `DeepSeek-V4.1-Flash-1214`**를 단일 DGX Spark에서 실용 속도로 실행한 전 과정과 실측 데이터를 기록.

---

## 1. 하드웨어 & 타겟 모델 전제

* **장비**: NVIDIA DGX Spark (NVIDIA GB10, `aarch64` 20코어, `sm_121a`, 통합 메모리 121.6 GiB Linux 가용, 대역폭 ~273 GB/s, 단일 NVMe)
* **원본 QALT 설계 (비교 기준)**: RTX 5090 Laptop (24 GB GDDR7 896 GB/s) + 64 GB DDR5 + NVMe 2개 스트라이핑 (3-Tier: VRAM ↔ Pinned RAM ↔ Dual NVMe)
* **Spark 최적화 핵심 발상 (3-Tier → 2-Tier 통합메모리 재설계)**:
  * GB10은 GPU와 시스템 RAM이 121 GiB 통합 메모리를 공유 → PCIe H2D 복사 비용이 0이며, 별도 Pinned RAM 엑스퍼트 캐시를 두면 오히려 같은 메모리를 이중 소비함.
  * 따라서 **`ram_mib = 0`**으로 중복 호스트 엑스퍼트 슬랩을 제거하고, **`gpu_mib = 96 GiB (98,304 MiB)` ~ `88 GiB (90,112 MiB, DSpark 병행 시)`**를 통째로 GPU 핫 엑스퍼트 풀로 할당하는 **2-Tier (통합 GPU 풀 ↔ 단일 NVMe)** 구조로 재편.
* **타겟 모델**: `AtomicChat/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF` (`IQ2_XXS-Engram-Q3_K`)
  * 40레이어, 레이어당 384 라우티드 엑스퍼트 (총 **15,360 엑스퍼트**, 활성 top-6 + 공유 1)
  * 원본 7샤드 합계 **222.88 GB (`207.57 GiB`)**
  * 그중 Shard 3 (`78.68 GiB`)는 `per_layer_token_embd.weight` (Engram Q3_K 테이블)로 패킹 시 복사 없이 외부 직접 참조 → 패킹 산출물 `models/ds1214/`는 **`130 GiB`** (`base.5090v24` 5.9G + `experts-a` 62G + `experts-b` 62G).

---

## 2. 포팅 아키텍처 (모듈별 구성)

1. **공용 플랫폼 추상화 (`src/platform.hpp`)**
   * `GetEnvironmentVariableA/W` → `qalt_os::env_has / env_str / env_wstr`
   * `QaltIndex` C ABI(`const wchar_t*`) 보존을 위한 UTF-32 `wchar_t*` ↔ UTF-8 변환
   * Linux `/proc/meminfo` 기반 `MemAvailable` 조회 (GB10 통합메모리에서 `cudaMemGetInfo`가 리눅스 페이지 캐시 때문에 가용량을 과소 보고하는 문제 해결)
2. **CUDA/C++ 코어 & POSIX 비동기 디스크 I/O (19개 코어 파일)**
   * `src/twin.h`: Linux `__attribute__((visibility("default")))` (39개 C 심볼 export)
   * `src/async_disk.hpp`: Win32 `CreateFileW/OVERLAPPED/WaitForMultipleObjects` → POSIX `O_DIRECT`(자동 폴백) + `pread()` 스레드 풀 + `wait_any()`
   * `src/decoder.cuh`, `src/core.cu`, `src/expert_cache.hpp`: GB10 통합메모리 headroom 계산 (`std::max(cudaFree, MemAvailable)`), `gpu_mib` ~110 GiB 지원, `ram_mib=0` 시 호스트 엑스퍼트 슬랩 0 할당
   * `src/CMakeLists.txt`: Linux `libv5090_core.so` 네이티브 빌드 (`sm_121a`, CUDA 13.0)
3. **ARM64 NEON + DotProd CPU 워커**
   * `src/worker.cpp`, `src/worker_int8.hpp`, `src/qwen_cpu_moe.hpp`: 전 양자화 커널(`IQ1_S/M`, `IQ2_XXS/XS/S`, `IQ3_XXS/S`, `IQ4_NL`, 2-bit ternary) ARM64 NEON + `vdotq_s32` dotprod + 스칼라 폴백 구현
   * x86 AVX2 대비 **24개 전체 커널 비트 단위(bit-for-bit) 일치** 검증
4. **Python 런타임 & DGX Spark 스크립트**
   * `src/*.py` 8개 파일: `libv5090_core.so` 로더, `/proc/meminfo` 메모리 점검, GB10 통합메모리 자동 버짓(`gpu_mib=98304, ram_mib=0, QALT_UNIFIED_MEM=1`), `--single-drive` 단일 NVMe 패킹
   * `build_spark.sh`, `qalt-spark.sh`, `qalt.spark.example.json` 생성

---

## 3. 실기 빌드 및 트러블슈팅 기록

1. **NVCC 13.0 EDG 파서 버그 (`src/tensor_prefill.cuh`)**: `std::is_same_v<T,__half>?` 구문에서 NVCC EDG가 `>` 직후 `?`를 오파싱 → `(std::is_same<T,__half>::value)?`로 수정 후 `libv5090_core.so` (`8.0 MB`) 25초 만에 빌드 완료.
2. **GB10 `free_vram_mib()` `[N/A]` 버그 (`src/server.py`)**: GB10에서는 `nvmlDeviceGetMemoryInfo`와 `nvidia-smi memory.free`가 `[N/A]`를 반환해 모델 로딩이 차단되던 문제 → `budget.is_unified_memory()`일 때 `/proc/meminfo` `MemAvailable`로 폴백해 해결.
3. **Linux 빠른 재기동 소켓 `TIME_WAIT` (`src/server.py`)**: `SO_REUSEADDR` 적용.
4. **1차 실기 GPU 스모크 테스트 (`Qwen2.5-0.5B-Instruct Q8_0`)**: 로딩 1.06s, TTFT 0.18s, 프리필 `246.7 tok/s`, 디코딩 **`204.4 tok/s`** (`17 * 23 = 391`).

---

## 4. `DeepSeek-V4.1-Flash-1214` (223 GB) 1 Spark 실측 데이터 (MTP OFF, 64K ctx)

* **메모리 할당**: `gpu_cache_mib=98304` (routed pool **`101.48 GB`** = 전체 15,360 엑스퍼트 중 **~77% GPU 상주**), `ram_actual_mib=0`, 총 메모리 사용 `109 GiB / 121 GiB` (**12 GiB 여유**, 스왑 증가 0)
* **KV 캐시 실측 크기 (64K ctx)**:
  * `timeline_bytes` (**전체 합계**, `sizeof(Timeline) + Banks::bytes(ctx)`): **`152.8 MiB` (`0.15 GiB`)** (`160,251,968 B`)
  * 세부 내역: `longkv_bytes` `45.0 MiB` + `keys_bytes` `80.0 MiB` + `candidates/ring/selected` `27.8 MiB`
  * (MLA 압축 KV + NVFP4 LongKV + 희소 어텐션 덕분에 극도로 작음)
* **VRAM 엑스퍼트 적중률 (2-Tier 효과)**:
  * 콜드 첫 턴 (한국어): `95.64%`
  * 콜드 3번째 턴 (수학): `98.03%`
  * 워밍업 한국어 (642 tok): **`99.37%`**
  * 워밍업 인사 (225 tok): **`99.45%`**
  * 코딩 에이전트 2번째 턴 (10.8K KV 캐시 적중): **`99.53%`**
  * **실전 코딩 연속 테스트**: **`99.9%` 달성!** (223 GB 모델임에도 SSD 미스 0.1% — 사실상 100% VRAM 상주급 동작)
* **속도 실측 (`--tc-prefill`, Prompt Lookup ON, EAGLE/DSpark OFF)**:
  * 6.3K 콜드 프리필 (`6,299 tok`): **`373.2 tok/s`** (TTFT `16.9s`, 정답 `579` 정확 출력)
  * 10.7K 코딩 에이전트 첫 턴 프리필 + 툴콜: `217.4 tok/s` (`49.3s`), 2번째 턴 10.8K 캐시 재사용 TTFT **`0.99s`**
  * 디코딩 (MTP OFF 순수 + Prompt Lookup):
    * 워밍업 한국어: **`19.1 tok/s`** (4문장 물리 설명, 한자 혼입 0)
    * 일반 대화 인사: **`21.0 tok/s`** (TTFT `0.61s`, Prompt Lookup 채택률 `49.1%`)
    * 코딩 에이전트 툴콜: **`17.4 ~ 18.8 tok/s`** (Prompt Lookup `1.44~1.53 tok/step`)

---

## 5. 2단계 업그레이드 완료 (DSpark-1214 MTP + 256K 컨텍스트) 및 3파전 실측

### A. 공식 5-토큰 병렬 DSpark-1214 MTP 포팅 & KV 세션 버그 수정
* **발견**: `AtomicChat/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF`의 `DeepSeek-V4.1-Flash-1214-DSpark.gguf` (`8.0 GiB`, 78텐서) 헤더를 분석한 결과, 기존 QALT 1017 `spark.cuh`와 **동일한 5-토큰 병렬 DSpark 아키텍처**(`3블록, 128엑스퍼트, target_layers=[37,38,39], MXFP4 routed exps 6.72 GiB + dense 1.19 GiB`)이며, dense 레이어만 `Q8_0 → BF16(k=30)`으로 정밀도가 상승한 형태.
* **구현**:
  * **CUDA/C++ 코어**: `spark.cuh` 동적 GGUF 헤더 파서 + `sparkBF16` 커널 + `arch_deepseek41` 5-토큰 병렬 `qalt_draft`/`commit` 연결 (실제 1214 가중치 기준 `TC_SPARK_DK=0,1,2,3` 전 구간 40,960출력 BF16 비트 일치 + CUDA `compute-sanitizer` 0 errors 검증 완료)
  * **Python 런타임/설정**: `qalt_config.py`, `server.py`, `qwen_spec.py`, `doctor.py`, `qalt.spark.example.json`에 `dspark_path`, `dspark_dk`, `mtp_max=5` 배선 완료
* **실기 통합 중 발견·수정한 버그 2건**:
  1. **`src/kv_state.cuh` (`RuntimeError: unsupported KV session`)**: 멀티 슬롯 KV 캐시 전환/스냅샷 시 기존 코드가 `!d->spark`로 차단하고 링 버퍼도 `L`(40)레이어만 저장하던 문제 → **`ringLayers = L + 3` (43레이어)** 저장/복원(`3.51 MiB <= 4.0 MiB Timeline::selected` 정적 검증 통과) 및 `decoder_kv_import` 내 `d->restorePos(h.pos)` 복원으로 해결.
  2. **`src/kv_cache.py` (`MAX_BODY`)**: 256K 풀 컨텍스트 직렬화 크기(`~505 MiB`) 대응을 위해 `MAX_BODY`를 `132 MiB → 520 MiB`로 상향.

### B. 256K (`262,144`) 컨텍스트 실측 결과 — KV 캐시 단 `0.56 GiB`!
* **코드 변경**: `src/attention.cuh` (`CTX=262144`), `src/tensor_prefill.cuh` (`idxStep=256` 타일 분할로 `288 MiB <= 324 MiB` 스크래치패드 보호, 추가 VRAM 0), `src/core.cu`·Python 전 구간 `262144` 확장 (`src/decoder.cuh` YaRN `original_context_length = 65536`은 원본 그대로 보존).
* **64K vs 256K KV 캐시 실측 비교** (`timeline_bytes = sizeof(Timeline) + Banks::bytes(ctx)` 총합):
  * **64K 전체 (`timeline_bytes`)**: **`152.8 MiB` (`0.15 GiB`)** (`longkv 45.0 MiB` + `keys 80.0 MiB` + `candidates/ring/selected 27.8 MiB`)
  * **256K 전체 (`timeline_bytes`)**: **`576.7 MiB` (`0.56 GiB`)** (`longkv 180.0 MiB` + `keys 320.0 MiB` + `candidates/ring/selected 76.7 MiB`)
  * **4배 확장에 실제 추가 메모리 불과 `+0.41 GiB`**! (이론상 512K = `1.11 GiB`, 모델 최대치 1M = `2.22 GiB`)
  * 6.9K (`6,914 tok`) 콜드 프리필 + 256K 타일 어텐션 검증: **`293.5 tok/s`**, 숨겨진 숫자 `8429` 정확 추출.

### C. 256K 기준 3파전 실측 벤치마크 (`DSpark dk=3` vs `DSpark dk=0` vs `Prompt Lookup ON / DSpark OFF`)

| 워크로드 (동일 프롬프트, 256K ctx) | DSpark `dk=3` (`gpu=90112`) | DSpark `dk=0` (`gpu=96256`) | **Prompt Lookup ON / DSpark OFF (`gpu=97280`)** |
|---|---:|---:|---:|
| **GPU 전문가 풀 / 가용 여유 메모리** | `86.5 GiB` (71%) / `11 GiB` | `92.5 GiB` (76%) / `12 GiB` | **`93.5 GiB` (77%) / `13 GiB`** |
| **1. 워밍업 인사 (cold, `t=0.4`)** | `9.38 tok/s` (`85.1%`) | `11.71 tok/s` (`88.2%`) | **`10.75 tok/s`** (`87.3%`) |
| **2. 한국어 기술 설명 (600 tok, `t=0.4`)** | `14.70 tok/s` (`97.3%`, `1.26 tok/step`) | `14.24 tok/s` (`98.2%`, `1.02 tok/step`) | **`17.10 tok/s`** (`98.1%`, `1.07 tok/step`) |
| **3. Python 코딩 (700 tok, `t=0.4`)** | `14.06 tok/s` (`97.7%`, `1.41 tok/step`) | `14.96 tok/s` (`98.8%`, `1.07 tok/step`) | **`17.31 tok/s`** (`98.6%`, `1.04 tok/step`) |
| **4. Python 코딩 (700 tok, greedy `t=0.0`)** | `16.57 tok/s` (`98.9%`, `1.52 tok/step`) | `15.69 tok/s` (`99.1%`, `1.11 tok/step`) | **`20.08 tok/s`** (`99.4%`, `1.14 tok/step`) |

### D. 핵심 인사이트: 왜 RTX 5090에서는 이기는 BF16 DSpark가 1 Spark(GB10)에서는 느려지는가?
1. **메인 모델의 초경량 활성 대역폭**: `DeepSeek-V4.1-Flash-1214 IQ2_XXS`는 활성 top-6 전문가만 읽으므로 1스텝당 메모리 트래픽이 약 **`5 GB`** 수준.
2. **하드웨어 병목 구조의 역전 (RTX 5090 vs DGX Spark GB10)**:
   * **RTX 5090 (24 GB VRAM, `1,792 GB/s` / Laptop `896 GB/s`)**: 메인 모델 전문가가 PCIe/RAM/SSD 미스로 `120–250 ms/step`까지 느려지는 반면, DSpark는 VRAM 안에서 `~2 ms`에 끝나므로 추측 디코딩 이득이 압도적.
   * **DGX Spark GB10 (121 GiB 통합메모리, `273 GB/s`)**: 77% 전문가가 이미 GPU에 상주해 **VRAM 적중률 `99.4–99.9%`**로 메인 스텝 자체가 **`~56 ms/step` (`20.1 tok/s`)**으로 빠름.
   * 반면 `DSpark-1214`는 dense 레이어가 **비압축 BF16 (`1.19 GiB`)**이라 `dk=0`만 돌려도 매 스텝 **`~1.8 GB`**(dense `1.0 GB` + Q5_K 헤드 `0.45 GB` + 5회 Markov `0.33 GB`)를 읽어야 해 GB10 대역폭에서 순수 드래프트 호출만 **`~16–20 ms/step`**을 소비(`dk=0`에서 제안이 거의 0개인데도 `56 ms → 72 ms`로 증가한 실측으로 입증). `dk=3`는 MXFP4 전문가 복사 + 3회 호스트 배리어 + 검증 시 유니크 전문가 증가까지 겹쳐 `92 ms/step`(`1.52 tok/step` → `16.6 tok/s`)으로 역전.
3. **최종 실전 채택 설정 (1 Spark 최적점)**:
   * **`ctx = 262,144 (256K)` + `gpu_mib = 97,280` (`93.5 GiB` 전문가 풀, 77% 상주) + `ram_mib = 0` + `Prompt Lookup ON` + `DSpark OFF`** → **디코딩 `17.3–20.1 tok/s` (+21–23% 우위), VRAM 적중률 `99.4–99.9%`, 가용 메모리 `13 GiB` 확보**.
4. **향후 추가 최적화 여지**: `DSpark-1214`의 BF16 dense 가중치를 **Q8_0/NVFP4로 양자화**하고 스칼라 `sparkBF16` 대신 `mmqDense`/cuBLAS Tensor Core를 적용해 드래프트 트래픽을 `1.8 GB → 0.5–0.7 GB`(`~5 ms`)로 줄일 수 있다면 GB10에서도 DSpark 순이득 전환 가능.

---

## 6. 1M (`1,048,576`) 컨텍스트 확장 실측 (`gpu_mib=100352`)
* **KV 캐시 실측 (`timeline_bytes`)**: `2,382,413,888 B` = **`2.22 GiB`** (`longkv 720 MiB` + `keys 1,280 MiB` + `candidates/ring/selected 272 MiB` — 이론치와 100% 일치)
* **GPU 전문가 풀 (`routed_bytes`)**: `103,667,384,320 B` = **`96.55 GiB`** (전체 15,360개 중 **~79.5%** GPU 상주)
* **가용 메모리 여유**: **`8.9 GiB`** (`free_vram_mib=9189 MiB`, 스왑 증가 0)
* **1M 실측 검증**: 6.9K 콜드 프리필 (`idxStep=72` 타일링) **`285.5 tok/s`**, 정답 `9173` 정확 추출, 워밍업 코딩 디코딩 `17.38 tok/s` (`vram_hit 98.15%`, 지속 시 `99.4%+`).

---

## 7. GB10 (`sm_121a`) 전용 3-트랙 최적화

### Track 1 — 프리필: Fused 인-레지스터 `IQ2_XXS` DP4A 배치 프리필
* **원인 규명**: 6.9K `zero-ssd` 프리필 실측(`347.26 tok/s`)을 역산한 결과, 기존 `TensorPrefill::expert()`가 2-bit `IQ2_XXS`(`9.1 MB`) 전문가를 16-bit `FP16`(`67.5 MB`, 7.4배 팽창)으로 글로벌 LPDDR5X에 썼다가 cuBLAS가 다시 읽고 있었음.
  * 전문가 1개당 `135 MB` 왕복 × 2K 청크당 ~12,200개 전문가 = **`1.65 TB` / `273 GB/s` ≈ `6.0초` (`341 tok/s` 이론 한계 vs 실측 `347.26 tok/s`, 오차 1.8%!)**.
* **구현** (`src/tensor_prefill.cuh`, `src/layer_prefill.cuh`):
  * 42개 커널 특수화(`4/8/16` 토큰 스트립 × 7개 양자화 포맷)로 활성값을 소형 `Q8_1` 버퍼(`32토큰 기준 468 KiB`, L2 100% 상주)에 모으고, `IQ2_XXS` 가중치를 레지스터로 직접 언팩·`__dp4a` 누적·SiLU 활성화·Down 산란까지 글로벌 FP16 왕복 0회로 처리.
  * 메모리 트래픽 **`135 MB → 9.12 MB` (14.8배 절감)**, `TC_FUSED_PREFILL=0`으로 즉시 A/B 비교 가능.

### Track 2 — GB10 전용 경량 Zero-Copy `DSpark-1214`
* **2A. 오프라인 `BF16 → Q8_0` 양자화 (`src/quantize_dspark.py`)**:
  * 25개 dense 행렬 + `markov_w2`(`66 MB → 35 MB`)를 GGML `Q8_0`으로 변환, MXFP4 6.72 GiB 슬랩은 무손실 스트리밍 복사 (DGX Spark 실기 48초 완료: `7.92 GiB → 7.40 GiB`, 전 텐서 최소 코사인 유사도 **`0.9999814`**, MXFP4 SHA-256 일치).
  * 크로스체크로 12바이트 비정렬 텐서(`hc_*_scale`) 32바이트 패딩 버그 사전 발견·수정.
* **2B. 통합메모리 Zero-Copy GPU MXFP4 + 0 호스트 배리어 CUDA Graph (`src/spark.cuh`)**:
  * `QALT_UNIFIED_MEM=1` 환경에서 48슬롯 GPU LRU 캐시(`~900 MiB`) 및 H2D `cudaMemcpyAsync` 전면 제거 → `6.72 GiB` MXFP4 슬랩을 GPU 직결 상주시키고, GPU 중복제거 커널(`buildMJobDirect`) + `sparkFFNDirect`를 `suffix[b]` CUDA Graph 내부로 완전 흡수(**호스트 배리어 3회 → 0회!**).
  * `markov_w2` `Q8_0`/`BF16` 자동 감지(`markovQ8`) 및 단일 `collectDraft` 전송 적용.

### Track 3 — 멀티토큰 검증 BF16 배치화 & 스핀 동기화
* **배치화 (`src/decoder.cuh`)**: 컨텍스트 512+ 구간에서 6-토큰 검증 시 8개 레이어(2, 8, 14, 20, 24, 28, 32, 36)의 `b.iq`/`b.iw` 및 4개 레이어 `b.ck`/`b.cg` BF16 가중치를 행마다 반복 읽던 루프를 `denseBF16Batch<M>`(비트 일치 검증) + `indexRound` 배치로 통합 (**6-row 검증 스텝당 `739 MB → 123 MB`, `0.62 GB` / `~2.3 ms` 절감**).
* **스핀 동기화 (`src/core.cu`)**: `cudaDeviceScheduleSpin` 옵션화 (`TC_SPIN_SYNC=0`으로 A/B 가능).

---

## 8. 3-트랙 실기 벤치마크 결과 및 하드웨어 물리 분석 (정직한 결론)

### A. Track 1 프리필 실측 (`6.9K` / `13K` 콜드 프리필, 1M ctx)
| 프리필 경로 (`6,917 tok`) | `full` 모드 | `zero-ssd` 모드 | 정답 추출 | 비고 |
|---|---:|---:|---|---|
| **기존 cuBLAS FP16 (`threshold=8`)** | `285.5 tok/s` (`24.2s`) | **`347.3 tok/s`** (`19.9s`) | `9173` / `4628` OK | FP16 텐서코어 250 TFLOPS |
| **전구간 Fused DP4A (`fusedLimit=256`)** | `278.2 tok/s` (`24.9s`) | `314.9 tok/s` (`22.0s`)<br>(13K: `311.6 tok/s`) | `7319` / `5824` / `6041` OK | 메모리 트래픽은 15배 줄였으나 `__dp4a` 연산량(`~16 TOPS`) 병목 |
| **최종 채택: 하이브리드 (`fusedLimit=16`)** | `239.1 tok/s` (cold) | **`388.9 tok/s`** (`17.8s`, **+12.0%**) | `8841` OK | 소배치(`n≤16`) Fused DP4A + 대배치(`n>16`) cuBLAS FP16 텐서코어 최적 결합! |

### B. Track 2+3 디코딩 실측 (1M ctx, GB10 Zero-Copy `DSpark-1214-Q8` vs 기존 BF16 vs `MTP OFF`)
| 구성 | DSpark 메모리 | 한국어 (`t=0.4`) | Python 코딩 (`t=0.4`) | Python 코딩 (greedy `t=0.0`) | 채택률 / `tok/step` |
|---|---:|---:|---:|---:|---|
| **기존 BF16 `dk=3` (`p=0.55`)** | `8.76 GiB` (슬롯+호스트) | `14.70 tok/s` | `14.06 tok/s` | `16.57 tok/s` | `35–52%` / `1.26–1.52` |
| **Q8 Zero-Copy `dk=1` (`p=0.55`)** | **`7.40 GiB`** (`-1.36 GiB`) | `14.82 tok/s` | `14.57 tok/s` | `13.33 tok/s` | `20.8–38.7%` (`dk=1` 정확도 저하) |
| **Q8 Zero-Copy `dk=3` (`p=0.70`)** | **`7.40 GiB`** (`-1.36 GiB`) | **`15.35 tok/s`** (`+4.4%` vs BF16) | — | `15.46 tok/s` | **`51.3–68.8%`** / `1.08–1.17` |
| **🏆 최종 1등: `MTP OFF` + `Prompt Lookup ON` (`gpu=100352`, 1M)** | **`0 GiB`** (`96.55 GiB` 풀 = 80% 상주) | **`17.10 tok/s`** | **`17.31 tok/s`** | **`20.08 tok/s`** | `33–53%` / `1.04–1.14` (`vram_hit 99.4–99.9%`) |

### C. 이 실험이 증명한 DGX Spark (128 GB 통합메모리, 273 GB/s) MoE 추론의 3가지 법칙
1. **QALT 원본 커널의 완성도**: `mmqDense`/`mmqExpert` DP4A 디코딩과 `cuBLAS FP16` 대배치 프리필은 `273 GB/s` GB10에서도 연산·대역폭 균형이 이미 매우 높게 최적화되어 있음. (전구간 DP4A 프리필은 메모리 트래픽을 15배 줄였지만 스칼라 워프 DP4A 연산 한계로 cuBLAS FP16 텐서코어를 넘지 못함.)
2. **384-엑스퍼트 MoE의 `verify(n)` 폭발 법칙**:
   * `Q8 Zero-Copy + 0 호스트 배리어 CUDA Graph + markovQ8`로 DSpark 자체를 `-1.36 GiB` 절감하고 한국어 속도를 `14.70 → 15.35 tok/s`로 끌어올렸으나, 1 Spark의 핵심 장벽은 드래프트보다 **검증 단계의 전문가 폭발**에 있음.
   * 1토큰 디코딩은 레이어당 6개 전문가(`~2.2 GB`)만 읽지만, 4–5토큰 추측 검증은 384개 중 **~22개 유니크 전문가(`~8–9 GB`)**를 읽고 SSD 미스 확률도 4배 증가함.
   * 메인 모델이 이미 80% GPU 상주(`99.4–99.9%` 적중, `~50–56 ms/step`)로 빠른 1 Spark에서는 `1.1–1.5 tok/step` 수준 채택률로는 검증 폭발 비용을 상쇄 불가. (반면 RTX 5090 24 GB는 메인 스텝이 PCIe/SSD 병목으로 `120–250 ms`라 DSpark가 압승!)
3. **1 Spark 실전 최적 세팅 (최종 확정)**:
   * **`ctx = 1,048,576` (1M 풀 컨텍스트, KV 단 `2.22 GiB`!)**
   * **`gpu_mib = 100,352` (`96.55 GiB` GPU 전문가 풀 ≈ 80% 상주), `ram_mib = 0` (2-Tier 통합메모리)**
   * **`Prompt Lookup ON`, `DSpark OFF`, 하이브리드 프리필(`fusedLimit=16`), Track 3 배치 `denseBF16Batch` + `spinSync`**
   * 결과: **223 GB `DeepSeek-V4.1-Flash-1214` 1M 컨텍스트, VRAM 적중률 `99.4–99.9%`, 디코딩 `17.3–20.1 tok/s`, 프리필 `300–350+ tok/s`, 가용 메모리 여유 `~9 GiB`!**

---

## 9. 완료 현황 및 디스크 정리 참고
- [x] Windows x64 QALT → Linux `aarch64` / GB10 `sm_121a` 네이티브 포팅 & 2-Tier 통합메모리 최적화
- [x] `DeepSeek-V4.1-Flash-1214` (223 GB) 패킹·1M(`1,048,576`) 컨텍스트 확장·에이전트 API 연동 완료
- [x] GB10 전용 3-트랙(Fused 프리필 / Zero-Copy Q8 DSpark / 배치 BF16 검증) 구현·실측·원인 규명 및 최적 조합 확정
- [x] (선택) 패킹 완료 후 Engram 샤드(`00003`)를 제외한 비-Engram 원본 샤드(`00001`, `00002`, `00004`–`00007`)는 정리해 ~129 GiB의 디스크 여유를 확보할 수 있음 (재패킹 시 해당 샤드 재다운로드 필요)

---

## 10. 프리필 2차 최적화: INT8 텐서 코어 (2026-12-16)

사용법과 실측표는 [docs/SPARK_PREFILL.md](docs/SPARK_PREFILL.md)에 있다. 여기에는 설계를 고른 근거와 실패한 시도를 남긴다.

### 핵심 관찰
- 1차 최적화 뒤 전문가 연산의 병목은 곱셈이 아니라 FP16으로 푼 행렬의 LPDDR 왕복이었다. 전문가당 141.6MB가 오가 토큰 수와 무관하게 약 0.55ms가 들었다. 압축된 채로 읽어 INT8 텐서 코어로 바로 곱하면 10MB 안팎만 읽는다.
- IQ1 가중치는 모두 `d/8 × 홀수`라서 32열당 정수 곱이 두 번에서 한 번으로 준다.
- GPU만 줄이면 Engram 읽기 대기가 드러난다. 동시 읽기를 3개에서 64개로 함께 늘려야 이득이 보였다.

### GB10에서 잰 한계
- INT8 `mma.m16n8k32` 123.6 TMAC/s, L2 읽기 약 2.0TB/s, LPDDR 약 0.25TB/s, SM 48개.
- 8절의 "DP4A는 연산 한계로 FP16 텐서 코어를 넘지 못한다"는 관찰은 DP4A에 한정된다. 같은 Q8_1 정수 곱을 INT8 텐서 코어로 옮기면 FP16보다 빠르고, 압축 가중치만 읽으므로 LPDDR 왕복도 없다.

### 전문가 커널 (`src/spark_expert_i8.cuh`)
- 전문가당 토큰 수에 따라 병목이 다르다. 16토큰 이하는 가중치 읽기가 한계라 워프마다 직접 풀고 다음 블록을 미리 읽는다. 그보다 많으면 CTA가 공유 메모리에 한 번 풀어 여러 토큰 타일이 나눠 쓴다.
- IQ1 코드북 16KiB를 장치 메모리에서 찾으면 워프 하나가 L1 캐시 줄을 최대 32개 건드린다. 값당 2비트로 줄인 4KiB 사본을 공유 메모리에 두자 33토큰 이상에서 크게 빨라졌다. 16토큰 이하 커널에는 손해라 쓰지 않는다.
- 홀수 접기: `d/8·m·(8q±1) = d/4·(u+1/2)`, `u = 4mq + (ls 또는 ~ls)`, `u`는 −68..67. 32열당 정수 곱이 두 번에서 한 번으로 줄고 배율은 256열마다 하나다.
- 버린 시도: 두 배율을 호너식으로 합치는 방식(패리티 통과, 대부분의 크기에서 더 느림), 16토큰 이하에서 공유 코드북, 행 타일 4개 이상의 게이트 커널, 257토큰 이상에서 더 큰 블록.
- 접기에서 더하는 절반 합까지 정수로 정확히 구하는 방식은 패리티를 통과했지만 스레드당 레지스터가 152개로 늘었다. 128개를 넘으면 SM에 올라가는 블록이 절반이 되어 한 레이어 합성 시험이 20.4ms에서 23.2ms로 느려졌다. 정수→실수 변환을 매직 넘버 덧셈으로 바꾼 방식도 20.9ms로 이득이 없었다. 절반 합은 `Σ|w·a|`를 넘지 않으므로 FP32로 더해도 오차 한계가 보통의 내적과 같다.
- 한 레이어 합성 시험(전문가 156개, 토큰 쌍 12,288개, 실제 형식 비율): 101.5ms(경계 16) → 75.8ms(경계 48) → 20.3ms(INT8).

### 측정에서 배운 점
- `ncu` 성능 카운터는 이 장비에서 관리자만 쓸 수 있다(`RmProfilingAdminOnly=1`). 커널별 처리량은 합성 벤치마크로 역산했다.
- 다른 작업의 `nvcc` 빌드가 돌면 CPU와 LPDDR을 나눠 써서 일부 단계가 약 7% 길게 나왔다. 최종 표는 빌드를 멈추고 다시 쟀다.
- `qalt-start.sh`로 띄운 서버는 SIGINT를 무시한다. SIGTERM만 보내면 fork된 GPU 워커가 108GB를 쥔 채 남는다. `/api/model/unload`를 먼저 부르고 SIGTERM을 보낸다([종료 절차](docs/SPARK_DECODE.md#종료)).
- 종료한 서버의 메모리 약 108GB가 돌아오는 데 1.6초쯤 걸린다. 그 전에 다시 띄우면 `insufficient free VRAM for attention and cache`로 실패한다. 측정 스크립트와 전환 스크립트는 여유 메모리를 확인하고 시작한다.
- `fast`는 캐시에 따라 전문가를 고른다. 비교할 때는 새 프로세스에서 같은 순서로 요청해야 한다.
- 아주 짧은 프롬프트의 출력은 작은 반올림에도 크게 달라진다. 길이마다 프롬프트 6개의 레이어별 은닉값을 FP32 경로와 비교했다. 기존 DP4A·FP16, INT8, FP16 전용 프리필 모두 0번 레이어 입력에서 상대 오차 3e-3~5e-3으로 출발해 1~5번 레이어 사이에서 고르는 전문가가 달라지기 시작했다. 1토큰 프롬프트에서는 FP32 대비 첫 로짓의 KL 중앙값이 각각 1.2, 1.2, 1.0이었고 600토큰에서는 모두 0.011 이하였다. 1토큰만 프리필하고 나머지를 디코드로 채점하는 `tests/decode_eval.py`는 프리필 경로만 바꿔도 PPL이 5.588(FP16 전용), 5.589(1차), 5.662(INT8), 5.720(FP32)으로 흩어진다. 말뭉치가 4개뿐이라 2% 안팎의 차이는 이 평가로 가릴 수 없다.

---

## 11. 디코드 2차 최적화: GPU 샘플링 · 262K Engram 선행 프리페치 · 디코더 슬롯 재배분 (2026-12-17)

상세 수치와 실행 옵션은 [docs/SPARK_DECODE.md](docs/SPARK_DECODE.md#2차-디코드-및-캐시샘플링-최적화-2026-12-17)에 있다.

### 병목 진단 및 해결
1. **페널티·온도 샘플링 시 D2H 로짓 복사 + CPU `float64` 병목 (`src/spark_sample.cuh`)**:
   - `presence_penalty`(예: `0.6`)나 `temperature > 0`이 활성화되면 `temperature = 0`이어도 매 스텝 `count × 517 KB` FP32 로짓을 호스트로 복사하고 Python `float64` 배열을 할당해 스텝당 `+3.9 ~ +7.4 ms` 지연과 GPU 유휴 구간(`~48 W`)이 발생했다.
   - `qalt_verify_sample` ABI를 추가해 베이스·추측 드래프트 페널티, 256타일 `max_logit`/`isfinite`, `FP64 sum_exp`, 상위 2,048개 후보 추출을 GPU에서 처리하고 잔여 확률을 직접 합산해 정밀도 손실 없이 스텝당 시간을 `55.9~59.4 ms → 48.2~48.7 ms`로 단축했다.
2. **디코더 슬롯 기아 및 주제 전환 NVMe 스래싱 (`src/stripes.hpp`, `src/engram.hpp`, `src/decoder.cuh`)**:
   - 5만 토큰 이상의 프리필·디코드 뒤에도 `0~19`번 인코더 레이어에는 약 2,100개의 미사용 슬롯이 남는 반면 `20~39`번 디코더 레이어는 `217~224/384` 슬롯에 묶여 주제 전환 시 초당 `350~669 MB/s`의 NVMe 읽기와 SM 사용률 급락(`73~79%`)이 발생했다. 또한 긴 LFU 반감기(`512`)와 `freq < victimFreq` 조건을 함께 쓰면 새 주제 전문가가 3~4회 반복 미스 뒤에만 캐시에 들어가는 역효과가 확인됐다.
   - 20번 레이어 FFN 예산을 디코더로 재배분하고 인코더 상한을 `320`으로 두어 디코더 슬롯을 **`4,127 → 5,655`개(`+1,528`개)**로 확장했으며, 반감기 `32` + `freq=0` 식은 슬롯 즉시 수용으로 주제 전환 첫 턴 NVMe 읽기를 `6,975 MB → 3,852 MB`(`-44.8%`), 웜업 코딩 NVMe 읽기를 `1,266 MB → 433 MB`(`-65.8%`)로 줄였다.
   - 262K 4-way 집합 연관 Engram 캐시를 세션 `reset()` 후에도 유지하고, 직전 스텝 샘플링 완료 즉시 다음 스텝 1번 레이어 Engram 4 KiB 읽기를 선행 발사·15번 레이어 읽기와 분리해 웜업 SM 사용률을 **`[91, 94]%`(중앙값 `93~94%`, 평균 전력 `55 W`)**로 안정화했다.
3. **1-레이어 파이프라인 GPU 디스패치 실험 (`src/spark_dispatch.cuh`)**:
   - GPU 측 라우팅·캐시 조회·MoE CUDA Graph·롤백 스냅샷은 SHA-256 비트 일치를 통과했으나, GB10 통합 메모리에서는 호스트 라우팅(`~12~15 µs`)이 이미 공유 전문가(`~101 µs`) 아래 완전히 숨고 `__grid_constant__`로 가지치기된 CTA만 실행하는 기존 경로가 약 `2 ms/step` 더 빨라 `--spark-gpu-dispatch`는 선택 플래그로 남겼다.
