<p align="center"><a href="README.md">English</a> | <a href="README_KO.md">한국어</a></p>
<p align="center">
  <a href="LICENSE"><img alt="MIT License" src="https://img.shields.io/badge/License-MIT-ff2d87"></a>
  <img alt="NVIDIA DGX Spark GB10 sm_121a" src="https://img.shields.io/badge/NVIDIA_DGX_Spark-GB10_sm__121a-76b900">
  <img alt="Linux aarch64 + CUDA 13.0" src="https://img.shields.io/badge/Linux_aarch64-CUDA_13.0-38f6d2">
  <img alt="OpenAI and Anthropic API" src="https://img.shields.io/badge/API-OpenAI_%26_Anthropic-ff2d87">
  <a href="requirements.txt"><img alt="3 Runtime Deps" src="https://img.shields.io/badge/Runtime-3_deps-38f6d2"></a>
</p>

# QALT-Spark

[`kea9997/QALT`](https://github.com/kea9997/QALT)를 Linux `aarch64` / **NVIDIA DGX Spark (GB10, `sm_121a`)** 환경으로 포팅하고 최적화한 추론 엔진입니다.

PyTorch 없이 **DGX Spark 한 대(128 GB 통합 메모리, 단일 NVMe)**에서 **223 GB `DeepSeek-V4.1-Flash-1214`**(`IQ2_XXS-Engram-Q3_K`) 모델을 **1M (`1,048,576`) 컨텍스트**, 장문 프리필 **~1,044–1,453 tok/s**, 디코드 **~19.5–21.7 tok/s** 속도로 실행합니다.

[프로젝트 개요](#프로젝트-개요) · [실측 성능](#dgx-spark-실측-성능) · [설치 방법](#설치-방법) · [서버 실행 및 로딩](#서버-실행-및-모델-로딩) · [클라이언트 연결](#클라이언트-및-에이전트-연결) · [삭제 방법](#삭제-및-정리-방법)

## 프로젝트 개요

원본 [QALT](https://github.com/kea9997/QALT)는 Windows x64 기반 3-Tier(`VRAM ↔ Pinned RAM ↔ Dual NVMe`) CUDA MoE 엔진입니다. **QALT-Spark**는 이를 Linux `aarch64`로 이식하고 **NVIDIA Grace Blackwell GB10 (DGX Spark)**의 통합 메모리와 연산 구조에 맞춰 재설계했습니다.

- **2-Tier 통합 메모리 구조 (`통합 GPU 풀 ↔ 단일 NVMe`)**: GPU와 시스템 RAM이 메모리를 공유하는 GB10 특성에 맞춰 중복 호스트 RAM 캐시를 제거(`ram_mib = 0`)하고, 최대 ~100 GiB(`gpu_mib = 100352`)를 GPU 핫 전문가 풀로 직접 할당합니다. 전체 15,360개 전문가 중 약 80%를 상주시켜 디코드 적중률 **99.4–99.9%**를 달성합니다.
- **네이티브 1M (`1,048,576`) 컨텍스트**: MLA 압축 KV와 NVFP4 LongKV로 1M 전체 컨텍스트를 **2.22 GiB**에 수용합니다.
- **GB10 프리필 최적화 (`server-prefill` / `server-fast`)**:
  - **INT8 텐서 코어 전문가·인덱서** (`src/spark_expert_i8.cuh`, `src/spark_index_i8.cuh`): 압축된 IQ 가중치를 LPDDR에 FP16으로 풀지 않고 INT8 텐서 코어로 직접 곱합니다.
  - **CED 프리필 및 인코더 캐시**: 보호된 꼬리 구간 이전의 21~39번 레이어 연산을 생략하고, 프리필 중 읽은 전문가를 빈 GPU 슬롯에 유지합니다.
  - **연산 결합 및 Engram 64 동시 읽기** (`src/spark_fused.cuh`): 혼합·정규화·회전 연산을 하나로 합치고 4 KiB 무작위 Engram 읽기를 GPU 연산과 겹칩니다.
- **GB10 디코드 최적화 (`server-fast`)**: 무손실 F32→BF16 라우터 압축, Q5_K 전용 커널, 공유 메모리 KV 타일 디코드 어텐션, 장문 컴팩트 인덱서, GPU 측 로짓 페널티 및 멀티 SM `FP64` top-p 샘플링(`src/spark_sample.cuh`), 스텝 간 1번 레이어 선행 프리페치를 결합한 262K 4-way 무삭제 Engram 캐시(`src/engram.hpp`), 디코더 전문가 슬롯 재배분(`5,655` 디코더 슬롯 / `6,400` 인코더 슬롯)을 적용해 검증 스트림에서 로짓을 100% 일치시키며 처리량을 높입니다.
- **Linux 네이티브 코어**: POSIX `O_DIRECT`/`pread` 비동기 디스크 I/O (`src/async_disk.hpp`), ARM64 NEON + DotProd CPU 워커 (`src/worker.cpp`), `/proc/meminfo` 기반 통합 메모리 버짓 계산을 제공합니다.
- **듀얼 네이티브 API + 웹 대시보드**: OpenAI (`/v1/chat/completions`)와 Anthropic (`/v1/messages`) API, 스트리밍, 병렬 도구 호출, 유휴 시 자동 언로드(대기 모드), KV 디스크 스냅샷을 지원합니다.
- **단일 바이너리(`libv5090_core.so`)로 세 아키텍처 지원**: `deepseek41` (`DeepSeek-V4.1-Flash-1214`, DGX Spark 실기 검증·최적화 완료), `generic_gguf` (Llama·Qwen2/3/3.5/4, DGX Spark 스모크 테스트 완료), `qwen_moe` (`Qwen3.8-Flash-Next`, Linux 통합 메모리·ARM64 NEON 포팅 및 빌드 포함 / DGX Spark 실모델 벤치마크는 미실시).
- **최소 런타임 의존성**: Python 3.10+ 환경에서 `numpy`, `regex`, `jinja2` 3개 패키지만 사용합니다(PyTorch 불필요).

> Windows x64 빌드, 트레이 UI 및 RTX 5090 벤치마크는 원본 저장소 [`kea9997/QALT`](https://github.com/kea9997/QALT)를 참고하세요.

## DGX Spark 실측 성능

**NVIDIA DGX Spark 1대** (GB10, `sm_121a`, 128 GB 통합 메모리 / Linux 가용 121.6 GiB, CUDA 13.0, 단일 NVMe), `DeepSeek-V4.1-Flash-1214` (`IQ2_XXS-Engram-Q3_K`, 1M 컨텍스트 할당, `preset=fast`, `gpu_mib=100352`, `ram_mib=0`, Prompt Lookup 켬, `server-fast`) 기준 실기 측정값입니다.

### 구간별 프리필 속도 (`cached = 0`, 12자리 숫자 회수 검증)

| 입력 길이 (`cached = 0`) | TTFT | 프리필 속도 | CED 스킵 토큰 | 12자리 숫자 회수 |
|---|---:|---:|---:|:---:|
| **4K** (`4,157 tok`) | 7.07초 | **587.8 tok/s** | 0 | PASS |
| **8K** (`8,305 tok`) | 9.55초 | **869.9 tok/s** | 4,096 | PASS |
| **16K** (`16,448 tok`) | 15.17초 | **1,084.1 tok/s** | 12,288 | PASS |
| **32K** (`32,853 tok`) | 26.87초 | **1,222.6 tok/s** | 28,672 | PASS |
| **64K** (`65,474 tok`) | 50.15초 | **1,305.6 tok/s** | 61,440 | PASS |
| **128K** (`130,873 tok`) | 98.50초 | **1,328.6 tok/s** | 126,976 | PASS |
| **128K KV 캐시 재사용** (`+20 new tok`) | **0.81초** | — | — | PASS |

*(단독 프로세스 측정에서는 152K 프리필 **1,453 tok/s** / 104.57초 기록 — 초기 포팅 ~160 tok/s / 약 16분 대비 약 9배 단축. 상세 비교는 [docs/SPARK_PREFILL.md](docs/SPARK_PREFILL.md) 참고.)*

### 실전 워크로드별 디코드 속도 (워밍업 서버, ~11,930 / 15,360 전문가 상주)

| 워크로드 | 출력 | 디코드 속도 | TTFT | VRAM 적중률 | 비고 |
|---|---:|---:|---:|---:|---|
| **한국어 기술 설명** (`t=0.0`) | 512 tok | **20.87 tok/s** | 0.72초 | **99.83%** | |
| **Python 코드 생성** (`t=0.0`) | 512 tok | **21.70 tok/s** | 0.59초 | **99.90%** | GPU 샘플링 (`src/spark_sample.cuh`) |
| **Python 코드 + 페널티** (`t=0.0, presence=0.6`) | 512 tok | **21.45–21.62 tok/s** | 0.59초 | **99.96%** | D2H 로짓 복사 제거 (CPU 페널티 대비 `+16%`) |
| **Python 샘플링 + 페널티** (`t=0.6, top_p=0.95, pen=0.6`) | 512 tok | **21.11–21.17 tok/s** | 0.59초 | **99.95%** | 멀티 SM `FP64` GPU top-p (CPU 대비 `+21%`) |
| **수학 풀이** (`t=0.0`) | 512 tok | **20.86 tok/s** | 0.97초 | **99.53%** | Prompt Lookup 43.6% |
| **한국어 설명 샘플링** (`t=0.4`) | 512 tok | **20.80 tok/s** | 0.53초 | **99.83%** | 부분 Top-p 적용 |
| **128K 장문 문맥 디코드** (`130,935` ctx) | 384 tok | **19.48 tok/s** | 1.17초 | **99.85%** | 128K 숫자 회수 PASS |
| **Anthropic `/v1/messages` 병렬 툴콜** | 132 tok | **27.8–30.5 tok/s** | 1.43–1.61초 | **99.1–99.7%** | 4개 병렬 툴콜 (`2.05 tok/step`) |
| **유휴 대기 메모리** | — | — | — | **0 MiB** | 20분 유휴 시 자동 언로드 |

상세 측정 조건, PPL 일치 검증, 옵션별 끄기 방법:
- [프리필 최적화 및 실측 (`docs/SPARK_PREFILL.md`)](docs/SPARK_PREFILL.md)
- [디코드 최적화 및 PPL 검증 (`docs/SPARK_DECODE.md`)](docs/SPARK_DECODE.md)
- [포팅 구조 요약 (`SPARK_PORT.md`)](SPARK_PORT.md)
- [엔지니어링 작업 일지 (`ENGINEERING_LOG.md`)](ENGINEERING_LOG.md)

## 설치 방법

### 사전 요구사항

- **하드웨어**: NVIDIA DGX Spark (GB10, `aarch64`, 128 GB 통합 메모리)
- **소프트웨어**: Linux (`aarch64`), CUDA 13.0 (`/usr/local/cuda`에 `nvcc` 및 cuBLAS 설치), CMake 3.24+, GCC/G++ (C++17), Python 3.11+ (실행 최소 3.10+), `curl`, `flock` (`util-linux`)
- **디스크 여유 공간** (`DeepSeek-V4.1-Flash-1214` 기준): 다운로드 + 패킹 중 약 355 GiB 필요 (패킹 후 비-Engram 원본 6샤드 정리 시 약 210 GiB 유지)

### 1. 저장소 복제, 가상환경 구성 및 빌드

```bash
git clone https://github.com/bjh1004/qalt-spark.git
cd qalt-spark

# Python 가상환경 생성 및 런타임 패키지 3개 설치 (PyTorch 불필요)
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

# DGX Spark 기본 설정 파일 복사
cp qalt.spark.example.json qalt.json

# sm_121a 네이티브 라이브러리 빌드 (bin/libv5090_core.so)
./build_spark.sh

# 환경·GPU·통합 메모리 버짓·라이브러리 점검
./qalt-spark.sh doctor
```

### 2. 모델 준비

**방법 A**(223 GB `DeepSeek-V4.1-Flash-1214`) 또는 **방법 B**(단일 GGUF 파일) 중 하나를 선택합니다.

**방법 A · DeepSeek-V4.1-Flash-1214 (`IQ2_XXS-Engram-Q3_K`, 단일 NVMe 패킹)**

```bash
# hf CLI가 없다면: .venv/bin/pip install huggingface_hub
hf download AtomicChat/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF \
  --include "IQ2_XXS-Engram-Q3_K/*.gguf" \
  --local-dir downloads/ds1214

# DGX Spark 단일 NVMe용으로 models/ds1214에 패킹
./qalt-spark.sh pack-deepseek --single-drive \
  --shards downloads/ds1214/IQ2_XXS-Engram-Q3_K \
  --out-a models/ds1214
```

- `qalt.spark.example.json`에는 이미 `"default_model": "deepseek-v4.1-flash-1214-iq2-xxs"`, `gpu_mib: 100352`, `ram_mib: 0`, `ctx: 1048576`이 설정되어 있습니다.
- **Shard `00003`(Engram Q3_K 테이블, ~78.7 GiB)은 반드시 원래 경로에 유지하세요.** 패킹 매니페스트가 복사 없이 직접 참조합니다. 패킹 완료와 동작 확인 후에는 나머지 원본 6샤드(`00001`, `00002`, `00004`–`00007`)를 선택적으로 삭제해 약 129 GiB의 디스크 공간을 확보할 수 있습니다(나중에 재패킹할 때는 다시 받아야 합니다).

**방법 B · 단일 GGUF 파일로 빠른 테스트**

`qalt.json`에서 `"default_model": "local-gguf"`로 바꾸고, `models.local-gguf.shards`에 보유한 `.gguf` 경로(예: `["models/your-model.gguf"]`)와 맞는 `quant`를 지정합니다.

실행 전 최종 점검:

```bash
./qalt-spark.sh doctor --strict
```

## 서버 실행 및 모델 로딩

> 223 GB DeepSeek 모델을 올리려면 약 110 GiB의 통합 메모리가 필요합니다. 실행 전 다른 대용량 GPU 프로세스를 먼저 종료하세요.

### 권장: 백그라운드 실행 스크립트 (`qalt-start.sh`)

```bash
# 최적화 서버를 8089 포트에서 백그라운드로 실행
# (server-fast, 1M 컨텍스트, 자동 로드, 20분 유휴 해제)
./qalt-start.sh

# 현재 상태 확인
./qalt-start.sh status

# 실제 실행 명령만 확인 (실행하지 않음)
./qalt-start.sh --dry-run

# 모델 메모리(~108 GiB) 해제 후 안전하게 서버 종료
./qalt-start.sh stop
```

- 로그와 PID는 `logs/qalt-ds1214.log`, `logs/qalt-ds1214.pid`에 저장됩니다.
- `qalt-start.sh`는 인증 없이 `0.0.0.0:8089`로 바인딩합니다. 신뢰하는 내부 네트워크에서만 사용하고, 로컬 접속만 허용하려면 아래 `--host 127.0.0.1` 옵션을 사용하세요.
- 이미 서버가 떠 있을 때 `./qalt-start.sh`를 다시 실행해도 기존 세션을 끊지 않고 상태만 확인합니다.

### 포그라운드 직접 실행 (`qalt-spark.sh`)

```bash
# 로컬 전용, 프리필 + 디코드 전체 최적화 (권장)
./qalt-spark.sh server-fast --host 127.0.0.1 --port 8089 --snapshot-namespace spark-decode-v1

# 대기(standby) 모드로 시작 (모델 메모리 0 MiB, 첫 API 요청 시 자동 로딩)
./qalt-spark.sh server-fast --host 127.0.0.1 --port 8089 --standby --auto-load

# 프리필 최적화만 사용
./qalt-spark.sh server-prefill --host 127.0.0.1 --port 8089

# 기본 서버 / 범용 GGUF 모델 실행
./qalt-spark.sh server --host 127.0.0.1 --port 8089 --no-prewarm-ram
```

### 수동 모델 로딩·언로드 및 안전한 종료

- **웹 대시보드**: 브라우저에서 `http://127.0.0.1:8089/` 접속
- **상태 확인**:
  ```bash
  curl http://127.0.0.1:8089/health
  curl http://127.0.0.1:8089/v1/models
  ```
- **API로 모델 수동 로드 / 언로드** (HTTP 서버는 유지):
  ```bash
  curl -X POST http://127.0.0.1:8089/api/model/load
  curl -X POST http://127.0.0.1:8089/api/model/unload
  ```
- **수동 종료 시 주의사항**: 모델이 올라온 상태에서 `SIGTERM`만 바로 보내면 fork된 GPU 워커가 약 108 GiB를 점유한 채 남을 수 있습니다. 반드시 먼저 언로드한 뒤 종료하세요.
  ```bash
  curl -sf -X POST http://127.0.0.1:8089/api/model/unload && kill "$(cat logs/qalt-ds1214.pid)"
  ```
  종료 후 메모리가 OS로 완전히 반환되기까지 1~2초가 걸립니다.

## 클라이언트 및 에이전트 연결

**curl (OpenAI / Anthropic API)**

```bash
# OpenAI 호환 API
curl http://127.0.0.1:8089/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"deepseek-v4.1-flash-1214-iq2-xxs","max_tokens":128,"messages":[{"role":"user","content":"KV 캐싱을 간단히 설명해 주세요."}]}'

# Anthropic Messages API
curl http://127.0.0.1:8089/v1/messages \
  -H 'Content-Type: application/json' \
  -H 'anthropic-version: 2023-06-01' -H 'x-api-key: local' \
  -d '{"model":"deepseek-v4.1-flash-1214-iq2-xxs","max_tokens":128,"messages":[{"role":"user","content":"KV 캐싱을 간단히 설명해 주세요."}]}'
```

**Python (OpenAI SDK)**

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8089/v1", api_key="local")
reply = client.chat.completions.create(
    model="deepseek-v4.1-flash-1214-iq2-xxs",
    max_tokens=256,
    messages=[{"role": "user", "content": "KV 캐싱을 간단히 설명해 주세요."}],
)
print(reply.choices[0].message.content)
```

**Claude Code**

```bash
export ANTHROPIC_BASE_URL="http://127.0.0.1:8089"
export ANTHROPIC_API_KEY="local"
export ANTHROPIC_MODEL="deepseek-v4.1-flash-1214-iq2-xxs"
claude
```

## 삭제 및 정리 방법

QALT-Spark는 시스템 전역 바이너리, systemd 서비스, 전역 Python 패키지를 설치하지 않고 저장소 폴더 내부에서만 동작합니다.

1. **실행 중인 서버 종료** (모델 메모리를 먼저 해제):
   ```bash
   cd /path/to/qalt-spark
   ./qalt-start.sh stop
   # 수동으로 띄운 서버라면:
   # curl -sf -X POST http://127.0.0.1:8089/api/model/unload || true
   # pkill -f "src/server.py"
   ```
2. **선택 — 부분 정리** (저장소는 남기고 빌드·캐시·모델만 삭제):
   ```bash
   rm -rf build/ bin/libv5090_core.so cache/ logs/ runs/ .venv/
   # 다운로드 및 패킹한 모델 파일도 삭제하려면:
   rm -rf downloads/ models/
   ```
3. **완전 삭제**:
   ```bash
   cd ..
   rm -rf qalt-spark
   ```
   *(필요 시 `hf download`로 생성된 `~/.cache/huggingface`도 함께 정리할 수 있습니다.)*

## 문서 안내

- [SPARK_PORT.md](SPARK_PORT.md) — Linux `aarch64` / DGX Spark 포팅 구조 요약
- [docs/SPARK_PREFILL.md](docs/SPARK_PREFILL.md) — 1차·2차(INT8 텐서 코어) 프리필 최적화, 실측표 및 옵션 안내
- [docs/SPARK_DECODE.md](docs/SPARK_DECODE.md) — 디코드 최적화, PPL 일치 검증 및 종료 절차
- [ENGINEERING_LOG.md](ENGINEERING_LOG.md) — 전체 포팅·최적화 엔지니어링 일지
- [CONTRIBUTING.md](CONTRIBUTING.md) — 빌드 및 검증 안내

## 감사의 말 (Acknowledgments)

PyTorch 없이 동작하는 초경량 CUDA/C++17 MoE 엔진, 저비트 IQ·Q3_K Engram 커널, MLA/NVFP4 KV 캐시 구조를 설계하고 오픈소스로 공개해 주신 원저자 **[`kea9997`](https://github.com/kea9997)** ([`kea9997/QALT`](https://github.com/kea9997/QALT)) 님께 깊이 감사드립니다.

## 라이선스 및 출처

- [MIT 라이선스](LICENSE) · [ggml 저작권 고지](src/LICENSE-ggml.txt)
- [`kea9997/QALT`](https://github.com/kea9997/QALT)를 기반으로 DGX Spark용으로 포팅·최적화했습니다. 모델과 토크나이저에는 각각의 라이선스가 적용됩니다.
