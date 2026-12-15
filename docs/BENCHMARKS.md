# QALT benchmark data · 실측 상세

[English](../README.md) · [한국어](../README_KO.md)

RTX 5090 Laptop · 64 GB · Windows · IQ2_XS · 65,536 tokens. Each row is a single measurement. The final prompt token produces the first sample. Decode throughput counts the remaining tokens. Engine TTFT excludes startup, HTTP parsing and tokenization. Wire TTFT includes request processing up to the first model delta.

## Sprint 15 · Tensor Core prefill

The profiler times GPU stream intervals, including submission gaps. GEMM overlaps the stage totals. GB/s DMA measures routed transfers, GB/s TTFT divides FFN traffic by elapsed time. The first baseline row includes the initial shared weight load.

| Build | Tokens | Embed + Engram s | Dense + norms s | Attention + index s | Router + shared s | Routed s | Exposed waits s | Head s | GEMM ms | H2D GB | GB/s TTFT | GB/s DMA | Unique |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Before | 512 | 1.17811 | 3.21319 | 2.61624 | 2.41587 | 2.35177 | 0.90946 | 0.00482 | 0.00 | 51.349 | 4.04 | n/a | 7095 |
| Before | 1024 | 0.94137 | 6.45942 | 5.73910 | 0.74035 | 4.41651 | 1.41448 | 0.00275 | 0.00 | 82.610 | 4.19 | n/a | 13162 |
| Before | 2048 | 1.95406 | 13.29909 | 12.44210 | 1.56953 | 9.12629 | 2.45690 | 0.00393 | 0.00 | 156.250 | 3.82 | n/a | 25510 |
| After | 512 | 0.61596 | 0.24601 | 0.09947 | 1.48837 | 1.38248 | 0.36150 | 0.00412 | 2041.97 | 31.304 | 7.43 | 18.65 | 4323 |
| After | 1024 | 0.21827 | 0.36153 | 0.23271 | 0.06792 | 1.53797 | 0.12704 | 0.00326 | 947.82 | 29.965 | 11.72 | 20.69 | 4493 |
| After | 2048 | 0.45134 | 0.73596 | 0.59958 | 0.13729 | 1.97045 | 0.07351 | 0.00325 | 1685.24 | 30.751 | 7.72 | 20.75 | 4640 |

### Prompt length, speed and recall

The five single-key cases and the 4,096-token two-key case (multi) have separate inputs. Every configuration starts a new process, resets KV between inputs and retains expert weights. FFN traffic uses decimal GB. Zero uses resident GPU and RAM experts. A cap adds at most that many ranked RAM experts per layer to GPU residents.

| Mode | Tokens | Prefill tok/s | TTFT s | H2D GB | SSD GB | Decode tok/s | PPL | Recall |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| exact FP32 | 269 | 24.27 | 11.0831 | 66.2960 | 41.4908 | 9.90 | 3.419287247 | PASS |
| exact FP32 | 512 | 39.92 | 12.8246 | 82.7026 | 36.2783 | 11.23 | 3.419287247 | PASS |
| exact FP32 | 1024 | 41.35 | 24.7671 | 142.6320 | 54.1976 | 10.90 | 3.419287247 | PASS |
| exact FP32 | 2048 | 40.02 | 51.1681 | 267.9084 | 85.6549 | 10.96 | 3.419287247 | PASS |
| exact FP32 | 4096 | 39.12 | 104.7044 | 530.5717 | 151.7164 | 9.78 | 3.419287247 | PASS |
| exact FP32 | multi | 38.88 | 105.3416 | 522.4908 | 149.8069 | 10.41 | 3.419287247 | PASS |
| fast TC zero | 269 | 64.38 | 4.1782 | 28.4007 | 0.0000 | 12.50 | 3.783611615 | PASS |
| fast TC zero | 512 | 281.16 | 1.8210 | 27.3712 | 0.0000 | 24.26 | 3.783611615 | PASS |
| fast TC zero | 1024 | 434.93 | 2.3544 | 28.1398 | 0.0000 | 22.50 | 3.783611615 | PASS |
| fast TC zero | 2048 | 546.11 | 3.7502 | 29.0487 | 0.0000 | 25.31 | 3.783611615 | PASS |
| fast TC zero | 4096 | 545.27 | 7.5119 | 53.4775 | 0.0000 | 25.07 | 3.783611615 | PASS |
| fast TC zero | multi | 552.97 | 7.4073 | 53.2397 | 0.0000 | 18.50 | 3.783611615 | PASS |
| fast TC cap32 | 269 | 94.97 | 2.8326 | 9.6919 | 0.0000 | 12.02 | 3.812695642 | PASS |
| fast TC cap32 | 512 | 432.95 | 1.1826 | 10.5820 | 0.0000 | 20.10 | 3.812695642 | PASS |
| fast TC cap32 | 1024 | 567.01 | 1.8060 | 10.8102 | 0.0000 | 23.27 | 3.812695642 | PASS |
| fast TC cap32 | 2048 | 646.26 | 3.1690 | 11.0112 | 0.0000 | 22.57 | 3.812695642 | PASS |
| fast TC cap32 | 4096 | 634.61 | 6.4544 | 20.9090 | 0.0000 | 22.45 | 3.812695642 | PASS |
| fast TC cap32 | multi | 642.07 | 6.3794 | 20.8163 | 0.0000 | 17.26 | 3.812695642 | PASS |
| fast TC cap16 | 269 | 93.50 | 2.8770 | 5.1133 | 0.0000 | 12.54 | 3.752752669 | PASS |
| fast TC cap16 | 512 | 496.17 | 1.0319 | 5.5768 | 0.0000 | 19.98 | 3.752752669 | PASS |
| fast TC cap16 | 1024 | 605.28 | 1.6918 | 5.6266 | 0.0000 | 20.62 | 3.752752669 | PASS |
| fast TC cap16 | 2048 | 664.38 | 3.0826 | 5.6698 | 0.0000 | 22.77 | 3.752752669 | PASS |
| fast TC cap16 | 4096 | 652.18 | 6.2805 | 10.8549 | 0.0000 | 22.26 | 3.752752669 | PASS |
| fast TC cap16 | multi | 650.78 | 6.2939 | 10.7768 | 0.0000 | 17.21 | 3.752752669 | PASS |
| fast TC cap0 | 269 | 96.59 | 2.7851 | 0.0000 | 0.0000 | 12.55 | 3.536822718 | PASS |
| fast TC cap0 | 512 | 592.85 | 0.8636 | 0.0000 | 0.0000 | 19.58 | 3.536822718 | PASS |
| fast TC cap0 | 1024 | 652.61 | 1.5691 | 0.0000 | 0.0000 | 23.95 | 3.536822718 | PASS |
| fast TC cap0 | 2048 | 684.13 | 2.9936 | 0.0000 | 0.0000 | 24.12 | 3.536822718 | PASS |
| fast TC cap0 | 4096 | 676.14 | 6.0579 | 0.0000 | 0.0000 | 22.54 | 3.536822718 | PASS |
| fast TC cap0 | multi | 669.16 | 6.1211 | 0.0000 | 0.0000 | 17.96 | 3.536822718 | PASS |
| balanced TC cap0 | 269 | 101.18 | 2.6587 | 0.0000 | 0.0000 | 10.81 | 3.515782179 | PASS |
| balanced TC cap0 | 512 | 587.58 | 0.8714 | 0.0000 | 0.0000 | 17.00 | 3.515782179 | PASS |
| balanced TC cap0 | 1024 | 639.48 | 1.6013 | 0.0000 | 0.0000 | 19.05 | 3.515782179 | PASS |
| balanced TC cap0 | 2048 | 692.98 | 2.9554 | 0.0000 | 0.0000 | 20.14 | 3.515782179 | PASS |
| balanced TC cap0 | 4096 | 665.80 | 6.1520 | 0.0000 | 0.0000 | 19.09 | 3.515782179 | PASS |
| balanced TC cap0 | multi | 665.64 | 6.1535 | 0.0000 | 0.0000 | 14.88 | 3.515782179 | PASS |
| balanced TC cap16 | 269 | 88.72 | 3.0320 | 5.2616 | 0.0000 | 11.03 | 3.708572332 | PASS |
| balanced TC cap16 | 512 | 494.17 | 1.0361 | 5.6508 | 0.0000 | 17.08 | 3.708572332 | PASS |
| balanced TC cap16 | 1024 | 594.58 | 1.7222 | 5.7855 | 0.0000 | 19.98 | 3.708572332 | PASS |
| balanced TC cap16 | 2048 | 654.73 | 3.1280 | 5.8251 | 0.0000 | 19.38 | 3.708572332 | PASS |
| balanced TC cap16 | 4096 | 641.46 | 6.3855 | 11.1486 | 0.0000 | 19.56 | 3.708572332 | PASS |
| balanced TC cap16 | multi | 640.91 | 6.3909 | 11.2401 | 0.0000 | 14.53 | 3.708572332 | PASS |
| balanced TC zero | 269 | 65.75 | 4.0915 | 29.5901 | 0.0000 | 11.07 | 3.788707557 | PASS |
| balanced TC zero | 512 | 281.65 | 1.8178 | 28.0622 | 0.0000 | 19.83 | 3.788707557 | PASS |
| balanced TC zero | 1024 | 429.94 | 2.3817 | 28.8187 | 0.0000 | 22.66 | 3.788707557 | PASS |
| balanced TC zero | 2048 | 546.15 | 3.7499 | 29.6426 | 0.0000 | 23.78 | 3.788707557 | PASS |
| balanced TC zero | 4096 | 545.09 | 7.5143 | 55.1245 | 0.0000 | 22.52 | 3.788707557 | PASS |
| balanced TC zero | multi | 546.34 | 7.4972 | 54.8136 | 0.0000 | 15.31 | 3.788707557 | PASS |

### Quality and allocation

PPL is a separate 573-position held-out evaluation per mode. The quality gate requires all six recall answers and PPL below the 3.7457 IQ1_M reference. The reported GPU pool includes router and shared weights and staging. Its routed portion in the 16,530 MiB configuration is 16,048,316,416 bytes.

| Mode | PPL | Recall | PPL < 3.7457 and recall | RAM MiB | Pinned MiB | Host experts | GPU experts | GPU pool MiB | Load s |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| exact FP32 | 3.419287247 | 6/6 | PASS | 33262 | 33262 | 3601 | 1700 | 17590 | 27.06 |
| fast TC zero | 3.783611615 | 6/6 | FAIL | 38865 | 38865 | 4207 | 1649 | 16530 | 37.07 |
| fast TC cap32 | 3.812695642 | 6/6 | FAIL | 39161 | 39161 | 4239 | 1649 | 16530 | 31.86 |
| fast TC cap16 | 3.752752669 | 6/6 | FAIL | 38533 | 38533 | 4171 | 1649 | 16530 | 30.84 |
| fast TC cap0 | 3.536822718 | 6/6 | PASS | 40777 | 40777 | 4400 | 1649 | 16530 | 28.36 |
| balanced TC cap0 | 3.515782179 | 6/6 | PASS | 40777 | 40777 | 4400 | 1649 | 16530 | 27.42 |
| balanced TC cap16 | 3.708572332 | 6/6 | PASS | 40777 | 40777 | 4400 | 1649 | 16530 | 27.03 |
| balanced TC zero | 3.788707557 | 6/6 | FAIL | 40777 | 40777 | 4400 | 1649 | 16530 | 28.44 |

### Hermes-style SSE · fast TC cap0

| Turn | Prompt | Cached | Engine TTFT s | Wire TTFT s | Prefill tok/s | Decode tok/s | Calls | Finish |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | 788 | 0 | 3.614532 | 3.622563 | 218.0088 | 18.8378 | 1 | tool_calls |
| 2 | 1437 | 1029 | 0.822623 | 0.832807 | 495.9746 | 22.6655 | 1 | tool_calls |
| 3 | 1901 | 1490 | 0.774303 | 0.799481 | 530.7998 | 21.244 | 0 | stop |

## Sprint 16 · Dashboard

The combined peak of both NVMe read counters was 11.06 GB/s during startup. The 61:39 split refers to expert stripe bytes. Activity counters cover all drive activity, so individual readings vary.

## Sprint 17 · QALT

