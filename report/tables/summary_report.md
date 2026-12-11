# Edge ALPR v5.2 — Evaluation Summary

Generated: 2026-12-11T21:49:21.814315+07:00

## Available evaluation results
- **m1_yolo**: `report\metrics\m1_yolo_day.json`
- **m1_dfine**: `report\metrics\m1_dfine_day.json`
- **m3_ppocr**: `report\metrics\m3_ppocr_val.json`
- **m3_lprnet**: `report\metrics\m3_lprnet_val.json`
- **m2**: `report\metrics\m2_yolo_val.json`
- **benchmark**: `report\benchmarks\e2e_matrix_crowded.json`

## Per-model metrics
### m1_yolo

```json
{
  "map50": 0.2033248582862847,
  "map50_95": 0.1419945938724724,
  "precision": 0.6941431670281996,
  "recall": 0.3883495145631068,
  "f1": 0.4980544747081712,
  "weights_mb": 10.014404296875,
  "latency_ms": {
    "p50": 25.596499996026978,
    "p95": 29.38873999955831,
    "mean": 24.613553642583256
  }
}
```

### m1_dfine

```json
{
  "map50": 0.5206211002165397,
  "map50_95": 0.38203430896244606,
  "precision": 0.47282071555643407,
  "recall": 0.7257281553398058,
  "f1": 0.572591262716936,
  "weights_mb": 14.687691688537598,
  "latency_ms": {
    "p50": 26.95059999678051,
    "p95": 35.29678999766473,
    "mean": 28.770498145594868
  }
}
```

### m3_ppocr

```json
{
  "exact_match_accuracy": 0.732739420935412,
  "cer": 0.05019305019305019,
  "regex_valid_rate": 0.888641425389755,
  "weights_mb": 7.2731828689575195,
  "latency_ms": {
    "p50": 10.823799995705485,
    "p95": 18.73362000187624,
    "mean": 12.750017371991616
  }
}
```

### m3_lprnet

```json
{
  "exact_match_accuracy": 0.5657015590200446,
  "cer": 0.09601029601029601,
  "regex_valid_rate": 0.8017817371937639,
  "weights_mb": 1.1783218383789062,
  "latency_ms": {
    "p50": 3.140900000289548,
    "p95": 6.672580001759342,
    "mean": 4.524001781705545
  }
}
```

### m2

```json
{
  "map50": 0.8851030534966189,
  "map50_95": 0.700859625347646,
  "precision": 0.964095744680851,
  "recall": 0.8610451306413301,
  "f1": 0.9096612296110413,
  "weights_mb": 9.940986633300781,
  "latency_ms": {
    "p50": 21.24010000261478,
    "p95": 26.658899994799867,
    "mean": 21.960051588520567
  }
}
```


## Benchmark environment

```json
{
  "environment": {
    "platform": "Windows-11-10.0.26300-SP0",
    "cpu_count": 16,
    "onnxruntime_version": "1.22.0",
    "available_providers": [
      "TensorrtExecutionProvider",
      "CUDAExecutionProvider",
      "CPUExecutionProvider"
    ],
    "selected_provider": [
      "CUDAExecutionProvider"
    ]
  },
  "selected_provider": [
    "CUDAExecutionProvider"
  ],
  "weights_total_mb": 43.094587326049805,
  "warmup": 5,
  "frames": 32
}
```


## Tables
- [`m1_comparison.md`](m1_comparison.md)
- [`m3_comparison.md`](m3_comparison.md)

## Figures
- ![m1_per_class_ap.png](../figures/m1_per_class_ap.png)
- ![m3_layout_comparison.png](../figures/m3_layout_comparison.png)
- ![e2e_stage_latency.png](../figures/e2e_stage_latency.png)
