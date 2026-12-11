# M3 validation/test comparison

| split | model | samples | exact_match | cer | regex_valid_rate | latency_p50_ms | latency_p95_ms |
|---|---|---|---|---|---|---|---|
| val | PP-OCRv5 | 449 | 0.7327 | 0.0502 | 0.8886 | 10.8238 | 18.7336 |
| val | LPRNet | 449 | 0.5657 | 0.0960 | 0.8018 | 3.1409 | 6.6726 |
| test | PP-OCRv5 | 133 | 0.6090 | 0.0790 | 0.8722 | 7.8753 | 12.3793 |
| test | LPRNet | 133 | 0.3985 | 0.1809 | 0.6090 | 2.7825 | 4.2461 |
