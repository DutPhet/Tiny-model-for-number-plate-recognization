# M3 validation/test comparison

| split | model | samples | exact_match | cer | post_exact_match | post_cer | regex_valid_rate | latency_p50_ms | latency_p95_ms |
|---|---|---|---|---|---|---|---|---|---|
| val | PP-OCRv5 | 449 | 0.7461 | 0.0481 | 0.8107 | 0.0420 | 0.8708 | 8.9352 | 16.7057 |
| val | LPRNet | 449 | 0.5657 | 0.0960 | 0.5657 | 0.0996 | 0.8018 | 3.4338 | 6.1227 |
| test | PP-OCRv5 | 133 | 0.6241 | 0.0825 | 0.6541 | 0.0799 | 0.8421 | 9.1309 | 14.3982 |
| test | LPRNet | 133 | 0.3985 | 0.1809 | 0.3985 | 0.1888 | 0.6090 | 3.5708 | 6.1792 |
