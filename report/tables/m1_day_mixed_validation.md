# M1 validation: day and day/night

| split | model | images | map50 | map50_95 | precision | recall | ap50_car | ap50_motorcycle | ap50_truck | ap50_bus | latency_p50_ms |
|---|---|---|---|---|---|---|---|---|---|---|---|
| day_val | YOLO11n Gemini day/night | 755 | 0.2033 | 0.1420 | 0.6941 | 0.3883 | 0.4324 | 0.3447 | 0.0362 | 0.0000 | 25.5965 |
| day_val | D-FINE-N | 755 | 0.5206 | 0.3820 | 0.4728 | 0.7257 | 0.6592 | 0.6843 | 0.1778 | 0.5613 | 26.9506 |
| day_night_val | YOLO11n Gemini day/night | 145 | 0.4099 | 0.2817 | 0.8086 | 0.5432 | 0.4985 | 0.5433 | 0.1881 | 0.0000 | 16.6319 |
| day_night_val | D-FINE-N | 145 | 0.4916 | 0.3595 | 0.5734 | 0.7793 | 0.6970 | 0.7755 | 0.0024 | 0.0000 | 24.0153 |
