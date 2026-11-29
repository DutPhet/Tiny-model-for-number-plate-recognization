# Thư mục `configs/schemas/` — JSON Schema Xác thực Cấu hình & Sidecar

Tuân thủ **§2.1** và **§2.2** của đặc tả kỹ thuật v3.0.

Mọi schema đều đặt `additionalProperties: false`: bất kỳ khóa lạ, thiếu khóa bắt buộc hoặc sai kiểu/khoảng giá trị đều làm bộ nạp ném `ConfigError` (hoặc `ContractMismatchError` với sidecar `.meta.json`).

| Tệp Schema | Tệp đích được kiểm tra |
| :--- | :--- |
| [`model_contracts.schema.json`](model_contracts.schema.json) | `configs/model_contracts.json` |
| [`inference.schema.json`](inference.schema.json) | `configs/inference.json` (và kết quả sau khi gộp Tier/Profile) |
| [`plate_rules.schema.json`](plate_rules.schema.json) | `configs/plate_rules.json` |
| [`tier_override.schema.json`](tier_override.schema.json) | `configs/tiers/{A,B,C}.json` |
| [`profile_override.schema.json`](profile_override.schema.json) | `configs/profiles/<device_id>.json` |
| [`model_meta.schema.json`](model_meta.schema.json) | `weights/*.meta.json` |
