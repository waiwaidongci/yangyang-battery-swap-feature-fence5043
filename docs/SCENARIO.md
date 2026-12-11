# 自行车换电站的仓位电芯遥测帧的操作演示

在工程根目录对新库运行 `python3 -m service --db state/demo.sqlite3 demo`。输出逐步列出结构化响应。使用 `python3 -m service actions` 获取其余操作，`choose-swap-bay` 是一个可单独调用的业务入口。按下表准备前置状态后，再执行该动作。

| 步骤 | 动作 | 核对字段或状态 |
| --- | --- | --- |
| 1 | `stage-battery-bays` | `edition`、`accepted` |
| 2 | `activate-bay-types` | `edition`、`epoch` |
| 3 | `bind-bay-sensor` | `generation` |
| 4 | `import-bay-telemetry` | `recorded` |
| 5 | `bind-bay-sensor` | `generation` |
| 6 | `import-bay-telemetry` | `recorded` |
| 7 | `choose-swap-bay` | `selected`、`epoch` |
| 8 | `record-swap-outcome` | `recorded`、`item` |
| 9 | `import-bay-telemetry` | `recorded` |
| 10 | `diagnose-current-inputs` | `violations`、`findings` |
| 11 | `choose-swap-bay` | `selected` |
| 12 | `compare-receipt-inputs` | `repeatable_inputs` |
| 13 | `import-bay-telemetry` | `recorded` |
| 14 | `diagnose-current-inputs` | `violations`、`findings` |
| 15 | `choose-swap-bay` | `selected` |
| 16 | `import-bay-telemetry` | HTTP 409 |
| 17 | `sample-outcomes` | 业务成功 |
