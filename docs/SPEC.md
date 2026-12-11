# 接口与数据契约规范 (`SPEC.md`)

## 1. 核心数据对象

### 1.1 采样记录 `SlurryCakeSample`
| 字段名 | 类型 | 单位 / 约束 | 说明 |
| --- | --- | --- | --- |
| `sample_id` | `str` | 非空唯一键 | 滤饼采样唯一编号 |
| `tower_id` | `str` | 非空 | 吸收塔分片标识，如 `ABS-1A` |
| `belt_id` | `str` | 非空 | 真空皮带脱水机标识，如 `VBD-01` |
| `cycle_ts_ms` | `int` | 毫秒时间戳 | 滤饼周期采样时刻 |
| `slurry_ph` | `float` | pH [2.0, 9.0] | 吸收塔石灰石浆液 pH 值 |
| `lg_ratio` | `float` | L/Nm3 [4.0, 40.0] | 吸收塔液气比 |
| `vacuum_kpa` | `float` | kPa [5.0, 98.0] | 真空盒负压绝对值 |
| `cloth_speed_mpm` | `float` | m/min [0.5, 25.0] | 脱水机滤布线速 |
| `ox_air_nm3h` | `float` | Nm3/h [2000, 65000] | 氧化风机风量 |
| `so2_inlet_mg` | `float` | mg/Nm3 [100, 12000] | 原烟气入口 SO2 浓度 |
| `cake_moisture_pct` | `float` | % [3.5, 32.0] | 石膏滤饼含湿量目标值 |
| `sample_weight` | `float` | kg (> 0) | 对应干石膏质量权重 |
| `is_padding` | `bool` | 默认 `False` | 固定批帧填充槽位标记 |
| `is_empty_zone` | `bool` | 默认 `False` | 空滤布/冲洗空档标记 |
| `foam_alarm` | `bool` | 默认 `False` | 吸收塔起泡溢流告警 |
| `vac_cavitation` | `bool` | 默认 `False` | 真空泵抽空漏气告警 |

### 1.2 缩放规则配置 `NormRuleProfile`
| 字段名 | 类型 | 说明 |
| --- | --- | --- |
| `rule_version` | `str` | 规则版本号，如 `fgd-r1` |
| `feature_means` | `dict[str, float]` | 各特征中心值 |
| `feature_stds` | `dict[str, float]` | 各特征标准差（受零方差下限保护） |
| `sentinels` | `tuple[float, ...]` | 传感器缺失哨兵集合 |
| `variance_floor` | `float` | 最小方差阈值，默认 `1e-12` |

### 1.3 分片归约摘要 `ShardMomentSummary`
包含 `shard_id`、`rule_version`、`valid_count`、`total_weight`、各特征加权均值与加权二阶中心矩、目标含湿量加权均值与加权方差、特征与含湿量加权协方差，以及精确有理数内部状态快照，用于任意顺序合并。

### 1.4 持久化检查点 `VaultCheckpoint`
| 字段名 | 类型 | 说明 |
| --- | --- | --- |
| `scope_key` | `str` | 检查点作用域（默认 `global_fgd`） |
| `revision` | `int` | 严格递增的乐观锁修订号 |
| `rule_version` | `str` | 关联的缩放规则版本号 |
| `weights` | `list[float]` | 6 维岭回归权重向量 |
| `bias` | `float` | 含湿量偏置项 |
| `step_count` | `int` | 已执行参数步进次数 |
| `last_batch_id` | `str` | 最近提交的批次号 |
| `updated_at_ms` | `int` | 更新时间戳 |
| `verification_state` | `str` | `verified`（可直接供生产）或 `unverified`（撤回后无法重算，禁止生产使用） |
| `verification_reason` | `str` | 不可验证时的原因说明 |

> `checkpoint.usable_for_production` 为其派生布尔字段，仅当 `verification_state == "verified"` 时为真。

## 2. HTTP API 契约

### `GET /healthz`
返回 `200 OK`：
```json
{"status": "ok", "service": "fgd_gypsum_bal", "db_mode": "wal", "active_rule_version": "fgd-r1"}
```

### `GET /routes`
返回 `200 OK`，列出所有路由路径及支持的方法。

### `POST /fgd/rules`
请求体：
```json
{
  "rule_version": "fgd-r2",
  "feature_means": {"slurry_ph": 5.4, "lg_ratio": 17.0, "vacuum_kpa": 58.0, "cloth_speed_mpm": 8.0, "ox_air_nm3h": 21000.0, "so2_inlet_mg": 2900.0},
  "feature_stds": {"slurry_ph": 0.25, "lg_ratio": 2.2, "vacuum_kpa": 7.5, "cloth_speed_mpm": 1.8, "ox_air_nm3h": 4500.0, "so2_inlet_mg": 980.0},
  "activate": true
}
```
返回 `201 Created` 及已登记的规则记录。

### `POST /fgd/gypsum/align`
请求体：
```json
{
  "batch_id": "batch-20261210-001",
  "rule_version": "fgd-r1",
  "micro_batch_size": 4,
  "window_start_ms": 1700000000000,
  "window_end_ms": 1700000600000,
  "expected_revision": 0,
  "samples": [ ... ]
}
```
返回 `200 OK`，包含：
- `idempotent_replay`: 是否命中同批次幂等重放
- `revision`: 提交后检查点修订号
- `rule_version`: 实际生效的规则版本
- `version_switched`: 是否发生换版清空旧态
- `aligned_summary`: 归约后的有效样本数、总权重与加权含湿量均值
- `reconciliation`: 批前/批后加权 MAE、RMSE 与残差改善量
- `veto_summary`: 各吸收塔分片降权与高硫煤长尾保留统计
- `checkpoint`: 最新权重与偏置

冲突状态码：
- `409 Conflict`：乐观锁修订号冲突，或相同 `batch_id` 携带不同载荷摘要。
- `400 Bad Request`：JSON 非法、缺少必需字段或时间窗范围无效。

### `GET /fgd/vault`
返回当前激活规则、最新检查点、最近提交批次列表与撤回记录。

### `POST /fgd/shards/retract`
请求体：
```json
{"batch_id": "batch-20261210-001", "tower_id": "ABS-2B", "reason": "late_foam_audit"}
```
原子撤回指定吸收塔分片，并从落盘前的时间线原点重放全部已存档批次，返回 `200 OK` 及新的修订号与重建后权重。

- 存档完整时：同批健康塔与后续班次会被整体重算，结果等价于「从未收到该塔样本」；`checkpoint.verification_state` 为 `verified`，同批及后续批次回执同步刷新为重建后的权重与对账数据（`rebuilt_after_retraction=true`）。
- 缺失原始记录时：无法重算，检查点标记为 `unverified`（`usable_for_production=false`）并记录 `verification_reason`；受影响批次的旧回执状态置为 `unverified`，不再作为有效结果被幂等重放，待补齐原始记录后重算。
- 并发撤回：以乐观锁重试；在撤回准备期间已确认提交的新批次不会被丢弃，重放会纳入该批次。
- 重复撤回同一 `(batch_id, tower_id)` 返回 `409 Conflict`；未知分片返回 `404 Not Found`。

### `GET /fgd/vault`
返回当前激活规则、最新检查点、`usable_for_production` 标志、最近提交批次列表（含 `status`/`superseded_by`）与撤回记录（含 `rebuilt_batch_ids`/`rebuilding_error`）。

## 3. 命令行子命令契约

- `python3 -m fgd_gypsum_bal demo`：输出多吸收塔对齐结果、五态一致性最大误差与残差对账 JSON。
- `python3 -m fgd_gypsum_bal bench --cakes 600 --batch-size 12`：输出 `cakes`、`batch_size`、`elapsed_ms`、`throughput_cakes_per_s`、`p95_ms`、`peak_kb` 及线性内存比值。
- `python3 -m fgd_gypsum_bal fault-replay`：依次回放幂等重复提交、换版清空、离群塔降权、高硫长尾保留与迟到分片撤回回滚，输出 JSON 验证报告。
- `python3 -m fgd_gypsum_bal serve --host 0.0.0.0 --port 8080 --db <path>`：启动多线程 HTTP 服务。

## 4. 二期契约扩展预留

- `POST /fgd/gypsum/align` 请求体预留可选 `coal_sulfur_tier` 扩展位，便于二期按低/中/高硫煤切换多头权重。
- `GET /fgd/vault` 预留 `include_drift_window` 查询参数扩展位，供二期输出多班次滤布结垢偏置轨迹。
