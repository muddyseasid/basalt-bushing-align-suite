# 工程规格与验收契约 (`SPEC.md`)

## 1. 运行环境与依赖边界

- **运行时**：Python 3.11+，仅允许使用标准库（`sqlite3`、`http.server`、`dataclasses`、`argparse`、`unittest`、`math`、`json`、`hashlib`、`tracemalloc`、`time`、`pathlib`、`typing` 等）。
- **外部服务**：零外部数据库、消息队列或缓存依赖，持久化仅使用内置 SQLite（支持 `:memory:` 与本地文件 WAL 模式）。

## 2. 数值不变性与容错指标

| 校验项 | 验收标准 | 负责模块 |
| --- | --- | --- |
| 六态批等价（单条 / 微批 / 整批 / 乱序 / 多分片 / 含填充） | 区段均值、方差、牵伸梯度、异常权重最大绝对误差 $\le 10^{-12}$ | `bushing_tree_fold`, `bushing_audit_replay` |
| 高基准大偏移方差稳定性 | 基准偏移达 $10^8$ 量级时方差误差 $\le 10^{-11}$，不出现负方差 | `melt_offset_norm` |
| 零方差与空桶降级 | 恒温样本或零有效样本不触发 `ZeroDivisionError` / `NaN` / `Inf` | `melt_offset_norm` |
| 堵孔与填充掩码隔离 | 任意数量的堵孔/填充/哨兵记录对聚合均值与梯度贡献严格为 $0.0$ | `nozzle_frame_ingest`, `bushing_tree_fold` |
| 超时读数不计入牵伸 | `is_timeout=True`（兼容 `timed_out`/`is_stale`/`timeout` 字段）的读数计入 `timeout_filtered_count`，对区段均值、方差与牵伸梯度贡献严格为 $0.0$ | `nozzle_frame_ingest`, `melt_offset_norm`, `bushing_tree_fold`, `filament_drift_fence` |
| 分区上报等价 | 按温区上报（`zone` 参数或分区请求）得到的区段均值、方差与牵伸梯度与混批一致，误差 $\le 10^{-12}$ | `nozzle_frame_ingest`, `bushing_audit_replay` |
| 批次/混送/乱序重排等价 | 同一采样轮（`round_key`）的读数按任意分批、混送、乱序或分片到齐后，各区牵伸目标与整批**完全相等**（差值 $=0$） | `draw_rate_accum`, `workflow` |
| 每区调速只生效一次 | 并发重试、同批重放或重启续报时，同一 `(round_key, 区段)` 的调速只生效一次；重放请求返回 `reason_code=zone_already_applied` 且不改变任何速度 | `furnace_snap_store`, `draw_rate_accum` |
| 调速窗口决策 | 邻区未齐时若立即调速将超出速差阈值且窗口仍充足则返回 `action=wait`；窗口即将耗尽则返回 `action=apply`；决策始终携带 `reason`/`reason_code` | `draw_rate_accum`, `workflow` |
| 极端幅值权重稳定性 | 残差打分在 $[-1000, +1000]$ 范围内不发生上溢或全零下溢，权重和为 $1.0$ | `filament_drift_fence` |
| 因果水位截断 | `event_ts_ms > watermark_ts_ms` 的样本被严格截断并计入隔离统计 | `nozzle_frame_ingest` |
| 迟到分片撤回精度 | 合并分片 $A+B$ 后撤回 $B$，结果与仅处理 $A$ 的最大误差 $\le 10^{-12}$ | `bushing_tree_fold`, `furnace_snap_store` |
| 并发乐观锁与幂等提交 | 过期的 `expected_rev` 抛出冲突异常；重复 `batch_key` 不重复累积 | `furnace_snap_store` |
| 版本回滚代际隔离 | 切换或回滚标定版本后，旧代未提交微批梯度立即清空且计数可审计 | `draw_rate_accum`, `furnace_snap_store` |
| 流式内存复杂度 | 随批次增长，归约状态仅保留 $O(Z)$ 区段标量，不累积平方级历史列表 | `bushing_tree_fold`, `bushing_audit_replay` |

## 3. CLI 与 HTTP 协议契约

### 3.1 CLI 子命令
- `demo`：生成典型 4 区段耐碱玄武岩漏板温场数据，运行接入、归一、树归约、牵伸累积、漂移监测与快照提交，输出 JSON 报告。
- `bench --items <N> --batches <B>`：使用 `tracemalloc` 与单调时钟统计吞吐量、P95 批延迟（ms）和峰值内存（bytes）。
- `fault-replay`（别名 `fuzz`）：执行六态数值对拍、迟到撤回精度校验、幂等去重与版本回滚隔离演练，全部通过返回退出码 `0`。
- `serve --host <H> --port <P> [--db <PATH>]`：启动多线程 HTTP API 服务。

### 3.2 HTTP 端点契约
- `GET /healthz` -> `200 OK`，包含 `status`, `active_version`, `committed_batches`。
- `GET /routes` -> `200 OK`，返回已注册 HTTP 路由列表。
- `POST /api/v1/bushing/frames` -> `200 OK`（重复提交返回 `idempotent_replay: true`；参数非法返回 `400`；摘要冲突返回 `409`）。请求除 `batch_key`、`watermark_ts_ms`、`frames`、`apply_draw_step` 外还接受：
  - `zone`：仅统计该温区（其余温区读数计入 `cross_zone_filtered_count`），用于分区上报。
  - `round_key`：同一次采样轮次的标识，默认等于 `batch_key`；同一轮的分片共享此值。
  - `expected_zones`：本轮应覆盖的温区全集，用于判断邻区是否到齐。
  - `now_ts_ms`：调度时钟，用于计算调速窗口剩余时间。
  - 响应新增 `draw_decisions`（逐区 `action`/`reason_code`/`reason`/`window_remaining_ms`/`pending_neighbor_zones`/`projected_spread_mps`）与 `draw_step.round_key`、`draw_step.applied_zones`、`draw_step.skipped_applied_zones`。
- `GET /api/v1/bushing/snapshot` -> `200 OK`，返回当前激活标定参数、区段折叠统计、牵伸步进状态、隔离区段列表与最新校验指纹。
- `GET /api/v1/bushing/audit` -> `200 OK`，返回六态等价与故障回放校验结果。
- `POST /api/v1/bushing/revert` -> `200 OK`，支持 `action: "switch_version"`（版本切换/回滚）与 `action: "retract_batch"`（迟到批次撤回）。
- 未匹配路径 -> `404 Not Found`，返回标准错误 JSON。

## 4. 二期演进兼容要求

后续接入混合动态微批紧凑打包、灰度双版本影子回滚或自适应软降权快照时，必须保持既有 JSON 字段向后兼容，并继续满足六态批等价误差 $\le 10^{-12}$ 与单测耗时 $\le 1.0\text{s}$ 的基线约束。
