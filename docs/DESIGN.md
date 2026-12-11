# 系统架构设计说明 (`DESIGN.md`)

## 1. 业务背景与数值挑战

耐碱玄武岩连续纤维生产依赖高温铂铑漏板（典型温度区间 1320–1420 °C）将均化熔体经数百至数千个微孔拉丝成型，再由高速卷绕机实施恒张力牵伸。工业现场的实时数据链路普遍存在以下数值与状态一致性难题：

1. **调度切批差异导致聚合漂移**：边缘网关按单帧流式转发、按微批拼包、按区段分片并行处理或因网络抖动乱序到达时，普通浮点连加不满足结合律，导致均值、方差与牵伸梯度出现肉眼可见的偏移。
2. **高基准温度下的有效位数灾难性抵消**：熔体基准温度处于千度级甚至极端偏移场景，而空间温差仅在 0.1–5.0 °C 量级。直接展开平方和均值差会迅速损失低位有效数字，产生负方差或严重失真。
3. **堵孔与定长微批填充污染**：高温拉丝中常出现局部堵孔、热电偶断线哨兵值以及为适配定长张量补齐的零值填充槽，若未在聚合前完全隔离，会拉偏区段温场均值与方差。
4. **极端热冲击与断纤脉冲溢出**：断纤瞬间局部温度与张力残差剧烈跳变，直接对残差做指数加权会导致上溢或全部下溢为零，进而触发除零异常。
5. **未来窗口泄漏与标定版本串扰**：乱序到达的未来事件帧会污染当前水位统计；标定配方切换或紧急回滚时，若旧版本累积的微批梯度未彻底清理，会引发卷绕速度震荡。

## 2. 分层有向无环图（DAG）设计

七个独立业务子包严格按四层 DAG 组织，禁止跨层逆向引用，且跨包导入仅允许访问 `schemas.py`、`facade.py` 或包顶层 `__init__.py`：

```text
Layer 0 (接入与持久化基座)
  ├── nozzle_frame_ingest      [无内部依赖]
  └── furnace_snap_store       [无内部依赖]

Layer 1 (高精度数值归约核心)
  ├── melt_offset_norm         ──> nozzle_frame_ingest
  └── bushing_tree_fold        ──> nozzle_frame_ingest, melt_offset_norm

Layer 2 (牵伸控制与异常围栏)
  ├── draw_rate_accum          ──> bushing_tree_fold, furnace_snap_store
  └── filament_drift_fence     ──> nozzle_frame_ingest, melt_offset_norm, bushing_tree_fold

Layer 3 (审计回放与基准验证)
  └── bushing_audit_replay     ──> 上述全部六个子包

Orchestration (顶层编排与协议入口)
  └── workflow.py / http_api.py / cli.py / __main__.py
```

## 3. 核心数值算法与状态机机制

### 3.1 分区上报、采样轮次与调速窗口

- **温区统计**：`NozzleFrameIngestor.ingest(..., zone=Z)` 只保留该温区读数，其余计入 `cross_zone_filtered_count`；`MeltOffsetNormalizer.normalize_zone` 亦显式按温区过滤，避免分区上报把多温区混算。
- **超时隔离**：`is_timeout` 读数在接入层即计入 `timeout_filtered_count`，不进入归一、折叠、漂移或牵伸任一路径。
- **采样轮次（round）**：`workflow.ingest_and_align` 以 `round_key` 标识一次采样轮次，并以 `(calibration_version, round_key, sample_hash)` 持久化已计入的物理样本，`sample_hash` 由温区、孔位与事件时间戳构成——与投递它的 `batch_key` 无关，因此换键重试不会重复计数。
- **绝对目标而非增量**：每区在轮次内的调速目标是 `round_base + round_gain * clip(round_mean_gradient)`，`round_base` 在该轮首次触达时锁定并持久化，`round_gain` 由持久化的轮次序号决定，与分批次数无关。新增分片只会把目标**细化**到整批等效值，绝不会叠加第二次增量。
- **一次生效**：`draw_zone_applied` 以 `(calibration_version, round_key, bushing_zone)` 为主键，目标未变时重放为无操作并返回 `zone_already_applied`；进程重启后由 `draw_speed_state`、`draw_round_state`、`draw_rounds`、`round_samples` 恢复速度、轮次基线与轮次序号。
- **窗口决策**：`DrawWindowPolicy` 给出调速窗口预算与区际速差阈值。`DrawRateAccumulator.decide_zone` 在邻区未齐时比较“立即调速的预计速差”与阈值：窗口仍充足且可能拉大速差则 `wait`，窗口即将耗尽则 `apply`，并始终返回结构化 `reason` 与 `reason_code`。

### 3.2 规范键排序与双精度补偿二叉树归约
- `nozzle_frame_ingest` 为每条有效读数构建规范排序键 `(bushing_zone, tip_index, event_ts_ms, frame_id)`，并执行因果水位截断（`event_ts_ms <= watermark_ts_ms`）与掩码过滤。
- `bushing_tree_fold` 采用无误差分裂补偿数对 `(hi, lo)` 表示约 106 位有效精度的中间累加量，在区段内以成对二叉树折叠规避线性连加误差；跨微批与跨分片采用二阶中心矩结合律并行合并公式在双精度补偿数对上精确归约。
- 迟到分片撤回利用二阶中心矩精确逆合并恒等式，直接从当前区段状态减去被撤回分片的统计贡献，无需保存全量历史原始记录，内存复杂度严格受限于漏板区段数 $O(Z)$。

### 3.3 标定版本全局传播与事务一致性
- `furnace_snap_store` 使用 SQLite WAL 模式及 `BEGIN IMMEDIATE` 写锁管理三张表：`bushing_calibrations`、`nozzle_commits` 与 `furnace_rollbacks`。
- 更新标定配置必须校验 `expected_rev` 乐观锁；提交微批以 `batch_key` 为幂等主键，相同摘要重放直接返回幂等命中，摘要冲突立即拒绝。
- 当前激活的 `CalibrationProfile` 由编排层统一读取并传播至四个下游组件：`melt_offset_norm`（参考温度偏移基准）、`bushing_tree_fold`（版本标记摘要）、`draw_rate_accum`（目标温度、张力、步进增益及代际清零边界）以及 `filament_drift_fence`（温漂告警阈值与最低张力门槛）。

## 4. 二期演进预留钩子（Phase-2 Hooks）

为支撑后续产线扩容而不破坏一期接口契约，以下扩展钩子已预留明确边界：

1. **混合动态微批紧凑打包对齐**：在 `nozzle_frame_ingest.schemas.WatermarkPolicy` 与 `bushing_tree_fold.facade` 之间预留变长区段槽位压缩钩子，未来可支持不同漏板区段混装在同一定长微批内的零填充偏移映射。
2. **灰度双版本影子回滚隔离**：在 `furnace_snap_store.facade` 与 `draw_rate_accum.facade` 之间预留 `shadow_version` 旁路槽位，支持主控配方与候选配方并行累积统计，在验证误差收敛后再执行原子切流。
3. **自适应离群区段软降权与增量对账快照**：在 `filament_drift_fence.facade` 中预留连续异常窗口权重衰减因子及 `furnace_snap_store` 的周期性检查点导出接口，用于极端长周期运行下的平滑恢复。
