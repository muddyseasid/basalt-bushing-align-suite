> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# 耐碱玄武岩拉丝漏板温场微批分片聚合与批不变对齐引擎 (`basalt_bushing_align`)

面向耐碱玄武岩连续纤维拉丝工段的铂铑漏板多孔温场实时监测与牵伸控制后端。系统针对 800–2400 孔铂铑漏板在约 1320–1420 °C 高基准熔体温度下的微批采样数据，实现单条流式、微批切分、整批汇聚、乱序到达、多区段分片及堵孔填充等不同调度形态下的数值等价聚合与牵伸梯度对齐。全部实现基于 Python 3.11 标准库，无需安装任何第三方依赖。

## 本地运行与验证

确保本地安装 Python 3.11 及以上版本，在项目根目录直接执行标准库测试与命令行工具：

```bash
# 运行全量单元测试（标准库 unittest）
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v

# 若本地已安装 pytest，也可直接运行
pytest -q
```

命令行工具提供合成温场演示、性能与内存基准、多形态等价回放及 HTTP 服务启动四个入口：

```bash
# 运行合成漏板温场全流程并输出结构化 JSON 诊断
PYTHONPATH=src python3 -m basalt_bushing_align.cli demo

# 运行线性内存（tracemalloc）与 P95 批处理延迟基准
PYTHONPATH=src python3 -m basalt_bushing_align.cli bench --items 600 --batches 12

# 运行单条/微批/整批/乱序/分片/填充等价对拍与迟到撤回、版本回滚回放
PYTHONPATH=src python3 -m basalt_bushing_align.cli fault-replay

# 启动纯标准库 HTTP API 服务
PYTHONPATH=src python3 -m basalt_bushing_align.cli serve --host 127.0.0.1 --port 8000
```

## 系统架构与核心模块

系统由七个物理独立的领域子包构成严格有向无环依赖（DAG），各子包统一通过 `schemas.py` 与 `facade.py` 暴露公共接口，由顶层 `workflow.py` 编排串联：

1. `nozzle_frame_ingest`：漏板孔位热电偶采样帧接入，执行因果事件时间戳水位截断（防止未来窗口热场泄漏）、堵孔/微批填充槽位/超时读数的零贡献掩码、异常哨兵值隔离、按温区切片统计以及规范键排序与帧内去重。
2. `melt_offset_norm`：高基准熔体温度大偏移场景下的锚点平移中心矩统计与标准化，防范大均值相减导致的有效位数丢失，并对零方差恒温区与空桶提供安全降级保护。
3. `bushing_tree_fold`：基于规范键排序与无误差分裂双精度补偿（double-double pair）的成对二叉树归约引擎，支持跨分片结合律合并与迟到分片精确代数撤回，消除浮点加和顺序误差。
4. `draw_rate_accum`：拉丝牵伸速度梯度微批累积、L2 范数限幅、基于确定性提交步数的衰减调度，以及标定版本切换时的代际隔离（阻止旧版本残余梯度跨代混入）。按采样轮次（`round_key`）为每区计算绝对目标速度：分批、混送、乱序或重试上报都收敛到与整批完全相同的调速值，每区每轮只生效一次；邻区未齐时由窗口策略决定先调还是等齐并返回理由。
5. `filament_drift_fence`：断纤热冲击脉冲与漏板区段温漂监测，采用最大值平移指数归一化计算极端幅值下的防上下溢区段权重，并将超限或张力跌落区段隔离出正常控制反馈。
6. `furnace_snap_store`：基于 SQLite WAL 模式的标定快照持久化层（`bushing_calibrations`、`nozzle_commits`、`furnace_rollbacks`），通过 `BEGIN IMMEDIATE` 事务提供乐观锁版本校验、幂等批次去重、提交撤回与原子版本回滚，并将激活标定版本透传至下游各计算模块。
7. `bushing_audit_replay`：六态切批/乱序/分片/填充等价对拍器、迟到撤回与版本回滚故障回放器，以及 `tracemalloc` 峰值内存与 P95 延迟基准测试套件。

## HTTP 接口说明

服务基于 `http.server.ThreadingHTTPServer` 实现，所有响应均返回 UTF-8 JSON：

- `GET /healthz`：服务健康检查，返回运行状态、当前激活标定版本与已提交批次数。
- `GET /routes`：返回已注册路由清单与说明。
- `POST /api/v1/bushing/frames`：提交一批漏板孔位热电偶采样帧并执行因果过滤、树形归约、牵伸累积与快照提交。支持 `zone`（按温区统计）、`round_key`（采样轮次）、`expected_zones`（本轮温区全集）与 `now_ts_ms`（调度时钟）；响应含逐区 `draw_decisions`（调速/等待及理由）。
- `GET /api/v1/bushing/snapshot`：查询当前激活标定配置、各漏板区段归约统计、牵伸梯度累积状态、离群隔离区段及摘要指纹。
- `GET /api/v1/bushing/audit`：触发六态等价对拍与故障回放校验并返回最大数值偏差报告。
- `POST /api/v1/bushing/revert`：执行标定版本切换/回滚或指定批次迟到撤回操作。

## 后续演进接口

项目在文档与接口契约中为二期演进预留了三类清晰扩展锚点（详见 `docs/DESIGN.md` 与 `docs/SPEC.md`）：

- 混合动态微批紧凑打包对齐（跨漏板变长有效孔位序列的定长槽位压缩与掩码对齐）。
- 灰度双版本影子回滚隔离（主备两套标定参数并行累积、偏差比对与瞬时无损切换）。
- 自适应离群区段软降权与增量对账快照（基于连续温漂轨迹平滑衰减区段权重并支持断点增量恢复）。

## 容器化部署（可选）

如需在隔离容器中运行 HTTP 服务（默认将容器 `8000` 端口映射至宿主机 `18452` 端口），可在项目根目录执行：

```bash
docker compose up -d --build
curl -s http://127.0.0.1:18452/healthz
```
