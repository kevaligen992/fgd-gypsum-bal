> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# 烟气脱硫吸收塔浆液石膏含湿量微批分片聚合与数值对齐 (`fgd_gypsum_bal`)

面向燃煤电厂湿法石灰石-石膏烟气脱硫系统（WFGD）的纯 Python 3.11 标准库数值计算与状态治理服务。针对多座吸收塔向真空皮带脱水机供浆过程中产生的滤饼周期切分、传感器缺失哨兵、吸收塔起泡/真空抽空离群扰动以及微批并发归约数值漂移问题，提供确定性分片聚合、版本隔离岭回归步进与可回滚检查点存储。

## 本地快速验证与命令行探测

本项目仅使用 Python 3.11 标准库，无需安装任何第三方依赖，可直接在本地完成单元测试与核心命令行诊断：

```bash
# 运行全部单元测试（推荐 unittest，亚秒级完成）
PYTHONPATH=src python3 -m unittest discover -s tests -v

# 兼容 pytest 运行方式
PYTHONPATH=src pytest -q

# 运行端到端脱硫石膏含湿量对齐示例
PYTHONPATH=src python3 -m fgd_gypsum_bal demo

# 运行 O(N) 吞吐、P95 延迟与 tracemalloc 内存基准
PYTHONPATH=src python3 -m fgd_gypsum_bal bench --cakes 600 --batch-size 12

# 运行故障回放（重复批次幂等、换版清空旧态、起泡降权与迟到分片撤回回滚）
PYTHONPATH=src python3 -m fgd_gypsum_bal fault-replay

# 启动本地 HTTP 服务（默认监听 127.0.0.1:8080）
PYTHONPATH=src python3 -m fgd_gypsum_bal serve --host 127.0.0.1 --port 8080 --db ./gypsum_vault.sqlite3
```

## 系统模块划分

工程按严格无环依赖（DAG）划分为 7 个独立子包，跨模块交互仅经由公开 `contracts` 与 `service` 契约衔接：

| 子包目录 | 职责摘要 |
| --- | --- |
| `src/fgd_gypsum_bal/absorber_feed` | 吸收塔浆液与真空皮带采样接入、半开时间窗边界裁剪、空滤段/填充槽位掩码与规范键微批切分 |
| `src/fgd_gypsum_bal/limestone_norm` | 版本化特征缩放、传感器缺失哨兵隔离、极端尺度安全放缩与零方差保护 |
| `src/fgd_gypsum_bal/scrubber_veto` | 起泡溢流与真空泵抽空分片降权隔离、物理上下界裁决、高硫煤高氧化风量合法长尾保留 |
| `src/fgd_gypsum_bal/belt_reduce` | 多吸收塔分片确定性归约，采用规范排序与精确有理数锚点平移二阶矩，保障五态数值严格一致 |
| `src/fgd_gypsum_bal/dewater_accum` | 规则版本锁定的加权岭回归微批梯度累积、换版强制清空旧态与安全范数裁剪步进 |
| `src/fgd_gypsum_bal/gypsum_vault` | SQLite WAL 持久化检查点、规则版本表、批次幂等去重、乐观锁并发冲突检测与迟到分片原子撤回 |
| `src/fgd_gypsum_bal/moisture_probe` | 批前/批后含湿量残差对账、五态等价对拍验证器与 O(N) 吞吐/P95/内存基准 |

## HTTP API 路由

| 方法与路径 | 说明 |
| --- | --- |
| `GET /healthz` | 服务存活与数据库连通性探测 |
| `GET /routes` | 列出当前注册的全部业务路由 |
| `POST /fgd/gypsum/align` | 提交多吸收塔真空皮带滤饼微批，执行掩码、缩放、降权、确定性归约、岭回归步进与幂等落盘 |
| `GET /fgd/vault` | 查询当前生效的规则版本、最新检查点权重、修订号及已提交批次摘要 |
| `POST /fgd/shards/retract` | 撤回指定迟到或异常吸收塔分片，按存档原始输入重放时间线，使权重与回执等价于该塔从未上报；无原始记录时标记未核实并拦截生产使用 |
| `POST /fgd/rules` | 注册或切换新的浆液特征缩放规则版本（触发下游版本隔离校验） |

更多架构细节与字段契约请查阅 [docs/DESIGN.md](docs/DESIGN.md) 与 [docs/SPEC.md](docs/SPEC.md)。

## 可选容器化部署

如需在容器环境中运行服务（宿主机端口 `18552` 映射容器 `8080`，原生兼容 Apple Silicon arm64 与 x86_64）：

```bash
docker compose up -d --build
curl -s http://127.0.0.1:18552/healthz
```
