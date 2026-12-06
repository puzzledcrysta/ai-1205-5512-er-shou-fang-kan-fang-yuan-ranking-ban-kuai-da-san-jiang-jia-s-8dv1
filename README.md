> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# estate_tour_rank (5512)

二手房看房源精排、降价时效衰减、小区去重滑动窗、学区板块配额、经纪人疲劳度重排与多买家合单行程并发裁定后端系统（纯 Python 3.11 标准库实现）。

## 模块组成

- **方向归属**：AI/ML - 搜索与推荐（精排重排与多样性-时效约束）
- **八大独立子包**：
  1. `listing_value_scorer`：基于历史看房点击率、学区评分、单价优势、户型与轨交计算房源成交价值分，执行 IPS 曝光位置纠偏、LogSumExp 稳定 Softmax、温度 ECE 校准与能量 OOD 拦截。
  2. `price_drop_freshness`：按半开区间 `[drop_ts, drop_expiry_ts)` 判定降价生效期与时效分桶，给予急售房源指数衰减加权。
  3. `compound_dedup_win`：对同小区房源实施滑动窗去重，并以显式约束优先级队列仲裁未核验房源剔除、急售保留与同楼层阻尼。
  4. `district_mix_quota`：采用 `Decimal` 最大余额法分配核心学区、轨交通勤与滨江新区板块看房槽位，确保总名额守恒。
  5. `agent_fatigue_guard`：追踪单经纪人在看房单中的连续与累计暴露次数，对超限暴露施加幂律疲劳衰减。
  6. `tour_strategy_registry`：基于 SQLite WAL、`expected_revision` 乐观锁与原子 JSON 快照管理看房策略修订与回滚，生成 SHA-256 `config_hash` 并广播失效通知。
  7. `estate_rank_trace`：统计 HitRate@K、NDCG@K、MRR 与小区多样性比，安全防护空列表与零预订标注，并将轨迹落入 SQLite WAL 台账。
  8. `joint_tour_dispatch`：同一批次内并发裁定多位买家的合单行程。回溯源码评分/时效链路后，以精确回溯排期满足单经纪人负载、小区滑动间隔与板块配额硬约束，任一房源全局只能进入一位买家行程；仅下发完全满足的买家，其余带原因延期且不拖累他人，批次边界由系统按提交幂等键裁定并落 SQLite WAL 占用台账。

## 运行与验证

```bash
# 运行 65 条 unittest 测试
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v

# 运行 CLI 演示与退化场景
PYTHONPATH=src python3 -m estate_tour_rank.cli demo
PYTHONPATH=src python3 -m estate_tour_rank.cli degraded

# 合单行程：先无副作用预演，再正式提交（同批次重放不新增占用）
PYTHONPATH=src python3 -m estate_tour_rank.cli joint-batch \
  --batch-file sample_data/joint_tour_batch.json --preview
PYTHONPATH=src python3 -m estate_tour_rank.cli joint-batch \
  --batch-file sample_data/joint_tour_batch.json

# 启动 HTTP 服务（Compose 映射 18512:8000）
PYTHONPATH=src python3 -m estate_tour_rank.server --listen-host 127.0.0.1 --listen-port 18512
```

## HTTP API 路由

- `GET /healthz`：健康状态与 SQLite WAL 检查
- `GET /routes`：列出服务声明路由
- `POST /api/v1/tours/sort`：执行看房候选池端到端排序
- `POST /api/v1/tours/calibrate`：拟合温度参数并返回 ECE 对比
- `POST /api/v1/joint-tours/preview`：无占用副作用的合单批次裁定预演
- `POST /api/v1/joint-tours/batches`：幂等提交合单批次并原子写入房源占用（冲突返回 409）
- `GET /api/v1/joint-tours/batches`：查询已下发合单批次
- `GET /api/v1/joint-tours/occupancy`：查询全局已占用房源台账
- `GET /api/v1/strategy/active`：读取当前生效看房策略
- `POST /api/v1/strategy/bump`：带乐观锁升级策略版本并失效下游缓存
- `POST /api/v1/strategy/rollback`：回滚至历史策略修订
- `GET /api/v1/strategy/revisions`：查询策略版本历史
- `GET /api/v1/traces/recent`：查询近期重排轨迹记录
