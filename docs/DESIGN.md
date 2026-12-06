# 系统设计文档 · 二手房看房源精排与板块打散降价时效重排（`estate_tour_rank`）

## 1. 系统定位与架构概览

- 领域：AI/ML - 搜索与推荐
- 核心机制：串联 IPS 历史位置纠偏与能量 OOD 拒识、半开区间降价时效衰减、小区滑动窗去重与确定性约束仲裁、板块最大余额配额守恒、经纪人暴露疲劳控制及 `config_hash` 驱动的跨模块缓存失效。
- 使用者与场景：房产交易平台排序工程师在急售降价过期临界点、同小区扎堆挂牌、未核验房源混入、异常特征冲击与策略版本迭代时校验排序稳定性。
- **业务对象与输出**：对象：购房客候选房源精排池与学区板块及降价时效；结果：受小区去重窗、板块配额与急售降价衰减约束的看房排序单
- **运行与存储基线**：零第三方运行时依赖；持久化采用本地 SQLite WAL 事务与原子 JSON 快照写入，支持只读目录挂载下自动回退临时运行目录。

## 2. 子系统职责与模块边界

各功能子系统采用物理子包隔离，仅通过公开契约（`contracts.py` / `service.py` / `__init__.py`）交互，模块依赖保持严格有向无环图（DAG）。

| 子系统 | 核心职责 | 调用入口 | 关键源码 | 对应测试 |
| --- | --- | --- | --- | --- |
| 房源价值与纠偏打分 | 计算成交价值分、IPS 点击位置纠偏、LogSumExp Softmax、ECE 校准与能量 OOD 拦截 | 模块门面 `service.py` | `src/estate_tour_rank/listing_value_scorer/contracts.py` `src/estate_tour_rank/listing_value_scorer/deal_prob_model.py` `src/estate_tour_rank/listing_value_scorer/service.py` | `tests/test_listing_value_scorer.py` |
| 降价时效半开衰减 | 按 `[drop_ts, drop_expiry_ts)` 半开区间判定降价生效性并执行天数半衰期加权 | 模块门面 `service.py` | `src/estate_tour_rank/price_drop_freshness/contracts.py` `src/estate_tour_rank/price_drop_freshness/drop_decay_engine.py` `src/estate_tour_rank/price_drop_freshness/service.py` | `tests/test_price_drop_freshness.py` |
| 小区滑动窗去重仲裁 | 限制滑动窗内同小区挂牌密度，并用显式优先级队列仲裁多约束冲突 | 模块门面 `service.py` | `src/estate_tour_rank/compound_dedup_win/contracts.py` `src/estate_tour_rank/compound_dedup_win/compound_window.py` `src/estate_tour_rank/compound_dedup_win/service.py` | `tests/test_compound_dedup_win.py` |
| 学区板块配额均衡 | 使用 `Decimal` Hamilton 最大余额法分配核心学区/轨交/滨江板块看房槽位 | 模块门面 `service.py` | `src/estate_tour_rank/district_mix_quota/contracts.py` `src/estate_tour_rank/district_mix_quota/submarket_quota.py` `src/estate_tour_rank/district_mix_quota/service.py` | `tests/test_district_mix_quota.py` |
| 经纪人暴露疲劳控制 | 统计经纪人累计出现次数并对超配额房源施加幂律疲劳衰减 | 模块门面 `service.py` | `src/estate_tour_rank/agent_fatigue_guard/contracts.py` `src/estate_tour_rank/agent_fatigue_guard/broker_exposure.py` `src/estate_tour_rank/agent_fatigue_guard/service.py` | `tests/test_agent_fatigue_guard.py` |
| 看房策略版本注册表 | SQLite WAL 乐观锁发布/回滚策略，生成 `config_hash` 并失效下游 M3/M4/M5 缓存 | 模块门面 `service.py` | `src/estate_tour_rank/tour_strategy_registry/contracts.py` `src/estate_tour_rank/tour_strategy_registry/strategy_vault.py` `src/estate_tour_rank/tour_strategy_registry/service.py` | `tests/test_tour_strategy_registry.py` |
| 看房重排追踪评估 | 计算 HitRate@K、NDCG@K、MRR 与小区多样性比，防护空/零命中并写入追踪账本 | 模块门面 `service.py` | `src/estate_tour_rank/estate_rank_trace/contracts.py` `src/estate_tour_rank/estate_rank_trace/tour_audit_metrics.py` `src/estate_tour_rank/estate_rank_trace/service.py` | `tests/test_estate_rank_trace.py` |
| 多买家合单行程并发裁定 | 复用价值分与时效衰减后，按精确回溯排期满足经纪人负载/小区间隔/板块配额硬约束，全局占用互斥并幂等下发 | 模块门面 `service.py` | `src/estate_tour_rank/joint_tour_dispatch/contracts.py` `src/estate_tour_rank/joint_tour_dispatch/dispatch_engine.py` `src/estate_tour_rank/joint_tour_dispatch/dispatch_store.py` | `tests/test_joint_tour_dispatch.py` |

## 3. 边界条件与可靠性设计

下表汇总系统在数值计算、时间窗口、并发版本、数据隔离及状态同步等关键边界上的工程保护策略：

| 边界场景 | 异常风险与背景 | 工程实现方案 | 代码位置 | 验证测试 |
| --- | --- | --- | --- | --- |
| 规则优先级冲突仲裁 (M3) | 急售降价保留与同小区去重窗同时命中同一房源；常见误区：依赖规则字典书写顺序或输入排列决定谁胜出 | 按 `(-priority, constraint_name)` 排序仲裁并记录 `CompoundConflictNote` | `src/estate_tour_rank/compound_dedup_win/compound_window.py:44` | `tests/test_compound_dedup_win.py::TestCompoundDedupWin::test_deterministic_constraint_priority_independent_of_order` |
| 半开时间与数值区间边界 (M2) | 当前时间恰好落在降价有效期端点 `drop_expiry_ts` 或天桶边界；常见误区：闭区间两端都计入，导致已过期降价继续拿急售加分或天桶重计 | 采用半开区间 `[drop_ts, drop_expiry_ts)` 及 `[0,1)/[1,3)` 分桶 | `src/estate_tour_rank/price_drop_freshness/drop_decay_engine.py:18` | `tests/test_price_drop_freshness.py::TestPriceDropFreshness::test_half_open_drop_window_includes_start_and_excludes_expiry` |
| 离散配额舍入守恒分配 (M4) | 7 个看房席位均分至 3 个板块时四舍五入总和不等；常见误区：各自四舍五入得 2+2+2=6 丢失 1 席 | `Decimal` 精确计算余数并按最大余额补齐至 `allocated_total == slate_size` | `src/estate_tour_rank/district_mix_quota/submarket_quota.py:30` | `tests/test_district_mix_quota.py::TestDistrictMixQuota::test_hamilton_district_quota_conserves_exact_slate_size` |
| 极端得分数值溢出稳定性 (M1) | 极端 Logits 达 `±400` 时 Softmax 发生数值溢出或全零；常见误区：直接计算 `exp(x)` 报错或 `0/0` | `logsumexp_stable` 极值平移归一化，相对 50 位 `Decimal` 误差 `<1e-6` | `src/estate_tour_rank/listing_value_scorer/deal_prob_model.py:21` | `tests/test_listing_value_scorer.py::TestListingValueScorer::test_logsumexp_softmax_matches_decimal_oracle_at_extreme_logits` |
| 空集与零正样本安全评测 (M7) | 无正样本预订标签或空看房单计算 NDCG/MRR；常见误区：`idcg == 0` 触发除零错误或误报高分 | 显式短路返回 `ZERO_BOOKED_LABELS` / `EMPTY_TOUR_SLATE` 与空标签计数 | `src/estate_tour_rank/estate_rank_trace/tour_audit_metrics.py:24` | `tests/test_estate_rank_trace.py::TestEstateRankTrace::test_zero_booked_labels_guard_avoids_zero_division` |
| 置信度校准与分布外拒识 (M1) | 未校准高自信输出与分布外极端特征高分穿透；常见误区：异常超高 CTR/低价特征直接获 0.99 成交概率 | 温度缩放降低 ECE，且对特征超界或自由能异常样本置 `ood_flagged=True` | `src/estate_tour_rank/listing_value_scorer/deal_prob_model.py:68` | `tests/test_listing_value_scorer.py::TestListingValueScorer::test_energy_ood_rejection_clamps_extreme_feature_spike` |
| 多路异构分数融合与位置纠偏 (M1) | 首页曝光位垄断压制深位高转化急售房源；常见误区：直接按原始历史点击率排序，忽略曝光位置偏差 | 计算对数受限倾向度并应用 IPS 逆倾向倍率纠偏 | `src/estate_tour_rank/listing_value_scorer/deal_prob_model.py:62` | `tests/test_listing_value_scorer.py::TestListingValueScorer::test_ips_click_position_debiasing_lifts_deep_position_listing` |
| 版本与参数变更缓存自动失效 (M6) | 策略升版或回滚后下游去重/配额/疲劳模块仍用旧缓存；常见误区：仅更新配置表而不失效下游内存查表缓存 | 发布与回滚产出新 SHA-256 `config_hash` 并触发 M3/M4/M5 缓存清零 | `src/estate_tour_rank/tour_strategy_registry/strategy_vault.py:91` | `tests/test_tour_strategy_registry.py::TestTourStrategyRegistry::test_bump_and_rollback_emit_config_hash_invalidations` |
| 合单批次边界与部分失败隔离 (M8) | 一位买家超载若拖累整批确认，会阻塞其他可满足买家；常见误区：调用方自行切批次或下发半成品行程 | 系统按一次提交裁定批次：独立可行性先行停放不可满足买家，再做确定性联合排期，仅完全满足的买家进入下发单，其余携带原因码延期 | `src/estate_tour_rank/joint_tour_dispatch/dispatch_engine.py:276` | `tests/test_joint_tour_dispatch.py::TestJointDispatchEngine::test_overloaded_buyer_is_deferred_without_blocking_other_buyers` |
| 跨买家房源互斥与同批重放 (M8) | 同一房源被两位买家并发选中导致双约；同批重跑若再次写占用会产生重复锁定；常见误区：内存集合在多进程/重启后丢失 | 全局占用集合 + SQLite WAL `joint_tour_occupancy` 主键双保险；`dispatch_id` 由规范化请求 SHA-256 派生，幂等键命中直接回放且不新增占用行 | `src/estate_tour_rank/joint_tour_dispatch/dispatch_store.py:42` | `tests/test_joint_tour_dispatch.py::TestJointDispatchPersistence::test_rerun_same_batch_is_replay_and_adds_no_occupancy` |
| 硬约束失败原因精确归因 (M8) | 经纪人负载、小区间隔、板块配额同时紧张时贪心探针会误标主因；常见误区：用单层贪心命中次数决定原因码 | 对同一精确回溯搜索逐族放松约束，首个放松后即可行的约束族为绑定约束，输出确定性原因码与违规房源清单 | `src/estate_tour_rank/joint_tour_dispatch/dispatch_engine.py:175` | `tests/test_joint_tour_dispatch.py::TestJointDispatchEngine::test_relaxed_probe_attributes_spacing_even_when_agents_distinct` |

## 4. 核心不变式与一致性约束

- 板块槽位守恒：`SubmarketCapPlan.allocated_total == slate_size` 对任意非负整数规模成立。
- 数值误差上界：极值 Softmax 相对 50 位 `Decimal` 参考值最大绝对误差 `< 1e-6`。
- 策略失效链路：`tour_strategy_registry` 升版或回滚后，`compound_dedup_win`、`district_mix_quota`、`agent_fatigue_guard` 的 `cache_resets` 同步递增并在 `estate_rank_trace` 落盘。
- 合单房源互斥：任一 `listing_id` 在 `joint_tour_occupancy` 中至多出现一次，下发行程经 Phase C 独立全量复核，经纪人负载、小区滑动间隔与板块配额任一被破坏则该买家整条行程不下发。
- 合单幂等稳定：同一规范化请求（买家与候选 ID 顺序无关）恒产生同一 `dispatch_id`；重放批次 `replayed=True` 且占用行数不增加，批次边界只能由系统裁定，调用方无法下发部分占用。

## 5. 运行边界与非目标范围

- 本系统定位为单机离线自足的检索/推荐核心引擎（CLI + 标准库 HTTP 服务），不依赖外部消息队列、分布式向量库或第三方 Python 运行时包。
- 持久化状态默认写入本地 SQLite WAL 数据库与原子 JSON 快照文件；容器部署支持纯标准库跨架构（`arm64` / `amd64`）无网运行。
