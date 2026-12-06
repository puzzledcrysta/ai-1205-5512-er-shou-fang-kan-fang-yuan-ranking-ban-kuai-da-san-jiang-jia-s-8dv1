# 架构与核心设计 · estate_tour_rank (5512)

- **运行栈**：Python 3.11 标准库（CLI + HTTP JSON API + SQLite WAL）
- **核心机制**：串联 IPS 历史位置纠偏与能量 OOD 拒识、半开区间降价时效衰减、小区滑动窗去重与确定性约束仲裁、板块最大余额配额守恒、经纪人暴露疲劳控制及 `config_hash` 驱动的跨模块缓存失效。
- **业务场景**：房产交易平台排序工程师在急售降价过期临界点、同小区扎堆挂牌、未核验房源混入、异常特征冲击与策略版本迭代时校验排序稳定性。

## 子系统与模块边界

| 子系统 | 核心职责 | 核心源码 | 单元测试 |
| --- | --- | --- | --- |
| 房源价值与纠偏打分 | 房源价值与纠偏打分；计算成交价值分、IPS 点击位置纠偏、LogSumExp Softmax、ECE 校准与能量 OOD 拦截 | `src/estate_tour_rank/listing_value_scorer/contracts.py` `src/estate_tour_rank/listing_value_scorer/deal_prob_model.py` `src/estate_tour_rank/listing_value_scorer/service.py` | `tests/test_listing_value_scorer.py` |
| 降价时效半开衰减 | 降价时效半开衰减；按 `[drop_ts, drop_expiry_ts)` 半开区间判定降价生效性并执行天数半衰期加权 | `src/estate_tour_rank/price_drop_freshness/contracts.py` `src/estate_tour_rank/price_drop_freshness/drop_decay_engine.py` `src/estate_tour_rank/price_drop_freshness/service.py` | `tests/test_price_drop_freshness.py` |
| 小区滑动窗去重仲裁 | 小区滑动窗去重仲裁；限制滑动窗内同小区挂牌密度，并用显式优先级队列仲裁多约束冲突 | `src/estate_tour_rank/compound_dedup_win/contracts.py` `src/estate_tour_rank/compound_dedup_win/compound_window.py` `src/estate_tour_rank/compound_dedup_win/service.py` | `tests/test_compound_dedup_win.py` |
| 学区板块配额均衡 | 学区板块配额均衡；使用 `Decimal` Hamilton 最大余额法分配核心学区/轨交/滨江板块看房槽位 | `src/estate_tour_rank/district_mix_quota/contracts.py` `src/estate_tour_rank/district_mix_quota/submarket_quota.py` `src/estate_tour_rank/district_mix_quota/service.py` | `tests/test_district_mix_quota.py` |
| 经纪人暴露疲劳控制 | 经纪人暴露疲劳控制；统计经纪人累计出现次数并对超配额房源施加幂律疲劳衰减 | `src/estate_tour_rank/agent_fatigue_guard/contracts.py` `src/estate_tour_rank/agent_fatigue_guard/broker_exposure.py` `src/estate_tour_rank/agent_fatigue_guard/service.py` | `tests/test_agent_fatigue_guard.py` |
| 看房策略版本注册表 | 看房策略版本注册表；SQLite WAL 乐观锁发布/回滚策略，生成 `config_hash` 并失效下游 M3/M4/M5 缓存 | `src/estate_tour_rank/tour_strategy_registry/contracts.py` `src/estate_tour_rank/tour_strategy_registry/strategy_vault.py` `src/estate_tour_rank/tour_strategy_registry/service.py` | `tests/test_tour_strategy_registry.py` |
| 多买家合单行程并发裁定 | 复用 M1/M2 评分后，对同批多买家做精确回溯排期与三阶段硬约束裁定，SQLite WAL 占用台账保证跨买家/跨批次房源互斥与幂等重放 | `src/estate_tour_rank/joint_tour_dispatch/contracts.py` `src/estate_tour_rank/joint_tour_dispatch/dispatch_engine.py` `src/estate_tour_rank/joint_tour_dispatch/dispatch_store.py` `src/estate_tour_rank/joint_tour_dispatch/service.py` | `tests/test_joint_tour_dispatch.py` |
| 看房重排追踪评估 | 看房重排追踪评估；计算 HitRate@K、NDCG@K、MRR 与小区多样性比，防护空/零命中并写入追踪账本 | `src/estate_tour_rank/estate_rank_trace/contracts.py` `src/estate_tour_rank/estate_rank_trace/tour_audit_metrics.py` `src/estate_tour_rank/estate_rank_trace/service.py` | `tests/test_estate_rank_trace.py` |

## 关键工程约束与不变量

| 约束编号 | 边界场景与工程实现 | 实现位置 | 回归测试 |
| --- | --- | --- | --- |
| INV-01 | M3：急售降价保留与同小区去重窗同时命中同一房源：按 `(-priority, constraint_name)` 排序仲裁并记录 `CompoundConflictNote` | `src/estate_tour_rank/compound_dedup_win/compound_window.py:44` | `tests/test_compound_dedup_win.py::TestCompoundDedupWin::test_deterministic_constraint_priority_independent_of_order` |
| INV-02 | M2：当前时间恰好落在降价有效期端点 `drop_expiry_ts` 或天桶边界：采用半开区间 `[drop_ts, drop_expiry_ts)` 及 `[0,1)/[1,3)` 分桶 | `src/estate_tour_rank/price_drop_freshness/drop_decay_engine.py:18` | `tests/test_price_drop_freshness.py::TestPriceDropFreshness::test_half_open_drop_window_includes_start_and_excludes_expiry` |
| INV-03 | M4：7 个看房席位均分至 3 个板块时四舍五入总和不等：`Decimal` 精确计算余数并按最大余额补齐至 `allocated_total == slate_size` | `src/estate_tour_rank/district_mix_quota/submarket_quota.py:30` | `tests/test_district_mix_quota.py::TestDistrictMixQuota::test_hamilton_district_quota_conserves_exact_slate_size` |
| INV-04 | M1：极端 Logits 达 `±400` 时 Softmax 发生数值溢出或全零：`logsumexp_stable` 极值平移归一化，相对 50 位 `Decimal` 误差 `<1e-6` | `src/estate_tour_rank/listing_value_scorer/deal_prob_model.py:21` | `tests/test_listing_value_scorer.py::TestListingValueScorer::test_logsumexp_softmax_matches_decimal_oracle_at_extreme_logits` |
| INV-05 | M7：无正样本预订标签或空看房单计算 NDCG/MRR：显式短路返回 `ZERO_BOOKED_LABELS` / `EMPTY_TOUR_SLATE` 与空标签计数 | `src/estate_tour_rank/estate_rank_trace/tour_audit_metrics.py:24` | `tests/test_estate_rank_trace.py::TestEstateRankTrace::test_zero_booked_labels_guard_avoids_zero_division` |
| INV-06 | M1：未校准高自信输出与分布外极端特征高分穿透：温度缩放降低 ECE，且对特征超界或自由能异常样本置 `ood_flagged=True` | `src/estate_tour_rank/listing_value_scorer/deal_prob_model.py:68` | `tests/test_listing_value_scorer.py::TestListingValueScorer::test_energy_ood_rejection_clamps_extreme_feature_spike` |
| INV-07 | M1：首页曝光位垄断压制深位高转化急售房源：计算对数受限倾向度并应用 IPS 逆倾向倍率纠偏 | `src/estate_tour_rank/listing_value_scorer/deal_prob_model.py:62` | `tests/test_listing_value_scorer.py::TestListingValueScorer::test_ips_click_position_debiasing_lifts_deep_position_listing` |
| INV-08 | M6：策略升版或回滚后下游去重/配额/疲劳模块仍用旧缓存：发布与回滚产出新 SHA-256 `config_hash` 并触发 M3/M4/M5 缓存清零 | `src/estate_tour_rank/tour_strategy_registry/strategy_vault.py:91` | `tests/test_tour_strategy_registry.py::TestTourStrategyRegistry::test_bump_and_rollback_emit_config_hash_invalidations` |
| INV-09 | M8：超载买家拖累整批确认：Phase A 独立可行性先停放不可满足买家，Phase B 仅对可行买家联合排期，未满足者带原因码延期且不锁定房源 | `src/estate_tour_rank/joint_tour_dispatch/dispatch_engine.py:276` | `tests/test_joint_tour_dispatch.py::TestJointDispatchEngine::test_overloaded_buyer_is_deferred_without_blocking_other_buyers` |
| INV-10 | M8：同一房源进入两位买家行程：全局占用集合 + `joint_tour_occupancy.listing_id` 主键双保险，Phase C 复核双约即拒绝下发 | `src/estate_tour_rank/joint_tour_dispatch/dispatch_store.py:42` | `tests/test_joint_tour_dispatch.py::TestJointDispatchPersistence::test_concurrent_submissions_serialize_and_only_one_wins_contention` |
| INV-11 | M8：同批重跑新增占用或批次边界被调用方篡改：规范化请求派生确定性 `dispatch_id`，幂等键命中回放已存批次且占用行数不变 | `src/estate_tour_rank/joint_tour_dispatch/contracts.py:78` | `tests/test_joint_tour_dispatch.py::TestJointDispatchPersistence::test_rerun_same_batch_is_replay_and_adds_no_occupancy` |
