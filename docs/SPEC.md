# 规格契约文档 · estate_tour_rank

## 1. 数据契约与边界约束

- **输入房源 `ListingCandidate`**：包含 `listing_id`, `compound_id`, `submarket`, `agent_id`, `floor_band`, `verified`, `drop_ts`, `drop_expiry_ts`, `price_drop_pct`, `click_pos` 及浮点特征 `historical_tour_ctr`, `school_district_score`, `price_per_sqm_edge`, `layout_fit`, `transit_access`, `commute_km`。所有浮点特征须满足 `math.isfinite`，否则抛出 `ListingPayloadError`。
- **合单请求 `JointBatchRequest` / `BuyerRequirement`**：一次提交即一个批次，含 `batch_ref`、`now_ts` 与买家元组；每位买家声明 `candidate_listing_ids`（不可重复）、`slot_count`（不得超过候选数）、`max_per_agent`、`compound_window_span`、`max_per_compound` 与可选 `submarket_caps`。空买家列表、重复 `buyer_id`、空候选集均抛 `ListingPayloadError`。规范化快照对买家与候选 ID 排序，保证排列无关的 SHA-256 `dispatch_id`。
- **策略快照 `TourStrategyBundle`**：含 `strategy_id`, `revision_no`, SHA-256 `config_hash`、线性权重、`ips_min_propensity`、`calibration_tau`、`ood_energy_limit`、`min_deal_prob_floor`、降价衰减参数、小区去重参数、板块配额参数及经纪人疲劳参数。
- **跨模块依赖规范**：八个业务子包仅通过彼此的 `__init__.py`、`contracts.py` 或 `service.py` 衔接，禁止穿透引用内部私有算法模块。

## 2. 数学模型与容限定义

- **IPS 点击位置纠偏**：`propensity = max(ips_min_propensity, 1 / (1 + 0.40 * log2(click_pos)))`，纠偏倍率 `w = min(5.5, 1 / propensity)`，纠偏点击率 `ctr_debias = historical_tour_ctr * (1 + 0.22 * ln(w))`。
- **LogSumExp 稳定 Softmax**：`lse = max(x/T) + ln(sum_j exp(x_j/T - max(x/T)))`，`p_i = exp(x_i/T - lse)`，与 50 位 `Decimal` Oracle 最大绝对误差 `< 1e-6`。
- **半开降价有效窗**：当 `drop_ts <= now_ts < drop_expiry_ts` 且 `price_drop_pct >= min_drop_pct` 时处于降价生效窗；降价年龄 `age_days = (now_ts - drop_ts) / 86400`，按 `[0, 1)`, `[1, 3)`, `[3, 7)`, `[7, +inf)` 半开天窗分桶。
- **板块最大余额配额**：使用 `Decimal` 计算 `exact_units = slate_size * share / sum(shares)`，向下取整后按余数降序分配差额，确保 `allocated_total == slate_size`。
- **合单三阶段裁定**：Phase A 对每位买家在既有占用集上做精确回溯可行性判定，不可行者立即停放并归因，不消耗任何房源；Phase B 按「候选池最小、需求最大、`buyer_id`」排序对可行买家联合排期，每加入一条行程即扩充全局占用集，联合冲突记 `listing_contention_exhausted`；Phase C 独立重放每条行程的全部硬约束后才允许下发。
- **合单失败归因放松探针**：对同一回溯搜索分别放松经纪人负载、小区间隔、板块配额约束族；放松后首次可行的约束族即绑定约束。所有局部约束都放松仍不可行时，区分 `listing_contention_exhausted`（候选被既有批次锁定）与 `insufficient_candidates`（合格池过小）。
- **合单占用与幂等**：`joint_tour_batches` 以 `idempotency_key` 唯一、`joint_tour_occupancy` 以 `listing_id` 主键保证跨批次互斥；同键重放返回 `replayed=True` 且不写入新占用，并发提交由 `BEGIN IMMEDIATE` 串行化，竞争失败者收到 `JointDispatchConflict`（HTTP 409）。
- **策略哈希缓存失效**：`compound_dedup_win`、`district_mix_quota` 与 `agent_fatigue_guard` 维护受 `config_hash` 键控的本地缓存，收到 `tour_strategy_registry` 的版本发布/回滚广播后即刻清空重建。

## 3. 状态码与退化标记表

| 状态/标记 | 产生模块 | 说明 |
|---|---|---|
| `ood_listing_clamped` | `listing_value_scorer` | 特征幅值或自由能超限，成交概率被截断 |
| `low_prob_floor` | `listing_value_scorer` | 成交概率低于 `min_deal_prob_floor` |
| `drop_window_expired` | `price_drop_freshness` | `now_ts >= drop_expiry_ts` 降价已失效 |
| `drop_not_yet_effective` | `price_drop_freshness` | `now_ts < drop_ts` 降价尚未生效 |
| `unverified_listing` | `compound_dedup_win` | 未通过核验房源被剔除出排序单 |
| `agent_overload` | `joint_tour_dispatch` | 买家行程无法满足 `max_per_agent`，该买家延期且不占用房源 |
| `compound_spacing_violation` | `joint_tour_dispatch` | 小区滑动窗间隔 `window_span/max_per_compound` 无解 |
| `submarket_quota_violation` | `joint_tour_dispatch` | 买家声明的 `submarket_caps` 无法满足 |
| `insufficient_candidates` | `joint_tour_dispatch` | 合格（已核验且未被占用）房源数少于请求槽位 |
| `listing_contention_exhausted` | `joint_tour_dispatch` | 候选被同批或既有批次锁定，独立可行但联合排期冲突 |
| `unknown_listing` | `joint_tour_dispatch` | 候选 ID 在提交房源池中不存在 |
| `EMPTY_TOUR_SLATE` | `estate_rank_trace` | 终排看房单为空 |
| `ZERO_BOOKED_LABELS` | `estate_rank_trace` | 成交/带看正样本标签集为空 |
| `ZERO_HITS_IN_SLATE` | `estate_rank_trace` | 终排前 K 位零命中正样本 |
