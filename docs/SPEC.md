# 规格契约文档 · estate_tour_rank

## 1. 数据契约与边界约束

- **输入房源 `ListingCandidate`**：包含 `listing_id`, `compound_id`, `submarket`, `agent_id`, `floor_band`, `verified`, `drop_ts`, `drop_expiry_ts`, `price_drop_pct`, `click_pos` 及浮点特征 `historical_tour_ctr`, `school_district_score`, `price_per_sqm_edge`, `layout_fit`, `transit_access`, `commute_km`。所有浮点特征须满足 `math.isfinite`，否则抛出 `ListingPayloadError`。
- **策略快照 `TourStrategyBundle`**：含 `strategy_id`, `revision_no`, SHA-256 `config_hash`、线性权重、`ips_min_propensity`、`calibration_tau`、`ood_energy_limit`、`min_deal_prob_floor`、降价衰减参数、小区去重参数、板块配额参数及经纪人疲劳参数。
- **跨模块依赖规范**：七个业务子包仅通过彼此的 `__init__.py`、`contracts.py` 或 `service.py` 衔接，禁止穿透引用内部私有算法模块。

## 2. 数学模型与容限定义

- **IPS 点击位置纠偏**：`propensity = max(ips_min_propensity, 1 / (1 + 0.40 * log2(click_pos)))`，纠偏倍率 `w = min(5.5, 1 / propensity)`，纠偏点击率 `ctr_debias = historical_tour_ctr * (1 + 0.22 * ln(w))`。
- **LogSumExp 稳定 Softmax**：`lse = max(x/T) + ln(sum_j exp(x_j/T - max(x/T)))`，`p_i = exp(x_i/T - lse)`，与 50 位 `Decimal` Oracle 最大绝对误差 `< 1e-6`。
- **半开降价有效窗**：当 `drop_ts <= now_ts < drop_expiry_ts` 且 `price_drop_pct >= min_drop_pct` 时处于降价生效窗；降价年龄 `age_days = (now_ts - drop_ts) / 86400`，按 `[0, 1)`, `[1, 3)`, `[3, 7)`, `[7, +inf)` 半开天窗分桶。
- **板块最大余额配额**：使用 `Decimal` 计算 `exact_units = slate_size * share / sum(shares)`，向下取整后按余数降序分配差额，确保 `allocated_total == slate_size`。
- **策略哈希缓存失效**：`compound_dedup_win`、`district_mix_quota` 与 `agent_fatigue_guard` 维护受 `config_hash` 键控的本地缓存，收到 `tour_strategy_registry` 的版本发布/回滚广播后即刻清空重建。

## 3. 状态码与退化标记表

| 状态/标记 | 产生模块 | 说明 |
|---|---|---|
| `ood_listing_clamped` | `listing_value_scorer` | 特征幅值或自由能超限，成交概率被截断 |
| `low_prob_floor` | `listing_value_scorer` | 成交概率低于 `min_deal_prob_floor` |
| `drop_window_expired` | `price_drop_freshness` | `now_ts >= drop_expiry_ts` 降价已失效 |
| `drop_not_yet_effective` | `price_drop_freshness` | `now_ts < drop_ts` 降价尚未生效 |
| `unverified_listing` | `compound_dedup_win` | 未通过核验房源被剔除出排序单 |
| `EMPTY_TOUR_SLATE` | `estate_rank_trace` | 终排看房单为空 |
| `ZERO_BOOKED_LABELS` | `estate_rank_trace` | 成交/带看正样本标签集为空 |
| `ZERO_HITS_IN_SLATE` | `estate_rank_trace` | 终排前 K 位零命中正样本 |
