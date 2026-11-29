-- ============================================================================
-- Project 02: 快消零售促销诊断 —— TypeA 定向发券净增量评估与补贴优化 (Dunnhumby)
-- Script: sql/01_build_datamart.sql
-- Purpose: 将 8 张原始业务表清洗建模为口径严密的零售分析宽表 (DuckDB SQL)
--
-- 核心业务口径定义 (Metric Definitions):
-- 1. 商品主口径 (is_merchandise = 1):
--    剔除 KIOSK-GAS (加油站燃油, 占总销额 6.75% 但 0 优惠券) 与 MISC SALES TRAN (杂项交易),
--    并剔除 QUANTITY <= 0 或 SALES_VALUE < 0 的退货/作废异常行，聚焦真实商超商品经营。
-- 2. 价格与折扣口径 (Dunnhumby 官方定义):
--    - RETAIL_DISC, COUPON_DISC, COUPON_MATCH_DISC 均为负数（代表减免额）
--    - net_sales = SALES_VALUE (顾客实付金额)
--    - retail_disc_abs = ABS(LEAST(RETAIL_DISC, 0)) (商超会员直降额)
--    - coupon_disc_abs = ABS(LEAST(COUPON_DISC, 0)) (品牌商优惠券减免额)
--    - match_disc_abs  = ABS(LEAST(COUPON_MATCH_DISC, 0)) (商超配套补贴额)
--    - shelf_sales = SALES_VALUE + retail_disc_abs + match_disc_abs (货架原价估算)
-- 3. 人口属性表 (hh_demographic): 仅覆盖 801 / 2,500 户 (32.0%)，主分析严禁 INNER JOIN 丢弃未覆盖家庭。
-- 4. 控制变量 DiD 面板 (dws_typea_did_panel):
--    选取 3 期大型 TypeA 活动 (Campaign 8 / 13 / 18，各覆盖 ~1,100 户，窗口不重叠)，
--    对齐每期活动的 [Pre: 活动前 56 天] / [During: 活动期内] / [Post: 活动后 56 天] 消费与频次，
--    同时校验“选样偏差 (Selection Bias)”与“活动后囤货透支 (Pantry Loading)”。
-- ============================================================================

-- 1. 商品维表 (dim_product)
CREATE OR REPLACE TABLE dim_product AS
SELECT
    PRODUCT_ID AS product_id,
    MANUFACTURER AS manufacturer_id,
    TRIM(DEPARTMENT) AS department,
    TRIM(BRAND) AS brand,
    TRIM(COMMODITY_DESC) AS commodity_desc,
    TRIM(SUB_COMMODITY_DESC) AS sub_commodity_desc,
    TRIM(CURR_SIZE_OF_PRODUCT) AS product_size,
    CASE
        WHEN TRIM(DEPARTMENT) IN ('KIOSK-GAS', 'MISC SALES TRAN', ' ', '') OR DEPARTMENT IS NULL THEN 0
        ELSE 1
    END AS is_merchandise
FROM read_csv_auto('{{RAW_DIR}}/product.csv');

-- 2. 清洗交易明细表 (dws_tx_clean)
CREATE OR REPLACE TABLE dws_tx_clean AS
SELECT
    t.household_key,
    t.BASKET_ID AS basket_id,
    t.DAY AS day,
    t.WEEK_NO AS week_no,
    t.STORE_ID AS store_id,
    t.PRODUCT_ID AS product_id,
    p.department,
    p.brand,
    p.commodity_desc,
    p.is_merchandise,
    t.QUANTITY AS quantity,
    t.SALES_VALUE AS net_sales,
    ABS(LEAST(t.RETAIL_DISC, 0)) AS retail_disc_abs,
    ABS(LEAST(t.COUPON_DISC, 0)) AS coupon_disc_abs,
    ABS(LEAST(t.COUPON_MATCH_DISC, 0)) AS match_disc_abs,
    (t.SALES_VALUE + ABS(LEAST(t.RETAIL_DISC, 0)) + ABS(LEAST(t.COUPON_MATCH_DISC, 0))) AS shelf_sales,
    CASE WHEN t.RETAIL_DISC < 0 THEN 1 ELSE 0 END AS has_retail_disc,
    CASE WHEN t.COUPON_DISC < 0 OR t.COUPON_MATCH_DISC < 0 THEN 1 ELSE 0 END AS has_coupon_disc
FROM read_csv_auto('{{RAW_DIR}}/transaction_data.csv') t
LEFT JOIN dim_product p ON t.PRODUCT_ID = p.product_id
WHERE t.QUANTITY > 0
  AND t.SALES_VALUE >= 0;

-- 3. 购物篮宽表 (dws_basket_wide): 仅限商超商品主口径 (is_merchandise = 1)
CREATE OR REPLACE TABLE dws_basket_wide AS
SELECT
    basket_id,
    ANY_VALUE(household_key) AS household_key,
    ANY_VALUE(day) AS day,
    ANY_VALUE(week_no) AS week_no,
    ANY_VALUE(store_id) AS store_id,
    COUNT(*) AS line_cnt,
    COUNT(DISTINCT product_id) AS distinct_sku_cnt,
    COUNT(DISTINCT department) AS distinct_dept_cnt,
    SUM(quantity) AS total_units,
    SUM(net_sales) AS basket_sales,
    SUM(shelf_sales) AS basket_shelf_sales,
    SUM(retail_disc_abs) AS basket_retail_disc,
    SUM(coupon_disc_abs) AS basket_coupon_disc,
    SUM(match_disc_abs) AS basket_match_disc,
    MAX(has_retail_disc) AS has_retail_disc,
    MAX(has_coupon_disc) AS has_coupon_disc
FROM dws_tx_clean
WHERE is_merchandise = 1
GROUP BY 1;

-- 4. 活动概览宽表 (dws_campaign_summary)
CREATE OR REPLACE TABLE dws_campaign_summary AS
WITH cdesc AS (
    SELECT CAMPAIGN AS campaign_id, DESCRIPTION AS camp_type, START_DAY AS start_day, END_DAY AS end_day,
           (END_DAY - START_DAY + 1) AS dur_days
    FROM read_csv_auto('{{RAW_DIR}}/campaign_desc.csv')
),
ctbl AS (
    SELECT CAMPAIGN AS campaign_id, COUNT(DISTINCT household_key) AS target_hh
    FROM read_csv_auto('{{RAW_DIR}}/campaign_table.csv')
    GROUP BY 1
),
credem AS (
    SELECT CAMPAIGN AS campaign_id, COUNT(*) AS redempt_cnt, COUNT(DISTINCT household_key) AS redempt_hh
    FROM read_csv_auto('{{RAW_DIR}}/coupon_redempt.csv')
    GROUP BY 1
)
SELECT
    d.campaign_id,
    d.camp_type,
    d.start_day,
    d.end_day,
    d.dur_days,
    COALESCE(t.target_hh, 0) AS target_hh,
    COALESCE(r.redempt_hh, 0) AS redempt_hh,
    COALESCE(r.redempt_cnt, 0) AS redempt_cnt,
    CASE WHEN COALESCE(t.target_hh, 0) > 0
         THEN ROUND(100.0 * COALESCE(r.redempt_hh, 0) / t.target_hh, 2)
         ELSE NULL END AS hh_redempt_rate_pct
FROM cdesc d
LEFT JOIN ctbl t USING (campaign_id)
LEFT JOIN credem r USING (campaign_id);

-- 5. 大型 TypeA 活动 (Campaign 8 / 13 / 18) DiD 控制变量评估面板 (dws_typea_did_panel)
--    每个活动对全量 2,500 户构建 Pre (前56天) / During (活动期, 折算至56天等口径日均*56) / Post (后56天)
CREATE OR REPLACE TABLE dws_typea_did_panel AS
WITH focus_camps AS (
    SELECT campaign_id, start_day, end_day, dur_days
    FROM dws_campaign_summary
    WHERE campaign_id IN (8, 13, 18)
),
all_hh AS (
    SELECT DISTINCT household_key FROM read_csv_auto('{{RAW_DIR}}/transaction_data.csv')
),
targets AS (
    SELECT CAMPAIGN AS campaign_id, household_key, 1 AS is_targeted
    FROM read_csv_auto('{{RAW_DIR}}/campaign_table.csv')
    WHERE CAMPAIGN IN (8, 13, 18)
),
redemptions AS (
    SELECT CAMPAIGN AS campaign_id, household_key, 1 AS is_redeemed, COUNT(*) AS redempt_cnt
    FROM read_csv_auto('{{RAW_DIR}}/coupon_redempt.csv')
    WHERE CAMPAIGN IN (8, 13, 18)
    GROUP BY 1, 2
),
grid AS (
    SELECT
        c.campaign_id, c.start_day, c.end_day, c.dur_days,
        h.household_key,
        COALESCE(t.is_targeted, 0) AS is_targeted,
        COALESCE(r.is_redeemed, 0) AS is_redeemed,
        COALESCE(r.redempt_cnt, 0) AS redempt_cnt
    FROM focus_camps c
    CROSS JOIN all_hh h
    LEFT JOIN targets t ON c.campaign_id = t.campaign_id AND h.household_key = t.household_key
    LEFT JOIN redemptions r ON c.campaign_id = r.campaign_id AND h.household_key = r.household_key
),
agg_baskets AS (
    SELECT
        g.campaign_id,
        g.household_key,
        -- Pre: [start_day - 56, start_day - 1] (56天)
        COALESCE(SUM(CASE WHEN b.day BETWEEN g.start_day - 56 AND g.start_day - 1 THEN b.basket_sales END), 0.0) AS pre_sales_56d,
        COUNT(CASE WHEN b.day BETWEEN g.start_day - 56 AND g.start_day - 1 THEN 1 END) AS pre_trips_56d,
        -- During: [start_day, end_day] (按活动实际天数，同时折算为56天标准化口径以便与Pre/Post直接相减)
        COALESCE(SUM(CASE WHEN b.day BETWEEN g.start_day AND g.end_day THEN b.basket_sales END), 0.0) AS dur_sales_raw,
        COALESCE(SUM(CASE WHEN b.day BETWEEN g.start_day AND g.end_day THEN b.basket_sales END), 0.0) * (56.0 / g.dur_days) AS dur_sales_56d_eq,
        COUNT(CASE WHEN b.day BETWEEN g.start_day AND g.end_day THEN 1 END) AS dur_trips_raw,
        COUNT(CASE WHEN b.day BETWEEN g.start_day AND g.end_day THEN 1 END) * (56.0 / g.dur_days) AS dur_trips_56d_eq,
        COALESCE(SUM(CASE WHEN b.day BETWEEN g.start_day AND g.end_day THEN b.basket_coupon_disc + b.basket_match_disc END), 0.0) AS dur_coupon_cost,
        COALESCE(SUM(CASE WHEN b.day BETWEEN g.start_day AND g.end_day THEN b.basket_retail_disc END), 0.0) AS dur_retail_disc,
        -- Post: [end_day + 1, end_day + 56] (56天，检测囤货透支)
        COALESCE(SUM(CASE WHEN b.day BETWEEN g.end_day + 1 AND g.end_day + 56 THEN b.basket_sales END), 0.0) AS post_sales_56d,
        COUNT(CASE WHEN b.day BETWEEN g.end_day + 1 AND g.end_day + 56 THEN 1 END) AS post_trips_56d
    FROM grid g
    LEFT JOIN dws_basket_wide b
      ON g.household_key = b.household_key
     AND b.day BETWEEN g.start_day - 56 AND g.end_day + 56
    GROUP BY g.campaign_id, g.household_key, g.dur_days
),
panel_with_tier AS (
    SELECT
        g.*,
        a.pre_sales_56d,
        a.pre_trips_56d,
        a.dur_sales_raw,
        a.dur_sales_56d_eq,
        a.dur_trips_raw,
        a.dur_trips_56d_eq,
        a.dur_coupon_cost,
        a.dur_retail_disc,
        a.post_sales_56d,
        a.post_trips_56d,
        (a.dur_sales_56d_eq - a.pre_sales_56d) AS delta_dur_vs_pre_sales,
        (a.post_sales_56d - a.pre_sales_56d) AS delta_post_vs_pre_sales,
        (a.dur_trips_56d_eq - a.pre_trips_56d) AS delta_dur_vs_pre_trips,
        -- 按活动前 56 天消费将全量家庭分为 4 档（控制选样偏差）
        CASE
            WHEN a.pre_sales_56d = 0 THEN '0_活动前零消费'
            WHEN a.pre_sales_56d < 150 THEN '1_低消费(<$150)'
            WHEN a.pre_sales_56d < 400 THEN '2_中消费($150-$400)'
            ELSE '3_高消费(>=$400)'
        END AS pre_spend_tier
    FROM grid g
    JOIN agg_baskets a USING (campaign_id, household_key)
)
SELECT * FROM panel_with_tier;

-- 6. 家庭年度价值分层表 (dws_hh_rfm): 基于全周期商超商品消费
CREATE OR REPLACE TABLE dws_hh_rfm AS
WITH base AS (
    SELECT
        household_key,
        COUNT(*) AS total_baskets,
        SUM(basket_sales) AS total_sales,
        AVG(basket_sales) AS avg_basket_sales,
        SUM(basket_retail_disc) AS total_retail_disc,
        SUM(basket_coupon_disc + basket_match_disc) AS total_coupon_disc,
        MAX(day) AS last_day,
        MIN(day) AS first_day,
        711 - MAX(day) AS recency_days
    FROM dws_basket_wide
    GROUP BY 1
),
red AS (
    SELECT household_key, COUNT(*) AS camp_redempt_cnt
    FROM read_csv_auto('{{RAW_DIR}}/coupon_redempt.csv')
    GROUP BY 1
)
SELECT
    b.*,
    COALESCE(r.camp_redempt_cnt, 0) AS camp_redempt_cnt,
    CASE WHEN COALESCE(r.camp_redempt_cnt, 0) > 0 THEN 1 ELSE 0 END AS ever_redeemed_camp_coupon,
    CASE
        WHEN b.recency_days <= 30 AND b.total_sales >= 3500 THEN '1_高频高值忠诚户'
        WHEN b.recency_days <= 30 AND b.total_sales >= 1500 THEN '2_稳定中坚户'
        WHEN b.recency_days <= 30 AND b.total_sales < 1500 THEN '3_活跃低客单户'
        WHEN b.recency_days <= 90 THEN '4_轻度沉默户(31-90天)'
        ELSE '5_深度流失户(>90天)'
    END AS hh_segment
FROM base b
LEFT JOIN red r USING (household_key);
