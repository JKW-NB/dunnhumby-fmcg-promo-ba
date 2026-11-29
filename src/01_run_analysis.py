"""
Project 02: 快消零售促销诊断 —— TypeA 定向发券净增量评估与补贴优化 (Dunnhumby)
Script: src/01_run_analysis.py
Usage:  python src/01_run_analysis.py

功能:
1. 相对路径自动定位，读取仓库内 sql/01_build_datamart.sql 构建临时 DuckDB，执行对账校验后原子替换
2. 输出：
   - 商超商品主口径（剔除加油站/杂项/异常退货）核心经营大盘
   - TypeA / TypeB / TypeC 三类活动核销效率对比
   - 选样偏差 (Selection Bias) 检验：TypeA 投放家庭 vs 未投放家庭的活动前基线差异
   - 分层 DiD 控制变量评估（控制活动前 56 天消费档位，计算净增量与 Welch t-test p 值）
   - 活动后 56 天囤货透支 (Pantry Loading) 检验
   - 品类折扣深度与购物篮连带效率分析
   - 盈亏平衡点 (Break-even) 矩阵（不同毛利率与券面补贴下的回本增量门槛）
"""

import json
from pathlib import Path
import duckdb
import numpy as np
import pandas as pd
from scipy import stats

PROJECT_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_DIR / "data" / "raw"
PROCESSED_DIR = PROJECT_DIR / "data" / "processed"
SQL_PATH = PROJECT_DIR / "sql" / "01_build_datamart.sql"
OUT_DIR = PROJECT_DIR / "outputs"

DB_PATH = PROCESSED_DIR / "dunnhumby_mart.duckdb"
TMP_DB_PATH = PROCESSED_DIR / "dunnhumby_mart.tmp.duckdb"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)


def build_and_verify_datamart() -> None:
    if not SQL_PATH.exists():
        raise FileNotFoundError(f"SQL script not found: {SQL_PATH}")

    sql_text = SQL_PATH.read_text(encoding="utf-8").replace(
        "{{RAW_DIR}}", RAW_DIR.as_posix()
    )
    if TMP_DB_PATH.exists():
        TMP_DB_PATH.unlink()

    con = duckdb.connect(str(TMP_DB_PATH))
    con.execute(sql_text)

    # ---- Automated Reconciliation Checks ----
    tx_merch_sales = con.execute(
        "SELECT ROUND(SUM(net_sales), 2) FROM dws_tx_clean WHERE is_merchandise = 1"
    ).fetchone()[0]
    basket_sales = con.execute(
        "SELECT ROUND(SUM(basket_sales), 2) FROM dws_basket_wide"
    ).fetchone()[0]
    assert abs(tx_merch_sales - basket_sales) < 0.1, (
        f"Sales mismatch between tx and basket table: tx={tx_merch_sales}, basket={basket_sales}"
    )

    panel_rows = con.execute("SELECT COUNT(*) FROM dws_typea_did_panel").fetchone()[0]
    assert panel_rows == 3 * 2500, f"Expected 7,500 rows in 3-campaign DiD panel, got {panel_rows}"

    con.close()
    if DB_PATH.exists():
        DB_PATH.unlink()
    TMP_DB_PATH.replace(DB_PATH)
    print(f"[OK] Dunnhumby Data Mart built & verified: {DB_PATH}")
    print(f"     Reconciled Merchandise Net Sales = ${basket_sales:,.2f}, DiD Panel Rows = {panel_rows:,}")


def run_analysis() -> None:
    con = duckdb.connect(str(DB_PATH), read_only=True)

    # 1. Merchandise Overview
    print("\n=== 1. Merchandise Core Overview (Excl. KIOSK-GAS / MISC / Invalid Rows) ===")
    ov = con.execute("""
        SELECT
            COUNT(DISTINCT household_key) AS hh_cnt,
            COUNT(*) AS baskets,
            ROUND(SUM(basket_sales), 2) AS net_sales,
            ROUND(SUM(basket_shelf_sales), 2) AS shelf_sales,
            ROUND(SUM(basket_retail_disc), 2) AS retail_disc,
            ROUND(SUM(basket_coupon_disc), 2) AS mfg_coupon_disc,
            ROUND(SUM(basket_match_disc), 2) AS match_coupon_disc,
            ROUND(100.0 * SUM(basket_retail_disc) / SUM(basket_shelf_sales), 2) AS retail_disc_depth_pct,
            ROUND(AVG(basket_sales), 2) AS avg_basket_sales,
            ROUND(AVG(distinct_sku_cnt), 2) AS avg_skus_per_basket,
            ROUND(100.0 * AVG(has_retail_disc), 2) AS retail_disc_basket_pct,
            ROUND(100.0 * AVG(has_coupon_disc), 2) AS coupon_basket_pct
        FROM dws_basket_wide
    """).fetchdf()
    print(ov.to_string(index=False))

    # 2. Campaign Type Comparison
    print("\n=== 2. Campaign Types Comparison (TypeA vs TypeB vs TypeC) ===")
    camp_type = con.execute("""
        SELECT
            camp_type,
            COUNT(*) AS camp_cnt,
            ROUND(AVG(dur_days), 1) AS avg_dur_d,
            SUM(target_hh) AS target_exposures,
            SUM(redempt_hh) AS redempt_hh,
            SUM(redempt_cnt) AS redempt_cnt,
            ROUND(100.0 * SUM(redempt_hh) / SUM(target_hh), 2) AS hh_redempt_pct,
            ROUND(100.0 * SUM(redempt_cnt) / SUM(SUM(redempt_cnt)) OVER(), 2) AS redempt_share_pct
        FROM dws_campaign_summary
        GROUP BY 1 ORDER BY 1
    """).fetchdf()
    print(camp_type.to_string(index=False))

    # 3. Selection Bias Check (TypeA Campaign 8, 13, 18)
    print("\n=== 3. Selection Bias Check: Targeted vs Untargeted in Pre-Campaign 56 Days ===")
    sel_bias = con.execute("""
        SELECT
            campaign_id,
            CASE WHEN is_targeted = 1 THEN 'Targeted(投放组)' ELSE 'Untargeted(未投放组)' END AS grp,
            COUNT(*) AS hh_cnt,
            ROUND(AVG(pre_sales_56d), 2) AS pre_sales_56d,
            ROUND(AVG(dur_sales_56d_eq), 2) AS dur_sales_56d_eq,
            ROUND(AVG(post_sales_56d), 2) AS post_sales_56d,
            ROUND(AVG(delta_dur_vs_pre_sales), 2) AS delta_dur_pre,
            ROUND(AVG(delta_post_vs_pre_sales), 2) AS delta_post_pre,
            ROUND(100.0 * AVG(is_redeemed), 2) AS redempt_pct
        FROM dws_typea_did_panel
        GROUP BY 1, 2 ORDER BY 1, 2 DESC
    """).fetchdf()
    print(sel_bias.to_string(index=False))

    # 4. Pooled & Stratified DiD (Controlling Pre-Campaign 56-Day Spend Tier!)
    print("\n=== 4. Stratified DiD (Controlling Pre-Spend Tier across Campaigns 8, 13, 18) ===")
    panel_df = con.execute("SELECT * FROM dws_typea_did_panel").fetchdf()

    # Overall DiD (unstratified)
    t_all = panel_df[panel_df["is_targeted"] == 1]
    c_all = panel_df[panel_df["is_targeted"] == 0]
    did_dur_all = t_all["delta_dur_vs_pre_sales"].mean() - c_all["delta_dur_vs_pre_sales"].mean()
    _, p_dur_all = stats.ttest_ind(t_all["delta_dur_vs_pre_sales"], c_all["delta_dur_vs_pre_sales"], equal_var=False)
    did_post_all = t_all["delta_post_vs_pre_sales"].mean() - c_all["delta_post_vs_pre_sales"].mean()
    _, p_post_all = stats.ttest_ind(t_all["delta_post_vs_pre_sales"], c_all["delta_post_vs_pre_sales"], equal_var=False)
    print(f"Pooled Unstratified DiD (During vs Pre, 56d-eq): ${did_dur_all:+.2f} / HH (p={p_dur_all:.4e})")
    print(f"Pooled Unstratified DiD (Post vs Pre, 56d-eq):   ${did_post_all:+.2f} / HH (p={p_post_all:.4e})")

    tier_rows = []
    for tier in sorted(panel_df["pre_spend_tier"].unique()):
        sub = panel_df[panel_df["pre_spend_tier"] == tier]
        tg = sub[sub["is_targeted"] == 1]
        cg = sub[sub["is_targeted"] == 0]
        did_dur = tg["delta_dur_vs_pre_sales"].mean() - cg["delta_dur_vs_pre_sales"].mean()
        _, p_dur = stats.ttest_ind(tg["delta_dur_vs_pre_sales"], cg["delta_dur_vs_pre_sales"], equal_var=False)
        did_post = tg["delta_post_vs_pre_sales"].mean() - cg["delta_post_vs_pre_sales"].mean()
        _, p_post = stats.ttest_ind(tg["delta_post_vs_pre_sales"], cg["delta_post_vs_pre_sales"], equal_var=False)
        did_trips = tg["delta_dur_vs_pre_trips"].mean() - cg["delta_dur_vs_pre_trips"].mean()
        # Net 112-day combined effect (During 56d-eq + Post 56d)
        net_112d = did_dur + did_post
        tier_rows.append({
            "pre_spend_tier": tier,
            "target_n": len(tg),
            "ctrl_n": len(cg),
            "target_pre_avg": round(tg["pre_sales_56d"].mean(), 1),
            "ctrl_pre_avg": round(cg["pre_sales_56d"].mean(), 1),
            "redempt_pct": round(100.0 * tg["is_redeemed"].mean(), 2),
            "did_dur_sales": round(did_dur, 2),
            "p_dur": round(p_dur, 4),
            "did_post_sales": round(did_post, 2),
            "p_post": round(p_post, 4),
            "net_112d_did": round(net_112d, 2),
            "did_dur_trips": round(did_trips, 2),
            "avg_coupon_cost": round(tg["dur_coupon_cost"].mean(), 2),
        })
    tier_df = pd.DataFrame(tier_rows)
    print(tier_df.to_string(index=False))

    # 5. Redeemers vs Non-Redeemers within Targeted Group (Showing Subsidy Concentration!)
    print("\n=== 5. Subsidy Concentration: Redeemers vs Non-Redeemers within Targeted TypeA ===")
    red_conc = con.execute("""
        SELECT
            pre_spend_tier,
            COUNT(*) AS targeted_exposures,
            ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER(), 2) AS target_share_pct,
            SUM(is_redeemed) AS redeemed_hh,
            ROUND(100.0 * SUM(is_redeemed) / SUM(SUM(is_redeemed)) OVER(), 2) AS redempt_share_pct,
            ROUND(SUM(dur_coupon_cost), 2) AS total_coupon_cost,
            ROUND(100.0 * SUM(dur_coupon_cost) / SUM(SUM(dur_coupon_cost)) OVER(), 2) AS cost_share_pct
        FROM dws_typea_did_panel
        WHERE is_targeted = 1
        GROUP BY 1 ORDER BY 1
    """).fetchdf()
    print(red_conc.to_string(index=False))

    # 6. Department Discount Efficiency & Basket Attachment
    print("\n=== 6. Top 8 Merchandise Departments: Discount Depth & Basket Role ===")
    dept_df = con.execute("""
        WITH dept_baskets AS (
            SELECT
                t.department,
                t.basket_id,
                SUM(t.net_sales) AS dept_sales_in_basket,
                SUM(t.shelf_sales) AS dept_shelf_in_basket,
                SUM(t.retail_disc_abs) AS dept_retail_disc,
                SUM(t.coupon_disc_abs + t.match_disc_abs) AS dept_coupon_disc,
                MAX(t.has_retail_disc) AS has_disc,
                ANY_VALUE(b.basket_sales) AS full_basket_sales,
                ANY_VALUE(b.distinct_dept_cnt) AS full_basket_depts
            FROM dws_tx_clean t
            JOIN dws_basket_wide b USING (basket_id)
            WHERE t.is_merchandise = 1
            GROUP BY 1, 2
        )
        SELECT
            department,
            COUNT(*) AS baskets,
            ROUND(SUM(dept_sales_in_basket), 0) AS dept_sales,
            ROUND(100.0 * SUM(dept_sales_in_basket) / SUM(SUM(dept_sales_in_basket)) OVER(), 2) AS sales_share_pct,
            ROUND(100.0 * SUM(dept_retail_disc) / NULLIF(SUM(dept_shelf_in_basket), 0), 2) AS retail_disc_depth_pct,
            ROUND(SUM(dept_coupon_disc), 0) AS coupon_disc_total,
            ROUND(AVG(full_basket_sales), 2) AS avg_attached_basket_sales,
            ROUND(AVG(full_basket_depts), 2) AS avg_attached_depts
        FROM dept_baskets
        GROUP BY 1 ORDER BY dept_sales DESC LIMIT 8
    """).fetchdf()
    print(dept_df.to_string(index=False))

    # 7. Break-Even Matrix for Targeted TypeA Coupon Campaigns
    # Given per-targeted-HH campaign execution cost (e.g. mailer/ops $1.0~$2.0 + incremental coupon match/discount)
    # Under Gross Margin M (20% / 25% / 30%), what incremental net sales per targeted HH is needed to break even?
    avg_target_coupon_cost = float(t_all["dur_coupon_cost"].mean())
    avg_target_retail_disc_rate = float(ov["retail_disc_depth_pct"].iloc[0]) / 100.0
    be_rows = []
    for promo_cost_per_hh in [2.0, 4.0, 6.0, 8.0]:
        row = {"每户投放+券补贴总成本($)": promo_cost_per_hh}
        for gm in [0.20, 0.25, 0.30]:
            row[f"毛利率{int(gm*100)}%回本需户均净增销额($)"] = round(promo_cost_per_hh / gm, 2)
        be_rows.append(row)
    be_df = pd.DataFrame(be_rows)
    print(f"\n=== 7. Break-Even Matrix (Observed Avg Coupon Cost / Targeted HH = ${avg_target_coupon_cost:.2f}) ===")
    print(be_df.to_string(index=False))

    summary = {
        "overview": ov.iloc[0].to_dict(),
        "camp_type": camp_type.to_dict(orient="records"),
        "pooled_did": {
            "did_dur_sales": round(float(did_dur_all), 2),
            "p_dur": float(f"{p_dur_all:.4e}"),
            "did_post_sales": round(float(did_post_all), 2),
            "p_post": float(f"{p_post_all:.4e}"),
            "avg_coupon_cost_per_targeted_hh": round(avg_target_coupon_cost, 2),
        },
        "stratified_did": tier_rows,
        "subsidy_concentration": red_conc.to_dict(orient="records"),
        "dept_efficiency": dept_df.to_dict(orient="records"),
        "breakeven_matrix": be_rows,
    }
    (OUT_DIR / "verified_metrics_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )
    con.close()


if __name__ == "__main__":
    build_and_verify_datamart()
    run_analysis()
