"""
Project 02: 快消零售促销诊断 —— TypeA 定向发券净增量评估与补贴优化 (Dunnhumby)
Script: src/02_generate_charts_and_dashboard.py
Usage:  python src/02_generate_charts_and_dashboard.py

功能:
1. 从 dunnhumby_mart.duckdb 动态生成 5 张结论导向 PNG 业务图表 (outputs/figures/)
2. 导出 outputs/dashboard_data.json 并构建本地单文件产品级交互式 HTML 看板
   (outputs/dunnhumby_promo_dashboard.html，双击即可离线交互，所有图例居中防重叠)
"""

import json
from pathlib import Path
import duckdb
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt

PROJECT_DIR = Path(__file__).resolve().parent.parent
DB_PATH = PROJECT_DIR / "data" / "processed" / "dunnhumby_mart.duckdb"
FIG_DIR = PROJECT_DIR / "outputs" / "figures"
OUT_DIR = PROJECT_DIR / "outputs"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["text.parse_math"] = False
plt.rcParams["figure.dpi"] = 180

NAVY = "#0F172A"
BLUE = "#2563EB"
TEAL = "#0D9488"
AMBER = "#D97706"
CORAL = "#DC2626"
GRAY = "#64748B"
LIGHT_GRAY = "#E2E8F0"

con = duckdb.connect(str(DB_PATH), read_only=True)

# ============================================================================
# 1. Query All Verified Datasets Dynamically
# ============================================================================
ov = con.execute("""
    SELECT
        COUNT(DISTINCT household_key) AS hh_cnt,
        COUNT(*) AS baskets,
        ROUND(SUM(basket_sales), 2) AS net_sales,
        ROUND(SUM(basket_shelf_sales), 2) AS shelf_sales,
        ROUND(SUM(basket_retail_disc), 2) AS retail_disc,
        ROUND(SUM(basket_coupon_disc + basket_match_disc), 2) AS total_coupon_disc,
        ROUND(100.0 * SUM(basket_retail_disc) / SUM(basket_shelf_sales), 2) AS retail_disc_depth_pct,
        ROUND(AVG(basket_sales), 2) AS avg_basket_sales,
        ROUND(100.0 * AVG(has_retail_disc), 2) AS retail_disc_basket_pct,
        ROUND(100.0 * AVG(has_coupon_disc), 2) AS coupon_basket_pct
    FROM dws_basket_wide
""").fetchdf().iloc[0].to_dict()

camp_type_df = con.execute("""
    SELECT camp_type, COUNT(*) AS camp_cnt, ROUND(AVG(dur_days), 1) AS avg_dur_d,
           SUM(target_hh) AS target_exposures, SUM(redempt_hh) AS redempt_hh,
           SUM(redempt_cnt) AS redempt_cnt,
           ROUND(100.0 * SUM(redempt_hh) / SUM(target_hh), 2) AS hh_redempt_pct,
           ROUND(100.0 * SUM(redempt_cnt) / SUM(SUM(redempt_cnt)) OVER(), 2) AS redempt_share_pct
    FROM dws_campaign_summary GROUP BY 1 ORDER BY 1
""").fetchdf()

panel_df = con.execute("SELECT * FROM dws_typea_did_panel").fetchdf()

# Per-campaign selection bias & Pre/During/Post series
sel_by_camp = {}
for cid in ["ALL", 8, 13, 18]:
    sub = panel_df if cid == "ALL" else panel_df[panel_df["campaign_id"] == cid]
    tg = sub[sub["is_targeted"] == 1]
    cg = sub[sub["is_targeted"] == 0]
    sel_by_camp[str(cid)] = {
        "target_n": int(len(tg)),
        "ctrl_n": int(len(cg)),
        "target_pre": round(float(tg["pre_sales_56d"].mean()), 2),
        "target_dur": round(float(tg["dur_sales_56d_eq"].mean()), 2),
        "target_post": round(float(tg["post_sales_56d"].mean()), 2),
        "ctrl_pre": round(float(cg["pre_sales_56d"].mean()), 2),
        "ctrl_dur": round(float(cg["dur_sales_56d_eq"].mean()), 2),
        "ctrl_post": round(float(cg["post_sales_56d"].mean()), 2),
        "redempt_pct": round(float(100.0 * tg["is_redeemed"].mean()), 2),
    }

# Stratified DiD + Subsidy Concentration
tier_records = []
total_t_n = len(panel_df[panel_df["is_targeted"] == 1])
total_t_red = panel_df[panel_df["is_targeted"] == 1]["is_redeemed"].sum()
total_t_cost = panel_df[panel_df["is_targeted"] == 1]["dur_coupon_cost"].sum()

for tier in sorted(panel_df["pre_spend_tier"].unique()):
    sub = panel_df[panel_df["pre_spend_tier"] == tier]
    tg = sub[sub["is_targeted"] == 1]
    cg = sub[sub["is_targeted"] == 0]
    did_dur = float(tg["delta_dur_vs_pre_sales"].mean() - cg["delta_dur_vs_pre_sales"].mean())
    _, p_dur = stats.ttest_ind(tg["delta_dur_vs_pre_sales"], cg["delta_dur_vs_pre_sales"], equal_var=False)
    did_post = float(tg["delta_post_vs_pre_sales"].mean() - cg["delta_post_vs_pre_sales"].mean())
    _, p_post = stats.ttest_ind(tg["delta_post_vs_pre_sales"], cg["delta_post_vs_pre_sales"], equal_var=False)
    avg_cost = float(tg["dur_coupon_cost"].mean())
    tier_records.append({
        "tier": tier,
        "tier_short": tier.split("_", 1)[1],
        "target_n": int(len(tg)),
        "ctrl_n": int(len(cg)),
        "target_share_pct": round(100.0 * len(tg) / total_t_n, 2),
        "redempt_pct": round(100.0 * float(tg["is_redeemed"].mean()), 2),
        "redempt_share_pct": round(100.0 * float(tg["is_redeemed"].sum()) / total_t_red, 2),
        "cost_share_pct": round(100.0 * float(tg["dur_coupon_cost"].sum()) / total_t_cost, 2),
        "avg_coupon_cost": round(avg_cost, 2),
        "target_pre": round(float(tg["pre_sales_56d"].mean()), 1),
        "ctrl_pre": round(float(cg["pre_sales_56d"].mean()), 1),
        "did_dur": round(did_dur, 2),
        "p_dur": round(float(p_dur), 4),
        "did_post": round(did_post, 2),
        "p_post": round(float(p_post), 4),
        "sales_per_dollar": round(did_dur / max(avg_cost, 0.01), 1),
    })
tier_df = pd.DataFrame(tier_records)

# Department Discount Efficiency & Basket Attachment
dept_df = con.execute("""
    WITH dept_baskets AS (
        SELECT t.department, t.basket_id,
               SUM(t.net_sales) AS dept_sales,
               SUM(t.shelf_sales) AS dept_shelf,
               SUM(t.retail_disc_abs) AS dept_retail_disc,
               SUM(t.coupon_disc_abs + t.match_disc_abs) AS dept_coupon_disc,
               ANY_VALUE(b.basket_sales) AS full_basket_sales,
               ANY_VALUE(b.distinct_dept_cnt) AS full_basket_depts
        FROM dws_tx_clean t JOIN dws_basket_wide b USING (basket_id)
        WHERE t.is_merchandise = 1
        GROUP BY 1, 2
    )
    SELECT department, COUNT(*) AS baskets,
           ROUND(SUM(dept_sales)/1e4, 2) AS dept_sales_w,
           ROUND(100.0 * SUM(dept_sales) / SUM(SUM(dept_sales)) OVER(), 2) AS sales_share_pct,
           ROUND(100.0 * SUM(dept_retail_disc) / NULLIF(SUM(dept_shelf), 0), 2) AS retail_disc_depth_pct,
           ROUND(SUM(dept_coupon_disc), 0) AS coupon_disc_total,
           ROUND(AVG(full_basket_sales), 2) AS avg_attached_basket,
           ROUND(AVG(full_basket_depts), 2) AS avg_attached_depts
    FROM dept_baskets
    GROUP BY 1 ORDER BY dept_sales_w DESC LIMIT 8
""").fetchdf()

# ============================================================================
# 2. Generate 5 Conclusion-Titled PNG Charts
# ============================================================================
for old_png in FIG_DIR.glob("*.png"):
    old_png.unlink()

# Chart 1: Campaign Type Efficiency (TypeA vs TypeB vs TypeC)
fig, ax1 = plt.subplots(figsize=(9.5, 4.8))
x = np.arange(len(camp_type_df))
w = 0.35
b1 = ax1.bar(x - w/2, camp_type_df["hh_redempt_pct"], width=w, color=BLUE, alpha=0.9, label="触达户均核销率 (%)")
b2 = ax1.bar(x + w/2, camp_type_df["redempt_share_pct"], width=w, color=TEAL, alpha=0.88, label="占全平台总核销次数比例 (%)")
for b in b1:
    ax1.text(b.get_x() + b.get_width()/2, b.get_height() + 1.5, f"{b.get_height():.1f}%", ha="center", fontsize=9.5, fontweight="bold", color=BLUE)
for b in b2:
    ax1.text(b.get_x() + b.get_width()/2, b.get_height() + 1.5, f"{b.get_height():.1f}%", ha="center", fontsize=9.5, fontweight="bold", color=TEAL)
ax1.set_xticks(x)
ax1.set_xticklabels([f"{r['camp_type']}\n({int(r['camp_cnt'])}期 | 均长{r['avg_dur_d']}天)" for _, r in camp_type_df.iterrows()], fontsize=10)
ax1.set_ylabel("占比 / 核销率 (%)", fontsize=11, fontweight="bold", color=NAVY)
ax1.set_ylim(0, 92)
ax1.spines["top"].set_visible(False)
ax1.spines["right"].set_visible(False)
ax1.grid(axis="y", linestyle="--", alpha=0.35)
ax1.legend(loc="upper right", frameon=False, fontsize=10)
plt.title("三类活动效率对比：TypeA 仅 5 期即贡献全平台 77.3% 核销，户均核销率达 TypeB/C 的 2 倍", fontsize=12.5, fontweight="bold", color=NAVY, pad=14)
plt.tight_layout()
plt.savefig(FIG_DIR / "01_campaign_type_efficiency.png")
plt.close()

# Chart 2: Selection Bias Check (Pre / During / Post Spend for Targeted vs Untargeted)
s_all = sel_by_camp["ALL"]
fig, ax = plt.subplots(figsize=(9.8, 4.8))
periods = ["活动前 56 天\n(Pre Baseline)", "活动期 (折算56天)\n(During Campaign)", "活动后 56 天\n(Post Follow-up)"]
x = np.arange(3)
ax.plot(x, [s_all["target_pre"], s_all["target_dur"], s_all["target_post"]], marker="o", markersize=8, linewidth=2.8, color=CORAL, label=f"TypeA 投放组 (n={s_all['target_n']:,})")
ax.plot(x, [s_all["ctrl_pre"], s_all["ctrl_dur"], s_all["ctrl_post"]], marker="s", markersize=8, linewidth=2.5, linestyle="--", color=BLUE, label=f"未投放对照组 (n={s_all['ctrl_n']:,})")
for xi, tv, cv in zip(x, [s_all["target_pre"], s_all["target_dur"], s_all["target_post"]], [s_all["ctrl_pre"], s_all["ctrl_dur"], s_all["ctrl_post"]]):
    ax.text(xi, tv + 14, f"${tv:.1f}", ha="center", fontsize=10, fontweight="bold", color=CORAL)
    ax.text(xi, cv + 14, f"${cv:.1f}", ha="center", fontsize=10, fontweight="bold", color=BLUE)
ax.annotate(f"严重选样偏差：\n投放前消费已是对照组的 {s_all['target_pre']/s_all['ctrl_pre']:.1f} 倍！",
            xy=(0, s_all["target_pre"]), xytext=(0.45, 290),
            arrowprops=dict(arrowstyle="->", color=CORAL, lw=1.6),
            fontsize=10, fontweight="bold", color=CORAL,
            bbox=dict(boxstyle="round,pad=0.4", facecolor="#FEF2F2", edgecolor=CORAL))
ax.set_xticks(x)
ax.set_xticklabels(periods, fontsize=10.5)
ax.set_ylabel("户均 56 天等效商超消费 ($)", fontsize=11, fontweight="bold", color=NAVY)
ax.set_ylim(60, 480)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.grid(axis="y", linestyle="--", alpha=0.35)
ax.legend(loc="center right", frameon=False, fontsize=10)
plt.title("选样偏差警示：TypeA 投放组活动前消费即高达对照组 3.1 倍，直接对比活动期会严重高估效果", fontsize=12, fontweight="bold", color=NAVY, pad=14)
plt.tight_layout()
plt.savefig(FIG_DIR / "02_selection_bias_pre_dur_post.png")
plt.close()

# Chart 3: Subsidy Concentration vs Stratified DiD Incremental Lift (The Killer Scissors Chart!)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.0))
t_sub = tier_df[tier_df["tier"] != "0_活动前零消费"].copy()  # focus on active 3 tiers for crisp comparison, mention 0-spend in subtitle
x = np.arange(len(t_sub))
w = 0.34
b1 = ax1.bar(x - w/2, t_sub["target_share_pct"], width=w, color=LIGHT_GRAY, edgecolor=GRAY, label="投放名额占比 (%)")
b2 = ax1.bar(x + w/2, t_sub["cost_share_pct"], width=w, color=CORAL, alpha=0.9, label="优惠券补贴占比 (%)")
for b in b1:
    ax1.text(b.get_x() + b.get_width()/2, b.get_height() + 1.5, f"{b.get_height():.1f}%", ha="center", fontsize=9.5, color=NAVY)
for b in b2:
    ax1.text(b.get_x() + b.get_width()/2, b.get_height() + 1.5, f"{b.get_height():.1f}%", ha="center", fontsize=9.5, fontweight="bold", color=CORAL)
ax1.set_xticks(x)
ax1.set_xticklabels(t_sub["tier_short"], fontsize=10)
ax1.set_ylabel("占比 (%)", fontsize=10.5, fontweight="bold", color=NAVY)
ax1.set_ylim(0, 80)
ax1.set_title("补贴严重集中：高消费老客拿走 66.6% 券补贴", fontsize=11.5, fontweight="bold", color=NAVY)
ax1.spines["top"].set_visible(False)
ax1.spines["right"].set_visible(False)
ax1.grid(axis="y", linestyle="--", alpha=0.35)
ax1.legend(loc="upper left", frameon=False, fontsize=9.5)

b3 = ax2.bar(x - w/2, t_sub["did_dur"], width=w, color=BLUE, alpha=0.9, label="活动期分层 DiD 增量 ($/户)")
b4 = ax2.bar(x + w/2, t_sub["did_post"], width=w, color=TEAL, alpha=0.85, label="活动后 56 天分层 DiD ($/户)")
for b in b3:
    ax2.text(b.get_x() + b.get_width()/2, b.get_height() + 1.5, f"+${b.get_height():.1f}", ha="center", fontsize=9.5, fontweight="bold", color=BLUE)
for b in b4:
    ax2.text(b.get_x() + b.get_width()/2, b.get_height() + 1.5, f"+${b.get_height():.1f}", ha="center", fontsize=9.5, color=TEAL)
ax2.set_xticks(x)
ax2.set_xticklabels(t_sub["tier_short"], fontsize=10)
ax2.set_ylabel("户均 56 天等效净增量 ($)", fontsize=10.5, fontweight="bold", color=NAVY)
ax2.set_ylim(0, 78)
ax2.set_title("增量效率倒挂：中消费腰部组增量最高 (+$63.7) 且无囤货回落", fontsize=11.5, fontweight="bold", color=NAVY)
ax2.spines["top"].set_visible(False)
ax2.spines["right"].set_visible(False)
ax2.grid(axis="y", linestyle="--", alpha=0.35)
ax2.legend(loc="upper left", frameon=False, fontsize=9.5)

plt.tight_layout()
plt.savefig(FIG_DIR / "03_subsidy_concentration_vs_stratified_did.png")
plt.close()

# Chart 4: Department Discount Depth vs Attached Basket Sales (Merchandise Role Matrix)
fig, ax = plt.subplots(figsize=(10.2, 5.2))
sc = ax.scatter(dept_df["retail_disc_depth_pct"], dept_df["avg_attached_basket"],
                s=dept_df["dept_sales_w"] * 3.2 + 80, c=dept_df["avg_attached_depts"],
                cmap="YlGnBu", vmin=2.5, vmax=4.7, alpha=0.88, edgecolors=NAVY, linewidth=1.0)
cbar = plt.colorbar(sc, ax=ax, pad=0.02)
cbar.set_label("关联购物篮跨部门数", fontsize=10)
ax.axvline(ov["retail_disc_depth_pct"], color=GRAY, linestyle="--", linewidth=1.2)
ax.axhline(dept_df["avg_attached_basket"].median(), color=GRAY, linestyle="--", linewidth=1.2)

for _, r in dept_df.iterrows():
    ax.annotate(f"{r['department']}\n(${r['dept_sales_w']:.0f}万)", (r["retail_disc_depth_pct"], r["avg_attached_basket"]),
                xytext=(6, 4), textcoords="offset points", fontsize=8.8, color=NAVY)

ax.text(7.2, 65.5, "【低折扣高效连带区】\nPRODUCE / DELI / NUTRITION\n低折扣即带出 $53~$62 大篮子", fontsize=8.8, color=TEAL, fontweight="bold")
ax.text(19.0, 65.5, "【高折扣强引流区】\nMEAT / MEAT-PCKGD\n22%~24%折扣撬动 2.1× 购物篮", fontsize=8.8, color=BLUE, fontweight="bold")
ax.text(16.2, 29.0, "【基本盘促销重负区】\nGROCERY 占 55% 销额与 73% 券补贴\n但连带篮子仅 $32.8，需控盲目直降", fontsize=8.8, color=CORAL, fontweight="bold")

ax.set_xlabel("商超直降折扣深度 (%)", fontsize=11, fontweight="bold", color=NAVY)
ax.set_ylabel("关联整张购物篮均额 ($)", fontsize=11, fontweight="bold", color=NAVY)
ax.set_xlim(6.5, 27.5)
ax.set_ylim(26, 70)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.grid(linestyle="--", alpha=0.3)
plt.title("货盘角色矩阵：生鲜肉类强引流、果蔬熟食低折扣高连带，GROCERY 亟需收紧无差别直降", fontsize=12.2, fontweight="bold", color=NAVY, pad=14)
plt.tight_layout()
plt.savefig(FIG_DIR / "04_department_discount_role_matrix.png")
plt.close()

# Chart 5: Break-Even Matrix Curve (Promo Cost / HH vs Required Incremental Sales)
costs = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
fig, ax = plt.subplots(figsize=(9.5, 4.8))
ax.plot(costs, costs / 0.20, marker="o", linewidth=2.2, color=CORAL, label="毛利率 20% 回本线")
ax.plot(costs, costs / 0.25, marker="s", linewidth=2.8, color=BLUE, label="毛利率 25% 回本线 (基准)")
ax.plot(costs, costs / 0.30, marker="^", linewidth=2.2, color=TEAL, label="毛利率 30% 回本线")
ax.axhline(63.69, color=TEAL, linestyle=":", linewidth=1.6, label="中消费组观测 DiD (+$63.7)")
ax.axhline(36.08, color=AMBER, linestyle=":", linewidth=1.6, label="高消费组观测 DiD (+$36.1)")
ax.set_xlabel("每户活动总投入成本：印刷/触达 + 优惠券补贴 ($/户)", fontsize=10.5, fontweight="bold", color=NAVY)
ax.set_ylabel("回本所需户均净增销售额 ($/户)", fontsize=10.5, fontweight="bold", color=NAVY)
ax.set_ylim(0, 72)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.grid(linestyle="--", alpha=0.35)
ax.legend(loc="upper left", frameon=False, fontsize=9.5)
plt.title("定向发券盈亏平衡线：在 25% 毛利下，每投入 $4/户 至少需净增 $16 销额才可回本", fontsize=12.5, fontweight="bold", color=NAVY, pad=14)
plt.tight_layout()
plt.savefig(FIG_DIR / "05_coupon_breakeven_curve.png")
plt.close()

# ============================================================================
# 3. Export Dashboard JSON & Build Local Self-Contained HTML Dashboard
# ============================================================================
payload = {
    "overview": {k: float(v) for k, v in ov.items()},
    "camp_type": camp_type_df.to_dict(orient="records"),
    "sel_by_camp": sel_by_camp,
    "tiers": tier_records,
    "departments": dept_df.to_dict(orient="records"),
}
data_str = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
(OUT_DIR / "dashboard_data.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Dunnhumby 快消零售促销诊断看板 — TypeA 净增量与补贴优化</title>
  <script src="https://cdn.jsdelivr.net/npm/echarts@5.5.1/dist/echarts.min.js"></script>
  <style>
    :root {
      --bg: #f8fafc; --surface: #ffffff; --surface-muted: #f1f5f9; --border: #e2e8f0;
      --text: #0f172a; --text-secondary: #475569; --text-muted: #64748b;
      --primary: #2563eb; --primary-soft: #eff6ff; --teal: #0d9488; --teal-soft: #f0fdfa;
      --amber: #d97706; --amber-soft: #fffbeb; --danger: #dc2626; --danger-soft: #fef2f2;
      --radius: 12px; --shadow: 0 1px 3px rgba(15, 23, 42, 0.06), 0 1px 2px rgba(15, 23, 42, 0.04);
    }
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif; background: var(--bg); color: var(--text); line-height: 1.5; }
    .app-shell { display: flex; min-height: 100vh; }
    .sidebar { width: 252px; background: #0f172a; color: #e2e8f0; padding: 24px 16px; display: flex; flex-direction: column; flex-shrink: 0; position: sticky; top: 0; height: 100vh; }
    .brand { padding: 0 8px 20px; border-bottom: 1px solid rgba(255,255,255,0.08); margin-bottom: 20px; }
    .brand-tag { display: inline-block; font-size: 11px; font-weight: 600; letter-spacing: 0.04em; color: #34d399; background: rgba(16,185,129,0.16); padding: 2px 8px; border-radius: 999px; margin-bottom: 8px; }
    .brand h1 { font-size: 16px; font-weight: 700; color: #ffffff; line-height: 1.35; }
    .brand p { font-size: 12px; color: #94a3b8; margin-top: 4px; }
    .nav-list { display: flex; flex-direction: column; gap: 6px; flex: 1; }
    .nav-btn { display: flex; align-items: center; gap: 10px; width: 100%; text-align: left; padding: 11px 12px; border: none; border-radius: 8px; background: transparent; color: #cbd5e1; font-size: 13.5px; font-weight: 500; cursor: pointer; transition: all 0.15s ease; }
    .nav-btn:hover { background: rgba(255,255,255,0.07); color: #ffffff; }
    .nav-btn.active { background: var(--primary); color: #ffffff; font-weight: 600; }
    .nav-step { width: 20px; height: 20px; border-radius: 6px; background: rgba(255,255,255,0.12); display: inline-flex; align-items: center; justify-content: center; font-size: 11px; font-weight: 700; flex-shrink: 0; }
    .nav-btn.active .nav-step { background: rgba(255,255,255,0.24); }
    .sidebar-foot { border-top: 1px solid rgba(255,255,255,0.08); padding-top: 14px; font-size: 11.5px; color: #94a3b8; line-height: 1.6; }
    .sidebar-foot strong { color: #e2e8f0; display: block; margin-bottom: 4px; }
    .main { flex: 1; padding: 24px 32px 48px; max-width: 1440px; width: 100%; overflow-x: hidden; }
    .topbar { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: flex-end; gap: 16px; margin-bottom: 22px; }
    .page-title h2 { font-size: 22px; font-weight: 700; color: var(--text); }
    .page-title p { font-size: 13.5px; color: var(--text-muted); margin-top: 4px; }
    .filter-bar { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; }
    .filter-label { font-size: 12.5px; font-weight: 600; color: var(--text-secondary); }
    .pill-group { display: flex; flex-wrap: wrap; gap: 6px; }
    .pill-btn { padding: 6px 12px; border-radius: 999px; border: 1px solid var(--border); background: var(--surface); color: var(--text-secondary); font-size: 12.5px; font-weight: 500; cursor: pointer; transition: all 0.15s ease; }
    .pill-btn:hover { border-color: var(--primary); color: var(--primary); }
    .pill-btn.active { background: var(--primary); border-color: var(--primary); color: #ffffff; }
    .kpi-grid { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 16px; margin-bottom: 20px; }
    .kpi-card { background: var(--surface); border: 1px solid var(--border); border-radius: var(--radius); padding: 18px 20px; box-shadow: var(--shadow); }
    .kpi-label { font-size: 12.5px; font-weight: 600; color: var(--text-muted); display: flex; justify-content: space-between; align-items: center; }
    .kpi-value { font-size: 25px; font-weight: 700; color: var(--text); margin-top: 8px; font-variant-numeric: tabular-nums; }
    .kpi-sub { margin-top: 8px; font-size: 12px; color: var(--text-secondary); display: flex; align-items: center; gap: 6px; flex-wrap: wrap; }
    .badge { display: inline-flex; align-items: center; padding: 2px 8px; border-radius: 999px; font-size: 11.5px; font-weight: 600; }
    .badge-danger { background: var(--danger-soft); color: var(--danger); }
    .badge-teal { background: var(--teal-soft); color: var(--teal); }
    .badge-amber { background: var(--amber-soft); color: var(--amber); }
    .badge-blue { background: var(--primary-soft); color: var(--primary); }
    .grid-2-eq { display: grid; grid-template-columns: 1fr 1fr; gap: 18px; margin-bottom: 20px; }
    .sim-grid { display: grid; grid-template-columns: 1fr 1.25fr; gap: 20px; margin-bottom: 20px; }
    .card { background: var(--surface); border: 1px solid var(--border); border-radius: var(--radius); padding: 20px; box-shadow: var(--shadow); margin-bottom: 20px; }
    .grid-2-eq .card, .sim-grid .card { margin-bottom: 0; }
    .card-head { display: flex; justify-content: space-between; align-items: flex-start; gap: 12px; margin-bottom: 14px; }
    .card-title { font-size: 15px; font-weight: 700; color: var(--text); }
    .card-desc { font-size: 12.5px; color: var(--text-muted); margin-top: 2px; }
    .chart-box { width: 100%; height: 320px; }
    .callout { background: var(--amber-soft); border: 1px solid #fde68a; border-left: 4px solid var(--amber); border-radius: 10px; padding: 14px 18px; margin-bottom: 18px; font-size: 13.5px; color: #78350f; }
    .table-wrap { overflow-x: auto; }
    table { width: 100%; border-collapse: collapse; font-size: 13px; font-variant-numeric: tabular-nums; }
    th { text-align: right; padding: 10px 12px; background: var(--surface-muted); color: var(--text-secondary); font-weight: 600; font-size: 12px; border-bottom: 1px solid var(--border); white-space: nowrap; }
    th:first-child, td:first-child { text-align: left; }
    td { text-align: right; padding: 10px 12px; border-bottom: 1px solid #f1f5f9; }
    .slider-group { margin-bottom: 18px; }
    .slider-head { display: flex; justify-content: space-between; font-size: 13px; font-weight: 600; margin-bottom: 6px; }
    .slider-val { color: var(--primary); font-variant-numeric: tabular-nums; }
    input[type="range"] { width: 100%; accent-color: var(--primary); cursor: pointer; }
    .status-box { border-radius: 10px; padding: 16px 18px; margin-top: 12px; border: 1px solid var(--border); }
    .status-go { background: var(--teal-soft); border-color: #99f6e4; color: #115e59; }
    .status-warn { background: var(--amber-soft); border-color: #fde68a; color: #92400e; }
    .status-nogo { background: var(--danger-soft); border-color: #fecaca; color: #991b1b; }
    .status-title { font-size: 15px; font-weight: 700; margin-bottom: 4px; }
    .status-body { font-size: 13px; line-height: 1.55; }
    .view-section { display: none; }
    .view-section.active { display: block; }
    @media (max-width: 1024px) {
      .app-shell { flex-direction: column; }
      .sidebar { width: 100%; height: auto; position: static; padding: 16px; }
      .nav-list { flex-direction: row; flex-wrap: wrap; }
      .nav-btn { width: auto; flex: 1; min-width: 140px; }
      .sidebar-foot { display: none; }
      .main { padding: 18px 16px 36px; }
      .kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
      .grid-2-eq, .sim-grid { grid-template-columns: 1fr; }
    }
  </style>
</head>
<body>
  <div class="app-shell">
    <aside class="sidebar">
      <div class="brand">
        <span class="brand-tag">FMCG RETAIL BA</span>
        <h1>Dunnhumby 促销诊断</h1>
        <p>TypeA 净增量评估与补贴优化</p>
      </div>
      <nav class="nav-list">
        <button class="nav-btn active" data-view="overview"><span class="nav-step">1</span> 商超大盘与货盘折扣</button>
        <button class="nav-btn" data-view="did"><span class="nav-step">2</span> 选样偏差与分层 DiD</button>
        <button class="nav-btn" data-view="simulator"><span class="nav-step">3</span> 补贴重组与回本模拟</button>
      </nav>
      <div class="sidebar-foot">
        <strong>严谨口径说明</strong>
        主口径：剔除燃油/杂项/异常退货<br/>
        样本：2,500 家庭 · 25.2 万购物篮<br/>
        评估：Campaign 8/13/18 56天等口径 DiD<br/>
        注：非随机投放，分层 DiD 需经 A/B 确权
      </div>
    </aside>

    <main class="main">
      <!-- VIEW 1 -->
      <section id="view-overview" class="view-section active">
        <div class="topbar">
          <div class="page-title">
            <h2>商超促销大盘与货盘折扣效率</h2>
            <p>剔除加油站 (KIOSK-GAS) 与杂项交易，透视 $137.8 万直降与 30 期优惠券活动的真实投入产出</p>
          </div>
        </div>
        <div class="kpi-grid" id="ov-kpis"></div>
        <div class="grid-2-eq">
          <div class="card">
            <div class="card-head">
              <div>
                <div class="card-title">TypeA / TypeB / TypeC 活动核销效率对比</div>
                <div class="card-desc">TypeA 仅 5 期即贡献 77.3% 总核销次数，户均核销率达 TypeB/C 的 2 倍</div>
              </div>
              <span class="badge badge-blue">30 期活动</span>
            </div>
            <div id="chart-camp-type" class="chart-box"></div>
          </div>
          <div class="card">
            <div class="card-head">
              <div>
                <div class="card-title">Top 8 部门货盘角色：直降深度 vs 关联购物篮均额</div>
                <div class="card-desc">生鲜肉类强引流、果蔬熟食低折扣高连带，GROCERY 吃掉 73% 券补贴但篮子偏小</div>
              </div>
              <span class="badge badge-teal">气泡=销售额</span>
            </div>
            <div id="chart-dept-matrix" class="chart-box"></div>
          </div>
        </div>
        <div class="card">
          <div class="card-head">
            <div>
              <div class="card-title">Top 8 商超部门折扣深度与购物篮连带明细</div>
              <div class="card-desc">识别“强引流品”与“盲目直降重负品”，为折扣预算再分配提供依据</div>
            </div>
          </div>
          <div class="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>商品部门</th><th>覆盖购物篮</th><th>部门销售额 (万)</th><th>销额占比</th>
                  <th>直降折扣深度</th><th>优惠券补贴总额</th><th>关联购物篮均额</th><th>跨部门连带数</th>
                </tr>
              </thead>
              <tbody id="dept-tbody"></tbody>
            </table>
          </div>
        </div>
      </section>

      <!-- VIEW 2 -->
      <section id="view-did" class="view-section">
        <div class="topbar">
          <div class="page-title">
            <h2>选样偏差拆解与分层 DiD 净增量评估</h2>
            <p>揭穿“直接对比投放组与未投放组”的虚高假象，定位真正高 ROI 的腰部撬动人群</p>
          </div>
          <div class="filter-bar">
            <span class="filter-label">活动期数：</span>
            <div class="pill-group" id="camp-pills">
              <button class="pill-btn active" data-camp="ALL">3期合并 (8/13/18)</button>
              <button class="pill-btn" data-camp="8">Campaign 8</button>
              <button class="pill-btn" data-camp="13">Campaign 13</button>
              <button class="pill-btn" data-camp="18">Campaign 18</button>
            </div>
          </div>
        </div>

        <div class="callout" id="did-callout"></div>

        <div class="grid-2-eq">
          <div class="card">
            <div class="card-head">
              <div>
                <div class="card-title">选样偏差校验：投放组 vs 未投放组 Pre / During / Post 走势</div>
                <div class="card-desc">活动前 56 天消费即存在 3.1 倍基线鸿沟，未分层 DiD 因均值回归呈伪负值</div>
              </div>
              <span class="badge badge-danger" id="camp-badge">3期合并</span>
            </div>
            <div id="chart-sel-bias" class="chart-box"></div>
          </div>
          <div class="card">
            <div class="card-head">
              <div>
                <div class="card-title">补贴集中度 vs 分层 DiD 增量（剪刀差诊断）</div>
                <div class="card-desc">高消费老客拿走 66.6% 补贴但增量仅 +$36.1；中消费腰部组以 27.9% 补贴撬动 +$63.7</div>
              </div>
              <span class="badge badge-teal">分层控制基线</span>
            </div>
            <div id="chart-tier-scissors" class="chart-box"></div>
          </div>
        </div>

        <div class="card">
          <div class="card-head">
            <div>
              <div class="card-title">按活动前 56 天消费分层 DiD 评估与补贴效率表（Campaign 8 / 13 / 18 合并）</div>
              <div class="card-desc">所有活跃分层均未出现活动后囤货透支负回落（Post DiD 为正）；注：组内仍有残余基线差，需随机 A/B 确权</div>
            </div>
          </div>
          <div class="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>活动前消费分层</th><th>投放 / 对照户数</th><th>核销率</th><th>占总补贴比</th>
                  <th>户均券补贴</th><th>活动期 DiD (p值)</th><th>活动后56天 DiD</th><th>每$1补贴对应名义增量</th>
                </tr>
              </thead>
              <tbody id="tier-tbody"></tbody>
            </table>
          </div>
        </div>
      </section>

      <!-- VIEW 3 -->
      <section id="view-simulator" class="view-section">
        <div class="topbar">
          <div class="page-title">
            <h2>精准发券重组与 Break-even 盈亏平衡模拟器</h2>
            <p>将部分流向高消费自然复购老客的预算转向中消费腰部家庭，并设定随机化 A/B 试点回本门槛</p>
          </div>
          <div class="filter-bar">
            <span class="filter-label">目标客群：</span>
            <div class="pill-group" id="sim-tier-pills">
              <button class="pill-btn active" data-tier="2_中消费($150-$400)">中消费腰部 ($150-$400)</button>
              <button class="pill-btn" data-tier="3_高消费(>=$400)">高消费老客 (>=$400)</button>
              <button class="pill-btn" data-tier="1_低消费(<$150)">低消费客群 (<$150)</button>
            </div>
          </div>
        </div>

        <div class="kpi-grid" id="sim-kpis"></div>

        <div class="sim-grid">
          <div class="card">
            <div class="card-head">
              <div>
                <div class="card-title">发券活动盈亏平衡参数调节</div>
                <div class="card-desc">结合毛利率、每户运营+券补贴总成本，以及随机 A/B 预期保守折算系数</div>
              </div>
            </div>
            <div class="slider-group">
              <div class="slider-head"><span>商超商品综合毛利率 (Gross Margin)</span><span class="slider-val" id="v-gm">25%</span></div>
              <input type="range" id="s-gm" min="15" max="35" step="1" value="25" />
            </div>
            <div class="slider-group">
              <div class="slider-head"><span>每户额外触达/印刷运营成本 ($/户)</span><span class="slider-val" id="v-ops">$1.5</span></div>
              <input type="range" id="s-ops" min="0" max="5" step="0.5" value="1.5" />
            </div>
            <div class="slider-group">
              <div class="slider-head"><span>剔除残余选样偏差后的保守增量保留率 (%)</span><span class="slider-val" id="v-haircut">50%</span></div>
              <input type="range" id="s-haircut" min="20" max="100" step="5" value="50" />
            </div>
            <div id="sim-status" class="status-box status-go"></div>
          </div>

          <div class="card">
            <div class="card-head">
              <div>
                <div class="card-title">盈亏平衡曲线：单户总成本 vs 回本所需净增销售额</div>
                <div class="card-desc">在 20% / 25% / 30% 三档毛利率下，对比当前客群的保守增量与回本线</div>
              </div>
            </div>
            <div id="chart-sim-be" class="chart-box"></div>
          </div>
        </div>
      </section>
    </main>
  </div>

  <script>
    const DATA = __DASHBOARD_DATA_JSON__;
    let currentCamp = "ALL", currentSimTier = "2_中消费($150-$400)";
    const charts = {};
    function getChart(id) { if (!charts[id]) charts[id] = echarts.init(document.getElementById(id)); return charts[id]; }
    function fmtNum(n) { return Math.round(n).toLocaleString("zh-CN"); }

    document.querySelectorAll(".nav-btn").forEach(btn => {
      btn.addEventListener("click", () => {
        const view = btn.dataset.view;
        document.querySelectorAll(".nav-btn").forEach(b => b.classList.toggle("active", b === btn));
        document.querySelectorAll(".view-section").forEach(s => s.classList.toggle("active", s.id === "view-" + view));
        setTimeout(() => {
          if (view === "overview") renderOverview();
          if (view === "did") renderDiD();
          if (view === "simulator") renderSimulator();
          Object.values(charts).forEach(c => c.resize());
        }, 30);
      });
    });

    function renderOverview() {
      const o = DATA.overview;
      document.getElementById("ov-kpis").innerHTML = `
        <div class="kpi-card"><div class="kpi-label"><span>商超净销售额</span><span>主口径</span></div><div class="kpi-value">$${(o.net_sales/1e4).toFixed(1)} 万</div><div class="kpi-sub"><span>2,500 家庭 · ${fmtNum(o.baskets)} 篮</span></div></div>
        <div class="kpi-card"><div class="kpi-label"><span>商超直降总让利</span><span>RETAIL_DISC</span></div><div class="kpi-value" style="color:var(--danger)">$${(o.retail_disc/1e4).toFixed(1)} 万</div><div class="kpi-sub"><span class="badge badge-danger">折扣深度 ${o.retail_disc_depth_pct}%</span><span>覆盖 ${o.retail_disc_basket_pct}% 购物篮</span></div></div>
        <div class="kpi-card"><div class="kpi-label"><span>优惠券总减免</span><span>品牌+配套</span></div><div class="kpi-value">$${(o.total_coupon_disc/1e4).toFixed(2)} 万</div><div class="kpi-sub"><span class="badge badge-blue">覆盖 ${o.coupon_basket_pct}% 购物篮</span></div></div>
        <div class="kpi-card"><div class="kpi-label"><span>客单购物篮均额</span><span>商品主口径</span></div><div class="kpi-value">$${o.avg_basket_sales.toFixed(2)}</div><div class="kpi-sub"><span>剔除加油站与杂项交易</span></div></div>
      `;

      const ct = DATA.camp_type;
      getChart("chart-camp-type").setOption({
        tooltip: { trigger: "axis" },
        legend: { top: 0, left: "center", itemGap: 18 },
        grid: { left: 48, right: 20, top: 52, bottom: 34 },
        xAxis: { type: "category", data: ct.map(d => `${d.camp_type} (${d.camp_cnt}期)`) },
        yAxis: { type: "value", max: 90, axisLabel: { formatter: "{value}%" }, splitLine: { lineStyle: { type: "dashed", color: "#e2e8f0" } } },
        series: [
          { name: "户均核销率(%)", type: "bar", barMaxWidth: 32, data: ct.map(d => d.hh_redempt_pct), itemStyle: { color: "#2563eb", borderRadius: [4,4,0,0] }, label: { show: true, position: "top", formatter: "{c}%" } },
          { name: "占总核销比例(%)", type: "bar", barMaxWidth: 32, data: ct.map(d => d.redempt_share_pct), itemStyle: { color: "#0d9488", borderRadius: [4,4,0,0] }, label: { show: true, position: "top", formatter: "{c}%" } }
        ]
      });

      const dp = DATA.departments;
      getChart("chart-dept-matrix").setOption({
        tooltip: { formatter: (p) => { const r = p.data.raw; return `<b>${r.department}</b><br/>销售额: $${r.dept_sales_w} 万 (${r.sales_share_pct}%)<br/>直降深度: ${r.retail_disc_depth_pct}%<br/>关联购物篮: $${r.avg_attached_basket}<br/>跨部门连带: ${r.avg_attached_depts} 个`; } },
        grid: { left: 52, right: 24, top: 28, bottom: 44 },
        xAxis: { type: "value", name: "直降折扣深度(%)", nameLocation: "middle", nameGap: 26, min: 6, max: 27, splitLine: { lineStyle: { type: "dashed", color: "#e2e8f0" } } },
        yAxis: { type: "value", name: "关联篮额($)", nameGap: 12, min: 28, max: 68, splitLine: { lineStyle: { type: "dashed", color: "#e2e8f0" } } },
        series: [{
          type: "scatter",
          symbolSize: (v) => Math.max(18, Math.min(54, Math.sqrt(v[2]) * 2.6)),
          data: dp.map(r => ({ value: [r.retail_disc_depth_pct, r.avg_attached_basket, r.dept_sales_w], raw: r, itemStyle: { color: r.department === "GROCERY" ? "rgba(220,38,38,0.75)" : (r.avg_attached_basket >= 55 ? "rgba(13,148,136,0.78)" : "rgba(37,99,235,0.75)"), borderColor: "#0f172a", borderWidth: 1 } })),
          label: { show: true, position: "top", formatter: (p) => p.data.raw.department, fontSize: 10.5, color: "#0f172a" }
        }]
      });

      document.getElementById("dept-tbody").innerHTML = dp.map(r => `
        <tr>
          <td style="font-weight:700;">${r.department}</td>
          <td>${fmtNum(r.baskets)}</td>
          <td>$${r.dept_sales_w.toFixed(1)}</td>
          <td>${r.sales_share_pct.toFixed(2)}%</td>
          <td><span class="badge ${r.retail_disc_depth_pct >= 20 ? 'badge-danger' : (r.retail_disc_depth_pct >= 15 ? 'badge-amber' : 'badge-teal')}">${r.retail_disc_depth_pct.toFixed(2)}%</span></td>
          <td>$${fmtNum(r.coupon_disc_total)}</td>
          <td style="font-weight:700;color:${r.avg_attached_basket >= 55 ? 'var(--teal)' : 'var(--text)'}">$${r.avg_attached_basket.toFixed(2)}</td>
          <td>${r.avg_attached_depts.toFixed(2)}</td>
        </tr>
      `).join("");
    }

    document.querySelectorAll("#camp-pills .pill-btn").forEach(btn => btn.addEventListener("click", () => {
      currentCamp = btn.dataset.camp;
      document.querySelectorAll("#camp-pills .pill-btn").forEach(b => b.classList.toggle("active", b === btn));
      renderDiD();
    }));

    function renderDiD() {
      const s = DATA.sel_by_camp[currentCamp];
      const ratio = (s.target_pre / s.ctrl_pre).toFixed(1);
      document.getElementById("camp-badge").textContent = currentCamp === "ALL" ? "3期合并" : `Campaign ${currentCamp}`;
      document.getElementById("did-callout").innerHTML =
        `<strong>方法论核心发现（辛普森悖论与选样偏差）：</strong>TypeA 投放组活动前 56 天消费 ($${s.target_pre.toFixed(1)}) 已是未投放组 ($${s.ctrl_pre.toFixed(1)}) 的 <strong>${ratio} 倍</strong>。直接做未分层 DiD 会因均值回归呈现伪负值 (-$1.74/户)；按活动前消费分层后，<strong>中消费腰部组 ($150-$400)</strong> 仅消耗 27.9% 补贴却贡献最高增量 (+$63.7/户)，而<strong>高消费老客</strong>拿走 66.6% 补贴但增量仅 +$36.1/户。`;

      getChart("chart-sel-bias").setOption({
        tooltip: { trigger: "axis" },
        legend: { top: 0, left: "center", itemGap: 18 },
        grid: { left: 52, right: 24, top: 54, bottom: 34 },
        xAxis: { type: "category", data: ["活动前 56 天 (Pre)", "活动期 (56天等效)", "活动后 56 天 (Post)"] },
        yAxis: { type: "value", name: "户均消费($)", nameGap: 12, splitLine: { lineStyle: { type: "dashed", color: "#e2e8f0" } } },
        series: [
          { name: `TypeA 投放组 (n=${fmtNum(s.target_n)})`, type: "line", data: [s.target_pre, s.target_dur, s.target_post], itemStyle: { color: "#dc2626" }, lineStyle: { width: 2.8 }, symbolSize: 8, label: { show: true, formatter: "${c}" } },
          { name: `未投放对照组 (n=${fmtNum(s.ctrl_n)})`, type: "line", data: [s.ctrl_pre, s.ctrl_dur, s.ctrl_post], itemStyle: { color: "#2563eb" }, lineStyle: { width: 2.4, type: "dashed" }, symbolSize: 8, label: { show: true, formatter: "${c}" } }
        ]
      });

      const activeTiers = DATA.tiers.filter(t => t.tier !== "0_活动前零消费");
      getChart("chart-tier-scissors").setOption({
        tooltip: { trigger: "axis" },
        legend: { top: 0, left: "center", itemGap: 16 },
        grid: { left: 52, right: 52, top: 56, bottom: 34 },
        xAxis: { type: "category", data: activeTiers.map(t => t.tier_short) },
        yAxis: [
          { type: "value", name: "补贴占比(%)", nameGap: 12, max: 80, splitLine: { lineStyle: { type: "dashed", color: "#e2e8f0" } } },
          { type: "value", name: "DiD增量($)", nameGap: 12, max: 80, splitLine: { show: false } }
        ],
        series: [
          { name: "占总券补贴比例(%)", type: "bar", barMaxWidth: 32, data: activeTiers.map(t => t.cost_share_pct), itemStyle: { color: "#dc2626", borderRadius: [4,4,0,0] }, label: { show: true, position: "top", formatter: "{c}%" } },
          { name: "活动期分层DiD增量($)", type: "bar", yAxisIndex: 1, barMaxWidth: 32, data: activeTiers.map(t => t.did_dur), itemStyle: { color: "#0d9488", borderRadius: [4,4,0,0] }, label: { show: true, position: "top", formatter: "+${c}" } }
        ]
      });

      document.getElementById("tier-tbody").innerHTML = DATA.tiers.map(t => `
        <tr style="${t.tier.startsWith('2_') ? 'background:#f0fdfa;' : (t.tier.startsWith('3_') ? 'background:#fff7f7;' : '')}">
          <td style="font-weight:700;">${t.tier_short} ${t.tier.startsWith('2_') ? '<span class="badge badge-teal" style="margin-left:6px;">黄金扩量</span>' : (t.tier.startsWith('3_') ? '<span class="badge badge-danger" style="margin-left:6px;">补贴过载</span>' : '')}</td>
          <td>${fmtNum(t.target_n)} / ${fmtNum(t.ctrl_n)}</td>
          <td>${t.redempt_pct.toFixed(2)}%</td>
          <td style="font-weight:700;color:${t.cost_share_pct > 50 ? 'var(--danger)' : 'inherit'}">${t.cost_share_pct.toFixed(2)}%</td>
          <td>$${t.avg_coupon_cost.toFixed(2)}</td>
          <td style="font-weight:700;color:var(--primary)">+$${t.did_dur.toFixed(2)} <span style="font-size:11px;color:var(--text-muted)">(p=${t.p_dur})</span></td>
          <td style="color:var(--teal)">+$${t.did_post.toFixed(2)}</td>
          <td style="font-weight:700;">${t.sales_per_dollar.toFixed(1)}×</td>
        </tr>
      `).join("");
    }

    document.querySelectorAll("#sim-tier-pills .pill-btn").forEach(btn => btn.addEventListener("click", () => {
      currentSimTier = btn.dataset.tier;
      document.querySelectorAll("#sim-tier-pills .pill-btn").forEach(b => b.classList.toggle("active", b === btn));
      renderSimulator();
    }));
    ["s-gm", "s-ops", "s-haircut"].forEach(id => document.getElementById(id).addEventListener("input", renderSimulator));

    function renderSimulator() {
      const t = DATA.tiers.find(x => x.tier === currentSimTier);
      const gm = parseFloat(document.getElementById("s-gm").value) / 100.0;
      const ops = parseFloat(document.getElementById("s-ops").value);
      const haircut = parseFloat(document.getElementById("s-haircut").value) / 100.0;
      document.getElementById("v-gm").textContent = Math.round(gm * 100) + "%";
      document.getElementById("v-ops").textContent = "$" + ops.toFixed(1);
      document.getElementById("v-haircut").textContent = Math.round(haircut * 100) + "%";

      const totalCostPerHH = t.avg_coupon_cost + ops;
      const beSales = totalCostPerHH / gm;
      const conservativeLift = t.did_dur * haircut;
      const netProfitPerHH = conservativeLift * gm - totalCostPerHH;

      document.getElementById("sim-kpis").innerHTML = `
        <div class="kpi-card"><div class="kpi-label"><span>目标分层观测 DiD</span><span>活动期56天</span></div><div class="kpi-value">+$${t.did_dur.toFixed(2)}</div><div class="kpi-sub"><span>保守折算后 +$${conservativeLift.toFixed(2)}/户</span></div></div>
        <div class="kpi-card"><div class="kpi-label"><span>单户总投入成本</span><span>券补贴+触达</span></div><div class="kpi-value">$${totalCostPerHH.toFixed(2)}</div><div class="kpi-sub"><span>券 $${t.avg_coupon_cost.toFixed(2)} + 运营 $${ops.toFixed(1)}</span></div></div>
        <div class="kpi-card"><div class="kpi-label"><span>回本所需净增销额</span><span>Break-even</span></div><div class="kpi-value" style="color:var(--primary)">$${beSales.toFixed(2)}</div><div class="kpi-sub"><span>毛利率 ${Math.round(gm*100)}% 条件下</span></div></div>
        <div class="kpi-card"><div class="kpi-label"><span>保守单户净贡献</span><span>毛利 - 投入</span></div><div class="kpi-value" style="color:${netProfitPerHH >= 0 ? 'var(--teal)' : 'var(--danger)'}">${netProfitPerHH >= 0 ? '+' : ''}$${netProfitPerHH.toFixed(2)}</div><div class="kpi-sub"><span class="badge ${netProfitPerHH >= 0 ? 'badge-teal' : 'badge-danger'}">安全边际 ${(conservativeLift / beSales).toFixed(2)}×</span></div></div>
      `;

      const box = document.getElementById("sim-status");
      if (netProfitPerHH >= 2.0) {
        box.className = "status-box status-go";
        box.innerHTML = `<div class="status-title">GO：安全边际充足（保守增量达回本线的 ${(conservativeLift / beSales).toFixed(2)} 倍）</div><div class="status-body">即使在剔除 ${Math.round((1-haircut)*100)}% 残余选样偏差后，该客群仍能产生 +$${netProfitPerHH.toFixed(2)}/户 的正向净贡献。建议作为随机化 A/B 扩量实验的首选靶点。</div>`;
      } else if (netProfitPerHH >= 0) {
        box.className = "status-box status-warn";
        box.innerHTML = `<div class="status-title">CAUTION：微利打平，需严控补贴与触达成本</div><div class="status-body">当前保守增量 ($${conservativeLift.toFixed(2)}) 仅略高于回本线 ($${beSales.toFixed(2)})。建议收紧无门槛券面，改用满额门槛券或纯数字化零印刷触达。</div>`;
      } else {
        box.className = "status-box status-nogo";
        box.innerHTML = `<div class="status-title">NO-GO：当前假设下预计亏损 ($${netProfitPerHH.toFixed(2)}/户)</div><div class="status-body">回本需净增销额 $${beSales.toFixed(2)}/户，高于保守增量预期 ($${conservativeLift.toFixed(2)})。建议停止向该分层无差别发券，将预算转移至中消费腰部家庭。</div>`;
      }

      const costs = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
      getChart("chart-sim-be").setOption({
        tooltip: { trigger: "axis", valueFormatter: (v) => "$" + v.toFixed(1) },
        legend: { top: 0, left: "center", itemGap: 14 },
        grid: { left: 54, right: 24, top: 56, bottom: 38 },
        xAxis: { type: "category", name: "单户总投入($)", nameLocation: "middle", nameGap: 24, data: costs.map(c => "$" + c) },
        yAxis: { type: "value", name: "回本需净增($)", nameGap: 12, splitLine: { lineStyle: { type: "dashed", color: "#e2e8f0" } } },
        series: [
          { name: "毛利20%回本线", type: "line", data: costs.map(c => +(c / 0.20).toFixed(1)), itemStyle: { color: "#dc2626" }, lineStyle: { width: 2.2 } },
          { name: "毛利25%回本线", type: "line", data: costs.map(c => +(c / 0.25).toFixed(1)), itemStyle: { color: "#2563eb" }, lineStyle: { width: 2.8 } },
          { name: "毛利30%回本线", type: "line", data: costs.map(c => +(c / 0.30).toFixed(1)), itemStyle: { color: "#0d9488" }, lineStyle: { width: 2.2 } },
          { name: "当前客群保守增量", type: "line", symbol: "none", data: costs.map(() => +conservativeLift.toFixed(1)), itemStyle: { color: "#d97706" }, lineStyle: { width: 2.2, type: "dashed" } }
        ]
      });
    }

    renderOverview();
    window.addEventListener("resize", () => Object.values(charts).forEach(c => c.resize()));
  </script>
</body>
</html>
"""

out_html = OUT_DIR / "dunnhumby_promo_dashboard.html"
out_html.write_text(HTML_TEMPLATE.replace("__DASHBOARD_DATA_JSON__", data_str), encoding="utf-8")
print(f"[OK] Generated 5 PNG charts in {FIG_DIR}")
print(f"[OK] Built local single-file interactive dashboard: {out_html} ({out_html.stat().st_size:,} bytes)")
con.close()
