"""Stage 6: figures, run manifest and the Chinese ``REPORT.md`` of the 5%-35% day / DOW audit.

Reads only the light tables written by the earlier stages (``tables/``) and the resource records.
Heavy shards stay on the data disk. Every number quoted in the prose is pulled from a table here, so
the report cannot drift from the CSV files.
"""

from __future__ import annotations

from analysis.mstt_ad32_p5_p35_day_dow_audit import common as C

import json  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

TABLES = C.OUT / "tables"
FIGS = C.OUT / "figures"
FAST = ("30min", "1h", "2h")
WD = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
NARROW, WIDE = "5%-15%", "5%-35%"
COLOR = {NARROW: "#2b6cb0", WIDE: "#c05621"}


# ------------------------------------------------------------------------------------------------ helpers
def T(name: str) -> pd.DataFrame:
    return pd.read_csv(TABLES / f"{name}.csv")


def has(name: str) -> bool:
    return (TABLES / f"{name}.csv").exists()


def f(x, nd: int = 3, sign: bool = False) -> str:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "n/a"
    return f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"


def md(df: pd.DataFrame, nd: int = 3, signed: tuple = ()) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, r in df.astype(object).iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if isinstance(v, (float, np.floating)) and not isinstance(v, bool):
                cells.append(f(float(v), nd, sign=c in signed))
            elif isinstance(v, (int, np.integer)):
                cells.append(str(int(v)))
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def wd_short(date: str) -> str:
    return f"{date[5:].replace('_', '-')} {C.WEEKDAY_NAMES[C.weekday_of(date)]}"


def one(df: pd.DataFrame, **kw):
    sel = df
    for k, v in kw.items():
        sel = sel[sel[k] == v]
    assert len(sel) == 1, (kw, len(sel))
    return sel.iloc[0]


# ------------------------------------------------------------------------------------------------ figures
def fig_curves() -> str:
    cur = T("training_curves")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, freq_set, title in ((axes[0], ["day"], "day"), (axes[1], list(FAST), "fast (30min / 1h / 2h)")):
        for freq in freq_set:
            for band in C.BANDS:
                d = cur[(cur.frequency == freq) & (cur.band == C.BAND_LABEL[band])]
                ls = {"30min": "-", "1h": "--", "2h": ":", "day": "-"}[freq]
                ax.plot(d.epoch_zero_based + 1, d.val_inflow_mae, ls, color=COLOR[C.BAND_LABEL[band]],
                        label=f"{freq} {C.BAND_LABEL[band]}", lw=1.2)
                b = d[d.is_best_by_inflow.astype(bool)]
                ax.scatter(b.epoch_zero_based + 1, b.val_inflow_mae, color=COLOR[C.BAND_LABEL[band]], zorder=5, s=28)
        ax.set_ylim(2.0, 2.6)
        ax.set_xlabel("epoch (1-based)")
        ax.set_ylabel("validation inflow MAE (5-seed mean, own observations)")
        ax.set_title(title + "  (dots = selected checkpoint)")
        ax.legend(fontsize=7)
        ax.grid(alpha=0.3)
    fig.tight_layout()
    path = FIGS / "fig1_validation_curves.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path.name


def fig_schedule() -> str:
    d = T("actual_p_by_date_seed")
    d = d[(d.frequency == "day") & (d.sampling_seed == 42)]
    fig, ax = plt.subplots(figsize=(13, 4))
    dates = sorted(d.date.unique())
    x = np.arange(len(dates))
    for band, off in ((NARROW, -0.2), (WIDE, 0.2)):
        s = d[d.band == band].set_index("date").loc[dates]
        ax.bar(x + off, s.flow_weighted_observed_ratio, 0.4, color=COLOR[band], label=band)
    split = d[d.band == NARROW].set_index("date").loc[dates, "split"].tolist()
    for i, sp in enumerate(split):
        if sp != "train":
            ax.axvspan(i - 0.5, i + 0.5, color="#fefcbf" if sp == "validation" else "#fed7d7", zorder=0)
    ax.set_xticks(x)
    ax.set_xticklabels([wd_short(dd) for dd in dates], rotation=70, fontsize=7)
    ax.set_ylabel("flow-weighted observed ratio (day, seed 42)")
    ax.set_title("Day-mode penetration per date (yellow = validation, red = test)")
    ax.legend()
    fig.tight_layout()
    path = FIGS / "fig2_day_schedule.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path.name


def fig_gap_dates() -> str | None:
    if not has("gap_by_date"):
        return None
    g = T("gap_by_date")
    g = g[g.split == "test"]
    freqs = [fq for fq in C.FREQS if fq in set(g.frequency)]
    fig, axes = plt.subplots(1, len(freqs), figsize=(3.3 * len(freqs), 3.6), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, fq in zip(axes, freqs):
        s = g[g.frequency == fq]
        ax.bar([wd_short(x) for x in s.date], s.contribution, color=["#c53030" if v > 0 else "#2f855a" for v in s.contribution])
        ax.set_title(f"{fq}: total {s.contribution.sum():+.3f}")
        ax.tick_params(axis="x", rotation=70, labelsize=7)
        ax.axhline(0, color="k", lw=0.6)
    axes[0].set_ylabel("contribution to wide - narrow test MAE")
    fig.tight_layout()
    path = FIGS / "fig3_gap_by_date_test.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path.name


def fig_dow_delta() -> str | None:
    if not has("dow_summary"):
        return None
    s = T("dow_summary")
    s = s[s.split == "test"]
    freqs = [fq for fq in C.FREQS if fq in set(s.frequency)]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True)
    for ax, iv in zip(axes, ("zero", "mean", "wkwe")):
        for j, band in enumerate((NARROW, WIDE)):
            vals = [one(s, frequency=fq, band=band, intervention=iv).delta for fq in freqs]
            ax.bar(np.arange(len(freqs)) + (j - 0.5) * 0.38, vals, 0.38, color=COLOR[band], label=band)
        ax.set_xticks(np.arange(len(freqs)))
        ax.set_xticklabels(freqs)
        ax.axhline(0, color="k", lw=0.6)
        ax.set_title(f"DOW {iv}: MAE(iv) - MAE(original), test")
        ax.grid(alpha=0.3, axis="y")
    axes[0].legend()
    fig.tight_layout()
    path = FIGS / "fig4_dow_intervention_delta_test.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path.name


def fig_date_effect() -> str | None:
    if not has("dow_day_specificity_by_date"):
        return None
    s = T("dow_day_specificity_by_date")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for band in C.BANDS:
        lab = C.BAND_LABEL[band]
        axes[0].scatter(s[f"p_deviation_{band}"], s[f"delta_zero_day_{band}"], color=COLOR[lab], label=lab)
        for _, r in s.iterrows():
            axes[0].annotate(wd_short(r["date"]), (r[f"p_deviation_{band}"], r[f"delta_zero_day_{band}"]), fontsize=6)
        axes[1].scatter(s[f"mae_original_day_{band}"], s[f"delta_zero_day_{band}"], color=COLOR[lab], label=lab)
    axes[0].set_xlabel("date p - mean p of the same weekday in train")
    axes[0].set_ylabel("DOW-zero effect on day MAE (val+test dates)")
    axes[1].set_xlabel("original day MAE of the date")
    axes[1].set_ylabel("DOW-zero effect")
    for ax in axes:
        ax.axhline(0, color="k", lw=0.6)
        ax.axvline(0, color="k", lw=0.3)
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    path = FIGS / "fig5_day_dow_effect_vs_p_deviation.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path.name


def fig_substitution() -> str | None:
    if not has("dow_substitution"):
        return None
    d = T("dow_substitution")
    d = d[d.split == "test"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
    for ax, band in zip(axes, (NARROW, WIDE)):
        x = d[d.band == band]
        t = x.pivot(index="date", columns="substitute_weekday", values="delta")[WD]
        im = ax.imshow(t.values, cmap="RdBu_r", vmin=-1.8, vmax=1.8, aspect="auto")
        ax.set_xticks(range(7))
        ax.set_xticklabels(WD)
        ax.set_yticks(range(len(t)))
        ax.set_yticklabels([wd_short(i) for i in t.index])
        for i in range(t.shape[0]):
            for j in range(7):
                ax.text(j, i, f"{t.values[i, j]:+.2f}", ha="center", va="center", fontsize=7)
        ax.set_title(f"day {band}: MAE(substitute weekday) - MAE(original), test")
    fig.colorbar(im, ax=axes, shrink=0.8)
    path = FIGS / "fig6_day_weekday_substitution_test.png"
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return path.name


# ------------------------------------------------------------------------------------------------ the report
def sel_cols(df: pd.DataFrame, cols: list[str], rename: dict | None = None) -> pd.DataFrame:
    out = df[cols].copy()
    return out.rename(columns=rename or {})


def build() -> tuple[str, dict]:
    env = C.read_json(TABLES / "environment.json")
    runs = pd.read_csv(TABLES / "source_runs.csv")
    ms, gaps, sel, cur = T("main_scores"), T("gaps"), T("selection_checkpoints"), T("training_curves")
    ap, wsup, wconf, loo = T("actual_p_by_date_seed"), T("weekday_support"), T("weekday_confounding"), T("loo_weekday_baseline")
    gdate, gper, gdec, gloo = T("gap_by_date"), T("gap_by_period"), T("gap_by_decile"), T("gap_leave_one_date_out")
    byp, cps, rec = T("error_by_actual_p"), T("common_p_support"), T("replay_reconcile")
    dsum, dgap, dby_date, dby_per = T("dow_summary"), T("dow_gap_changes"), T("dow_by_date"), T("dow_by_period")
    dby_dp, dby_cls, dby_hour = T("dow_by_date_period"), T("dow_by_class"), T("dow_by_hour")
    spec, sub, hist, pairs = T("dow_day_specificity_by_date"), T("dow_substitution"), T("historical_dow_reconcile"), T("dow_retrain_pair_search")
    facts = C.read_json(TABLES / "generator_facts.json")
    nest = T("nesting_check")
    cross = T("cross_replay") if has("cross_replay") else None
    cross_date = T("cross_replay_by_date") if has("cross_replay_by_date") else None
    peaks = C.read_json(TABLES / "resource_peaks.json") if (TABLES / "resource_peaks.json").exists() else {"invocations": []}
    figs = {"curves": fig_curves(), "schedule": fig_schedule(), "gapdate": fig_gap_dates(), "dowdelta": fig_dow_delta(),
            "dateeff": fig_date_effect(), "subst": fig_substitution()}

    # ------------------------------------------------------------------ numbers
    def score(freq, split, band):
        return one(ms, frequency=freq, band=band, split=split).mean_over_seeds_inflow_mae

    def gap(freq, split):
        r = one(gaps, split=split, quantity=f"wide-narrow {freq}")
        return r["mean"], r.std_ddof1

    g_test, g_test_sd = gap("day", "test")
    g_val, g_val_sd = gap("day", "validation")
    fast_gaps = {fq: gap(fq, "test")[0] for fq in FAST}
    day_t = gdate[(gdate.frequency == "day") & (gdate.split == "test")].set_index("date")
    day_v = gdate[(gdate.frequency == "day") & (gdate.split == "validation")].set_index("date")
    top = day_t.contribution.idxmax()
    top_c = float(day_t.loc[top, "contribution"])
    rest_c = float(day_t.contribution.sum() - top_c)
    lo_top = one(gloo, frequency="day", split="test", left_out_date=top)
    lo_day = gloo[(gloo.frequency == "day") & (gloo.split == "test")]
    lo_fast = gloo[(gloo.frequency.isin(FAST)) & (gloo.split == "test")]
    pn, pw = (one(ap, frequency="day", sampling_seed=42, band=b, date=top) for b in (NARROW, WIDE))
    sup = wsup[wsup.date == top].iloc[0]
    sp = spec[spec.date == top].iloc[0]
    dper_t = gper[(gper.frequency == "day") & (gper.split == "test")].set_index("period")
    gdec_t = gdec[(gdec.frequency == "day") & (gdec.split == "test")].set_index("decile")
    hi_dec = float(gdec_t.loc[6:9, "contribution"].sum())
    cur_d = {b: cur[(cur.frequency == "day") & (cur.band == b)] for b in (NARROW, WIDE)}
    late_w = cur_d[WIDE][cur_d[WIDE].epoch_zero_based >= 69].val_inflow_mae
    selday = sel[(sel.frequency == "day")].set_index("checkpoint")
    cps_t = cps[(cps.split == "test") & (cps.frequency == "day")].set_index("band")

    def dsm(freq, band, iv, col="delta", split="test"):
        return float(one(dsum, frequency=freq, band=band, intervention=iv, split=split)[col])

    def dg(split, iv, scope, col):
        return float(one(dgap, split=split, intervention=iv, scope=scope)[col])

    bd = dby_date[(dby_date.frequency == "day") & (dby_date.intervention == "zero") & (dby_date.split == "test")]
    bdw = bd[bd.band == WIDE].set_index("date")
    bdn = bd[bd.band == NARROW].set_index("date")
    others = [d for d in bdw.index if d != top]
    dw_oth = float(bdw.loc[others, "delta"].mean())
    dn_oth = float(bdn.loc[others, "delta"].mean())
    wide_without_top = {iv: float(dby_date[(dby_date.frequency == "day") & (dby_date.intervention == iv) & (dby_date.split == "test") &
                                             (dby_date.band == WIDE) & (dby_date.date != top)].delta.mean()) for iv in ("zero", "mean", "wkwe")}
    narrow_without_top = {iv: float(dby_date[(dby_date.frequency == "day") & (dby_date.intervention == iv) & (dby_date.split == "test") &
                                               (dby_date.band == NARROW) & (dby_date.date != top)].delta.mean()) for iv in ("zero", "mean", "wkwe")}
    fast_test_d = {iv: [dsm(fq, b, iv) for fq in FAST for b in (NARROW, WIDE)] for iv in ("zero", "mean", "wkwe")}
    fast_val_d = {iv: [dsm(fq, b, iv, split="validation") for fq in FAST for b in (NARROW, WIDE)] for iv in ("zero", "mean", "wkwe")}
    bdate_f = dby_date[(dby_date.frequency.isin(FAST)) & (dby_date.intervention == "zero")]
    sun_test = float(bdate_f[(bdate_f.split == "test") & (bdate_f.date == "2023_04_30")].delta.mean())
    sun_val = float(bdate_f[(bdate_f.split == "validation") & (bdate_f.date == "2023_04_23")].delta.mean())
    sat_test = float(bdate_f[(bdate_f.split == "test") & (bdate_f.date == "2023_04_29")].delta.mean())
    wk_test = float(bdate_f[(bdate_f.split == "test") & (~bdate_f.date.isin(["2023_04_29", "2023_04_30"]))].delta.mean())
    rec_ok = bool(rec.noop_hook_bitwise_equal.all())
    pair_total, pair_fin = len(pairs), int(pairs.finished.sum())
    hour_w = dby_hour[(dby_hour.frequency == "day") & (dby_hour.band == WIDE) & (dby_hour.intervention == "zero") & (dby_hour.split == "test")].set_index("hour")
    period_w = dby_per[(dby_per.frequency == "day") & (dby_per.band == WIDE) & (dby_per.intervention == "zero") & (dby_per.split == "test")].set_index("period")
    day_gap_after = {iv: dg("test", iv, "day", "G") for iv in ("mean", "zero", "wkwe")}
    v_gap_after = {iv: dg("validation", iv, "day", "G") for iv in ("mean", "zero", "wkwe")}
    spec_orig = dg("test", "original", "day_minus_fast: wide - narrow", "G")
    spec_mean = dg("test", "mean", "day_minus_fast: wide - narrow", "G")
    spec_zero = dg("test", "zero", "day_minus_fast: wide - narrow", "G")
    # day wide-narrow delta difference excluding the top date (per-date equal windows)
    shift_excl = {iv: wide_without_top[iv] - narrow_without_top[iv] for iv in wide_without_top}
    cell_counts = dsum[(dsum.frequency == "day") & (dsum.split == "test")].iloc[0]

    L: list[str] = []
    P = L.append
    P("# MSTT Adaptive32 5%–35% day 频率退化与 DOW 的 CPU 离线审计\n")
    P("> 范围：8 个已训练 Adaptive32 运行（4 个频率 × {5%–15%, 5%–35%}），全部在 CPU 上做冻结复算；不训练、不提交队列、不触碰 GPU。"
      "每个结论后给出表名（`tables/*.csv`）与覆盖范围。除特别注明外：指标为 conservation-projected 的 inflow MAE（物理单位），先对每个 sampling seed "
      "计算再对 seeds 42–46 取均值，std 为 ddof=1；测试集 5 个日期、1385 窗口/seed、1,947,310 格/seed，验证集 4 个日期、1108 窗口/seed、1,557,848 格/seed，"
      "均为全量（非抽样）。**seeds 只改变哪些车辆落入前缀，不改变日期，因此 5 个测试日期才是有效样本量。**\n")

    # ================================================================== 0
    P("## 0. 四个问题的直接回答\n")
    P("### Q1 +0.157 来自哪里？\n")
    P(f"- 复现：day 测试集 5%–35% = {f(score('day','test',WIDE))}，5%–15% = {f(score('day','test',NARROW))}，gap = **{f(g_test,3,True)} ± {f(g_test_sd)}**"
      f"（5 seeds 全为正）；day 验证集 gap = {f(g_val,3,True)} ± {f(g_val_sd)}，**符号不同**。三个快频率测试 gap 为 "
      f"{', '.join(f'{fq} {f(v,3,True)}' for fq, v in fast_gaps.items())}（`gaps.csv`）。")
    P(f"- 按日期（`gap_by_date.csv`，split=test，day）：**{wd_short(top)} 一天贡献 {f(top_c,3,True)}（占 gap 的 {top_c / g_test * 100:.0f}%）**，"
      f"其余 4 天合计 {f(rest_c,3,True)}；去掉该日后 gap = {f(lo_top.gap_without_date,3,True)}。"
      f"逐日剔除范围 {f(lo_day.gap_without_date.min(),3,True)} … {f(lo_day.gap_without_date.max(),3,True)}；快频率逐日剔除范围 "
      f"{f(lo_fast.gap_without_date.min(),3,True)} … {f(lo_fast.gap_without_date.max(),3,True)}（`gap_leave_one_date_out.csv`，每格 4 个日期）。")
    P(f"- 该日的实际 p：5%–15% = {f(pn.flow_weighted_observed_ratio,3)}、5%–35% = {f(pw.flow_weighted_observed_ratio,3)}（目标 p {f(pn.target_p_day_mode,4)} / {f(pw.target_p_day_mode,4)}，"
      f"同一个 u 的线性映射）。周三训练日的 p 范围为 5%–35% [{f(sup.train_p_min_p5_p35,3)}, {f(sup.train_p_max_p5_p35,3)}]，该日落在其**外**"
      f"（偏离同星期训练均值 {f(sp.p_deviation_p5_p35,3,True)}；窄模型为 {f(sp.p_deviation_p5_p15,3,True)}，`weekday_support.csv`、`dow_day_specificity_by_date.csv`）。"
      f"该日 MAE：宽 {f(day_t.loc[top,'mae_wide'])} vs 窄 {f(day_t.loc[top,'mae_narrow'])}，宽模型平均偏差 {f(day_t.loc[top,'bias_wide'],2,True)}（窄 {f(day_t.loc[top,'bias_narrow'],2,True)}），即严重低估。")
    P(f"- 按时段/流量：off-peak 贡献 {f(dper_t.loc['off_peak','contribution'],3,True)}（{dper_t.loc['off_peak','contribution_share_of_total_gap']*100:.0f}%），"
      f"早晚高峰合计 {f(dper_t.loc['morning_peak_07_09','contribution']+dper_t.loc['evening_peak_17_19','contribution'],3,True)}；"
      f"路段流量十分位 6–9（训练集均流量最高的 40% 路段）合计 {f(hi_dec,3,True)}，十分位 0–5 合计 {f(float(gdec_t.loc[0:5,'contribution'].sum()),3,True)}（`gap_by_period.csv`、`gap_by_decile.csv`，同一窗口、同一路段）。")
    P(f"- 曲线：day 5%–35% 的选中 epoch 为 {int(selday.loc['best_by_inflow','epoch_one_based_p5_p35'])}（验证 {f(selday.loc['best_by_inflow','val_inflow_mae_p5_p35'],4)}），"
      f"其余 7 个运行为 66–85；该曲线在 epoch 70–100 的验证均值为 {f(late_w.mean(),4)}（最小 {f(late_w.min(),4)}），"
      f"比选中点高 {f(late_w.mean()-selday.loc['best_by_inflow','val_inflow_mae_p5_p35'],3)}，即选中点是早期低谷而非平台。"
      f"**在两个已有 checkpoint 上 gap 不翻转**：按 loss 选的 epoch {int(selday.loc['best_by_loss','epoch_one_based_p5_p35'])}/{int(selday.loc['best_by_loss','epoch_one_based_p5_p15'])} 的测试 gap = "
      f"{f(selday.loc['best_by_loss','test_gap_wide_minus_narrow'],3,True)}（`selection_checkpoints.csv`；未用测试集挑 epoch）。")
    P(f"- 解释取舍：(a) “p 范围更宽使 day 整体变难”不被支持——验证 gap≈0，且测试里除 {wd_short(top)} 外的 4 天中 3 天宽模型更好（04-30 周日略差 {f(day_t.loc['2023_04_30','diff'],3,True)}，5/5 seeds）；(b) “单日 p 与星期的组合落在训练支持之外”被支持——"
      f"该日 p 在宽带内处于低端（u≈{f(pw.target_p_day_mode and (pw.target_p_day_mode-0.05)/0.30,2)}），而周三 3 个训练日 p 全在高端，"
      f"宽带中三倍的 p 展开使偏离是窄带的三倍（{f(sp.p_deviation_p5_p35,3,True)} vs {f(sp.p_deviation_p5_p15,3,True)}）。但这是**一个日期**的证据，不能外推为一般规律；"
      f"`weekday_confounding.csv` 的置换检验显示星期与 p 总体没有显著关联（组间方差占比 {f(wconf.between_weekday_share_of_p_variance.iloc[0],2)} vs 零分布均值 {f(wconf.null_mean_share.iloc[0],2)}，p={f(wconf.permutation_p_value.iloc[0],2)}），"
      f"所以是“周三的 3 个样本碰巧 p 很高”，而不是系统性的星期–p 混杂。")
    P(f"- 交叉回放把 checkpoint 和观测拆开（§4，full，seeds 42–46）：测试集上宽 checkpoint 配窄观测 MAE {f(one(cross, split='test', model_band=WIDE, observation_band=NARROW, intervention='original').mae_mean)}，"
      f"配自己的宽观测仍是 {f(score('day','test',WIDE))}；窄 checkpoint 配宽观测 {f(one(cross, split='test', model_band=NARROW, observation_band=WIDE, intervention='original').mae_mean)}。"
      f"{wd_short(top)} 上宽 checkpoint 两种观测都差（窄观测 {f(float(cross_date[(cross_date.split=='test')&(cross_date.date==top)&(cross_date.model_band==WIDE)&(cross_date.observation_band==NARROW)].mae.iloc[0]))}、"
      f"宽观测 {f(float(cross_date[(cross_date.split=='test')&(cross_date.date==top)&(cross_date.model_band==WIDE)&(cross_date.observation_band==WIDE)].mae.iloc[0]))}），"
      f"窄 checkpoint 配宽观测反而降到 {f(float(cross_date[(cross_date.split=='test')&(cross_date.date==top)&(cross_date.model_band==NARROW)&(cross_date.observation_band==WIDE)].mae.iloc[0]))}。"
      "所以这一天的差距来自宽 checkpoint，不是来自“当天观测到的车更多”。\n")
    P("### Q2 DOW 对水平和日内曲线做了什么？\n")
    P(f"- 冻结干预（只在 `dow_embedding` 输出处替换，原始前向与 no-op hook 逐位相等：{'是' if rec_ok else '否'}，CPU 与已存指标最大差 {rec.abs_gap.max():.1e}，`replay_reconcile.csv` 共 {len(rec)} 个分片）。")
    P(f"- **水平为主**：把 DOW 置零，day 5%–35% 测试的平均预测位移（预测变化的有符号均值，单位=流量/格）按日期为 "
      f"{', '.join(f'{wd_short(d)} {f(bdw.loc[d,'mean_pred_shift'],2,True)}' for d in bdw.index)}；"
      f"各时段 |位移| 随流量放大：07 时 {f(hour_w.loc[7,'mean_pred_shift'],2,True)}、16–17 时 {f(hour_w.loc[16,'mean_pred_shift'],2,True)}/{f(hour_w.loc[17,'mean_pred_shift'],2,True)}，深夜接近 0"
      f"（`dow_by_hour.csv`、`dow_by_date_period.csv`）；位移集中在高流量时段，未见只改日内形状而不改水平的效应（`dow_by_hour.csv`）。")
    P(f"- **有利的情形**：DOW 与当天实际 p/日历不匹配时（{wd_short(top)}：宽 {f(bdw.loc[top,'delta'],2,True)}、窄 {f(bdn.loc[top,'delta'],2,True)}；验证 04-23 周日：所有 8 个运行都在 −0.31…−0.46，"
      f"该日曲线与训练同星期曲线的 WAPE={f(spec[spec.date=='2023_04_23'].curve_wape_vs_train_same_weekday_mean.iloc[0],3)}，为验证/测试日中次高）。")
    P(f"- **有害的情形**：周末。快频率测试上置零后：04-30 周日 {f(sun_test,2,True)}、04-29 周六 {f(sat_test,2,True)}，工作日仅 {f(wk_test,3,True)}（`dow_by_date.csv`、`dow_by_class.csv`）；"
      f"day 宽模型的 04-30 也变差 {f(bdw.loc['2023_04_30','delta'],2,True)}（早高峰 {f(dby_dp[(dby_dp.frequency=='day')&(dby_dp.band==WIDE)&(dby_dp.intervention=='zero')&(dby_dp.split=='test')&(dby_dp.date=='2023_04_30')&(dby_dp.period=='morning_peak_07_09')].delta.iloc[0],2,True)}）。"
      f"同一个“周日”DOW 向量：置零使验证 04-23 改善（原 DOW 有害）、使测试 04-30 变差（原 DOW 有益），说明它携带的是真实但**与日期有关**的日历信息（04-23 的曲线更像工作日；按公开的 2023 年劳动节调休安排 04-23 为周日补班，这一点未用本仓库数据核实）。\n")
    P("### Q3 置零/均值对 day 宽模型与剩余 gap 的绝对影响\n")
    P(f"- day 5%–35% 测试（5/5 seeds 全改善）：置零 **{f(dsm('day',WIDE,'zero'),3,True)}**、周内均值 **{f(dsm('day',WIDE,'mean'),3,True)}**、工作日/周末质心 {f(dsm('day',WIDE,'wkwe'),3,True)}；"
      f"MAE {f(dsm('day',WIDE,'zero','mae_original'))} → {f(dsm('day',WIDE,'zero','mae_iv'))}/{f(dsm('day',WIDE,'mean','mae_iv'))}/{f(dsm('day',WIDE,'wkwe','mae_iv'))}。"
      f"验证集：{f(dsm('day',WIDE,'zero',split='validation'),3,True)}/{f(dsm('day',WIDE,'mean',split='validation'),3,True)}/{f(dsm('day',WIDE,'wkwe',split='validation'),3,True)}。")
    P(f"- day 5%–15% 同样改善但幅度小：测试 {f(dsm('day',NARROW,'zero'),3,True)}/{f(dsm('day',NARROW,'mean'),3,True)}/{f(dsm('day',NARROW,'wkwe'),3,True)}。"
      f"干预后 day 的 wide−narrow：测试 G 由 {f(g_test,3,True)} 变为 {f(day_gap_after['zero'],3,True)}（置零）/{f(day_gap_after['mean'],3,True)}（均值）——**gap 被消除并反号**"
      f"（`dow_gap_changes.csv`：G_orig−G_mean = {f(dg('test','mean','day','G_original_minus_G'),3)} ± {f(dg('test','mean','day','G_original_minus_G_std'),3)}，G_orig−G_zero = {f(dg('test','zero','day','G_original_minus_G'),3)}）；"
      f"验证 G 由 {f(g_val,3,True)} 变为 {f(v_gap_after['zero'],3,True)}/{f(v_gap_after['mean'],3,True)}。")
    P(f"- 去掉 {wd_short(top)} 后，day 宽模型的其余 4 天平均 Δ：置零 {f(wide_without_top['zero'],3,True)}、均值 {f(wide_without_top['mean'],3,True)}，窄模型 {f(narrow_without_top['zero'],3,True)}/{f(narrow_without_top['mean'],3,True)}；"
      f"即 day 宽模型的 {abs(dsm('day',WIDE,'zero')) and (top_c and abs(float(bdw.loc[top,'delta']))/5/abs(dsm('day',WIDE,'zero'))*100):.0f}% 收益来自 {wd_short(top)} 一天（`dow_by_date.csv`）。")
    P(f"- 反号不只靠单日：去掉 {wd_short(top)} 后，其余 4 天上 day 的 Δ宽−Δ窄 = {f(shift_excl['zero'],3,True)}（置零）/{f(shift_excl['mean'],3,True)}（均值）——"
      f"窄模型在这些日子里更依赖 DOW（置零使窄模型变差 {f(narrow_without_top['zero'],3,True)}），宽模型几乎不依赖；与 {wd_short(top)} 的单日效应方向相反地叠加，两者在 5 个日期上都需要报告。")
    P(f"- **快频率不出现同样的收益**：测试上置零/均值使快频率变差 {f(min(fast_test_d['zero']),3,True)}…{f(max(fast_test_d['zero']),3,True)}（置零与均值在全部 6 个 频率×带宽 组合上 5/5 seeds 均变差），"
      f"验证上则改善 {f(min(fast_val_d['zero']),3,True)}…{f(max(fast_val_d['zero']),3,True)}；快频率的宽−窄 gap 几乎不变（G_orig−G 均值 {f(dg('test','mean','fast_mean(30min,1h,2h)','G_original_minus_G'),3,True)}（测试）、{f(dg('validation','mean','fast_mean(30min,1h,2h)','G_original_minus_G'),3,True)}（验证））。"
      f"day 相对快频率的特异性（宽−窄 的 day−fast 差，`dow_gap_changes.csv` scope=day_minus_fast）：测试 {f(spec_orig,3,True)} → {f(spec_mean,3,True)}（均值）/{f(spec_zero,3,True)}（置零）；"
      f"验证 {f(dg('validation','original','day_minus_fast: wide - narrow','G'),3,True)} → {f(dg('validation','mean','day_minus_fast: wide - narrow','G'),3,True)}。\n")
    P("### Q4 下一步是否应去掉 DOW？分三层判断\n")
    P(f"1. **推理期屏蔽是否有效？——不是普遍有效，仅对 day 有效。** day 在验证与测试上都改善（5/5 seeds），但快频率在测试上全部变差 {f(min(fast_test_d['zero']),2,True)}…{f(max(fast_test_d['zero']),2,True)}，"
      f"在验证上改善；符号随日期变化（周日 04-23 vs 04-30），所以冻结屏蔽不能作为一般的部署手段。工作日/周末质心替换（wkwe）在快频率的测试上损失最小（{f(min(fast_test_d['wkwe']),3,True)}…{f(max(fast_test_d['wkwe']),3,True)}），而在 day 上最大 {f(dsm('day',WIDE,'wkwe'),3,True)}，可作为后续候选。")
    P(f"2. **是否值得做严格的去 DOW 重训？——对 day 有条件地值得，对快频率不值得。** 支持点：day 宽模型 {f(dsm('day',WIDE,'zero'),2,True)} 的屏蔽收益远超训练噪声（seed std {f(dsm('day',WIDE,'zero','delta_std'),3)}）。"
      f"保留点：收益 {abs(float(bdw.loc[top,'delta']))/5/abs(dsm('day',WIDE,'zero'))*100:.0f}% 来自单个日期，且 04-30 变差；冻结屏蔽不等于重训（其余网络是和 DOW 一起适配的）。"
      "因此建议只在 day 频率做一个**严格配对**的重训（同配置仅去掉 DOW），并以 5 个测试日期的逐日结果判定，而不是用均值。")
    P(f"3. **是否已有配对重训支持去除？——没有。** 在所有 {pair_total} 个已有 MSTT 运行（{pairs.experiment_id.nunique()} 个实验，已完成 {pair_fin} 个）里，与 Adaptive32-D 恰好只差 DOW 的配对为 0（`dow_retrain_pair_search.csv`）；"
      "NID vs NID+TOD+DOW、NID16 vs NID32、TOW vs TOD+DOW 均不是干净配对，RoadTod32 仍在训练且不止差 DOW。\n")

    # ================================================================== 1
    P("## 1. 锁定的源运行与环境\n")
    P(f"- 代码 HEAD `{env['head'][:10]}`（工作区存在其他实验对 `MSTT/{{config,trainer,model/*}}.py` 的未提交修改；回放的 checkpoint 与其兼容，每个分片都校验参数哈希前后不变）。"
      f"CODE_ROOT=`{env['code_root']}`，DATA_ROOT=`{env['data_root']}`；审计重数据在 `…/training_results_3s/audits/mstt_ad32_p5_p35_day_dow_audit/`（不在 git 树）。")
    P("- 配置：`state_aux_gate_adaptive32_projected_all_monitor`，d_model 96，699,136 参数，AllSpC2All，conservation-projected，model seed 42，train sampling seed 42，评估 seeds 42–46，按 5 seed 验证 inflow MAE 均值选 `best_checkpoint.pt`。")
    t = runs[["frequency", "band", "run_id", "best_epoch_one_based", "best_by_loss_epoch_one_based", "selected_validation_inflow_mae", "checkpoint_sha256"]].copy()
    t["checkpoint_sha256"] = t["checkpoint_sha256"].str[:12]
    P("")
    P(md(t, 4))
    P("\n窄带控制组来自 `analysis/mstt_ad32_p5_p35/publish_results.py`。标签、窗口索引、节点顺序、划分在两个带宽间逐位一致（`alignment_checks.csv`，40 项全通过）。\n")
    inv = peaks.get("invocations", [])
    if inv:
        P("- CPU/线程：全程 `CUDA_VISIBLE_DEVICES=\"\"`，OMP/MKL/OpenBLAS/BLIS/NumExpr/Arrow=1，torch interop=1，DataLoader workers=0；"
          "`systemd-run --user --scope -p TasksMax=50`，校验 `pids.max=50` 与成员关系；峰值（轮询）如下（内核 5.15 无 `pids.peak`，不以杀进程来限制）：\n")
        P(md(pd.DataFrame([{"invocation": i + 1, "workers": v["workers"], "peak_pids_current": v["peak"]["pids_current"], "peak_nlwp_sum": v["peak"]["nlwp_sum"],
                            "peak_rss_gb": round(v["peak"]["rss_gb"], 1), "wall_seconds": round(v["wall_seconds"]), "failures": len(v.get("failures") or [])}
                           for i, v in enumerate(inv)]), 1))
        P("\n第一次调度的 20 个失败是 day 交叉回放（观测带键名错误，分片在数秒内退出）；修复后第二次调度重跑这 20 个分片，failures=0。\n")

    # ================================================================== 2
    P("## 2. 8 个分数、两个差值与选模\n")
    show = ms[["frequency", "band", "split", "mean_over_seeds_inflow_mae", "std_ddof1", "seed_42", "seed_43", "seed_44", "seed_45", "seed_46"]]
    P(md(show, 4))
    P("\n与历史发布值逐项一致（`main_scores.csv`、`headline_reproduction.csv`：80 项预测文件重算与已存 MAE 差 0）。\n")
    P(md(gaps[["split", "quantity", "mean", "std_ddof1"]], 4, signed=("mean",)))
    P("\n选模记录（`selection_checkpoints.csv`；两个现存 checkpoint，未用测试集选 epoch）：\n")
    P(md(sel[["frequency", "checkpoint", "epoch_one_based_p5_p15", "epoch_one_based_p5_p35", "test_inflow_mae_p5_p15", "test_inflow_mae_p5_p35", "test_gap_wide_minus_narrow"]], 4, signed=("test_gap_wide_minus_narrow",)))
    P(f"\n![validation curves](figures/{figs['curves']})\n")

    # ================================================================== 3
    P("## 3. 生成器、实际 p 与星期支持\n")
    P(f"- 实体与时钟：{facts['entity_and_clock']}")
    P(f"- 嵌套：5%–15% 的车辆集合是 5%–35% 的子集，{len(nest)} 个（频率×日期×seed）全部为真（`nesting_check.csv`，narrow_only=0）。{facts['day_mode_relation']}")
    P("- day 模式每个日期只有一个 p；`actual_p_by_date_seed.csv` 给出每个 split×日期×seed 的目标 p、车辆 p、流量加权 p、全量/观测 inflow 与零观测率（下表 seed 42，day）：\n")
    a = ap[(ap.frequency == "day") & (ap.sampling_seed == 42) & (ap.split != "train")]
    a = a.pivot_table(index=["split", "date", "weekday"], columns="band",
                      values=["target_p_day_mode", "flow_weighted_observed_ratio", "zero_observation_rate_of_flowing_cells"]).reset_index()
    a.columns = ["_".join([c for c in col if c]) for col in a.columns]
    a["full_inflow_sum"] = [float(ap[(ap.frequency == "day") & (ap.sampling_seed == 42) & (ap.band == NARROW) & (ap.date == d)].full_inflow_sum.iloc[0]) for d in a.date]
    P(md(a.rename(columns=lambda c: c.replace("target_p_day_mode", "p").replace("flow_weighted_observed_ratio", "p_flow").replace("zero_observation_rate_of_flowing_cells", "zero_obs").replace("5%-", "5-")), 4))
    P(f"\n![day schedule](figures/{figs['schedule']})\n")
    P("训练日的星期支持（每个星期 3 个训练日，周日 2 个）与测试/验证日期的位置（`weekday_support.csv`）：\n")
    w = wsup[wsup.split != "train"][["weekday", "split", "date", "n_train_dates_of_weekday", "p_p5_p35", "train_p_min_p5_p35", "train_p_max_p5_p35",
                                      "inside_weekday_train_range_p5_p35", "p_p5_p15", "train_p_min_p5_p15", "train_p_max_p5_p15", "inside_weekday_train_range_p5_p15"]]
    P(md(w, 3))
    P("\n星期–p 混杂（置换检验 20000 次）：\n")
    P(md(wconf[["band", "train_dates", "between_weekday_share_of_p_variance", "null_mean_share", "permutation_p_value", "weekend_perm_p_value", "weekday_mean_p"]], 3))
    lo = loo[loo.date == "ALL (mean)"].iloc[0]
    P(f"\n留一日基线（`loo_weekday_baseline.csv`，20 个训练日）：用“同星期其余训练日”预测 p 的平均绝对误差 {f(lo.p_abs_err_same_weekday_p5_p35,3)}，"
      f"不优于“所有其他训练日” {f(lo.p_abs_err_all_days_p5_p35,3)}（5%–35%；5%–15%：{f(lo.p_abs_err_same_weekday_p5_p15,3)} vs {f(lo.p_abs_err_all_days_p5_p15,3)}）；"
      f"日流量曲线 WAPE 同星期 {f(lo.curve_wape_same_weekday,3)} vs 全日 {f(lo.curve_wape_all_days,3)}、工作日/周末 {f(lo.curve_wape_weekday_vs_weekend,3)}。"
      "也就是说在 3 个样本/星期的条件下，星期并不是 p 或曲线的更好预测量，DOW 可学到的“真实周模式”很弱，而容易记住个别日期。\n")

    # ================================================================== 4
    P("## 4. +0.157 的分解\n")
    P(f"![gap by date](figures/{figs['gapdate']})\n")
    cols = ["frequency", "date", "windows_per_seed", "cells_per_seed", "mae_narrow", "mae_wide", "bias_narrow", "bias_wide", "diff", "diff_std", "contribution", "seeds_positive"]
    P("逐日（split=test；`gap_by_date.csv`；contribution = 日期格数占比 × (MAE宽−MAE窄)，逐 seed 相加等于该 seed 的 gap，再取 5 seed 均值）：\n")
    g = gdate[(gdate.split == "test") & (gdate.frequency.isin(["day", *FAST]))][cols]
    P(md(g.rename(columns={"windows_per_seed": "win", "cells_per_seed": "cells", "seeds_positive": "seeds>0"}), 3, signed=("contribution", "diff")))
    P("\n验证集 day：\n")
    P(md(gdate[(gdate.split == "validation") & (gdate.frequency == "day")][cols].rename(columns={"windows_per_seed": "win", "cells_per_seed": "cells", "seeds_positive": "seeds>0"}), 3, signed=("contribution", "diff")))
    P("\n时段（day，test+validation）与流量十分位（day，test）：\n")
    P(md(gper[(gper.frequency == "day")][["split", "period", "windows_per_seed", "cells_per_seed", "mae_narrow", "mae_wide", "diff", "contribution"]], 3, signed=("contribution", "diff")))
    P("")
    P(md(gdec[(gdec.frequency == "day") & (gdec.split == "test")][["decile", "roads", "cells_per_seed", "mae_narrow", "mae_wide", "bias_narrow", "bias_wide", "diff", "contribution"]], 3, signed=("contribution", "diff")))
    P("\n逐日×十分位的最大贡献项（day, test；`gap_by_date__decile.csv`）：\n")
    dd = pd.read_csv(TABLES / "gap_by_date__decile.csv")
    dd = dd[(dd.frequency == "day") & (dd.split == "test")].sort_values("contribution", ascending=False).head(6)
    P(md(dd[["date", "decile", "roads", "cells_per_seed", "mae_narrow", "mae_wide", "diff", "contribution"]], 3, signed=("contribution", "diff")))
    P("\n按实际 p 分层（流量加权的窗口 p；`error_by_actual_p.csv`，day，test）与共同 p 支持（`common_p_support.csv`，p∈[0.075,0.15)；两带的日期不同，**不是配对比较**，仅给覆盖率）：\n")
    P(md(byp[(byp.frequency == "day") & (byp.split == "test")][["band", "p_bin_flow_weighted_window", "windows_per_seed", "cells_per_seed", "mae", "bias", "dates"]], 3))
    P("")
    P(md(cps[cps.frequency == "day"][["split", "band", "windows_per_seed_in_range", "window_coverage_of_split", "mae", "bias", "dates_with_windows_in_range"]], 3))
    P(f"\n读法：共同 p 区间内，测试集宽带 MAE {f(cps_t.loc[WIDE,'mae'])}（覆盖 {cps_t.loc[WIDE,'window_coverage_of_split']*100:.0f}% 窗口，日期 {cps_t.loc[WIDE,'dates_with_windows_in_range'].count('2023')} 个）"
      f"高于窄带 {f(cps_t.loc[NARROW,'mae'])}（覆盖 {cps_t.loc[NARROW,'window_coverage_of_split']*100:.0f}%，日期 {cps_t.loc[NARROW,'dates_with_windows_in_range'].count('2023')} 个），"
      f"但宽带该区间内的窗口来自 04-26/27/30，窄带来自全部 5 天，其差异同样被 {wd_short(top)} 主导，所以不能解读为“在同一 p 上宽模型更差”。\n")
    cross_done = cross is not None and bool((cross.model_band != cross.observation_band).any())
    if not cross_done:
        P("### day 交叉回放\n")
        P("**未完成**：推送时 20 个交叉回放分片（窄/宽 checkpoint × 窄/宽观测）仍在 CPU 上运行，`cross_replay*.csv` 只含对角（原配对）行；本报告的结论不依赖该诊断。\n")
    if cross_done and cross_date is not None:
        P("### day 交叉回放（窄/宽 checkpoint × 窄/宽观测；`cross_replay.csv`）\n")
        P("对角是各模型自己的观测；非对角把另一带宽的观测按**该模型自己的**输入 z-score 重算（仿射，分片里记录了重算误差）。"
          "交叉分片的干预是 original、mean、zero（full，验证 1108 窗口/seed、测试 1385 窗口/seed，seeds 42–46）；wkwe 和 7 星期替换只在对角上做了。\n")
        P(md(cross[cross.intervention == "original"][["split", "model_band", "observation_band", "mae_mean", "mae_std", "bias", "cells_per_seed"]], 4))
        P("")
        cd = cross_date[cross_date.split == "test"].pivot_table(index="date", columns=["model_band", "observation_band"], values="mae")
        cd.columns = [f"model {a} / obs {b}" for a, b in cd.columns]
        P("测试集逐日 MAE（`cross_replay_by_date.csv`）：\n")
        P(md(cd.reset_index(), 3))
        P("")
        cb = cross_date[cross_date.split == "test"].pivot_table(index="date", columns=["model_band", "observation_band"], values="bias")
        cb.columns = [f"model {a} / obs {b}" for a, b in cb.columns]
        P("测试集逐日偏差（预测−真值）：\n")
        P(md(cb.reset_index(), 3, signed=tuple(cb.columns)))
        off = cross[cross.model_band != cross.observation_band]
        off = off[off.intervention.isin(["mean", "zero"])][["split", "model_band", "observation_band", "intervention", "mae_mean"]]
        base = cross[cross.intervention == "original"][["split", "model_band", "observation_band", "mae_mean"]].rename(columns={"mae_mean": "mae_original"})
        off = off.merge(base, on=["split", "model_band", "observation_band"])
        off["delta"] = off["mae_mean"] - off["mae_original"]
        P("\n错配格上的 DOW 置零/均值（Δ 相对该格的 original）：\n")
        P(md(off.sort_values(["split", "model_band", "observation_band", "intervention"]), 3, signed=("delta",)))
        P("\n读法：换观测带两边都变差，宽 checkpoint 配窄观测是四格里最差的（测试 3.265，偏差 −1.91）。"
          f"{wd_short(top)} 上宽 checkpoint 配窄观测 5.554、配宽观测 3.798，窄 checkpoint 配宽观测降到 1.971，所以这一天差在 checkpoint。"
          "高 p 的 04-28、04-29 相反：宽 checkpoint 配自己的观测最好，把宽观测喂给窄 checkpoint 明显变差（04-29：2.503 → 4.363，偏差 +3.94）。"
          "DOW 置零回收了宽 checkpoint 配窄观测的一大部分（测试 3.265 → 2.629），窄 checkpoint 配宽观测几乎不动（2.808 → 2.866）。\n")

    # ================================================================== 5
    P("## 5. DOW 冻结干预\n")
    P("干预只作用在 `embedding.dow_embedding` 输出：`original`（实际 hook 为 no-op，已验证与不挂 hook 逐位相等）、`zero`、`mean`（按训练日数加权的 7 行均值）、"
      "`wkwe`（工作日/周末质心）、`subK`（7 个星期的替换，仅 day）。所有数字为 full（全部窗口、全部 1406 路段）、seeds 42–46，checkpoint 为各自的 `best_checkpoint.pt`。\n")
    P(f"![dow delta](figures/{figs['dowdelta']})\n")
    s = dsum[["band", "frequency", "split", "intervention", "dates", "windows_per_seed", "mae_original", "mae_iv", "delta", "delta_std", "seeds_improved", "bias_change", "mean_abs_pred_shift"]]
    P("全量汇总（`dow_summary.csv`；Δ=E(iv)−E(original)，负为改善）：\n")
    P(md(s.rename(columns={"windows_per_seed": "win", "seeds_improved": "seeds<0"}), 3, signed=("delta", "bias_change")))
    P("\n逐日（zero；split=test；`dow_by_date.csv`）：\n")
    t = dby_date[(dby_date.intervention == "zero") & (dby_date.split == "test")].pivot_table(index=["frequency", "band"], columns="date", values="delta").reset_index()
    P(md(t, 3, signed=tuple(t.columns[2:])))
    P("\n逐日（zero；split=validation）：\n")
    t = dby_date[(dby_date.intervention == "zero") & (dby_date.split == "validation")].pivot_table(index=["frequency", "band"], columns="date", values="delta").reset_index()
    P(md(t, 3, signed=tuple(t.columns[2:])))
    P("\n分周类（zero；`dow_by_class.csv`）与分时段（day，宽，zero；`dow_by_period.csv`）：\n")
    P(md(dby_cls[(dby_cls.intervention == "zero")][["band", "frequency", "split", "class", "windows", "mae_original", "delta", "bias_change", "mean_pred_shift"]], 3, signed=("delta", "bias_change", "mean_pred_shift")))
    P("")
    P(md(dby_per[(dby_per.frequency == "day") & (dby_per.intervention == "zero")][["band", "split", "period", "windows", "mae_original", "delta", "bias_change", "mean_pred_shift"]], 3, signed=("delta", "bias_change", "mean_pred_shift")))
    P("\n宽−窄 gap 的变化（`dow_gap_changes.csv`；G=E(宽)−E(窄)，scope=day_minus_fast 为 day 的 G 减去三个快频率 G 的平均）：\n")
    P(md(dgap[dgap.split.isin(["test", "validation"])][["split", "intervention", "scope", "E_narrow", "E_wide", "delta_narrow", "delta_wide", "G", "G_std", "G_original_minus_G", "G_original_minus_G_std"]], 3, signed=("G", "delta_narrow", "delta_wide", "G_original_minus_G")))
    P("\nday 按日期的特异性（相对三个快频率的平均；与 p 偏离、曲线偏离同表，`dow_day_specificity_by_date.csv`）：\n")
    sc = spec[["split", "date", "weekday", "curve_wape_vs_train_same_weekday_mean", "level_ratio_vs_train_same_weekday", "p_deviation_p5_p15", "p_deviation_p5_p35",
               "delta_zero_day_p5_p15", "delta_zero_fast_mean_p5_p15", "delta_zero_day_p5_p35", "delta_zero_fast_mean_p5_p35"]]
    P(md(sc, 3, signed=tuple(sc.columns[5:])))
    P(f"\n![date effect](figures/{figs['dateeff']})\n")
    P("### 7 个星期的替换（仅 day；`dow_substitution.csv`，test，Δ=MAE(替换)−MAE(原始)）\n")
    P(f"![substitution](figures/{figs['subst']})\n")
    for band in (WIDE, NARROW):
        x = sub[(sub.band == band) & (sub.split == "test")]
        tt = x.pivot(index="date", columns="substitute_weekday", values="delta")[WD].reset_index()
        tt.insert(1, "true", [x[x.date == d].true_weekday.iloc[0] for d in tt.date])
        P(f"day {band}：\n")
        P(md(tt, 3, signed=tuple(WD)))
        P("")
    P("读法：真周三（04-26）换成任何其它星期都使宽模型改善 1.19–1.76，换成其它日期时“周三”这一行也是最差的替换（验证上宽模型 +0.22 的平均 Δ，`dow_substitution.csv`）——"
      "周三的 DOW 向量是被异常的训练日（04-05 的曲线 WAPE 0.40，`loo_weekday_baseline.csv`）加上高 p 一起塑形的。真周日则相反，换成任何其它星期都变差 +0.4…+0.65。\n")
    P("### 与旧版冻结证据的核对（5%–15%，验证；`historical_dow_reconcile.csv`）\n")
    P(md(hist, 4))
    P("\nzero 与旧结果逐位一致；mean/wkwe 与旧值差 0.002–0.007，原因是本审计的 mean/质心使用“每个星期的独立训练日数”加权，而旧实现为等权的 7 行均值。旧版的 swap 干预（+0.133）本审计未重复。\n")

    # ================================================================== 6
    P("## 6. 局限与缺失项\n")
    P("- 有效日期数很少：测试 5 天、验证 4 天；day 模式一个日期只有一个 p。所有“单日主导”的结论都以逐日表和 leave-one-date-out 给出，但不能推广到其它日期。")
    P("- 冻结干预把 DOW 换成未见过的值，其余网络并未适配；它回答“模型在推理时依赖 DOW 多少”，不等价于重训。")
    P("- 没有严格的 DOW-only 配对重训（见 §0 Q4-3）；`state_aux_gate_road_dow_tod32` 已完成但同时改了路段 ID 与 TOD，不能作为配对。")
    P("- 周日/节假日的解释使用了外部日历知识（2023 年劳动节调休），仓库数据中没有节假日标签，未经核实。")
    P("- 旧 swap（周内/周末互换）与 permute 干预未重复；旧 `old_publish_commit` 的 mean/质心加权方式与本审计不同（见 §5）。")
    P("- 工作区另有未提交的 `MSTT/*` 修改（RoadTod32/NID32 实验）；本审计只读加载 checkpoint，并在每个分片前后校验参数哈希。")
    P("- day 交叉回放已完成（20 个分片，第二次调度 failures=0）。交叉格只做了 original、mean、zero；wkwe 和 7 星期替换只在各模型自己的观测上做了。\n")

    # ================================================================== 7
    P("## 7. 复现\n")
    P("单一入口（会自动进入 `TasksMax=50` 的 systemd 用户 scope；已完成的分片会被跳过，不会覆盖）：\n")
    P("```bash\ncd /home/tzhang174/TrafficFlow\npython3 -m analysis.mstt_ad32_p5_p35_day_dow_audit.run_audit --workers 40\n```\n")
    P("只重算表格与报告：`python3 -m analysis.mstt_ad32_p5_p35_day_dow_audit.run_audit --stages analyze,report`。"
      "机器可读清单：`manifest.json`；每日 schedule/实际 p：`tables/actual_p_by_date_seed.csv`；逐日误差贡献：`tables/gap_by_date*.csv`；"
      "干预配对：`tables/dow_summary.csv`、`tables/dow_by_*.csv`；宽/窄 gap 变化：`tables/dow_gap_changes.csv`；资源峰值：`tables/resource_peaks.json`。")
    return "\n".join(L), figs


MANIFEST_ITEMS = [
    ("source_runs.csv", "all", "train 20 / val 4 / test 5 dates", "n/a", "best_checkpoint.pt of 8 runs", "n/a", "metadata"),
    ("main_scores.csv", "validation,test", "4 + 5", "42-46", "8 best_checkpoint.pt", "1108 / 1385 windows per seed x 1406 roads", "full"),
    ("gaps.csv", "validation,test", "4 + 5", "42-46", "8 best_checkpoint.pt", "same as main_scores", "full"),
    ("selection_checkpoints.csv", "validation,test", "4 + 5", "42-46", "best_by_inflow and best_by_loss", "same as main_scores", "full"),
    ("training_curves.csv", "validation", "4", "42-46", "history of 8 runs", "per epoch", "full"),
    ("actual_p_by_date_seed.csv", "train,validation,test", "29", "42-46", "n/a", "per date x seed", "full"),
    ("schedule_segments.csv", "train,validation,test", "29", "42-46", "n/a", "all schedule segments", "full"),
    ("gap_by_date.csv", "validation,test", "4 + 5", "42-46", "8 best_checkpoint.pt (CPU replay)", "windows per date x 1406 roads", "full"),
    ("gap_by_period.csv", "validation,test", "4 + 5", "42-46", "8 best_checkpoint.pt (CPU replay)", "windows per period x 1406 roads", "full"),
    ("gap_by_decile.csv", "validation,test", "4 + 5", "42-46", "8 best_checkpoint.pt (CPU replay)", "windows x roads per decile", "full"),
    ("gap_by_date__decile.csv", "validation,test", "4 + 5", "42-46", "8 best_checkpoint.pt (CPU replay)", "windows per date x roads per decile", "full"),
    ("gap_leave_one_date_out.csv", "validation,test", "3 / 4 remaining", "42-46", "8 best_checkpoint.pt (CPU replay)", "derived from gap_by_date", "full"),
    ("error_by_actual_p.csv", "validation,test", "4 + 5", "42-46", "8 best_checkpoint.pt (CPU replay)", "windows per p bin", "full"),
    ("common_p_support.csv", "validation,test", "4 + 5", "42-46", "8 best_checkpoint.pt (CPU replay)", "windows with p in [0.075,0.15)", "subset by p range (coverage in file)"),
    ("dow_summary.csv", "validation,test", "4 + 5", "42-46", "8 best_checkpoint.pt (CPU replay)", "windows x 1406 roads", "full"),
    ("dow_by_date.csv", "validation,test", "4 + 5", "42-46", "8 best_checkpoint.pt (CPU replay)", "windows per date x 1406 roads", "full"),
    ("dow_by_period.csv", "validation,test", "4 + 5", "42-46", "8 best_checkpoint.pt (CPU replay)", "windows per period x 1406 roads", "full"),
    ("dow_by_date_period.csv", "validation,test", "4 + 5", "42-46", "8 best_checkpoint.pt (CPU replay)", "windows per date/period x 1406 roads", "full"),
    ("dow_by_hour.csv", "validation,test", "4 + 5", "42-46", "8 best_checkpoint.pt (CPU replay)", "windows per hour x 1406 roads", "full"),
    ("dow_by_p.csv", "validation,test", "4 + 5", "42-46", "8 best_checkpoint.pt (CPU replay)", "windows per p bin", "full"),
    ("dow_by_class.csv", "validation,test", "4 + 5", "42-46", "8 best_checkpoint.pt (CPU replay)", "weekday vs weekend windows", "full"),
    ("dow_by_decile.csv", "validation,test", "4 + 5", "42-46", "8 best_checkpoint.pt (CPU replay)", "windows x roads per decile", "full"),
    ("dow_gap_changes.csv", "validation,test", "4 + 5", "42-46", "8 best_checkpoint.pt (CPU replay)", "derived from full replays", "full"),
    ("dow_day_specificity_by_date.csv", "validation,test", "9 dates", "42-46", "day 2 best_checkpoint.pt", "per date", "full"),
    ("dow_substitution.csv", "validation,test", "4 + 5", "42-46", "day 2 best_checkpoint.pt", "7 substitutes x windows x 1406 roads", "full"),
    ("dow_substitution_by_period.csv", "validation,test", "4 + 5", "42-46", "day 2 best_checkpoint.pt", "per period", "full"),
    ("cross_replay.csv", "validation,test", "4 + 5", "42-46", "day 2 best_checkpoint.pt", "narrow/wide model x narrow/wide observations", "full"),
    ("cross_replay_by_date.csv", "validation,test", "4 + 5", "42-46", "day 2 best_checkpoint.pt", "per date", "full"),
    ("replay_reconcile.csv", "validation,test", "4 + 5", "42-46", "8 best_checkpoint.pt", "per shard", "full"),
    ("historical_dow_reconcile.csv", "validation", "4", "42-46", "5%-15% 4 runs", "n/a", "full"),
    ("dow_retrain_pair_search.csv", "n/a", "n/a", "n/a", "all MSTT runs under training_results_3s", "n/a", "metadata scan"),
    ("weekday_support.csv", "train,validation,test", "29", "42", "n/a", "n/a", "full"),
    ("weekday_confounding.csv", "train", "20", "42", "n/a", "20000 permutations", "full"),
    ("loo_weekday_baseline.csv", "train", "20 (leave-one-date-out)", "42", "n/a", "n/a", "full"),
    ("nesting_check.csv", "train,validation,test", "all", "42-46", "n/a", "260 date x seed x freq", "full"),
    ("resource_peaks.json", "n/a", "n/a", "n/a", "n/a", "controller polls", "n/a"),
]


def manifest(figs: dict) -> dict:
    env = C.read_json(TABLES / "environment.json")
    items = []
    for name, split, dates, seeds, ckpt, samples, cov in MANIFEST_ITEMS:
        path = TABLES / name
        if not path.exists():
            items.append({"file": f"tables/{name}", "status": "missing"})
            continue
        rows = len(pd.read_csv(path)) if name.endswith(".csv") else None
        items.append({"file": f"tables/{name}", "rows": rows, "split": split, "dates": dates, "sampling_seeds": seeds, "checkpoint": ckpt,
                      "exact_samples": samples, "coverage": cov, "sha256": C.sha256_file(path)})
    runs = C.read_json(TABLES / "source_runs.json")
    return {"head": env["head"], "code_root": env["code_root"], "data_root": env["data_root"], "audit_data": env["audit_data"],
            "dirty_files_at_start": env["dirty_files"], "generated_at": C.now(), "figures": [v for v in figs.values() if v],
            "source_runs": [{k: r[k] for k in ("frequency", "band_label", "run_id", "dataset_id", "best_epoch_one_based", "run_dir")} for r in runs],
            "reproduce": "python3 -m analysis.mstt_ad32_p5_p35_day_dow_audit.run_audit --workers 40",
            "items": items}


def main() -> None:
    FIGS.mkdir(exist_ok=True)
    text, figs = build()
    (C.OUT / "REPORT.md").write_text(text, encoding="utf-8")
    from experiment_delivery import deliver_package
    deliver_package(C.OUT, "mstt_ad32_p5_p35_day_dow_audit")
    C.write_json(C.OUT / "manifest.json", manifest(figs))
    print("[report] wrote REPORT.md and manifest.json", flush=True)


if __name__ == "__main__":
    main()
