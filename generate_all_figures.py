"""
Generates main figures (Figures 1-6) and supplementary figures (Figs. B.1-B.2)
from Panel_Dataset.xlsx.

Repository: https://github.com/wahiduzzamansrijon/beyond-aggregate-gdp-replication
"""

import argparse
import json
import urllib.request
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore")

SEED = 42

PHYS_NL = [
    "spei12_drought_sev",
    "spei12_wet_sev",
    "cru_tmp",
    "cru_tmp_sq",
    "cyc_land_wind_100",
    "eq_land_ln_energy_sh",
]
EMDAT_4 = [
    "dis_drought_pct_w99",
    "dis_flood_pct_w99",
    "dis_storm_pct_w99",
    "dis_quake_pct_w99",
]
SECTORS_8 = [
    "g_GDP_pc", "g_agri_pc", "g_cereal_yield", "g_crop_prod",
    "g_food_prod", "g_mfg_pc", "g_services_pc", "g_non_mfg_ind_pc",
]
CORE_5 = ["g_GDP_pc", "g_agri_pc", "g_cereal_yield", "g_crop_prod", "g_food_prod"]
EXTREME_8_ISOS = ["COG", "COD", "MLI", "GNB", "MAR", "SLE", "LBN", "ZWE"]

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial"],
    "font.size": 9.3,
    "axes.titlesize": 10.3,
    "axes.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})


# Estimation helpers

def winsorize_series(s, p_low=0.01, p_high=0.99):
    lo, hi = s.quantile(p_low), s.quantile(p_high)
    return s.clip(lower=lo, upper=hi)


def fe_ols_ci(data, y_col, x_cols, target_cols=None, fe_cols=("iso3", "fe_inc_yr"), dk_lag=3):
    if target_cols is None:
        target_cols = list(x_cols)
    req = list(dict.fromkeys([y_col, "iso3", "year"] + list(fe_cols) + list(x_cols)))
    sub = data[req].dropna().copy()
    n = len(sub)
    y = sub[y_col].to_numpy(float)
    X_all = sub[x_cols].to_numpy(float)
    D = np.hstack([pd.get_dummies(sub[c], drop_first=False, dtype=float).to_numpy() for c in fe_cols])

    cl_c, cl_u = pd.factorize(sub["iso3"])
    G = len(cl_u)
    C_mat = np.zeros((n, G))
    C_mat[np.arange(n), cl_c] = 1.0

    yrs = np.sort(sub["year"].unique())
    T_len = len(yrs)
    Y_mat = np.zeros((n, T_len))
    Y_mat[np.arange(n), sub["year"].map({v: i for i, v in enumerate(yrs)}).to_numpy()] = 1.0

    # Absorb fixed effects via SVD projection
    U_d, s_d, _ = np.linalg.svd(D, full_matrices=False)
    Q_d = U_d[:, s_d > max(D.shape) * np.finfo(float).eps * s_d[0]]
    y_d = y - Q_d @ (Q_d.T @ y)
    X_d = X_all - Q_d @ (Q_d.T @ X_all)

    out = {}
    for j, col in enumerate(x_cols):
        if col not in target_cols:
            continue
        xk = X_d[:, j]
        oth = [m for m in range(len(x_cols)) if m != j]
        if oth:
            Xo = X_d[:, oth]
            Uo, so, _ = np.linalg.svd(Xo, full_matrices=False)
            Qo = Uo[:, so > max(Xo.shape) * np.finfo(float).eps * so[0]]
            xt = xk - Qo @ (Qo.T @ xk)
            ut = y_d - Qo @ (Qo.T @ y_d)
            Keff = Q_d.shape[1] + Qo.shape[1] + 1
        else:
            xt, ut = xk, y_d
            Keff = Q_d.shape[1] + 1

        denom = float(np.dot(xt, xt))
        beta = float(np.dot(xt, ut) / denom)
        uh = ut - beta * xt

        c_cr1 = (G / (G - 1.0)) * ((n - 1.0) / (n - Keff))
        se_cr1 = float(np.sqrt(max(c_cr1 * np.sum((C_mat.T @ (xt * uh)) ** 2), 1e-24)) / denom)
        p_cr1 = float(2.0 * stats.t.sf(abs(beta / se_cr1), df=G - 1))
        tc_cr1 = stats.t.ppf(0.975, df=G - 1)

        ht = Y_mat.T @ (xt * uh)
        om = float(np.dot(ht, ht)) + sum(
            2.0 * (1.0 - lg / (dk_lag + 1.0)) * float(np.dot(ht[lg:], ht[:-lg]))
            for lg in range(1, min(dk_lag, T_len - 1) + 1)
        )
        c_dk = (T_len / (T_len - 1.0)) * ((n - 1.0) / (n - Keff))
        se_dk = float(np.sqrt(c_dk * max(om, 1e-24)) / denom)
        p_dk = float(2.0 * stats.t.sf(abs(beta / se_dk), df=T_len - 1))
        tc_dk = stats.t.ppf(0.975, df=T_len - 1)

        out[col] = {
            "beta": beta, "se_cr1": se_cr1, "p_cr1": p_cr1,
            "lo_cr1": beta - tc_cr1 * se_cr1, "hi_cr1": beta + tc_cr1 * se_cr1,
            "se_dk": se_dk, "p_dk": p_dk,
            "lo_dk": beta - tc_dk * se_dk, "hi_dk": beta + tc_dk * se_dk,
        }
    return out


def fe_ols_vcov(data, y_col, x_cols, fe_cols=("iso3", "fe_inc_yr")):
    req = list(dict.fromkeys([y_col, "iso3"] + list(fe_cols) + list(x_cols)))
    sub = data[req].dropna().copy()
    n = len(sub)
    y = sub[y_col].to_numpy(float)
    X = sub[x_cols].to_numpy(float)
    D = np.hstack([pd.get_dummies(sub[c], drop_first=False, dtype=float).to_numpy() for c in fe_cols])

    U, s, _ = np.linalg.svd(D, full_matrices=False)
    Q = U[:, s > max(D.shape) * np.finfo(float).eps * s[0]]
    yt = y - Q @ (Q.T @ y)
    Xt = X - Q @ (Q.T @ X)

    XtX_inv = np.linalg.inv(Xt.T @ Xt)
    beta = XtX_inv @ (Xt.T @ yt)
    u = yt - Xt @ beta

    cl_c, cl_u = pd.factorize(sub["iso3"])
    G = len(cl_u)
    meat = sum(
        np.outer(Xt[cl_c == g].T @ u[cl_c == g], Xt[cl_c == g].T @ u[cl_c == g])
        for g in range(G)
    )
    vcov = (G / (G - 1.0)) * ((n - 1.0) / (n - Q.shape[1] - X.shape[1])) * (XtX_inv @ meat @ XtX_inv)
    return dict(zip(x_cols, beta)), pd.DataFrame(vcov, index=x_cols, columns=x_cols), G


def tz_lp_curve(data, lp_prefix, lag_g, main_shk, others):
    d = data.sort_values(["iso3", "year"]).copy()
    gb = d.groupby("iso3")
    d["lag_g"] = gb[lag_g].shift(1)
    pre_c = [f"{main_shk}_l1", f"{main_shk}_l2"]
    d[pre_c[0]] = gb[main_shk].shift(1)
    d[pre_c[1]] = gb[main_shk].shift(2)

    fwd_c = [f"{main_shk}_f{k}" for k in range(1, 6)]
    for k, fc in enumerate(fwd_c, 1):
        d[fc] = gb[main_shk].shift(-k)

    dep_c = [f"{lp_prefix}_h{h}" for h in range(6)]
    req = ["iso3", "year", "fe_inc_yr", main_shk, "lag_g"] + others + pre_c + fwd_c + dep_c
    bal = d.dropna(subset=req).copy()

    rows = []
    for h in range(6):
        x_use = [main_shk, "lag_g"] + others + pre_c + [f"{main_shk}_f{k}" for k in range(1, h + 1)]
        r = fe_ols_ci(bal, f"{lp_prefix}_h{h}", x_use, target_cols=[main_shk], dk_lag=max(3, h + 1))[main_shk]
        r["h"] = h
        rows.append(r)
    return pd.DataFrame(rows)


def fetch_wdi_ans_subaccounts(isos, start_yr=1995, end_yr=2021):
    codes = {
        "NY.GNS.ICTR.GN.ZS": "gns_pct_gni",
        "NY.ADJ.DKAP.GN.ZS": "cfc_pct_gni",
        "NY.ADJ.AEDU.GN.ZS": "edu_pct_gni",
    }
    iso_str = ";".join(sorted(isos))
    frames = []
    for ind, col_nm in codes.items():
        url = (
            f"https://api.worldbank.org/v2/country/{iso_str}/indicator/{ind}"
            f"?date={start_yr}:{end_yr}&format=json&per_page=10000"
        )
        with urllib.request.urlopen(url, timeout=30) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        rows = [
            {"iso3": it["countryiso3code"], "year": int(it["date"]), col_nm: it["value"]}
            for it in (payload[1] or [])
        ]
        frames.append(pd.DataFrame(rows))

    out = frames[0]
    for f in frames[1:]:
        out = out.merge(f, on=["iso3", "year"], how="outer")
    out = out.sort_values(["iso3", "year"]).reset_index(drop=True)
    for c, dc in [("gns_pct_gni", "d_gns_pct_gni"), ("cfc_pct_gni", "d_cfc_pct_gni"), ("edu_pct_gni", "d_edu_pct_gni")]:
        out[dc] = out.groupby("iso3")[c].diff()
    return out


# Plotting functions

def plot_figure_1(df, out_dir):
    yr_agg = df.groupby("year").agg(
        spei_mean=("spei12_drought_sev", "mean"),
        tmp_z=("cru_tmp_z", "mean"),
        cyc_cnt=("cyc_land_wind_100", lambda s: (s > 0).sum()),
        eq_cnt=("eq_land_cnt_m60_sh", lambda s: (s > 0).sum()),
    ).reset_index()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 4.7))
    ax1.bar(yr_agg["year"], yr_agg["spei_mean"], color="#D9724B", alpha=0.88, width=0.68, label="SPEI-12 Drought Severity (Mean)")
    ax1.set_ylabel("Mean SPEI-12 Drought Severity (≤ −1.5)", color="#9E3B1B", fontweight="bold")
    ax1.set_xlabel("Year")
    ax1.set_title("(A) Exogenous Hydro-Climatic Anomalies (1995–2024)")
    ax1.grid(axis="y", ls=":", alpha=0.45)

    ax1b = ax1.twinx()
    ax1b.spines["top"].set_visible(False)
    ax1b.plot(yr_agg["year"], yr_agg["tmp_z"], color="#1B365D", marker="o", ms=4.2, lw=1.8, label="CRU v4.10 Temp. Anomaly (z-score)")
    ax1b.set_ylabel("CRU Temp. Anomaly vs. 1961–90 (SD)", color="#1B365D", fontweight="bold")
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1b.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=8.1, frameon=True, facecolor="white")

    ax2.plot(yr_agg["year"], yr_agg["cyc_cnt"], color="#1D6F72", marker="s", ms=4.5, lw=1.8, label="IBTrACS Landfall Cyclones (Countries/Yr)")
    ax2.plot(yr_agg["year"], yr_agg["eq_cnt"], color="#6A3D9A", marker="^", ms=5.0, lw=1.8, label="USGS Onshore Shallow M ≥ 6.0 (Countries/Yr)")
    ax2.fill_between(yr_agg["year"], yr_agg["eq_cnt"], color="#6A3D9A", alpha=0.10)
    ax2.set_ylim(0, 31)
    ax2.set_xlabel("Year")
    ax2.set_ylabel("Affected Sample Countries per Year", fontweight="bold")
    ax2.set_title("(B) Exogenous Cyclone & Seismic Country-Years (98 Economies)")
    ax2.legend(loc="upper left", fontsize=8.1, frameon=True, facecolor="white")
    ax2.grid(axis="y", ls=":", alpha=0.45)

    plt.tight_layout()
    plt.savefig(out_dir / "Figure_1.png", dpi=300)
    plt.close()


def plot_figure_2(df, out_dir):
    labels_8 = ["Aggregate GDP", "Agriculture VA", "Cereal Yield", "Crop Prod.", "Food Prod.", "Manufacturing VA", "Services VA", "Non-Mfg Ind."]
    res_phys = {y: fe_ols_ci(df, y, PHYS_NL, target_cols=["spei12_drought_sev", "cyc_land_wind_100"]) for y in SECTORS_8}
    res_em = {y: fe_ols_ci(df, y, EMDAT_4, target_cols=["dis_storm_pct_w99", "dis_flood_pct_w99"]) for y in SECTORS_8}

    fig, axes = plt.subplots(2, 2, figsize=(13.8, 9.2))
    yp = np.arange(len(SECTORS_8))[::-1]

    # Panel A: SPEI-12 drought
    ax = axes[0, 0]
    ax.axhspan(6.5, 7.5, color="#FFF3CD", alpha=0.55)
    ax.axhspan(2.5, 6.5, color="#E8F5E9", alpha=0.55)
    ax.axvline(0, color="#333", ls="--", lw=1)
    for i, y in enumerate(SECTORS_8):
        r = res_phys[y]["spei12_drought_sev"]
        ax.errorbar(r["beta"] * 100, yp[i], xerr=[[(r["beta"] - r["lo_cr1"]) * 100], [(r["hi_cr1"] - r["beta"]) * 100]],
                    fmt="o", color="#B84A27", capsize=3.5, elinewidth=1.7, ms=5.8)
        ax.text(r["beta"] * 100, yp[i] + 0.19, f"{r['beta']*100:+.2f}", ha="center", fontsize=8.0, color="#8C2F12", fontweight="bold")
    ax.set_yticks(yp)
    ax.set_yticklabels(labels_8)
    ax.set_xlabel("pp Growth per +1 Unit SPEI-12 (95% CR1 CI)")
    ax.set_title("(A) Exogenous SPEI-12 Drought: Acute Food Loss vs. Null GDP")
    ax.grid(axis="x", ls=":", alpha=0.45)

    # Panel B: Quadratic temperature relative to 13C
    ax = axes[0, 1]
    t_grid = np.linspace(5, 30, 100)
    t0 = 13.0
    ax.axhline(0, color="#333", ls="--", lw=1)
    for y, lbl, col, ls in [
        ("g_agri_pc", "Agriculture VA (Turn=13.2°C)", "#1B7837", "-"),
        ("g_food_prod", "Food Prod. (Turn=12.8°C)", "#D95F02", "--"),
        ("g_GDP_pc", "Aggregate GDP (Flat)", "#1D3557", ":"),
    ]:
        bm, V, G = fe_ols_vcov(df, y, PHYS_NL)
        b1, b2 = bm["cru_tmp"], bm["cru_tmp_sq"]
        v11 = V.loc["cru_tmp", "cru_tmp"]
        v22 = V.loc["cru_tmp_sq", "cru_tmp_sq"]
        v12 = V.loc["cru_tmp", "cru_tmp_sq"]
        d1, d2 = t_grid - t0, t_grid ** 2 - t0 ** 2
        eff = (b1 * d1 + b2 * d2) * 100
        se = np.sqrt(np.maximum(d1 ** 2 * v11 + d2 ** 2 * v22 + 2 * d1 * d2 * v12, 1e-24)) * 100
        tc = stats.t.ppf(0.975, df=G - 1)
        ax.plot(t_grid, eff, color=col, ls=ls, lw=2.2, label=lbl)
        ax.fill_between(t_grid, eff - tc * se, eff + tc * se, color=col, alpha=0.14)
    ax.set_xlabel("Annual Mean Temperature (°C, Relative to 13°C Reference)")
    ax.set_ylabel("Growth Effect vs. 13°C (pp, 95% CR1 CI)")
    ax.set_title("(B) Nonlinear Heat Masking (CRU Temp + Temp²)")
    ax.legend(loc="lower left", fontsize=8.0, frameon=True, facecolor="white")
    ax.grid(ls=":", alpha=0.45)

    # Panel C: IBTrACS wind DK vs CR1
    ax = axes[1, 0]
    ax.axhspan(6.5, 7.5, color="#FFF3CD", alpha=0.55)
    ax.axhspan(2.5, 6.5, color="#E8F5E9", alpha=0.55)
    ax.axvline(0, color="#333", ls="--", lw=1)
    for i, y in enumerate(SECTORS_8):
        r = res_phys[y]["cyc_land_wind_100"]
        ax.errorbar(r["beta"] * 100, yp[i] + 0.14, xerr=[[(r["beta"] - r["lo_dk"]) * 100], [(r["hi_dk"] - r["beta"]) * 100]],
                    fmt="s", color="#1D6F72", capsize=3, elinewidth=1.5, ms=5.0, label="95% DK CI" if i == 0 else None)
        ax.errorbar(r["beta"] * 100, yp[i] - 0.14, xerr=[[(r["beta"] - r["lo_cr1"]) * 100], [(r["hi_cr1"] - r["beta"]) * 100]],
                    fmt="o", color="#102A43", capsize=3, elinewidth=1.5, ms=5.0, label="95% CR1 CI" if i == 0 else None)
    ax.set_yticks(yp)
    ax.set_yticklabels(labels_8)
    ax.set_xlabel("pp Growth per +100 kt Landfall Wind")
    ax.set_title("(C) IBTrACS Cyclone Wind: DK vs. CR1 Inference Precision")
    ax.legend(loc="lower left", fontsize=8.0, frameon=True, facecolor="white")
    ax.grid(axis="x", ls=":", alpha=0.45)

    # Panel D: EM-DAT storms & floods
    ax = axes[1, 1]
    ax.axvline(0, color="#333", ls="--", lw=1)
    for i, y in enumerate(SECTORS_8):
        rs, rf = res_em[y]["dis_storm_pct_w99"], res_em[y]["dis_flood_pct_w99"]
        ax.errorbar(rs["beta"] * 100, yp[i] + 0.14, xerr=[[(rs["beta"] - rs["lo_cr1"]) * 100], [(rs["hi_cr1"] - rs["beta"]) * 100]],
                    fmt="o", color="#2B4C7E", capsize=3, elinewidth=1.5, ms=5.0, label="EM-DAT Storm (+1% Pop)" if i == 0 else None)
        ax.errorbar(rf["beta"] * 100, yp[i] - 0.14, xerr=[[(rf["beta"] - rf["lo_cr1"]) * 100], [(rf["hi_cr1"] - rf["beta"]) * 100]],
                    fmt="s", color="#2A9D8F", capsize=3, elinewidth=1.5, ms=5.0, label="EM-DAT Flood (+1% Pop)" if i == 0 else None)
    ax.set_yticks(yp)
    ax.set_yticklabels(labels_8)
    ax.set_xlabel("pp Growth per +1% Population Affected (95% CR1 CI)")
    ax.set_title("(D) Complementary Non-Biological EM-DAT Storms & Floods")
    ax.legend(loc="lower left", fontsize=8.0, frameon=True, facecolor="white")
    ax.grid(axis="x", ls=":", alpha=0.45)

    plt.tight_layout()
    plt.savefig(out_dir / "Figure_2.png", dpi=300)
    plt.close()


def plot_figure_3(df, out_dir, has_wdi_sub=False):
    tiers = ["LIC", "LMC", "UMC", "HIC"]
    sub_sh = df.dropna(subset=["L1_agri_share_gdp", "L1_agri_empl_share"])
    gdp_sh = [sub_sh[sub_sh["wb_income_hist"] == t]["L1_agri_share_gdp"].mean() for t in tiers]
    emp_sh = [sub_sh[sub_sh["wb_income_hist"] == t]["L1_agri_empl_share"].mean() for t in tiers]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.2))
    x = np.arange(len(tiers))
    w = 0.36
    ax1.bar(x - w / 2, gdp_sh, width=w, color="#5C6F82", label="Agricultural Share of GDP (%)")
    ax1.bar(x + w / 2, emp_sh, width=w, color="#2D7D5F", label="Agricultural Share of Employment (%)")
    for i in range(len(tiers)):
        ax1.text(x[i] - w / 2, gdp_sh[i] + 1.0, f"{gdp_sh[i]:.1f}%", ha="center", fontsize=8.3, fontweight="bold", color="#3A4A5A")
        ax1.text(x[i] + w / 2, emp_sh[i] + 1.0, f"{emp_sh[i]:.1f}%", ha="center", fontsize=8.3, fontweight="bold", color="#1E5A43")
        ax1.text(
            x[i], max(gdp_sh[i], emp_sh[i]) + 6.5, f"{emp_sh[i]/gdp_sh[i]:.2f}×",
            ha="center", fontsize=8.5, fontweight="bold", color="#8C2F12",
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#8C2F12", lw=0.9),
        )
    ax1.set_xticks(x)
    ax1.set_xticklabels(tiers, fontweight="bold")
    ax1.set_ylim(0, 75)
    ax1.set_ylabel("Mean Sector Share (% of Total, 1995–2024)")
    ax1.set_title("(A) Employment-to-GDP Exposure Ratio: Employment vs. GDP Weight")
    ax1.legend(loc="upper right", fontsize=8.3, frameon=True, facecolor="white")
    ax1.grid(axis="y", ls=":", alpha=0.45)

    # Panel B: 1-SD 95% CR1 intervals on winsorized ANS components
    if has_wdi_sub:
        comp_list = [
            ("d_ans_pct_gni", "Δ Total ANS (% GNI)", 1.0),
            ("d_gns_pct_gni", "Δ Gross Nat. Savings", 1.0),
            ("d_cfc_pct_gni", "Δ Fixed Cap. Deprec. (CFC)", 1.0),
            ("d_natres_depl_gni", "Δ Resource Depletion", 1.0),
            ("d_edu_pct_gni", "Δ Education Outlay", 1.0),
            ("g_anni_pc", "Δln ANNI pc (%)", 100.0),
        ]
    else:
        comp_list = [
            ("d_ans_pct_gni", "Δ Total ANS (% GNI)", 1.0),
            ("d_ans_expm_pct_gni", "Δ ANS excl. PM2.5", 1.0),
            ("d_natres_depl_gni", "Δ Resource Depletion", 1.0),
            ("g_anni_pc", "Δln ANNI pc (%)", 100.0),
        ]

    sd_sp = df["spei12_drought_sev"].std()
    sd_cy = df["cyc_land_wind_100"].std()
    yp = np.arange(len(comp_list))[::-1]
    ax2.axvline(0, color="#333", ls="--", lw=1)
    for i, (col_c, lbl_c, sc) in enumerate(comp_list):
        tmp = df.copy()
        tmp[f"{col_c}_w"] = winsorize_series(tmp[col_c], 0.01, 0.99)
        res = fe_ols_ci(tmp, f"{col_c}_w", PHYS_NL, target_cols=["spei12_drought_sev", "cyc_land_wind_100"])
        rs, rc = res["spei12_drought_sev"], res["cyc_land_wind_100"]
        ax2.errorbar(
            rs["beta"] * sd_sp * sc, yp[i] + 0.13,
            xerr=[[(rs["beta"] - rs["lo_cr1"]) * sd_sp * sc], [(rs["hi_cr1"] - rs["beta"]) * sd_sp * sc]],
            fmt="o", color="#C8552B", capsize=3.2, elinewidth=1.7, ms=5.6,
            label="SPEI-12 Drought (1-SD)" if i == 0 else None,
        )
        ax2.errorbar(
            rc["beta"] * sd_cy * sc, yp[i] - 0.13,
            xerr=[[(rc["beta"] - rc["lo_cr1"]) * sd_cy * sc], [(rc["hi_cr1"] - rc["beta"]) * sd_cy * sc]],
            fmt="s", color="#1D6F72", capsize=3.2, elinewidth=1.7, ms=5.4,
            label="IBTrACS Wind (1-SD)" if i == 0 else None,
        )
    ax2.set_yticks(yp)
    ax2.set_yticklabels([c[1] for c in comp_list])
    ax2.set_xlabel("1-SD Shock Effect (pp GNI / %, 95% CR1 Confidence Interval)")
    ax2.set_title("(B) Common-Sample Genuine Savings Blind Spot (p1/p99 Win.)")
    ax2.legend(loc="upper right", fontsize=8.1, frameon=True, facecolor="white")
    ax2.grid(axis="x", ls=":", alpha=0.45)

    plt.tight_layout()
    plt.savefig(out_dir / "Figure_3.png", dpi=300)
    plt.close()


def plot_figure_4(df, out_dir):
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.8))
    hs = np.arange(6)
    oth_sp = ["spei12_wet_sev", "cru_tmp", "cru_tmp_sq", "cyc_land_wind_100", "eq_land_ln_energy_sh"]
    oth_cy = ["spei12_drought_sev", "spei12_wet_sev", "cru_tmp", "cru_tmp_sq", "eq_land_ln_energy_sh"]

    # Panel A: SPEI-12 drought
    ax = axes[0, 0]
    ax.axhline(0, color="#333", ls="--", lw=1)
    for pref, lg, lbl, col, mk, ls in [
        ("lp_crop", "g_crop_prod", "Crop Prod. (95% CR1 CI)", "#C8552B", "o", "-"),
        ("lp_agri", "g_agri_pc", "Agriculture VA", "#E69F00", "s", "-."),
        ("lp_GDP", "g_GDP_pc", "Aggregate GDP (Null)", "#1B365D", "^", "--"),
    ]:
        c = tz_lp_curve(df, pref, lg, "spei12_drought_sev", oth_sp)
        ax.plot(hs, c["beta"] * 100, color=col, marker=mk, ls=ls, lw=2.0, label=lbl)
        ax.fill_between(hs, c["lo_cr1"] * 100, c["hi_cr1"] * 100, color=col, alpha=0.14)
    ax.set_xticks(hs)
    ax.set_xticklabels([f"h={h}" for h in hs])
    ax.set_ylabel("Cumulative Log Output Change (%)")
    ax.set_title("(A) SPEI-12 Drought (Pre-Lags t−1, t−2): Transient Contraction")
    ax.legend(loc="lower right", fontsize=8.0, frameon=True, facecolor="white")
    ax.grid(ls=":", alpha=0.45)

    # Panel B: IBTrACS wind
    ax = axes[0, 1]
    ax.axhline(0, color="#333", ls="--", lw=1)
    c_g = tz_lp_curve(df, "lp_GDP", "g_GDP_pc", "cyc_land_wind_100", oth_cy)
    c_c = tz_lp_curve(df, "lp_crop", "g_crop_prod", "cyc_land_wind_100", oth_cy)
    ax.plot(hs, c_g["beta"] * 100, color="#1D6F72", marker="s", ls="--", lw=1.8, label="Agg. GDP — 95% DK CI (p=0.047 at h=5)")
    ax.fill_between(hs, c_g["lo_dk"] * 100, c_g["hi_dk"] * 100, color="#1D6F72", alpha=0.22)
    ax.plot(hs, c_g["beta"] * 100, color="#102A43", marker="o", ls="--", lw=1.8, label="Agg. GDP — 95% CR1 CI (WCB p=0.323 at h=5)")
    ax.fill_between(hs, c_g["lo_cr1"] * 100, c_g["hi_cr1"] * 100, color="#102A43", alpha=0.12)
    ax.plot(hs, c_c["beta"] * 100, color="#D95F02", marker="^", ls=":", lw=2.0, label="Crop Prod. — 95% CR1 CI")
    ax.fill_between(hs, c_c["lo_cr1"] * 100, c_c["hi_cr1"] * 100, color="#D95F02", alpha=0.14)
    ax.set_xticks(hs)
    ax.set_xticklabels([f"h={h}" for h in hs])
    ax.set_title("(B) IBTrACS Wind (+100 kt): Negative Path, Imprecise by h=5 under WCB")
    ax.legend(loc="lower left", fontsize=7.9, frameon=True, facecolor="white")
    ax.grid(ls=":", alpha=0.45)

    # Panel C: EM-DAT storms
    ax = axes[1, 0]
    ax.axhline(0, color="#333", ls="--", lw=1)
    oth_st = ["dis_drought_pct_w99", "dis_flood_pct_w99", "dis_quake_pct_w99"]
    for pref, lg, lbl, col, mk, ls in [
        ("lp_agri", "g_agri_pc", "Agriculture VA (95% CR1 CI)", "#1B365D", "o", "-"),
        ("lp_food", "g_food_prod", "Food Prod. Index", "#1D8A7B", "s", "-."),
    ]:
        c = tz_lp_curve(df, pref, lg, "dis_storm_pct_w99", oth_st)
        ax.plot(hs, c["beta"] * 100, color=col, marker=mk, ls=ls, lw=2.0, label=lbl)
        ax.fill_between(hs, c["lo_cr1"] * 100, c["hi_cr1"] * 100, color=col, alpha=0.15)
    ax.set_xticks(hs)
    ax.set_xticklabels([f"h={h}" for h in hs])
    ax.set_xlabel("Horizon After Shock (Years)")
    ax.set_ylabel("Cumulative Log Output Change (%)")
    ax.set_title("(C) EM-DAT Storms (+1% Pop): Multi-Harvest Agricultural Contraction")
    ax.legend(loc="lower right", fontsize=8.0, frameon=True, facecolor="white")
    ax.grid(ls=":", alpha=0.45)

    # Panel D: EM-DAT flood non-mfg vs quake mfg
    ax = axes[1, 1]
    ax.axhline(0, color="#333", ls="--", lw=1)
    c_fl = tz_lp_curve(df, "lp_nonmfg", "g_non_mfg_ind_pc", "dis_flood_pct_w99", ["dis_drought_pct_w99", "dis_storm_pct_w99", "dis_quake_pct_w99"])
    c_qk = tz_lp_curve(df, "lp_mfg", "g_mfg_pc", "dis_quake_pct_w99", ["dis_drought_pct_w99", "dis_flood_pct_w99", "dis_storm_pct_w99"])
    ax.plot(hs, c_fl["beta"] * 100, color="#1D8A7B", marker="s", ls="-", lw=2.0, label="EM-DAT Flood → Non-Mfg (WCB p=0.015 at h=5)")
    ax.fill_between(hs, c_fl["lo_cr1"] * 100, c_fl["hi_cr1"] * 100, color="#1D8A7B", alpha=0.18)
    ax.plot(hs, c_qk["beta"] * 100, color="#6A3D9A", marker="D", ls="-.", lw=2.0, label="EM-DAT Quake → Mfg (WCB p=0.111 at h=1)")
    ax.fill_between(hs, c_qk["lo_cr1"] * 100, c_qk["hi_cr1"] * 100, color="#6A3D9A", alpha=0.13)
    ax.set_xticks(hs)
    ax.set_xticklabels([f"h={h}" for h in hs])
    ax.set_xlabel("Horizon After Shock (Years)")
    ax.set_title("(D) Industrial Divergence: Post-Flood Expansion vs. Tail Quake Dip")
    ax.legend(loc="upper left", fontsize=7.9, frameon=True, facecolor="white")
    ax.grid(ls=":", alpha=0.45)

    plt.tight_layout()
    plt.savefig(out_dir / "Figure_4.png", dpi=300)
    plt.close()


def plot_figure_5(df, out_dir):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.4))

    steps = [
        ("v1 98-Country Geo W\n(All EM-DAT, Year FE)", ["v1_dis_pct_win99", "v1_W_dis_pct"], "v1_W_dis_pct", ("iso3", "year"), "#C8552B"),
        ("v1 98-Country Geo W\n(All EM-DAT, Lag Inc×Yr)", ["v1_dis_pct_win99", "v1_W_dis_pct"], "v1_W_dis_pct", ("iso3", "fe_inc_yr"), "#D95F02"),
        ("98-Country Geo W\n(Non-Bio, Lag Inc×Yr)", ["dis_nat_pct_w99", "W98geo_dis_nat_pct_w99"], "W98geo_dis_nat_pct_w99", ("iso3", "fe_inc_yr"), "#E67E22"),
        ("World Geo W (217 ptrs)\n(Non-Bio, Lag Inc×Yr)", ["dis_nat_pct_w99", "WgeoW_dis_nat_pct_w99"], "WgeoW_dis_nat_pct_w99", ("iso3", "fe_inc_yr"), "#1D8A7B"),
        ("Init. 1995–99 Trade W\n(Non-Bio, Lag Inc×Yr)", ["dis_nat_pct_w99", "WtrPre_dis_nat_pct_w99"], "WtrPre_dis_nat_pct_w99", ("iso3", "fe_inc_yr"), "#1B365D"),
    ]
    yp = np.arange(len(steps))[::-1]
    ax1.axvline(0, color="#333", ls="--", lw=1)
    for i, (lbl, xc, tgt, fes, col) in enumerate(steps):
        r = fe_ols_ci(df, "g_mfg_pc", xc, target_cols=[tgt], fe_cols=fes)[tgt]
        ax1.errorbar(r["beta"] * 100, yp[i], xerr=[[(r["beta"] - r["lo_cr1"]) * 100], [(r["hi_cr1"] - r["beta"]) * 100]],
                     fmt="o", color=col, capsize=3.5, elinewidth=1.8, ms=6.0)
        ax1.text(r["beta"] * 100, yp[i] + 0.18, f"{r['beta']*100:+.2f} pp (DK p={r['p_dk']:.3f})", ha="center", fontsize=7.9, color=col, fontweight="bold")
    ax1.set_yticks(yp)
    ax1.set_yticklabels([s[0] for s in steps], fontsize=8.3)
    ax1.set_xlabel("Manufacturing Growth Spillover (pp per +1% Partner Pop, 95% CR1 CI)")
    ax1.set_title("(A) 5-Step Spillover Anatomy: Bio Removal & Global Weighting")
    ax1.grid(axis="x", ls=":", alpha=0.45)

    # Panel B: 1-SD foreign trade shocks at t vs t-1
    g = df.groupby("iso3")
    pairs_b = [
        ("SPEI-12 Trade W → GDP", "g_GDP_pc", "WtrPre_spei12_drought_sev"),
        ("SPEI-12 Trade W → Mfg", "g_mfg_pc", "WtrPre_spei12_drought_sev"),
        ("IBTrACS Trade W → GDP", "g_GDP_pc", "WtrInit_cyc_land_wind_100"),
        ("IBTrACS Trade W → Mfg", "g_mfg_pc", "WtrInit_cyc_land_wind_100"),
        ("USGS Trade W → GDP", "g_GDP_pc", "WtrInit_eq_land_ln_energy_sh"),
        ("USGS Trade W → Mfg", "g_mfg_pc", "WtrInit_eq_land_ln_energy_sh"),
    ]
    yb = np.arange(len(pairs_b))[::-1]
    ax2.axvline(0, color="#333", ls="--", lw=1)
    for i, (lbl, y_v, w_v) in enumerate(pairs_b):
        tmp = df.copy()
        tmp[f"L1_{w_v}"] = g[w_v].shift(1)
        sd_w = tmp[w_v].std()
        res = fe_ols_ci(tmp, y_v, PHYS_NL + [w_v, f"L1_{w_v}"], target_cols=[w_v, f"L1_{w_v}"])
        r0, r1 = res[w_v], res[f"L1_{w_v}"]
        ax2.errorbar(
            r0["beta"] * sd_w * 100, yb[i] + 0.13,
            xerr=[[(r0["beta"] - r0["lo_cr1"]) * sd_w * 100], [(r0["hi_cr1"] - r0["beta"]) * sd_w * 100]],
            fmt="s", color="#1B365D", capsize=3.2, elinewidth=1.6, ms=5.3,
            label="Contemporaneous (t)" if i == 0 else None,
        )
        ax2.errorbar(
            r1["beta"] * sd_w * 100, yb[i] - 0.13,
            xerr=[[(r1["beta"] - r1["lo_cr1"]) * sd_w * 100], [(r1["hi_cr1"] - r1["beta"]) * sd_w * 100]],
            fmt="o", color="#C8552B", capsize=3.2, elinewidth=1.6, ms=5.3,
            label="Lagged (t − 1)" if i == 0 else None,
        )
    ax2.set_yticks(yb)
    ax2.set_yticklabels([p[0] for p in pairs_b], fontsize=8.3)
    ax2.set_xlabel("Standardized 1-SD Foreign Trade-Weighted Shock (pp, 95% CR1 CI)")
    ax2.set_title("(B) Physical Trade Spillovers: Broad Annual Null at t and t − 1")
    ax2.legend(loc="lower left", fontsize=8.1, frameon=True, facecolor="white")
    ax2.grid(axis="x", ls=":", alpha=0.45)

    plt.tight_layout()
    plt.savefig(out_dir / "Figure_5.png", dpi=300)
    plt.close()


def plot_figure_6(df, out_dir):
    isos = sorted(df["iso3"].unique())
    loco_specs = [
        ("SPEI-12\n→ Agri VA", "g_agri_pc", "spei12_drought_sev", PHYS_NL, 100.0, "#B84A27"),
        ("SPEI-12\n→ Crop Prod.", "g_crop_prod", "spei12_drought_sev", PHYS_NL, 100.0, "#D95F02"),
        ("SPEI-12\n→ Cereal Yield", "g_cereal_yield", "spei12_drought_sev", PHYS_NL, 100.0, "#E69F00"),
        ("Temp²\n→ Agri VA (×10)", "g_agri_pc", "cru_tmp_sq", PHYS_NL, 1000.0, "#1B7837"),
        ("Temp²\n→ Food Prod. (×10)", "g_food_prod", "cru_tmp_sq", PHYS_NL, 1000.0, "#2B4C7E"),
        ("EM-DAT Flood\n→ Non-Mfg", "g_non_mfg_ind_pc", "dis_flood_pct_w99", EMDAT_4, 100.0, "#1D8A7B"),
    ]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.5))
    ax1.axhline(0, color="#333", ls="--", lw=1)
    rng = np.random.default_rng(SEED)
    for idx, (lbl, y_v, shk, x_c, sc, col) in enumerate(loco_specs):
        bs, ps = [], []
        for iso in isos:
            r = fe_ols_ci(df[df["iso3"] != iso], y_v, x_c, target_cols=[shk])[shk]
            bs.append(r["beta"] * sc)
            ps.append(r["p_cr1"])
        bs, ps = np.asarray(bs), np.asarray(ps)
        jitter = rng.uniform(-0.14, 0.14, size=len(bs))
        ax1.scatter(idx + jitter, bs, color=col, alpha=0.40, s=18, edgecolors="none")
        ax1.plot([idx, idx], [bs.min(), bs.max()], color=col, lw=2.0)
        ax1.scatter([idx], [bs.mean()], color="white", edgecolor=col, s=55, lw=1.8, zorder=5)
        pass_pct = 100.0 * np.mean(ps < 0.05)
        y_txt = bs.min() - 0.17 if bs.mean() < 0 else bs.max() + 0.10
        ax1.text(idx, y_txt, f"{bs.mean():+.2f}\n{pass_pct:.0f}% p<.05", ha="center", fontsize=7.6, color=col, fontweight="bold")
    ax1.set_xticks(range(len(loco_specs)))
    ax1.set_xticklabels([s[0] for s in loco_specs], fontsize=8.0)
    ax1.set_ylabel("LOCO Point Estimate (pp; Temp² ×10)")
    ax1.set_title("(A) 98-Drop Leave-One-Country-Out Stability (CR1)")
    ax1.grid(axis="y", ls=":", alpha=0.45)

    # Panel B: Robustness across specifications
    lbls_5 = ["Aggregate GDP\n(Null)", "Agriculture VA", "Cereal Yield", "Crop Prod.", "Food Prod."]
    yp = np.arange(len(CORE_5))[::-1]
    ax2.axvline(0, color="#333", ls="--", lw=1)
    specs_b = [
        ("Baseline (Raw)", df, False, "#1B365D", "o", +0.21),
        ("Winsorized (p1/p99)", df, True, "#1D8A7B", "s", +0.07),
        ("Excl. 8 Extreme Economies", df[~df["iso3"].isin(EXTREME_8_ISOS)], False, "#D95F02", "^", -0.07),
        ("Pre-COVID (1995–2019)", df[df["year"] <= 2019], False, "#7B3294", "D", -0.21),
    ]
    for slbl, sdf, do_win, col, mk, off in specs_b:
        for i, y in enumerate(CORE_5):
            tmp = sdf.copy()
            if do_win:
                tmp[y] = winsorize_series(tmp[y], 0.01, 0.99)
            r = fe_ols_ci(tmp, y, PHYS_NL, target_cols=["spei12_drought_sev"])["spei12_drought_sev"]
            ax2.errorbar(
                r["beta"] * 100, yp[i] + off,
                xerr=[[(r["beta"] - r["lo_cr1"]) * 100], [(r["hi_cr1"] - r["beta"]) * 100]],
                fmt=mk, color=col, capsize=3.0, elinewidth=1.5, ms=5.0,
                label=slbl if i == 0 else None,
            )
    ax2.set_yticks(yp)
    ax2.set_yticklabels(lbls_5)
    ax2.set_xlabel("SPEI-12 Drought Effect (pp Growth, 95% CR1 CI)")
    ax2.set_title("(B) Robustness: Winsorization, Conflict Exclusions & Pre-COVID")
    ax2.legend(loc="lower left", fontsize=7.9, frameon=True, facecolor="white")
    ax2.grid(axis="x", ls=":", alpha=0.45)

    plt.tight_layout()
    plt.savefig(out_dir / "Figure_6.png", dpi=300)
    plt.close()


def plot_fig_b1(df, out_dir):
    sub = df.dropna(subset=["L5_INFR_z_obs", "L5_ln_GDP_pc"]).copy()
    sub["u_c"] = sub["L5_INFR_z_obs"] - sub["L5_INFR_z_obs"].mean()
    sub["g_c"] = sub["L5_ln_GDP_pc"] - sub["L5_ln_GDP_pc"].mean()

    specs = [
        ("USGS Seismic → Mfg", "g_mfg_pc", "eq_land_ln_energy_sh", PHYS_NL, 100.0),
        ("EM-DAT Quake → Mfg (÷3)", "g_mfg_pc", "dis_quake_pct_w99", EMDAT_4, 100.0 / 3.0),
        ("SPEI-12 Drought → Agri", "g_agri_pc", "spei12_drought_sev", PHYS_NL, 100.0),
        ("SPEI-12 Drought → Food", "g_food_prod", "spei12_drought_sev", PHYS_NL, 100.0),
    ]
    fig, ax = plt.subplots(figsize=(9.2, 4.8))
    yp = np.arange(len(specs))[::-1]
    ax.axvline(0, color="#333", ls="--", lw=1)
    for i, (lbl, y_v, shk, bx, sc) in enumerate(specs):
        tmp = sub.copy()
        tmp["s_u"] = tmp[shk] * tmp["u_c"]
        tmp["s_g"] = tmp[shk] * tmp["g_c"]
        res = fe_ols_ci(tmp, y_v, bx + ["u_c", "g_c", "s_u", "s_g"], target_cols=["s_u", "s_g"])
        ru, rg = res["s_u"], res["s_g"]
        ax.errorbar(
            ru["beta"] * sc, yp[i] + 0.14,
            xerr=[[(ru["beta"] - ru["lo_cr1"]) * sc], [(ru["hi_cr1"] - ru["beta"]) * sc]],
            fmt="o", color="#1D6F72", capsize=3.5, elinewidth=1.8, ms=6.0,
            label="Shock × Basic Utilities (t−5)" if i == 0 else None,
        )
        ax.errorbar(
            rg["beta"] * sc, yp[i] - 0.14,
            xerr=[[(rg["beta"] - rg["lo_cr1"]) * sc], [(rg["hi_cr1"] - rg["beta"]) * sc]],
            fmt="s", color="#B84A27", capsize=3.5, elinewidth=1.8, ms=5.8,
            label="Shock × ln(GDP pc) (t−5)" if i == 0 else None,
        )
    ax.set_yticks(yp)
    ax.set_yticklabels([s[0] for s in specs])
    ax.set_xlabel("Interaction Slope (pp, 95% CR1 CI; Joint Horse-Race)")
    ax.set_title("Fig. B.1: Basic Household Utilities vs. Income Horse-Race (r = 0.84)")
    ax.legend(loc="lower right", fontsize=8.3, frameon=True, facecolor="white")
    ax.grid(axis="x", ls=":", alpha=0.45)

    plt.tight_layout()
    plt.savefig(out_dir / "Fig_B1.png", dpi=300)
    plt.close()


def plot_fig_b2(df, out_dir):
    g = df.groupby("iso3")
    d = df.copy()
    for c in ["spei12_drought_sev", "cru_tmp", "cru_tmp_sq", "cyc_land_wind_100"]:
        d[f"F1_{c}"] = g[c].shift(-1)
        d[f"F2_{c}"] = g[c].shift(-2)

    s_t0, s_t1, s_t2 = [], [], []
    for y in CORE_5:
        r1 = fe_ols_ci(d, y, PHYS_NL + ["F1_spei12_drought_sev", "F1_cru_tmp", "F1_cru_tmp_sq", "F1_cyc_land_wind_100"], target_cols=["F1_spei12_drought_sev"])
        r2 = fe_ols_ci(d, y, PHYS_NL + ["F2_spei12_drought_sev", "F2_cru_tmp", "F2_cru_tmp_sq", "F2_cyc_land_wind_100"], target_cols=["spei12_drought_sev", "F2_spei12_drought_sev"])
        s_t0.append(r2["spei12_drought_sev"])
        s_t1.append(r1["F1_spei12_drought_sev"])
        s_t2.append(r2["F2_spei12_drought_sev"])

    c_tmp = df.groupby("iso3")["cru_tmp"].agg(mean_tmp="mean", sd_tmp="std").reset_index()
    db = df.merge(c_tmp[["iso3", "mean_tmp"]], on="iso3", how="left")
    bin_defs = [
        ("tmp_lt13", "Cool (<13°C)", db["mean_tmp"] < 13.0),
        ("tmp_13_20", "Temperate (13–20°C)", (db["mean_tmp"] >= 13.0) & (db["mean_tmp"] < 20.0)),
        ("tmp_20_25", "Subtropical (20–25°C)", (db["mean_tmp"] >= 20.0) & (db["mean_tmp"] < 25.0)),
        ("tmp_gt25", "Tropical (≥25°C)", db["mean_tmp"] >= 25.0),
    ]
    bcols, bn, bsd = [], {}, {}
    for cb, lb, msk in bin_defs:
        db[cb] = np.where(msk, db["cru_tmp"], 0.0)
        bcols.append(cb)
        isos_b = db.loc[msk, "iso3"].unique()
        bn[cb] = len(isos_b)
        bsd[cb] = float(c_tmp[c_tmp["iso3"].isin(isos_b)]["sd_tmp"].median())

    b10 = {
        y: fe_ols_ci(db, y, ["spei12_drought_sev", "spei12_wet_sev"] + bcols + ["cyc_land_wind_100", "eq_land_ln_energy_sh"], target_cols=bcols)
        for y in ["g_GDP_pc", "g_crop_prod", "g_food_prod"]
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.7))
    out_lbls = ["Aggregate GDP", "Agriculture VA", "Cereal Yield", "Crop Prod.", "Food Prod."]
    yp = np.arange(len(CORE_5))[::-1]
    ax1.axvline(0, color="#333", ls="--", lw=1)
    for arr, off, col, mk, lg in [
        (s_t0, +0.20, "#B84A27", "o", "Actual Drought (t)"),
        (s_t1,  0.00, "#8C9BA5", "s", "Rolling Overlap Lead (t + 1)"),
        (s_t2, -0.20, "#1D6F72", "D", "Non-Overlapping Placebo (t + 2)"),
    ]:
        for i, r in enumerate(arr):
            ax1.errorbar(
                r["beta"] * 100, yp[i] + off,
                xerr=[[(r["beta"] - r["lo_cr1"]) * 100], [(r["hi_cr1"] - r["beta"]) * 100]],
                fmt=mk, color=col, elinewidth=1.7, capsize=3.2, ms=5.6,
                label=lg if i == 0 else None,
            )
    ax1.set_yticks(yp)
    ax1.set_yticklabels(out_lbls)
    ax1.set_ylim(-0.65, 4.65)
    ax1.set_xlabel("Growth Response per +1 Unit SPEI-12 (pp, 95% CR1 CI)")
    ax1.set_title("(A) Identification Check: Actual (t) vs. Rolling (t+1) & Non-Overlap (t+2)", pad=10)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.48, -0.15), ncol=2, fontsize=8.1, frameon=True, facecolor="white")
    ax1.grid(axis="x", ls=":", alpha=0.5)

    xb = np.arange(len(bin_defs))
    ax2.axhline(0, color="#333", ls="--", lw=1)
    for oc, nm, col, off, mk in [
        ("g_GDP_pc", "Aggregate GDP (Flat)", "#1D3557", -0.17, "^"),
        ("g_crop_prod", "Crop Production", "#D95F02", 0.00, "s"),
        ("g_food_prod", "Food Production", "#1B7837", +0.17, "o"),
    ]:
        for i, cb in enumerate(bcols):
            r = b10[oc][cb]
            ax2.errorbar(
                xb[i] + off, r["beta"] * 100,
                yerr=[[(r["beta"] - r["lo_cr1"]) * 100], [(r["hi_cr1"] - r["beta"]) * 100]],
                fmt=mk, color=col, elinewidth=1.8, capsize=3.5, ms=5.8,
                label=nm if i == 0 else None,
            )
    ax2.set_xticks(xb)
    ax2.set_xticklabels([f"{lb}\n(N={bn[cb]}, SD={bsd[cb]:.2f}°C)" for cb, lb, _ in bin_defs], fontsize=7.9)
    ax2.set_ylabel("Marginal +1°C Warming Effect (pp, 95% CR1 CI)")
    ax2.set_title("(B) Unrestricted Climate-Regime +1°C Slopes (No Parabola Imposed)", pad=10)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.50, -0.15), ncol=3, fontsize=8.1, frameon=True, facecolor="white")
    ax2.grid(axis="y", ls=":", alpha=0.5)

    plt.tight_layout()
    plt.savefig(out_dir / "Fig_B2.png", dpi=300)
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Generate manuscript and appendix figures.")
    parser.add_argument("--data", default="Panel_Dataset.xlsx", help="Path to panel workbook")
    parser.add_argument("--out", default="figures", help="Output directory for PNG files")
    parser.add_argument("--fetch-wdi", action="store_true", help="Fetch WDI ANS sub-accounts for Figure 3B")
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    xls = pd.ExcelFile(args.data)
    panel_sheet = "Master_Panel" if "Master_Panel" in xls.sheet_names else "Master_Panel_v3"
    df = pd.read_excel(xls, sheet_name=panel_sheet).sort_values(["iso3", "year"]).reset_index(drop=True)
    wdf = pd.read_excel(xls, sheet_name="W_Trade_Geo_98xWorld")

    df["fe_inc_yr"] = pd.Series(
        np.where(df["L1_wb_income_hist"].notna(), df["L1_wb_income_hist"].astype(str) + "_" + df["year"].astype(str), np.nan),
        index=df.index,
    )
    df["cru_tmp_sq"] = df["cru_tmp"] ** 2
    df["L5_ln_GDP_pc"] = df.groupby("iso3")["ln_GDP_pc"].shift(5)

    # 98-country non-biological inverse-distance spatial lag (Figure 5A)
    isos98 = sorted(df["iso3"].unique())
    w98 = wdf[wdf["iso3_o"].isin(isos98) & wdf["iso3_d"].isin(isos98) & (wdf["iso3_o"] != wdf["iso3_d"])].copy()
    w98["inv_d"] = 1.0 / w98["distw_harmonic"]
    w98["w98_geo"] = w98["inv_d"] / w98.groupby("iso3_o")["inv_d"].transform("sum")
    W98_mat = w98.pivot(index="iso3_o", columns="iso3_d", values="w98_geo").reindex(index=isos98, columns=isos98).fillna(0.0)
    piv_dis = df.pivot(index="year", columns="iso3", values="dis_nat_pct_w99").reindex(columns=isos98).fillna(0.0)
    W98_long = (piv_dis @ W98_mat.T).reset_index().melt(id_vars="year", var_name="iso3", value_name="W98geo_dis_nat_pct_w99")
    df = df.merge(W98_long, on=["iso3", "year"], how="left")

    has_wdi_sub = False
    if args.fetch_wdi:
        try:
            wdi_sub = fetch_wdi_ans_subaccounts(isos98, 1995, 2021)
            df = df.merge(wdi_sub, on=["iso3", "year"], how="left")
            has_wdi_sub = True
        except Exception as exc:
            print(f"Warning: WDI fetch failed ({exc}); using workbook series only.")

    plot_figure_1(df, out_dir)
    plot_figure_2(df, out_dir)
    plot_figure_3(df, out_dir, has_wdi_sub=has_wdi_sub)
    plot_figure_4(df, out_dir)
    plot_figure_5(df, out_dir)
    plot_figure_6(df, out_dir)
    plot_fig_b1(df, out_dir)
    plot_fig_b2(df, out_dir)

    print(f"Saved figures to {out_dir.resolve()}")


if __name__ == "__main__":
    main()
