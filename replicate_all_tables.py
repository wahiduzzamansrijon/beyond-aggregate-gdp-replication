"""
Replicates main tables (Tables 2-10) and supplementary tables (Tables B.1-B.11)
from Panel_Dataset.xlsx.

Repository: https://github.com/wahiduzzamansrijon/beyond-aggregate-gdp-replication
"""

import argparse
import json
import urllib.request
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore")

SEED = 42
B_WCB_DEFAULT = 999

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
SECTORS_5 = ["g_GDP_pc", "g_agri_pc", "g_mfg_pc", "g_services_pc", "g_non_mfg_ind_pc"]
BIO_3 = ["g_cereal_yield", "g_crop_prod", "g_food_prod"]
CORE_8 = SECTORS_5 + BIO_3
CORE_5 = ["g_GDP_pc", "g_agri_pc", "g_cereal_yield", "g_crop_prod", "g_food_prod"]
EXTREME_8_ISOS = ["COG", "COD", "MLI", "GNB", "MAR", "SLE", "LBN", "ZWE"]


# Estimation helpers

def bh_fdr(pvals):
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    order = np.argsort(p)
    ranked = p[order]
    q = np.empty(m, dtype=float)
    prev = 1.0
    for i in range(m - 1, -1, -1):
        val = min(prev, ranked[i] * m / (i + 1.0))
        q[i] = val
        prev = val
    out = np.empty(m, dtype=float)
    out[order] = q
    return out


def winsorize_series(s, p_low=0.01, p_high=0.99):
    lo, hi = s.quantile(p_low), s.quantile(p_high)
    return s.clip(lower=lo, upper=hi)


def fe_ols_wcb(
    data,
    y_col,
    x_cols,
    target_cols=None,
    fe_cols=("iso3", "fe_inc_yr"),
    cluster_col="iso3",
    time_col="year",
    dk_lag=3,
    B=B_WCB_DEFAULT,
    seed=SEED,
    add_country_trends=False,
):
    """Fixed-effects OLS via SVD projection with DK, CR1, and restricted Rademacher WCB inference."""
    if target_cols is None:
        target_cols = list(x_cols)
    all_x = list(x_cols)
    req = list(dict.fromkeys([y_col, cluster_col, time_col] + list(fe_cols) + all_x))
    sub = data[req].dropna().copy()
    n = len(sub)
    if n < 40:
        return []

    y = sub[y_col].to_numpy(dtype=float)
    X_all = sub[all_x].to_numpy(dtype=float)

    fe_blocks = [pd.get_dummies(sub[c], drop_first=False, dtype=float).to_numpy() for c in fe_cols]
    if add_country_trends:
        t_norm = (sub[time_col].to_numpy(dtype=float) - sub[time_col].mean()) / 10.0
        iso_dum = pd.get_dummies(sub[cluster_col], drop_first=False, dtype=float).to_numpy()
        fe_blocks.append(iso_dum * t_norm[:, None])
    D = np.hstack(fe_blocks)

    cl_codes, cl_u = pd.factorize(sub[cluster_col])
    G = len(cl_u)
    C_mat = np.zeros((n, G), dtype=float)
    C_mat[np.arange(n), cl_codes] = 1.0

    yr_vals = np.sort(sub[time_col].unique())
    T_len = len(yr_vals)
    Y_mat = np.zeros((n, T_len), dtype=float)
    Y_mat[np.arange(n), sub[time_col].map({v: i for i, v in enumerate(yr_vals)}).to_numpy()] = 1.0

    # Absorb fixed effects via SVD projection
    U_d, s_d, _ = np.linalg.svd(D, full_matrices=False)
    Q_d = U_d[:, s_d > max(D.shape) * np.finfo(float).eps * s_d[0]]
    y_d = y - Q_d @ (Q_d.T @ y)
    X_d = X_all - Q_d @ (Q_d.T @ X_all)

    results = []
    for j, col in enumerate(all_x):
        if col not in target_cols:
            continue
        rng = np.random.default_rng(seed)
        x_k = X_d[:, j]
        oth = [m for m in range(len(all_x)) if m != j]
        if oth:
            X_o = X_d[:, oth]
            U_o, s_o, _ = np.linalg.svd(X_o, full_matrices=False)
            Q_o = U_o[:, s_o > max(X_o.shape) * np.finfo(float).eps * s_o[0]]
            Q = np.hstack([Q_d, Q_o])
            xt = x_k - Q_o @ (Q_o.T @ x_k)
            ut = y_d - Q_o @ (Q_o.T @ y_d)
        else:
            Q = Q_d
            xt, ut = x_k, y_d
        K_eff = Q.shape[1] + 1

        denom = float(np.dot(xt, xt))
        if denom < 1e-12:
            continue

        beta = float(np.dot(xt, ut) / denom)
        uh = ut - beta * xt

        c_cr1 = (G / (G - 1.0)) * ((n - 1.0) / (n - K_eff))
        se_cr1 = float(np.sqrt(max(c_cr1 * np.sum((C_mat.T @ (xt * uh)) ** 2), 1e-24)) / denom)
        t_cr1 = beta / se_cr1
        p_cr1 = float(2.0 * stats.t.sf(abs(t_cr1), df=G - 1))
        tc_cr1 = stats.t.ppf(0.975, df=G - 1)

        ht = Y_mat.T @ (xt * uh)
        om = float(np.dot(ht, ht)) + sum(
            2.0 * (1.0 - lg / (dk_lag + 1.0)) * float(np.dot(ht[lg:], ht[:-lg]))
            for lg in range(1, min(dk_lag, T_len - 1) + 1)
        )
        c_dk = (T_len / (T_len - 1.0)) * ((n - 1.0) / (n - K_eff))
        se_dk = float(np.sqrt(c_dk * max(om, 1e-24)) / denom)
        p_dk = float(2.0 * stats.t.sf(abs(beta / se_dk), df=T_len - 1))

        if B > 0:
            W = rng.choice([-1.0, 1.0], size=(G, B))
            E = W[cl_codes, :] * ut[:, None]
            ME = E - Q @ (Q.T @ E)
            bb = (xt @ ME) / denom
            Rb = ME - np.outer(xt, bb)
            sb = np.sqrt(np.maximum(c_cr1 * np.sum((C_mat.T @ (xt[:, None] * Rb)) ** 2, axis=0), 1e-24)) / denom
            p_wcb = float(np.mean(np.abs(bb / sb) >= abs(t_cr1)))
        else:
            p_wcb = np.nan

        results.append({
            "outcome": y_col,
            "shock": col,
            "n_obs": n,
            "n_countries": G,
            "beta": beta,
            "se_dk": se_dk,
            "p_dk": p_dk,
            "se_cr1": se_cr1,
            "p_cr1": p_cr1,
            "ci_cr1_low": beta - tc_cr1 * se_cr1,
            "ci_cr1_high": beta + tc_cr1 * se_cr1,
            "p_wcb": p_wcb,
        })
    return results


def fe_ols_full_vcov(data, y_col, x_cols, fe_cols=("iso3", "fe_inc_yr"), cluster_col="iso3"):
    req = list(dict.fromkeys([y_col, cluster_col] + list(fe_cols) + list(x_cols)))
    sub = data[req].dropna().copy()
    n = len(sub)
    y = sub[y_col].to_numpy(dtype=float)
    X = sub[x_cols].to_numpy(dtype=float)
    D = np.hstack([pd.get_dummies(sub[c], drop_first=False, dtype=float).to_numpy() for c in fe_cols])

    U, s, _ = np.linalg.svd(D, full_matrices=False)
    Q = U[:, s > max(D.shape) * np.finfo(float).eps * s[0]]
    yt = y - Q @ (Q.T @ y)
    Xt = X - Q @ (Q.T @ X)
    K_eff = Q.shape[1] + X.shape[1]

    XtX_inv = np.linalg.inv(Xt.T @ Xt)
    beta = XtX_inv @ (Xt.T @ yt)
    u = yt - Xt @ beta

    cl_c, cl_u = pd.factorize(sub[cluster_col])
    G = len(cl_u)
    meat = np.zeros((X.shape[1], X.shape[1]))
    for g_id in range(G):
        idx = cl_c == g_id
        s_g = Xt[idx].T @ u[idx]
        meat += np.outer(s_g, s_g)

    c_cr1 = (G / (G - 1.0)) * ((n - 1.0) / (n - K_eff))
    vcov = c_cr1 * (XtX_inv @ meat @ XtX_inv)
    return dict(zip(x_cols, beta)), pd.DataFrame(vcov, index=x_cols, columns=x_cols), G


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
        rows = []
        if isinstance(payload, list) and len(payload) > 1 and payload[1]:
            for item in payload[1]:
                rows.append({"iso3": item["countryiso3code"], "year": int(item["date"]), col_nm: item["value"]})
        frames.append(pd.DataFrame(rows))

    out = frames[0]
    for f in frames[1:]:
        out = out.merge(f, on=["iso3", "year"], how="outer")
    out = out.sort_values(["iso3", "year"]).reset_index(drop=True)
    for col_nm, d_nm in [("gns_pct_gni", "d_gns_pct_gni"), ("cfc_pct_gni", "d_cfc_pct_gni"), ("edu_pct_gni", "d_edu_pct_gni")]:
        out[d_nm] = out.groupby("iso3")[col_nm].diff()
    return out


# Dynamic panel estimators

def run_anderson_hsiao_fdiv(data, y_col, x_cols, lag_z=2):
    d = data.sort_values(["iso3", "year"]).copy()
    g = d.groupby("iso3")
    d["dy"] = g[y_col].diff()
    d["d_lag1_y"] = d.groupby("iso3")["dy"].shift(1)
    d["z_lag_y"] = g[y_col].shift(lag_z)
    dx = [f"d_{c}" for c in x_cols]
    for c, dc in zip(x_cols, dx):
        d[dc] = g[c].diff()
    sub = d[["iso3", "year", "dy", "d_lag1_y", "z_lag_y"] + dx].dropna().copy().reset_index(drop=True)
    n = len(sub)

    Y_fe = pd.get_dummies(sub["year"], drop_first=False, dtype=float).to_numpy()
    U, s, _ = np.linalg.svd(Y_fe, full_matrices=False)
    Q = U[:, s > max(Y_fe.shape) * np.finfo(float).eps * s[0]]
    dm = lambda A: A - Q @ (Q.T @ A)

    y_fd = dm(sub["dy"].to_numpy(float))
    X_fd = dm(sub[["d_lag1_y"] + dx].to_numpy(float))
    Z_fd = dm(sub[["z_lag_y"] + dx].to_numpy(float))
    Zx_inv = np.linalg.inv(Z_fd.T @ X_fd)
    b = Zx_inv @ (Z_fd.T @ y_fd)
    u = y_fd - X_fd @ b

    cl_c, cl_u = pd.factorize(sub["iso3"])
    G = len(cl_u)
    meat = sum(np.outer(Z_fd[cl_c == gc].T @ u[cl_c == gc], Z_fd[cl_c == gc].T @ u[cl_c == gc]) for gc in range(G))
    c_cr1 = (G / (G - 1.0)) * ((n - 1.0) / (n - Q.shape[1] - X_fd.shape[1]))
    se = np.sqrt(np.diag(c_cr1 * (Zx_inv @ meat @ Zx_inv.T)))

    z_vec = dm(sub["z_lag_y"].to_numpy(float))
    X_oth = dm(sub[dx].to_numpy(float))
    U2, s2, _ = np.linalg.svd(X_oth, full_matrices=False)
    Q2 = U2[:, s2 > max(X_oth.shape) * np.finfo(float).eps * s2[0]]
    zt = z_vec - Q2 @ (Q2.T @ z_vec)
    dt = dm(sub["d_lag1_y"].to_numpy(float)) - Q2 @ (Q2.T @ dm(sub["d_lag1_y"].to_numpy(float)))
    b_fs = np.dot(zt, dt) / np.dot(zt, zt)
    u_fs = dt - b_fs * zt

    C_mat = np.zeros((n, G))
    C_mat[np.arange(n), cl_c] = 1.0
    c_fs = (G / (G - 1.0)) * ((n - 1.0) / (n - Q.shape[1] - len(dx) - 1))
    se_fs = np.sqrt(c_fs * np.sum((C_mat.T @ (zt * u_fs)) ** 2)) / np.dot(zt, zt)
    F_fs = float((b_fs / se_fs) ** 2)

    # Arellano-Bond AR(lag_z) test
    sub["u"] = u
    sub["u_lk"] = sub.groupby("iso3")["u"].shift(lag_z)
    sub["gapk"] = sub.groupby("iso3")["year"].diff(lag_z)
    mk_mask = (sub["gapk"] == lag_z) & sub["u_lk"].notna()
    u_lk_vec = np.where(mk_mask, sub["u_lk"].fillna(0.0).to_numpy(float), 0.0)
    num_k = float(np.dot(u_lk_vec, u))
    w_k = (u_lk_vec @ X_fd) @ Zx_inv
    psi_k = np.array([
        float(np.dot(u_lk_vec[cl_c == gc], u[cl_c == gc])) - float(w_k @ (Z_fd[cl_c == gc].T @ u[cl_c == gc]))
        for gc in range(G)
    ])
    p_mk = float(2.0 * stats.norm.sf(abs(num_k / np.sqrt(np.sum(psi_k ** 2)))))

    idx_spei = 1 + x_cols.index("spei12_drought_sev")
    idx_t2 = 1 + x_cols.index("cru_tmp_sq")
    return {
        "outcome": y_col,
        "lag_z": lag_z,
        "n_obs": n,
        "n_countries": G,
        "first_stage_F": F_fs,
        "beta_spei": float(b[idx_spei]),
        "p_spei": float(2.0 * stats.t.sf(abs(b[idx_spei] / se[idx_spei]), df=G - 1)),
        "beta_temp2_x10": float(b[idx_t2] * 10.0),
        "p_temp2": float(2.0 * stats.t.sf(abs(b[idx_t2] / se[idx_t2]), df=G - 1)),
        "ar1_lag": float(b[0]),
        f"ab_ar{lag_z}_p": p_mk,
    }


def run_twostep_system_gmm(data, y_col, exog_cols, ctrl_cols=("ln_FDI_win", "ln_GFCF_win"), lags=(3, 4)):
    """Two-step Blundell-Bond System GMM with collapsed lags and Windmeijer SEs."""
    d = data.sort_values(["iso3", "year"]).copy()
    g = d.groupby("iso3")
    d["L1_y"] = g[y_col].shift(1)
    d["dy"] = g[y_col].diff()
    d["d_L1_y"] = d.groupby("iso3")["L1_y"].diff()

    for lg in lags:
        d[f"z_y_L{lg}"] = g[y_col].shift(lg).fillna(0.0)
        for c in ctrl_cols:
            d[f"z_{c}_L{lg}"] = g[c].shift(lg).fillna(0.0)
    d["d_y_L1_inst"] = g[y_col].diff().shift(1).fillna(0.0)
    for c in ctrl_cols:
        d[f"d_{c}"] = g[c].diff()
        d[f"d_{c}_inst"] = d[f"d_{c}"].fillna(0.0)
    for c in exog_cols:
        d[f"d_{c}"] = g[c].diff()

    req_lvl = ["iso3", "year", y_col, "L1_y"] + list(exog_cols) + list(ctrl_cols)
    req_dif = ["iso3", "year", "dy", "d_L1_y"] + [f"d_{c}" for c in exog_cols] + [f"d_{c}" for c in ctrl_cols]
    sub_l = d.dropna(subset=req_lvl).copy()
    sub_d = d.dropna(subset=req_dif).copy()

    yrs = sorted(set(sub_l["year"]).intersection(set(sub_d["year"])))
    yrs_use = yrs[1:]
    sub_l = sub_l[sub_l["year"].isin(yrs)].copy()
    sub_d = sub_d[sub_d["year"].isin(yrs)].copy()

    isos = sorted(set(sub_l["iso3"]).intersection(set(sub_d["iso3"])))
    x_names = ["L1_y"] + list(exog_cols) + list(ctrl_cols) + [f"yr_{yr}" for yr in yrs_use]
    K = len(x_names)

    gmm_dif_cols = [f"z_y_L{lg}" for lg in lags] + [f"z_{c}_L{lg}" for c in ctrl_cols for lg in lags]
    gmm_lvl_cols = ["d_y_L1_inst"] + [f"d_{c}_inst" for c in ctrl_cols]
    n_iv_exog = len(exog_cols) + len(yrs_use)
    L_inst = len(gmm_dif_cols) + len(gmm_lvl_cols) + n_iv_exog

    Z_list, X_list, y_list, n_d_list = [], [], [], []
    for iso in isos:
        sd = sub_d[sub_d["iso3"] == iso]
        sl = sub_l[sub_l["iso3"] == iso]
        nd, nl = len(sd), len(sl)
        if nd < 2 or nl < 2:
            continue
        Yd_yr = np.column_stack([(sd["year"] == yr).astype(float).to_numpy() - (sd["year"] == yr + 1).astype(float).to_numpy() for yr in yrs_use])
        Yl_yr = np.column_stack([(sl["year"] == yr).astype(float).to_numpy() for yr in yrs_use])

        Xd = np.column_stack([sd["d_L1_y"].to_numpy()] + [sd[f"d_{c}"].to_numpy() for c in exog_cols] + [sd[f"d_{c}"].to_numpy() for c in ctrl_cols] + [Yd_yr])
        Xl = np.column_stack([sl["L1_y"].to_numpy()] + [sl[c].to_numpy() for c in exog_cols] + [sl[c].to_numpy() for c in ctrl_cols] + [Yl_yr])
        Xi = np.vstack([Xd, Xl])
        yi = np.concatenate([sd["dy"].to_numpy(), sl[y_col].to_numpy()])

        Zd_gmm = sd[gmm_dif_cols].to_numpy(float)
        Zl_gmm = sl[gmm_lvl_cols].to_numpy(float)
        Z_ex_d = np.column_stack([sd[f"d_{c}"].to_numpy() for c in exog_cols] + [Yd_yr])
        Z_ex_l = np.column_stack([sl[c].to_numpy() for c in exog_cols] + [Yl_yr])

        Zi = np.zeros((nd + nl, L_inst), dtype=float)
        Zi[:nd, :len(gmm_dif_cols)] = Zd_gmm
        Zi[nd:, len(gmm_dif_cols):len(gmm_dif_cols) + len(gmm_lvl_cols)] = Zl_gmm
        Zi[:nd, len(gmm_dif_cols) + len(gmm_lvl_cols):] = Z_ex_d
        Zi[nd:, len(gmm_dif_cols) + len(gmm_lvl_cols):] = Z_ex_l

        Z_list.append(Zi)
        X_list.append(Xi)
        y_list.append(yi)
        n_d_list.append(nd)

    G_eff = len(Z_list)
    S1 = np.zeros((L_inst, L_inst))
    ZX = np.zeros((L_inst, K))
    Zy = np.zeros(L_inst)
    for Zi, Xi, yi, nd in zip(Z_list, X_list, y_list, n_d_list):
        nl = len(yi) - nd
        Hd = 2.0 * np.eye(nd) - np.eye(nd, k=1) - np.eye(nd, k=-1)
        Hi = np.block([[Hd, np.zeros((nd, nl))], [np.zeros((nl, nd)), np.eye(nl)]])
        S1 += Zi.T @ Hi @ Zi
        ZX += Zi.T @ Xi
        Zy += Zi.T @ yi

    W1 = np.linalg.pinv(S1)
    A1 = np.linalg.pinv(ZX.T @ W1 @ ZX)
    b1 = A1 @ (ZX.T @ W1 @ Zy)

    S2 = np.zeros((L_inst, L_inst))
    for Zi, Xi, yi in zip(Z_list, X_list, y_list):
        ei = yi - Xi @ b1
        gi = Zi.T @ ei
        S2 += np.outer(gi, gi)
    W2 = np.linalg.pinv(S2)
    A2 = np.linalg.pinv(ZX.T @ W2 @ ZX)
    b2 = A2 @ (ZX.T @ W2 @ Zy)

    # Windmeijer correction
    u2_list = [yi - Xi @ b2 for Xi, yi in zip(X_list, y_list)]
    u1_list = [yi - Xi @ b1 for Xi, yi in zip(X_list, y_list)]
    Zu2 = sum(Zi.T @ u2i for Zi, u2i in zip(Z_list, u2_list))
    D_w = np.zeros((K, K))
    for p in range(K):
        dS2_dp = np.zeros((L_inst, L_inst))
        for Zi, Xi, u1_i in zip(Z_list, X_list, u1_list):
            gi = Zi.T @ u1_i
            dg = -Zi.T @ Xi[:, p]
            dS2_dp += np.outer(dg, gi) + np.outer(gi, dg)
        D_w[:, p] = -A2 @ (ZX.T @ W2 @ dS2_dp @ W2 @ Zu2)

    V1_rob = A1 @ (ZX.T @ W1 @ S2 @ W1 @ ZX) @ A1
    V2_wind = A2 + D_w @ A2 + A2 @ D_w.T + D_w @ V1_rob @ D_w.T
    se2 = np.sqrt(np.maximum(np.diag(V2_wind), 1e-24))

    J_stat = float(Zu2 @ W2 @ Zu2)
    df_j = max(L_inst - K, 1)
    p_hansen = float(stats.chi2.sf(J_stat, df=df_j))

    ar2_prods = []
    for u2i, nd in zip(u2_list, n_d_list):
        ud = u2i[:nd]
        if nd >= 3:
            ar2_prods.append(float(np.dot(ud[2:], ud[:-2])))
    ar2_arr = np.asarray(ar2_prods)
    z_ar2 = float(ar2_arr.sum() / np.sqrt(max((ar2_arr ** 2).sum(), 1e-24)))
    p_ar2 = float(2.0 * stats.norm.sf(abs(z_ar2)))

    idx_sp = x_names.index("spei12_drought_sev")
    idx_cy = x_names.index("cyc_land_wind_100")
    return {
        "outcome": y_col,
        "N": G_eff,
        "n_instruments": L_inst,
        "beta_spei": float(b2[idx_sp]),
        "se_spei_wind": float(se2[idx_sp]),
        "p_spei": float(2.0 * stats.t.sf(abs(b2[idx_sp] / se2[idx_sp]), df=G_eff - 1)),
        "beta_cyc": float(b2[idx_cy]),
        "se_cyc_wind": float(se2[idx_cy]),
        "p_cyc": float(2.0 * stats.t.sf(abs(b2[idx_cy] / se2[idx_cy]), df=G_eff - 1)),
        "p_ar2": p_ar2,
        "p_hansen": p_hansen,
    }


def run_robust_trimmed_ccemg(data, y_col, x_col="spei12_drought_sev", trim_frac=0.05):
    d = data[["iso3", "year", y_col, x_col]].dropna().copy()
    cs_means = d.groupby("year")[[y_col, x_col]].mean().rename(columns={y_col: "y_bar", x_col: "x_bar"})
    d = d.merge(cs_means, on="year", how="left")
    betas = []
    for _, grp in d.groupby("iso3"):
        if (grp[x_col] > 0).sum() < 3 or len(grp) < 12:
            continue
        X = np.column_stack([np.ones(len(grp)), grp[x_col].to_numpy(), grp["y_bar"].to_numpy(), grp["x_bar"].to_numpy()])
        b, _, _, _ = np.linalg.lstsq(X, grp[y_col].to_numpy(), rcond=None)
        betas.append(float(b[1]))

    arr = np.sort(np.asarray(betas))
    k = int(np.floor(len(arr) * trim_frac))
    trimmed = arr[k : len(arr) - k] if k > 0 else arr
    mean_b = float(np.mean(trimmed))
    se_b = float(np.std(trimmed, ddof=1) / np.sqrt(len(trimmed)))
    p_b = float(2.0 * stats.t.sf(abs(mean_b / se_b), df=len(trimmed) - 1))
    return {
        "outcome": y_col,
        "n_estimable": len(arr),
        "n_trim": len(trimmed),
        "mean_beta": mean_b,
        "median_beta": float(np.median(arr)),
        "se": se_b,
        "p_val": p_b,
    }


def main():
    parser = argparse.ArgumentParser(description="Replicate manuscript and supplementary tables.")
    parser.add_argument("--data", default="Panel_Dataset.xlsx", help="Path to panel workbook")
    parser.add_argument("--out", default="tables", help="Output directory for CSV tables")
    parser.add_argument("--B", type=int, default=B_WCB_DEFAULT, help="Wild cluster bootstrap draws")
    parser.add_argument("--fetch-wdi", action="store_true", help="Fetch WDI ANS sub-accounts for Table 5 and B.5")
    parser.add_argument("--quick", action="store_true", help="Use B=99 and skip 98-drop LOCO")
    args = parser.parse_args()

    B = 99 if args.quick else args.B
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
    df["cru_pre_z_sq"] = df["cru_pre_z"] ** 2
    df["L5_ln_GDP_pc"] = df.groupby("iso3")["ln_GDP_pc"].shift(5)

    # 98-country non-biological inverse-distance spatial lag (Table 9A step 3)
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

    # Table 2: Descriptive statistics
    t2_vars = [
        "g_GDP_pc", "g_agri_pc", "g_mfg_pc", "g_services_pc", "g_non_mfg_ind_pc",
        "g_cereal_yield", "g_crop_prod", "g_food_prod", "g_gfcf_pc", "g_gov_cons_pc",
        "ans_pct_gni", "d_ans_pct_gni", "d_natres_depl_gni", "g_anni_pc",
        "L1_agri_share_gdp", "L1_agri_empl_share", "mineral_rents_gdp", "tot_res_rents_gdp",
        "spei12_drought_sev", "spei12_wet_sev", "cru_tmp", "cru_pre_z",
        "cyc_land_wind_100", "eq_land_ln_energy_sh",
        "dis_drought_pct_w99", "dis_flood_pct_w99", "dis_storm_pct_w99", "dis_quake_pct_w99",
        "L5_ln_pwt_hc", "L5_INFR_z_obs", "L5_ln_life_exp", "ln_FDI_win", "ln_GFCF_win",
    ]
    if has_wdi_sub:
        t2_vars += ["d_gns_pct_gni", "d_cfc_pct_gni", "d_edu_pct_gni"]
    t2_rows = []
    for v in t2_vars:
        s = df[v].dropna()
        t2_rows.append({
            "variable": v, "obs": len(s), "N": int(df.loc[s.index, "iso3"].nunique()),
            "mean": s.mean(), "sd": s.std(), "min": s.min(), "median": s.median(), "max": s.max(),
        })
    pd.DataFrame(t2_rows).to_csv(out_dir / "Table_2_Descriptive_Stats.csv", index=False)

    # Table 3: Physical-to-loss exposure validation
    t3_rows = []
    for y_v, x_v in [
        ("dis_drought_pct_w99", "spei12_drought_sev"),
        ("dis_flood_pct_w99", "cru_wet_shock"),
        ("dis_storm_pct_w99", "cyc_land_wind_100"),
        ("dis_storm_pct_w99", "cyc_land_pdi_w99"),
        ("dis_quake_pct_w99", "eq_land_ln_energy_sh"),
        ("dis_quake_pct_w99", "eq_land_m60_dum"),
    ]:
        r = fe_ols_wcb(df, y_v, [x_v], B=0)[0]
        r["F_dk"] = (r["beta"] / r["se_dk"]) ** 2
        r["F_cr1"] = (r["beta"] / r["se_cr1"]) ** 2
        t3_rows.append(r)
    pd.DataFrame(t3_rows).to_csv(out_dir / "Table_3_Exposure_Validation.csv", index=False)

    # Table 4 & Table B.1: Physical baseline + 40-test BH-FDR + quadratic temperature
    t4_rows, b1_rows = [], []
    for y in CORE_8:
        t4_rows.extend(fe_ols_wcb(df, y, PHYS_NL, B=B))
        b_map, V, G = fe_ols_full_vcov(df, y, PHYS_NL)
        b1, b2 = b_map["cru_tmp"], b_map["cru_tmp_sq"]
        v11 = V.loc["cru_tmp", "cru_tmp"]
        v22 = V.loc["cru_tmp_sq", "cru_tmp_sq"]
        v12 = V.loc["cru_tmp", "cru_tmp_sq"]
        tp = -b1 / (2.0 * b2) if b2 < 0 else np.nan
        me10 = b1 + 2.0 * b2 * 10.0
        se10 = np.sqrt(max(v11 + 400.0 * v22 + 40.0 * v12, 1e-24))
        me25 = b1 + 2.0 * b2 * 25.0
        se25 = np.sqrt(max(v11 + 2500.0 * v22 + 100.0 * v12, 1e-24))
        b1_rows.append({
            "outcome": y, "beta_T": b1, "beta_T2": b2, "turning_point_C": tp,
            "me_10C_pp": me10 * 100, "p_10C": float(2 * stats.t.sf(abs(me10 / se10), df=G - 1)),
            "me_25C_pp": me25 * 100, "p_25C": float(2 * stats.t.sf(abs(me25 / se25), df=G - 1)),
        })
    t4_df = pd.DataFrame(t4_rows)
    fdr_mask = t4_df["shock"].isin(["spei12_drought_sev", "spei12_wet_sev", "cru_tmp_sq", "cyc_land_wind_100", "eq_land_ln_energy_sh"])
    t4_df.loc[fdr_mask, "q40_wcb"] = bh_fdr(t4_df.loc[fdr_mask, "p_wcb"].to_numpy())
    t4_df.to_csv(out_dir / "Table_4_Physical_Baseline_FDR40.csv", index=False)
    pd.DataFrame(b1_rows).to_csv(out_dir / "Appendix_Table_B1_Quadratic_Temp.csv", index=False)

    # Table 5 & Table B.5: Genuine savings decomposition
    ans_cols = ["d_ans_pct_gni", "d_ans_expm_pct_gni", "d_natres_depl_gni"]
    if has_wdi_sub:
        ans_cols = ["d_ans_pct_gni", "d_ans_expm_pct_gni", "d_gns_pct_gni", "d_cfc_pct_gni", "d_natres_depl_gni", "d_edu_pct_gni"]
    common_df = df.dropna(subset=ans_cols + ["fe_inc_yr"] + PHYS_NL).copy()

    t5_rows = []
    for y_w in ans_cols + ["g_anni_pc"]:
        sub_w = common_df.copy() if y_w in ans_cols else df.copy()
        sub_w[f"{y_w}_w"] = winsorize_series(sub_w[y_w], 0.01, 0.99)
        for r in fe_ols_wcb(sub_w, f"{y_w}_w", PHYS_NL, target_cols=["spei12_drought_sev", "cyc_land_wind_100"], B=B):
            r["spec"] = "common_win_p1_p99"
            t5_rows.append(r)
        for r in fe_ols_wcb(sub_w, y_w, PHYS_NL, target_cols=["spei12_drought_sev"], B=B):
            r["spec"] = "raw"
            t5_rows.append(r)
    pd.DataFrame(t5_rows).to_csv(out_dir / "Table_5_Genuine_Savings_Decomposition.csv", index=False)

    b5_rows = []
    for c_w in ans_cols:
        ext = df[df[c_w].abs() > 10.0][["iso3", "countryname", "year", c_w]].copy()
        ext["component"] = c_w
        ext = ext.rename(columns={c_w: "jump_pp_gni"})
        b5_rows.append(ext)
    if b5_rows:
        pd.concat(b5_rows, ignore_index=True).assign(abs_j=lambda x: x["jump_pp_gni"].abs()).sort_values("abs_j", ascending=False).drop(columns="abs_j").to_csv(
            out_dir / "Appendix_Table_B5_WDI_Wealth_Breaks.csv", index=False
        )

    # Table 6 & Table 7 (Panels A, B, C)
    t6_rows = [
        r for y in SECTORS_5 + ["g_gfcf_pc", "g_gov_cons_pc", "g_crop_prod", "g_food_prod", "d_ans_pct_gni"]
        for r in fe_ols_wcb(df, y, EMDAT_4, B=B)
    ]
    pd.DataFrame(t6_rows).to_csv(out_dir / "Table_6_EMDAT_Baseline.csv", index=False)

    t7a_rows = []
    for y1, y2, lbl in [
        ("g_agri_pc", "g_GDP_pc", "Agri - GDP"),
        ("g_agri_pc", "g_mfg_pc", "Agri - Mfg"),
        ("g_agri_pc", "g_non_mfg_ind_pc", "Agri - NonMfg"),
        ("g_cereal_yield", "g_GDP_pc", "Cereal - GDP"),
        ("g_crop_prod", "g_GDP_pc", "Crop - GDP"),
        ("g_food_prod", "g_GDP_pc", "Food - GDP"),
    ]:
        tmp = df.copy()
        tmp["diff_y"] = tmp[y1] - tmp[y2]
        for xset, tgts in [(PHYS_NL, ["spei12_drought_sev", "cyc_land_wind_100"]), (EMDAT_4, ["dis_storm_pct_w99", "dis_flood_pct_w99"])]:
            for r in fe_ols_wcb(tmp, "diff_y", xset, target_cols=tgts, B=B):
                r["contrast"] = lbl
                t7a_rows.append(r)
    pd.DataFrame(t7a_rows).to_csv(out_dir / "Table_7A_Cross_Sector_Masking.csv", index=False)

    t7b_rows = []
    for y_acc in ["gdp_w_agri", "empl_w_agri", "empl_gap_agri"]:
        for xset, tgts in [(PHYS_NL, ["spei12_drought_sev", "cyc_land_wind_100"]), (EMDAT_4, ["dis_storm_pct_w99"])]:
            t7b_rows.extend(fe_ols_wcb(df, y_acc, xset, target_cols=tgts, B=B))
    pd.DataFrame(t7b_rows).to_csv(out_dir / "Table_7B_Employment_vs_GDP_Exposure.csv", index=False)

    t7c_rows = []
    for lbl, sub_df, x_use in [
        ("Full Non-Mfg", df, EMDAT_4),
        ("+ Mineral & Resource Rents", df, EMDAT_4 + ["d_mineral_rents", "d_tot_res_rents"]),
        ("Excl. Mineral-Heavy", df[df["is_mineral_heavy"] == 0], EMDAT_4),
        ("Excl. Resource-Heavy", df[df["is_resource_heavy"] == 0], EMDAT_4),
        ("Excl. Both", df[(df["is_mineral_heavy"] == 0) & (df["is_resource_heavy"] == 0)], EMDAT_4),
    ]:
        for r in fe_ols_wcb(sub_df, "g_non_mfg_ind_pc", x_use, target_cols=["dis_flood_pct_w99", "dis_quake_pct_w99"], B=B):
            r["panel_spec"] = lbl
            t7c_rows.append(r)
    pd.DataFrame(t7c_rows).to_csv(out_dir / "Table_7C_NonMfg_Resource_Checks.csv", index=False)

    # Table 8 & Table B.11: Conditional TZ-LP vs. unconditional Jorda local projections
    lp_rows = []
    lp_specs = [
        ("lp_GDP", "g_GDP_pc", "spei12_drought_sev", ["spei12_wet_sev", "cru_tmp", "cru_tmp_sq", "cyc_land_wind_100", "eq_land_ln_energy_sh"]),
        ("lp_agri", "g_agri_pc", "spei12_drought_sev", ["spei12_wet_sev", "cru_tmp", "cru_tmp_sq", "cyc_land_wind_100", "eq_land_ln_energy_sh"]),
        ("lp_cereal", "g_cereal_yield", "spei12_drought_sev", ["spei12_wet_sev", "cru_tmp", "cru_tmp_sq", "cyc_land_wind_100", "eq_land_ln_energy_sh"]),
        ("lp_crop", "g_crop_prod", "spei12_drought_sev", ["spei12_wet_sev", "cru_tmp", "cru_tmp_sq", "cyc_land_wind_100", "eq_land_ln_energy_sh"]),
        ("lp_food", "g_food_prod", "spei12_drought_sev", ["spei12_wet_sev", "cru_tmp", "cru_tmp_sq", "cyc_land_wind_100", "eq_land_ln_energy_sh"]),
        ("lp_GDP", "g_GDP_pc", "cyc_land_wind_100", ["spei12_drought_sev", "spei12_wet_sev", "cru_tmp", "cru_tmp_sq", "eq_land_ln_energy_sh"]),
        ("lp_crop", "g_crop_prod", "cyc_land_wind_100", ["spei12_drought_sev", "spei12_wet_sev", "cru_tmp", "cru_tmp_sq", "eq_land_ln_energy_sh"]),
        ("lp_nonmfg", "g_non_mfg_ind_pc", "spei12_wet_sev", ["spei12_drought_sev", "cru_tmp", "cru_tmp_sq", "cyc_land_wind_100", "eq_land_ln_energy_sh"]),
        ("lp_nonmfg", "g_non_mfg_ind_pc", "cru_wet_shock", ["spei12_drought_sev", "cru_tmp", "cru_tmp_sq", "cyc_land_wind_100", "eq_land_ln_energy_sh"]),
        ("lp_nonmfg", "g_non_mfg_ind_pc", "dis_flood_pct_w99", ["dis_drought_pct_w99", "dis_storm_pct_w99", "dis_quake_pct_w99"]),
        ("lp_agri", "g_agri_pc", "dis_storm_pct_w99", ["dis_drought_pct_w99", "dis_flood_pct_w99", "dis_quake_pct_w99"]),
        ("lp_mfg", "g_mfg_pc", "dis_quake_pct_w99", ["dis_drought_pct_w99", "dis_flood_pct_w99", "dis_storm_pct_w99"]),
    ]
    for pref, lg, ms, others in lp_specs:
        d_lp = df.sort_values(["iso3", "year"]).copy()
        gb = d_lp.groupby("iso3")
        d_lp["lag_g"] = gb[lg].shift(1)
        pre_c = [f"{ms}_lag1", f"{ms}_lag2"]
        d_lp[pre_c[0]] = gb[ms].shift(1)
        d_lp[pre_c[1]] = gb[ms].shift(2)
        fwd_c = [f"{ms}_lead{k}" for k in range(1, 6)]
        for k, fc in enumerate(fwd_c, 1):
            d_lp[fc] = gb[ms].shift(-k)
        dep_c = [f"{pref}_h{h}" for h in range(6)]
        bal = d_lp.dropna(subset=["iso3", "year", "fe_inc_yr", ms, "lag_g"] + others + pre_c + fwd_c + dep_c).copy()
        for h in range(6):
            base_x = [ms, "lag_g"] + others + pre_c
            fwd_h = [f"{ms}_lead{k}" for k in range(1, h + 1)]
            for mode_lbl, x_use in [("Conditional_TZLP", base_x + fwd_h), ("Unconditional_Jorda", base_x)]:
                r = fe_ols_wcb(bal, f"{pref}_h{h}", x_use, target_cols=[ms], dk_lag=max(3, h + 1), B=B)[0]
                r["lp_series"] = pref
                r["h"] = h
                r["lp_mode"] = mode_lbl
                lp_rows.append(r)
    pd.DataFrame(lp_rows).to_csv(out_dir / "Table_8_and_B11_Local_Projections_Full12.csv", index=False)

    # Table 9 (Panels A, B, C) & Table B.7
    t9a_rows = []
    for step_lbl, x_c, tgt, fes in [
        ("Step1_v1_98Geo_All_YrFE", ["v1_dis_pct_win99", "v1_W_dis_pct"], "v1_W_dis_pct", ("iso3", "year")),
        ("Step2_v1_98Geo_All_LagIncYr", ["v1_dis_pct_win99", "v1_W_dis_pct"], "v1_W_dis_pct", ("iso3", "fe_inc_yr")),
        ("Step3_98Geo_NonBio_LagIncYr", ["dis_nat_pct_w99", "W98geo_dis_nat_pct_w99"], "W98geo_dis_nat_pct_w99", ("iso3", "fe_inc_yr")),
        ("Step4_WorldGeo_NonBio_LagIncYr", ["dis_nat_pct_w99", "WgeoW_dis_nat_pct_w99"], "WgeoW_dis_nat_pct_w99", ("iso3", "fe_inc_yr")),
        ("Step5_InitTrade_NonBio_LagIncYr", ["dis_nat_pct_w99", "WtrPre_dis_nat_pct_w99"], "WtrPre_dis_nat_pct_w99", ("iso3", "fe_inc_yr")),
    ]:
        r = fe_ols_wcb(df, "g_mfg_pc", x_c, target_cols=[tgt], fe_cols=fes, B=B)[0]
        r["step"] = step_lbl
        t9a_rows.append(r)
    pd.DataFrame(t9a_rows).to_csv(out_dir / "Table_9A_5Step_Spillover_Anatomy.csv", index=False)

    t9b_rows = [
        fe_ols_wcb(df, y, PHYS_NL + [w_y], target_cols=[w_y], B=B)[0]
        for y, w_y in [
            ("g_GDP_pc", "WtrPre_g_GDP_pc"),
            ("g_agri_pc", "WtrPre_g_agri_pc"),
            ("g_mfg_pc", "WtrPre_g_mfg_pc"),
            ("g_services_pc", "WtrPre_g_services_pc"),
        ]
    ]
    pd.DataFrame(t9b_rows).to_csv(out_dir / "Table_9B_OLS_Partner_Comovement.csv", index=False)

    g = df.groupby("iso3")
    for col_sp in ["WtrPre_spei12_drought_sev", "WtrInit_cyc_land_wind_100", "WtrInit_eq_land_ln_energy_sh"]:
        df[f"L1_{col_sp}"] = g[col_sp].shift(1)
    sp_rows = []
    for sample_lbl, sdf in [("Full_1995_2024", df), ("PostWeight_2000_2024", df[df["year"] >= 2000])]:
        for y in ["g_GDP_pc", "g_agri_pc", "g_mfg_pc", "g_services_pc"]:
            for w_col in ["WtrPre_spei12_drought_sev", "WtrInit_cyc_land_wind_100", "WtrInit_eq_land_ln_energy_sh"]:
                for r in fe_ols_wcb(sdf, y, PHYS_NL + [w_col, f"L1_{w_col}"], target_cols=[w_col, f"L1_{w_col}"], B=B):
                    r["sample"] = sample_lbl
                    sp_rows.append(r)
    pd.DataFrame(sp_rows).to_csv(out_dir / "Table_9C_and_B7_Trade_Spillovers.csv", index=False)

    # Tables B.2, B.3, B.4
    sub_b2 = df.dropna(subset=["L5_INFR_z_obs", "L5_ln_GDP_pc"]).copy()
    sub_b2["u_c"] = sub_b2["L5_INFR_z_obs"] - sub_b2["L5_INFR_z_obs"].mean()
    sub_b2["g_c"] = sub_b2["L5_ln_GDP_pc"] - sub_b2["L5_ln_GDP_pc"].mean()
    b2_rows = []
    for y_b2, shk_b2, base_x in [
        ("g_mfg_pc", "eq_land_ln_energy_sh", PHYS_NL),
        ("g_mfg_pc", "dis_quake_pct_w99", EMDAT_4),
        ("g_agri_pc", "spei12_drought_sev", PHYS_NL),
        ("g_food_prod", "spei12_drought_sev", PHYS_NL),
    ]:
        tmp2 = sub_b2.copy()
        tmp2["shk_x_util"] = tmp2[shk_b2] * tmp2["u_c"]
        tmp2["shk_x_gdp"] = tmp2[shk_b2] * tmp2["g_c"]
        for r in fe_ols_wcb(tmp2, y_b2, base_x + ["u_c", "g_c", "shk_x_util", "shk_x_gdp"], target_cols=["shk_x_util", "shk_x_gdp"], B=B):
            r["focal_shock"] = shk_b2
            b2_rows.append(r)
    pd.DataFrame(b2_rows).to_csv(out_dir / "Appendix_Table_B2_Utilities_vs_Income_HorseRace.csv", index=False)

    b3_list = []
    for col_y in [
        "g_GDP_pc", "g_agri_pc", "g_mfg_pc", "g_services_pc", "g_non_mfg_ind_pc",
        "g_cereal_yield", "g_crop_prod", "g_food_prod", "g_gfcf_pc", "g_gov_cons_pc", "g_anni_pc",
    ]:
        ext = df[df[col_y].abs() > 1.0][["iso3", "countryname", "year", col_y]].copy()
        ext["outcome"] = col_y
        ext = ext.rename(columns={col_y: "delta_ln_value"})
        b3_list.append(ext)
    pd.concat(b3_list, ignore_index=True).assign(av=lambda x: x["delta_ln_value"].abs()).sort_values("av", ascending=False).drop(columns="av").to_csv(
        out_dir / "Appendix_Table_B3_Extreme_Outcomes_Audit.csv", index=False
    )

    d_yrs = df.groupby("iso3")["spei12_drought_sev"].apply(lambda s: (s > 0).sum())
    pd.DataFrame([
        {"category": "0 severe SPEI-12 years", "countries": int((d_yrs == 0).sum())},
        {"category": "1-2 severe SPEI-12 years", "countries": int(((d_yrs >= 1) & (d_yrs <= 2)).sum())},
        {"category": "3-5 severe SPEI-12 years", "countries": int(((d_yrs >= 3) & (d_yrs <= 5)).sum())},
        {"category": ">=6 severe SPEI-12 years", "countries": int((d_yrs >= 6).sum())},
    ]).to_csv(out_dir / "Appendix_Table_B4_CCEMG_Drought_Exposure.csv", index=False)

    # Table B.6: Orthogonal SPEI vs quadratic temp + country linear trends
    b6_rows = []
    for y in ["g_GDP_pc", "g_agri_pc", "g_crop_prod", "g_food_prod"]:
        specs_b6 = [
            ("A_SPEI_Only", ["spei12_drought_sev", "spei12_wet_sev", "cyc_land_wind_100", "eq_land_ln_energy_sh"], ["spei12_drought_sev"], False),
            ("B1_Temp2_LinPre", ["cru_tmp", "cru_tmp_sq", "cru_pre_z", "cyc_land_wind_100", "eq_land_ln_energy_sh"], ["cru_tmp_sq"], False),
            ("B2_Temp2_QuadPre", ["cru_tmp", "cru_tmp_sq", "cru_pre_z", "cru_pre_z_sq", "cyc_land_wind_100", "eq_land_ln_energy_sh"], ["cru_tmp_sq"], False),
            ("C_Joint_Base", PHYS_NL, ["spei12_drought_sev", "cru_tmp_sq"], False),
            ("D_Joint_Plus_Trends", PHYS_NL, ["spei12_drought_sev", "cru_tmp_sq"], True),
        ]
        for col_lbl, x_c, tgts, tr_flag in specs_b6:
            for r in fe_ols_wcb(df, y, x_c, target_cols=tgts, B=B, add_country_trends=tr_flag):
                r["b6_spec"] = col_lbl
                b6_rows.append(r)
    pd.DataFrame(b6_rows).to_csv(out_dir / "Appendix_Table_B6_Orthogonal_PET_and_CountryTrends.csv", index=False)

    # Table 10 (Robustness, System GMM, CCEMG) & Table B.8 (FD-IV)
    t10a_rows = []
    for y in CORE_5:
        df_w = df.copy()
        df_w[y] = winsorize_series(df_w[y], 0.01, 0.99)
        for lbl, sdf in [
            ("Winsorized_p1_p99", df_w),
            ("Excl_8_Extreme", df[~df["iso3"].isin(EXTREME_8_ISOS)]),
            ("PreCOVID_1995_2019", df[df["year"] <= 2019]),
        ]:
            for r in fe_ols_wcb(sdf, y, PHYS_NL, target_cols=["spei12_drought_sev", "cru_tmp_sq"], B=B):
                r["robustness_spec"] = lbl
                t10a_rows.append(r)
    pd.DataFrame(t10a_rows).to_csv(out_dir / "Table_10A_Robustness_Matrix.csv", index=False)

    b8_rows = [run_anderson_hsiao_fdiv(df, y, PHYS_NL, lag_z=2) for y in CORE_5]
    b8_rows += [run_anderson_hsiao_fdiv(df, y, PHYS_NL, lag_z=3) for y in ["g_agri_pc", "g_cereal_yield"]]
    pd.DataFrame(b8_rows).to_csv(out_dir / "Appendix_Table_B8_FDIV_with_AB_AR2.csv", index=False)

    gmm_exog = ["spei12_drought_sev", "spei12_wet_sev", "cru_tmp", "cyc_land_wind_100", "eq_land_ln_energy_sh"]
    gmm_rows = [run_twostep_system_gmm(df, y, gmm_exog) for y in CORE_5]
    pd.DataFrame(gmm_rows).to_csv(out_dir / "Table_10B_System_GMM_TwoStep.csv", index=False)

    ccemg_rows = [run_robust_trimmed_ccemg(df, y) for y in ["g_GDP_pc", "g_cereal_yield", "g_food_prod"]]
    pd.DataFrame(ccemg_rows).to_csv(out_dir / "Table_10B_CCEMG.csv", index=False)

    # Table B.9 (placebo leads) & Table B.10 (nonparametric climate-regime slopes)
    g = df.groupby("iso3")
    for c in ["spei12_drought_sev", "cru_tmp", "cru_tmp_sq", "cyc_land_wind_100"]:
        df[f"F1_{c}"] = g[c].shift(-1)
        df[f"F2_{c}"] = g[c].shift(-2)
    b9_rows = []
    for y in CORE_5:
        b9_rows.extend(
            fe_ols_wcb(
                df, y,
                PHYS_NL + ["F1_spei12_drought_sev", "F1_cru_tmp", "F1_cru_tmp_sq", "F1_cyc_land_wind_100"],
                target_cols=["F1_spei12_drought_sev", "F1_cru_tmp_sq"],
                B=B,
            )
        )
        b9_rows.extend(
            fe_ols_wcb(
                df, y,
                PHYS_NL + ["F2_spei12_drought_sev", "F2_cru_tmp", "F2_cru_tmp_sq", "F2_cyc_land_wind_100"],
                target_cols=["spei12_drought_sev", "F2_spei12_drought_sev", "F2_cyc_land_wind_100"],
                B=B,
            )
        )
    pd.DataFrame(b9_rows).to_csv(out_dir / "Appendix_Table_B9_Placebo_Lead_Test.csv", index=False)

    c_tmp = df.groupby("iso3")["cru_tmp"].agg(mean_tmp="mean", sd_tmp="std").reset_index()
    df_b10 = df.merge(c_tmp[["iso3", "mean_tmp"]], on="iso3", how="left")
    bin_cols = ["tmp_bin_lt13", "tmp_bin_13_20", "tmp_bin_20_25", "tmp_bin_gt25"]
    df_b10["tmp_bin_lt13"] = np.where(df_b10["mean_tmp"] < 13.0, df_b10["cru_tmp"], 0.0)
    df_b10["tmp_bin_13_20"] = np.where((df_b10["mean_tmp"] >= 13.0) & (df_b10["mean_tmp"] < 20.0), df_b10["cru_tmp"], 0.0)
    df_b10["tmp_bin_20_25"] = np.where((df_b10["mean_tmp"] >= 20.0) & (df_b10["mean_tmp"] < 25.0), df_b10["cru_tmp"], 0.0)
    df_b10["tmp_bin_gt25"] = np.where(df_b10["mean_tmp"] >= 25.0, df_b10["cru_tmp"], 0.0)
    b10_rows = [
        r for y in CORE_5
        for r in fe_ols_wcb(df_b10, y, ["spei12_drought_sev", "spei12_wet_sev"] + bin_cols + ["cyc_land_wind_100", "eq_land_ln_energy_sh"], target_cols=bin_cols, B=B)
    ]
    pd.DataFrame(b10_rows).to_csv(out_dir / "Appendix_Table_B10_Nonparametric_Temp_Bins.csv", index=False)

    if not args.quick:
        loco_rows = []
        for iso_drop in isos98:
            sub_l = df[df["iso3"] != iso_drop]
            for y, shk in [
                ("g_agri_pc", "spei12_drought_sev"),
                ("g_crop_prod", "spei12_drought_sev"),
                ("g_cereal_yield", "spei12_drought_sev"),
                ("g_agri_pc", "cru_tmp_sq"),
                ("g_food_prod", "cru_tmp_sq"),
            ]:
                r = fe_ols_wcb(sub_l, y, PHYS_NL, target_cols=[shk], B=0)[0]
                r["dropped_iso3"] = iso_drop
                loco_rows.append(r)
        pd.DataFrame(loco_rows).to_csv(out_dir / "Table_10A_LOCO_98Drops.csv", index=False)

    print(f"Saved tables to {out_dir.resolve()}")


if __name__ == "__main__":
    main()
