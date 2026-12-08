"""make_vectors.py: Offline deterministic generator for 16D stock and investor embeddings.

Reads supplied files in data/ and pre-cutoff SEC EDGAR features/embeddings in
external.parquet, enforces the 2026-03-02 holdings cutoff, trains a 10+6
subspace hybrid collaborative-content model, and writes stocks.csv and managers.csv.
"""
import os
import random

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
HOLDINGS_CUTOFF = "2026-03-02"
SEED = 42


def set_seed(seed: int) -> None:
    """Fix all Python, NumPy, and PyTorch random seeds for deterministic reproduction."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)


def build_stock_features(companies: pd.DataFrame, ext: pd.DataFrame, train_mask: np.ndarray, n_pca: int = 16) -> np.ndarray:
    """Construct standardized stock feature matrix from pre-cutoff PLM embeddings, SIC, and filing metadata."""
    bge_cols = [c for c in ext.columns if c.startswith("bge_")]
    ml_cols = [c for c in ext.columns if c.startswith("minilm_")]
    e_bge = ext[bge_cols].to_numpy(dtype=np.float32)
    e_ml = ext[ml_cols].to_numpy(dtype=np.float32)

    parts = []
    for emb in (e_bge, e_ml):
        mu = emb[train_mask].mean(axis=0, keepdims=True)
        ec = emb - mu
        _, _, vt = np.linalg.svd(ec[train_mask], full_matrices=False)
        z = ec @ vt[:n_pca].T
        z = z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-8)
        parts.append(z)

    meta_cols = [
        "is_foreign", "n_s1_amends", "has_fwp", "has_reg_d",
        "n_bulge", "n_top5", "is_nasdaq", "is_nyse",
        "has_net_loss", "has_clinical", "has_ai_cloud",
    ]
    m_num = ext[meta_cols].to_numpy(dtype=np.float32).copy()
    is_ipo = (companies["status"] != "established").to_numpy(dtype=np.float32)[:, None]
    m_num = np.hstack([m_num, is_ipo])

    mu_m = m_num[train_mask].mean(axis=0, keepdims=True)
    sd_m = np.maximum(m_num[train_mask].std(axis=0, keepdims=True), 1e-6)
    m_std = np.clip((m_num - mu_m) / sd_m, -4.0, 4.0) * 0.25

    sic_1d = np.zeros((len(companies), 10), dtype=np.float32)
    for i, s in enumerate(ext["sic"]):
        s_str = str(s).strip()
        if s_str and s_str[0].isdigit():
            sic_1d[i, int(s_str[0])] = 1.0

    sic2 = ext["sic"].astype(str).str[:2]
    top_sic2 = sic2[train_mask].value_counts()
    keep_sic2 = sorted(top_sic2[top_sic2 >= 3].index.tolist())
    sic_2d = np.zeros((len(companies), len(keep_sic2)), dtype=np.float32)
    for j, code in enumerate(keep_sic2):
        sic_2d[:, j] = (sic2 == code).to_numpy(dtype=np.float32)

    parts.extend([m_std, sic_1d * 0.3, sic_2d * 0.3])
    return np.hstack(parts).astype(np.float32)


def build_manager_features(
    managers: pd.DataFrame,
    companies: pd.DataFrame,
    h_q: dict,
    h_any: np.ndarray,
    train_mask: np.ndarray,
    quarters: list,
) -> np.ndarray:
    """Construct manager metadata & portfolio-activity features strictly from pre-cutoff filings."""
    m_pos197 = np.log1p(managers["positions_in_197_stocks_dec2025"].to_numpy(dtype=np.float32))
    m_totpos = np.log1p(managers["total_positions_dec2025"].to_numpy(dtype=np.float32))
    m_aum = np.log1p(managers["total_value_usd_dec2025"].to_numpy(dtype=np.float32) / 1e6)
    m_ratio = (
        managers["positions_in_197_stocks_dec2025"]
        / managers["total_positions_dec2025"].clip(lower=1)
    ).to_numpy(dtype=np.float32)

    is_ipo = (companies["status"] != "established").to_numpy()
    ipo_tr = train_mask & is_ipo
    est_tr = train_mask & (~is_ipo)
    m_est_cnt = np.log1p(h_any[:, est_tr].sum(axis=1))
    m_ipo_cnt = np.log1p(h_any[:, ipo_tr].sum(axis=1)) if ipo_tr.sum() > 0 else np.zeros(len(managers), dtype=np.float32)

    adds = np.zeros(len(managers), dtype=np.float32)
    for k in range(len(quarters) - 1):
        adds += np.clip(h_q[quarters[k + 1]][:, est_tr] - h_q[quarters[k]][:, est_tr], 0, 1).sum(axis=1)
    m_turn = np.log1p(adds / max(len(quarters) - 1, 1))

    z = np.column_stack([m_pos197, m_totpos, m_aum, m_ratio, m_est_cnt, m_ipo_cnt, m_turn]).astype(np.float32)
    z = (z - z.mean(axis=0, keepdims=True)) / np.maximum(z.std(axis=0, keepdims=True), 1e-6)
    return z


class HybridSpace(nn.Module):
    """Joint content-projected + collaborative-residual embedding model."""

    def __init__(self, d_x: int, d_z: int, n_mgr: int, n_stk: int, dim: int):
        super().__init__()
        self.stock_proj = nn.Linear(d_x, dim)
        self.mgr_free = nn.Parameter(torch.randn(n_mgr, dim) * 0.1)
        self.mgr_meta = nn.Linear(d_z, dim)
        self.stock_resid = nn.Parameter(torch.zeros(n_stk, dim))

    def forward_stock(self, x: torch.Tensor, active_resid_mask: torch.Tensor = None, cold_drop: float = 0.0) -> torch.Tensor:
        s_c = self.stock_proj(x)
        if active_resid_mask is None:
            return s_c
        r = self.stock_resid * active_resid_mask.unsqueeze(1)
        if self.training and cold_drop > 0.0:
            keep = (torch.rand(x.shape[0], 1) > cold_drop).float()
            r = r * keep
        return s_c + r

    def forward_mgr(self, z: torch.Tensor) -> torch.Tensor:
        return self.mgr_free + 0.35 * self.mgr_meta(z)


def fit_cf_tower(
    y_target: np.ndarray,
    train_mask: np.ndarray,
    x_np: np.ndarray,
    z_np: np.ndarray,
    dim: int = 10,
    tau: float = 5.0,
    lr: float = 0.04,
    epochs: int = 320,
    reg_proj: float = 2e-2,
    reg_mgr: float = 1e-3,
    reg_resid: float = 1e-3,
    seed: int = 42,
):
    """Train the 10D collaborative-filtering + content-prior subspace (Subspace A)."""
    set_seed(seed)
    n_mgr, n_stk = y_target.shape
    model = HybridSpace(x_np.shape[1], z_np.shape[1], n_mgr, n_stk, dim=dim)
    x_t = torch.tensor(x_np, dtype=torch.float32)
    z_t = torch.tensor(z_np, dtype=torch.float32)
    y_t = torch.tensor(y_target, dtype=torch.float32)
    tr_t = torch.tensor(train_mask, dtype=torch.float32)
    tr_idx = torch.nonzero(tr_t > 0.5, as_tuple=False).squeeze(1)
    y_tr = y_t[:, tr_idx]
    pos_pairs = torch.nonzero(y_tr > 0.5, as_tuple=False)
    m_p, s_p = pos_pairs[:, 0], pos_pairs[:, 1]

    opt = torch.optim.Adam(
        [
            {"params": model.stock_proj.parameters(), "weight_decay": reg_proj},
            {"params": [model.mgr_free, *model.mgr_meta.parameters()], "weight_decay": reg_mgr},
            {"params": [model.stock_resid], "weight_decay": reg_resid},
        ],
        lr=lr,
    )

    for _ in range(epochs):
        model.train()
        opt.zero_grad()
        m = F.normalize(model.forward_mgr(z_t), dim=1)
        s_j = F.normalize(model.forward_stock(x_t, active_resid_mask=tr_t, cold_drop=0.05), dim=1)[tr_idx]
        s_c = F.normalize(model.forward_stock(x_t, active_resid_mask=None), dim=1)[tr_idx]
        logits_j = tau * (m @ s_j.T)
        logits_c = tau * (m @ s_c.T)

        loss = 0.85 * F.binary_cross_entropy_with_logits(logits_j, y_tr) + 0.15 * F.binary_cross_entropy_with_logits(logits_c, y_tr)
        if len(m_p) > 0:
            s_n = torch.randint(0, len(tr_idx), (len(m_p), 6))
            m_n = torch.randint(0, n_mgr, (len(m_p), 6))
            is_ns = (y_tr[m_p.unsqueeze(1), s_n] < 0.5).float()
            is_nm = (y_tr[m_n, s_p.unsqueeze(1)] < 0.5).float()
            l1 = (F.softplus(-(logits_j[m_p, s_p].unsqueeze(1) - logits_j[m_p.unsqueeze(1), s_n])) * is_ns).sum() / is_ns.sum().clamp(min=1)
            l2 = (F.softplus(-(logits_j[m_p, s_p].unsqueeze(1) - logits_j[m_n, s_p.unsqueeze(1)])) * is_nm).sum() / is_nm.sum().clamp(min=1)
            loss = loss + 0.4 * (l1 + l2)
        loss.backward()
        opt.step()

    model.eval()
    with torch.no_grad():
        return (
            model.forward_mgr(z_t).numpy(),
            model.forward_stock(x_t, active_resid_mask=tr_t, cold_drop=0.0).numpy(),
        )


def fit_ipo_tower(
    y_target: np.ndarray,
    train_mask: np.ndarray,
    x_np: np.ndarray,
    z_np: np.ndarray,
    is_ipo_np: np.ndarray,
    dim: int = 6,
    tau: float = 6.0,
    lr: float = 0.03,
    epochs: int = 300,
    reg_proj: float = 2e-2,
    reg_mgr: float = 1e-3,
    reg_resid: float = 5e-3,
    cold_drop: float = 0.35,
    ipo_weight: float = 5.0,
    col_w: float = 0.6,
    row_w: float = 0.2,
    t2_w: float = 0.45,
    joint_bce_w: float = 0.45,
    seed: int = 101,
):
    """Train the 6D cold-start IPO specialist subspace (Subspace B)."""
    set_seed(seed)
    n_mgr, n_stk = y_target.shape
    model = HybridSpace(x_np.shape[1], z_np.shape[1], n_mgr, n_stk, dim=dim)
    x_t = torch.tensor(x_np, dtype=torch.float32)
    z_t = torch.tensor(z_np, dtype=torch.float32)
    y_t = torch.tensor(y_target, dtype=torch.float32)
    tr_t = torch.tensor(train_mask, dtype=torch.float32)
    stk_w = torch.tensor(np.where(is_ipo_np > 0.5, ipo_weight, 1.0), dtype=torch.float32)

    opt = torch.optim.Adam(
        [
            {"params": model.stock_proj.parameters(), "weight_decay": reg_proj},
            {"params": [model.mgr_free, *model.mgr_meta.parameters()], "weight_decay": reg_mgr},
            {"params": [model.stock_resid], "weight_decay": reg_resid},
        ],
        lr=lr,
    )

    tr_idx = torch.nonzero(tr_t > 0.5, as_tuple=False).squeeze(1)
    y_tr = y_t[:, tr_idx]
    w_tr = stk_w[tr_idx]
    pos_pairs = torch.nonzero(y_tr > 0.5, as_tuple=False)
    m_p, s_p = pos_pairs[:, 0], pos_pairs[:, 1]

    ipo_in_tr = torch.nonzero(torch.tensor(is_ipo_np)[tr_idx] > 0.5, as_tuple=False).squeeze(1)
    pop_tr = y_tr.sum(axis=0)
    pop_order = torch.argsort(pop_tr)
    rank_of_s = torch.empty_like(pop_order)
    rank_of_s[pop_order] = torch.arange(len(tr_idx))

    for _ in range(epochs):
        model.train()
        opt.zero_grad()
        m = F.normalize(model.forward_mgr(z_t), dim=1)
        s_j = F.normalize(model.forward_stock(x_t, active_resid_mask=tr_t, cold_drop=cold_drop), dim=1)[tr_idx]
        s_c = F.normalize(model.forward_stock(x_t, active_resid_mask=None), dim=1)[tr_idx]

        logits_j = tau * (m @ s_j.T)
        logits_c = tau * (m @ s_c.T)
        bce_j = F.binary_cross_entropy_with_logits(logits_j, y_tr, reduction="none")
        bce_c = F.binary_cross_entropy_with_logits(logits_c, y_tr, reduction="none")
        loss = joint_bce_w * (bce_j * w_tr.unsqueeze(0)).mean() + (1.0 - joint_bce_w) * (bce_c * w_tr.unsqueeze(0)).mean()

        if col_w > 0 and len(m_p) > 0:
            m_n = torch.randint(0, n_mgr, (len(m_p), 6))
            is_neg = (y_tr[m_n, s_p.unsqueeze(1)] < 0.5).float()
            diff = logits_c[m_p, s_p].unsqueeze(1) - logits_c[m_n, s_p.unsqueeze(1)]
            loss = loss + col_w * (F.softplus(-diff) * is_neg * w_tr[s_p].unsqueeze(1)).sum() / is_neg.sum().clamp(min=1)

        if row_w > 0 and len(m_p) > 0:
            n_tr = len(tr_idx)
            delta = torch.randint(-20, 21, (len(m_p), 6))
            neg_ranks = (rank_of_s[s_p].unsqueeze(1) + delta).clamp(0, n_tr - 1)
            s_n = pop_order[neg_ranks]
            is_neg_s = (y_tr[m_p.unsqueeze(1), s_n] < 0.5).float()
            diff_s = logits_j[m_p, s_p].unsqueeze(1) - logits_j[m_p.unsqueeze(1), s_n]
            loss = loss + row_w * (F.softplus(-diff_s) * is_neg_s).sum() / is_neg_s.sum().clamp(min=1)

        if t2_w > 0 and len(ipo_in_tr) >= 2:
            ipo_pos = torch.nonzero(y_tr[:, ipo_in_tr] > 0.5, as_tuple=False)
            if len(ipo_pos) >= 4:
                idx1 = torch.randint(0, len(ipo_pos), (200,))
                idx2 = torch.randint(0, len(ipo_pos), (200,))
                mi, sa_rel = ipo_pos[idx1, 0], ipo_pos[idx1, 1]
                mj, sb_rel = ipo_pos[idx2, 0], ipo_pos[idx2, 1]
                sa, sb = ipo_in_tr[sa_rel], ipo_in_tr[sb_rel]
                valid_pair = (sa != sb) & (y_tr[mi, sb] < 0.5) & (y_tr[mj, sa] < 0.5)
                if valid_pair.any():
                    mi, mj, sa, sb = mi[valid_pair], mj[valid_pair], sa[valid_pair], sb[valid_pair]
                    diff_t2 = (logits_c[mi, sa] - logits_c[mi, sb]) - (logits_c[mj, sa] - logits_c[mj, sb])
                    loss = loss + t2_w * F.softplus(-diff_t2).mean()

        loss.backward()
        opt.step()

    model.eval()
    with torch.no_grad():
        return (
            model.forward_mgr(z_t).numpy(),
            model.forward_stock(x_t, active_resid_mask=tr_t, cold_drop=0.0).numpy(),
        )


def main() -> None:
    companies = pd.read_csv(os.path.join(HERE, "data", "companies.csv"), dtype={"sec_cik": str})
    managers = pd.read_csv(os.path.join(HERE, "data", "manager_info.csv"), dtype={"sec_cik": str})
    holdings = pd.read_csv(os.path.join(HERE, "data", "holdings.csv"))
    ext = pd.read_parquet(os.path.join(HERE, "external.parquet"))

    # Align external.parquet strictly to companies order
    ext = companies[["stock_id"]].merge(ext, on="stock_id", how="left")

    # Enforce strict 2026-03-02 public holdings cutoff
    holdings = holdings[holdings["filing_date"] <= HOLDINGS_CUTOFF].copy()

    mgr_ids = managers["manager_id"].tolist()
    stk_ids = companies["stock_id"].tolist()
    mgr_idx = {m: i for i, m in enumerate(mgr_ids)}
    stk_idx = {s: i for i, s in enumerate(stk_ids)}

    quarters = sorted(holdings["quarter_end"].unique().tolist())
    h_q = {}
    for q in quarters:
        mat = np.zeros((len(mgr_ids), len(stk_ids)), dtype=np.float32)
        sub = holdings[holdings["quarter_end"] == q]
        for m, s in zip(sub["manager_id"], sub["stock_id"]):
            mat[mgr_idx[m], stk_idx[s]] = 1.0
        h_q[q] = mat
    h_any = np.maximum.reduce([h_q[q] for q in quarters])

    train_mask = (companies["status"] != "ipo_2026").to_numpy()
    is_ipo_np = (companies["status"] != "established").to_numpy(dtype=np.float32)

    x_np = build_stock_features(companies, ext, train_mask, n_pca=16)
    z_np = build_manager_features(managers, companies, h_q, h_any, train_mask, quarters)

    ma, sa = fit_cf_tower(h_any, train_mask, x_np, z_np, dim=10, reg_resid=1e-3, seed=SEED)
    mb, sb = fit_ipo_tower(h_any, train_mask, x_np, z_np, is_ipo_np, dim=6, seed=SEED + 59)

    ma = ma / np.maximum(np.linalg.norm(ma, axis=1, keepdims=True), 1e-8)
    sa = sa / np.maximum(np.linalg.norm(sa, axis=1, keepdims=True), 1e-8)
    mb = mb / np.maximum(np.linalg.norm(mb, axis=1, keepdims=True), 1e-8)
    sb = sb / np.maximum(np.linalg.norm(sb, axis=1, keepdims=True), 1e-8)

    w_b = 0.8
    m_final = np.hstack([ma, w_b * mb])
    s_final = np.hstack([sa, w_b * sb])
    m_final = m_final / np.maximum(np.linalg.norm(m_final, axis=1, keepdims=True), 1e-8)
    s_final = s_final / np.maximum(np.linalg.norm(s_final, axis=1, keepdims=True), 1e-8)

    dims = [f"d{j}" for j in range(1, 17)]
    stocks_df = pd.DataFrame(s_final, columns=dims)
    stocks_df.insert(0, "stock_id", stk_ids)
    managers_df = pd.DataFrame(m_final, columns=dims)
    managers_df.insert(0, "manager_id", mgr_ids)

    stocks_df.to_csv(os.path.join(HERE, "stocks.csv"), index=False, float_format="%.8f", encoding="utf-8")
    managers_df.to_csv(os.path.join(HERE, "managers.csv"), index=False, float_format="%.8f", encoding="utf-8")
    print("Wrote stocks.csv and managers.csv successfully.")


if __name__ == "__main__":
    main()
