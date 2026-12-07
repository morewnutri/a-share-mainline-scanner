"""Objective market confirmation, rotation and decay signals."""
from __future__ import annotations

import numpy as np
import pandas as pd

MARKET_CONFIRMATION_WEIGHTS = {"confirm_trend": .30, "confirm_relative_strength": .20,
                               "confirm_persistence": .15, "confirm_volume": .20,
                               "confirm_breadth": .15}
EXHAUSTION_WEIGHTS = {"risk_trend": .25, "risk_relative": .20, "risk_volume": .15,
                      "risk_distribution": .25, "risk_crowding": .15}


def _rank(values: pd.Series) -> pd.Series:
    v = pd.to_numeric(values, errors="coerce")
    if v.notna().sum() < 3:
        return pd.Series(np.where(v.notna(), .5, np.nan), index=v.index)
    return v.rank(pct=True)


def _combine(frame: pd.DataFrame, weights: dict[str, float]) -> tuple[pd.Series, pd.Series]:
    values = pd.DataFrame({key: pd.to_numeric(frame[key], errors="coerce") for key in weights})
    weight = pd.Series(weights)
    available = values.notna().mul(weight).sum(axis=1)
    raw = values.fillna(0).mul(weight).sum(axis=1).div(available.replace(0, np.nan)) * 100
    coverage = available / weight.sum()
    return 50 + (raw - 50) * coverage, coverage


def add_quant_radar(scored: pd.DataFrame) -> pd.DataFrame:
    if scored.empty:
        return scored
    blocks = []
    for _, g in scored.groupby(["kind", "history_source"], sort=False):
        x = g.copy()
        x["confirm_trend"] = pd.to_numeric(x["mainline_score"], errors="coerce") / 100
        market_rs=pd.to_numeric(x.get("rs_market_5d",pd.Series(np.nan,index=x.index)),errors="coerce")
        # Use benchmark only when the entire peer group has it; otherwise same-source peers.
        x["confirm_relative_strength"] = _rank(market_rs if market_rs.notna().all() else x["rs_5d"])
        x["confirm_persistence"] = pd.to_numeric(x.get("top_rank_days_10", np.nan), errors="coerce")
        x["confirm_volume"] = _rank(x["amount_ratio_5_20"])
        x["confirm_breadth"] = pd.to_numeric(x.get("breadth", np.nan), errors="coerce")
        x["market_confirmation_score"], x["market_confirmation_coverage"] = _combine(x, MARKET_CONFIRMATION_WEIGHTS)
        x["market_confirmation_rank_score"] = x["market_confirmation_score"]
        x["risk_trend"] = pd.Series(np.where(x["slope_3d"] < 0, np.minimum(-x["slope_3d"] / 2, 1), 0), index=x.index).where(x["slope_3d"].notna())
        x["risk_relative"] = pd.Series(np.where(x["rs_5d"] < 0, np.minimum(-x["rs_5d"] / 10, 1), 0), index=x.index).where(x["rs_5d"].notna())
        x["risk_volume"] = pd.Series(np.where(x["amount_ratio_5_20"] < .8, np.minimum((.8 - x["amount_ratio_5_20"]) / .8, 1), 0), index=x.index).where(x["amount_ratio_5_20"].notna())
        def c(name):
            return pd.to_numeric(x.get(name,pd.Series(np.nan,index=x.index)),errors="coerce")
        activity=c("amount_ratio_5_prior20"); eff=c("price_efficiency_5d"); clv=c("mean_clv_3d")
        x["risk_distribution"]=((activity-1).clip(0,1)*.4+(1-eff.clip(-1,1))/2*.35+((.5-clv)/.5).clip(0,1)*.25).where(activity.notna() & eff.notna() & clv.notna())
        x["risk_crowding"]=(c("crowding_penalty")/18).clip(0,1)
        x["exhaustion_score"], x["exhaustion_coverage"] = _combine(x, EXHAUSTION_WEIGHTS)
        x["exhaustion_rank_score"] = x["exhaustion_score"]
        x["risk_alert"] = (x["exhaustion_coverage"] >= .75) & (x["exhaustion_score"] >= 70)
        # Diffusion is a strong established trend candidate, not a failed ignition.
        # Do not promote it to confirmed Mainline or remove independent risk flags.
        x["research_pool"] = np.select(
            [x["risk_alert"] | x["lifecycle"].isin(["Decay","Crowded"]), x["lifecycle"].eq("Mainline"),
             x["lifecycle"].isin(["Pullback","Divergence"]), x["lifecycle"].eq("Diffusion"), x["lifecycle"].eq("Ignition"), x["lifecycle"].eq("Seed")],
            ["风险观察","当前主线","强势调整/分歧","扩散强势观察","新主线形成","潜伏观察"],default="普通观察")
        x["research_permission"] = "研究候选；无独立开仓授权"
        x["quant_phase"] = np.select(
            [x["lifecycle"].eq("Mainline"), x["lifecycle"].isin(["Seed", "Ignition"]),
             x["lifecycle"].eq("Decay")], ["确认主线", "量化火种", "退潮风险"], default="量化观察")
        blocks.append(x)
    return pd.concat(blocks, ignore_index=True)


def add_switch_signals(scored: pd.DataFrame) -> pd.DataFrame:
    """Stateless handoff candidate, not evidence of actual inter-sector money transfer."""
    out=scored.copy()
    out["confirmation_change"]=pd.to_numeric(out.get("market_confirmation_score_delta_1d",np.nan),errors="coerce")
    out["turnover_change"]=pd.to_numeric(out.get("amount_share_delta_1d",np.nan),errors="coerce")
    out["switch_score"]=np.nan
    out["switch_from"]=""
    out["switch_reason"]="未发现同时满足旧强转弱和新强形成条件的候选"
    for _,g in out.groupby(["kind","history_source"]):
        def c(name):
            return pd.to_numeric(g.get(name,pd.Series(np.nan,index=g.index)),errors="coerce")
        prior=c("ret_5d_prior_3d")
        if prior.notna().sum()<3:
            continue
        # Previous five-day leader as of T-3, not today's leader or a saved snapshot.
        leaders=g.index[(prior.rank(pct=True)>=.8) & (prior>0) & (c("rs_accel_3d")<0) & (c("slope_3d")<0)]
        if not len(leaders):
            continue
        leader=prior.loc[leaders].idxmax()
        eligible=g["lifecycle"].isin(["Seed","Ignition"]) & g.get("ignition_gate",False) & (c("rs_accel_3d")>0) & (c("exhaustion_score")<60)
        if "research_pool" in g:
            eligible &= g["research_pool"].isin(["新主线形成","潜伏观察"])
        for idx in g.index[eligible]:
            if idx==leader:
                continue
            out.at[idx,"switch_from"]=str(out.at[leader,"name"])
            out.at[idx,"switch_score"]=out.at[idx,"ignition_score"]
            out.at[idx,"switch_reason"]="旧领先板块相对/短趋势恶化，新板块绝对上行且量价点火；仅候选，未证明资金迁移"
    return out
