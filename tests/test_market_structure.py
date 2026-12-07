import numpy as np
import pandas as pd
from mainline_scanner.market_structure import sessions_to,board_panel,index_structure,member_structure,stock_code

DAY=pd.Timestamp("2025-05-30")

def fixture(n=12,total=12):
    days=sessions_to(DAY,81)
    returns=np.tile([.01,-.02],41)[:len(days)]
    benchmark=pd.Series(100*np.cumprod(1+returns),index=days)
    boards=pd.DataFrame({"kind":"industry","code":[f"B{i}" for i in range(total)]})
    h={}
    for i in range(n):
        h[("industry",f"B{i}")]=pd.DataFrame({"date":days,"close":100*np.cumprod(1+returns*(.4 if i==0 else 1+i*.04)),"data_source":"原始"})
    market=pd.DataFrame({"date":days,"benchmark_close":benchmark.values})
    return days,boards,h,market

def test_fixed_cohort_missing_data_and_future_bars():
    days,boards,h,m=fixture(n=12,total=20)
    panel,b=board_panel(boards,h,m,DAY)
    a,_=index_structure(panel,b,boards)
    assert len(a)==20 and (a["matched_count"]==12).all()
    assert np.allclose(a["coverage"],.6)
    assert a["narrowing_watch"].isna().all() and a["expansion_watch"].isna().all()
    future=DAY+pd.Timedelta(days=3)
    for k in h:
        h[k]=pd.concat([h[k],pd.DataFrame({"date":[future],"close":[99999],"data_source":["原始"]})],ignore_index=True)
    panel2,b2=board_panel(boards,h,m,DAY)
    pd.testing.assert_frame_equal(panel,panel2)
    h[("industry","B0")]=h[("industry","B0")].iloc[1:]
    panel3,_=board_panel(boards,h,m,DAY)
    assert panel3.shape[1]==11

def test_defensive_is_behavior_not_industry_name():
    days,boards,h,m=fixture()
    panel,b=board_panel(boards,h,m,DAY)
    _,behavior=index_structure(panel,b,boards)
    d=behavior.set_index("code").loc["B0"]
    assert .39<d.beta60<.41 and d.down_hit_ratio==1
    assert d.index_behavior=="防御性相对强势候选"

def test_core_is_selected_from_prior_window_not_current_winners():
    days=sessions_to(DAY,10)
    codes={str(i).zfill(6) for i in range(20)}
    h={}
    for c in sorted(codes):
        i=int(c)
        ret=[2.]*5+[2.]*5 if i<3 else [-.3]*5+([-1.]*5 if i!=19 else [4.]*5)
        h[c]=pd.DataFrame({"return_pct":ret,"amount":[100.]*10},index=days)
    b=pd.Series(100*np.cumprod([.999]*10),index=days)
    result=member_structure(codes,h,b,DAY,.1)
    assert result["member_type"]=="核心抱团候选"
    assert set(result["core_codes"].split(","))=={"000000","000001","000002"}
    assert result["relative_breadth_1d"]>0
    assert member_structure(codes,dict(list(h.items())[:10]),b,DAY)["member_type"]=="成分数据不足"
    for frame in h.values(): frame["return_pct"]=1.
    assert member_structure(codes,h,b,DAY)["member_type"]=="全面扩散候选"

def test_stock_namespace():
    assert stock_code("688001")=="sh.688001"
    assert stock_code("300001")=="sz.300001"
    assert stock_code("399001") is None


def test_broad_collapse_does_not_require_widening_top_premium():
    days=sessions_to(DAY,81)
    n=20
    # All boards initially rise together, then lose participation together.
    bm=np.r_[np.zeros(75),[-.002]*6]
    benchmark=pd.Series(100*np.cumprod(1+bm),index=days)
    board_returns=np.r_[np.zeros(70),[.012]*6,[-.03]*5]
    panel=pd.DataFrame({("concept",str(i)):100*np.cumprod(1+board_returns) for i in range(n)},index=days)
    panel.columns=pd.MultiIndex.from_tuples(panel.columns)
    boards=pd.DataFrame({"kind":["concept"]*n,"code":[str(i) for i in range(n)]})
    summary,_=index_structure(panel,benchmark,boards)
    row=summary.iloc[-1]
    assert bool(row["collapse_watch"])
    assert not bool(row["narrowing_watch"])
    assert row["breadth_risk_state"]=="广泛强势瓦解"
    boards=pd.concat([boards,pd.DataFrame({"kind":["concept"]*n,"code":[str(i+n) for i in range(n)]})])
    summary,_=index_structure(panel,benchmark,boards)
    assert pd.isna(summary.iloc[-1]["collapse_watch"])


def test_short_term_slowdown_is_not_confirmed_decay():
    from mainline_scanner.analysis import classify_pullback
    d={"lifecycle":"Mainline","slope_3d":-1.,"acceleration":-2.,"ret_5d_prior_3d":8.,"ret_10d_prior_3d":12.,
       "mainline_score":81.,"prior_ret5_rank":.9,"prior_support10":95.,"prior_ma20":100.,"prior_vol20_pct":2.,
       "last_close":105.,"rs_accel_3d":-1.,"rs_5d":3.,"ret_3d":-2.,"ret_10d":8.,"amount_ratio_1_prior20":.8}
    a=classify_pullback(pd.DataFrame([d]))
    assert a.iloc[0]["lifecycle"]=="Pullback"
    assert a.iloc[0]["legacy_lifecycle"]=="Decay"
    a=classify_pullback(pd.DataFrame([{**d,"amount_ratio_1_prior20":1.5}]))
    assert a.iloc[0]["lifecycle"]=="Divergence"
    a=classify_pullback(pd.DataFrame([{**d,"last_close":90.,"rs_5d":-3.,"ret_3d":-8.}]))
    assert a.iloc[0]["lifecycle"]=="Decay"
    a=classify_pullback(pd.DataFrame([{**d,"last_close":90.,"rs_5d":-3.,"ret_3d":-8.,"prior_support10":np.nan}]))
    assert a.iloc[0]["lifecycle"]!="Decay"


def test_licensed_index_and_constituent_identity():
    import pytest
    from mainline_scanner.licensed_data import LicensedTHS
    from types import SimpleNamespace
    catalog=pd.DataFrame({"ts_code":["886058.TI"],"name":["华为昇腾"],"count":[2],"type":["N"],"exchange":["A"]})
    member=pd.DataFrame({"ts_code":["886058.TI"]*2,"con_code":["000001.SZ","600001.SH"]})
    api=SimpleNamespace(ths_index=lambda **kw:catalog,ths_member=lambda **kw:member)
    source=LicensedTHS(api)
    assert source.members("concept","华为昇腾")[0]=={"000001","600001"}
    with pytest.raises(LookupError): source.members("concept","华为昇腾",index_code="885957")
    with pytest.raises(LookupError): source.members("concept","算力")
    api.ths_member=lambda **kw:member.iloc[:1]
    with pytest.raises(ValueError): source.members("concept","华为昇腾")


def test_category_scope_keeps_observed_score_but_excludes_incomplete_industry():
    from mainline_scanner.market_structure import apply_coverage_scope
    boards=pd.DataFrame({"kind":["industry"]*5+["concept"]*2,"code":["a","b","c","d","e","x","y"]})
    scored=pd.DataFrame({"kind":["industry","concept","concept"],"code":["a","x","y"],
                         "history_source":"同花顺","research_pool":["当前主线","当前主线","风险观察"],
                         "lifecycle":["Mainline","Mainline","Decay"],"mainline_score":[83,81,60]})
    result=apply_coverage_scope(scored,boards)
    assert result.iloc[0]["research_pool"]=="低覆盖样本观察"
    assert result.iloc[0]["lifecycle"]=="Mainline"
    assert result.iloc[0]["mainline_score"]==83
    assert not bool(result.iloc[0]["category_rank_eligible"])
    assert result.iloc[1]["research_pool"]=="当前主线"
    assert result.iloc[2]["research_pool"]=="风险观察"


def test_market_sample_uses_one_day_and_keeps_rng_order(monkeypatch):
    from mainline_scanner import market_structure as ms
    import time
    class Result:
        error_code="0"
        fields=["code","tradeStatus"]
        def __init__(self):
            self.rows=iter([[f"sz.{i:06d}","1"] for i in range(1,101)])
        def next(self):
            self.row=next(self.rows,None)
            return self.row is not None
        def get_row_data(self):
            return self.row
    class BS:
        def query_all_stock(self,**kwargs): return Result()
    calls=[]
    def fake(bs,code,days):
        assert len(days)==1
        calls.append(code)
        return pd.DataFrame({"return_pct":[1.]},index=days)
    monkeypatch.setattr(ms,"stock_history",fake)
    days=ms.sessions_to(DAY,10)
    result,cache=ms.sample_market_breadth(BS(),DAY,days,time.monotonic()+10)
    assert len(calls)==80 and calls!=sorted(calls)
    assert result["market_sample_attempted"]==80
    assert result["market_breadth_value"]==1
    assert cache=={}


def test_persistence_distinguishes_start_follow_through_and_giveback():
    from mainline_scanner.market_structure import persistence_evidence
    days=sessions_to(DAY,42)
    base=np.resize(np.array([.002,-.002]),42)
    base[-4:]=[.05,.01,.01,.01]
    boards=pd.DataFrame({"kind":["concept"]*2,"code":["a","b"]})
    m=pd.DataFrame({"date":days,"benchmark_close":100.})
    h={}
    for code in ("a","b"):
        rr=base.copy()
        if code=="b": rr[-3:]=[-.04,-.01,0.]
        h[("concept",code)]=pd.DataFrame({"date":days,"close":100*np.cumprod(1+rr),"amount":100.,"data_source":"原始"})
    out=persistence_evidence(boards,h,m,DAY).set_index("code")
    assert out.loc["a","persistence_state"]=="延续证据较强"
    assert out.loc["b","persistence_state"]=="回吐警惕"
    assert out.loc["a","burst_age"]==3
    assert out.loc["b","burst_age"]==3
    # History after as_of does not change a prior observation.
    day0=days[-4]
    extra=sessions_to(day0,42)
    for k,f in h.items():
        pre=extra[~extra.isin(days)]
        h[k]=pd.concat([pd.DataFrame({"date":pre,"close":[100.]*len(pre),"amount":100.,"data_source":"原始"}),f],ignore_index=True)
    m=pd.DataFrame({"date":extra.union(days),"benchmark_close":100.})
    start=persistence_evidence(boards,h,m,day0).set_index("code")
    assert start.loc["a","persistence_state"]=="启动当日/待验证"
    assert pd.isna(start.loc["a","follow_excess_pp"])
    assert start.loc["a","burst_age"]==0
    no_benchmark=persistence_evidence(boards,h,pd.DataFrame(),DAY)
    assert no_benchmark["persistence_state"].eq("日线/基准不足").all()
