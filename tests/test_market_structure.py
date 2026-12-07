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
