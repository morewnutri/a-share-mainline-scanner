import numpy as np
import pandas as pd
import exchange_calendars as xcals

from mainline_scanner.analysis import build_metric_table, score_boards
from mainline_scanner.market_metrics import enrich_market_history
from mainline_scanner.quant_scores import add_quant_radar, add_switch_signals
from mainline_scanner.backtest import replay_rotation_daily


def fixture():
    cal=xcals.get_calendar("XSHG")
    dates=pd.DatetimeIndex(cal.sessions_in_range("2025-01-02","2025-05-30")).tz_localize(None).normalize()
    boards=[]; histories={}
    for i in range(8):
        code=f"B{i}"
        boards.append({"kind":"industry","code":code,"name":code,"breadth":.9})
        x=np.arange(len(dates),dtype=float)
        c=100*np.exp((i-4)*.0005*x + (i-3)*.00005*np.maximum(x-50,0)**2 + .005*np.sin(x+i))
        amount=100+np.maximum(x-50,0)*(i+1)
        histories[("industry",code)]=pd.DataFrame({"date":dates,"close":c,"high":c*1.01,"low":c*.99,"amount":amount})
    return pd.DataFrame(boards),histories


def test_replay_has_no_future_signal_leak(tmp_path):
    boards,histories=fixture()
    a=replay_rotation_daily(boards,histories,pd.DataFrame(),tmp_path/"a",count=30)
    original=pd.read_csv(a["rotation_replay"])
    cutoff=next(iter(histories.values()))["date"].iloc[-2]
    for h in histories.values():
        h.loc[h["date"]>cutoff,["close","high","low"]]*=1.5
    b=replay_rotation_daily(boards,histories,pd.DataFrame(),tmp_path/"b",count=30)
    changed=pd.read_csv(b["rotation_replay"])
    before=original[original["日期"]<=str(cutoff.date())].reset_index(drop=True)
    after=changed[changed["日期"]<=str(cutoff.date())].reset_index(drop=True)
    pd.testing.assert_frame_equal(before,after)
    summary=pd.read_csv(a["rotation_validation_summary"])
    assert set(summary["模型"]) >= {"新模型","5日动量","相对强度加速度"}
    assert summary["有效候选次数"].le(summary["信号次数"]).all()


def test_no_switch_to_declining_candidate():
    frame=pd.DataFrame({"kind":["industry"]*3,"history_source":["same"]*3,
        "name":["旧主线","弱势","新方向"],"ret_5d_prior_3d":[8,0,1],
        "rs_accel_3d":[-2,1,3],"slope_3d":[-.5,-.1,.4],
        "lifecycle":["Decay","Seed","Ignition"],"ignition_gate":[False,False,True],
        "exhaustion_score":[70,30,20],"ignition_score":[40,80,77]})
    result=add_switch_signals(frame)
    assert pd.isna(result.loc[1,"switch_score"])
    assert result.loc[2,"switch_from"]=="旧主线"
    assert result.loc[2,"switch_score"]==77


def test_missing_market_benchmark_uses_same_source_peers():
    boards,histories=fixture()
    scored=add_quant_radar(score_boards(enrich_market_history(
        build_metric_table(boards,histories,pd.DataFrame()),histories,pd.DataFrame())))
    assert scored["confirm_relative_strength"].notna().all()
