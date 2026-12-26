"""V4 independent structural observations. No scores or execution permissions are changed."""
from __future__ import annotations
import logging
import time
import re
from pathlib import Path
import numpy as np
import pandas as pd
import exchange_calendars as xcals

LOG=logging.getLogger(__name__)
PARAMS={"coverage":.8,"min_peers":10,"relative_strength_pp":2.0,"min_stock_coverage":.8,
        "min_members":10,"core_min_count":3,"core_excess_pp":3.0,"core_persistence":.6,
        "broad_positive":.6,"defensive_beta":.7,
        "defensive_vol_ratio":.8,"narrowing_pp":10.0,"weak_positive_pct":20.0,"weak_strong_pct":10.0,"forward_sigma":2.0,"member_budget":400,
        "board_budget":20,"time_budget_seconds":240}

def sessions_to(day,n):
    cal=xcals.get_calendar("XSHG")
    day=pd.Timestamp(day).normalize()
    return pd.DatetimeIndex(cal.sessions_in_range(day-pd.Timedelta(days=n*3+20),day)).tz_localize(None).normalize()[-n:]

def board_panel(boards,histories,market,day):
    """Fixed current-universe cohort; full aligned history, no forward fill or synthetic indices."""
    days=sessions_to(day,81)
    records=[]
    for row in boards.itertuples():
        key=(str(row.kind),str(row.code))
        h=histories.get(key)
        if h is None or h.empty:
            continue
        sources=h["data_source"].dropna().astype(str).unique() if "data_source" in h else []
        if len(sources)!=1 or "合成" in sources[0] or not sources[0]:
            continue
        dates=pd.to_datetime(h["date"],errors="coerce").dt.normalize()
        if dates.duplicated().any():
            continue
        p=pd.Series(pd.to_numeric(h["close"],errors="coerce").values,index=dates).reindex(days)
        if p.isna().any() or (p<=0).any():
            continue
        records.append((key,p))
    panel=pd.DataFrame({key:p for key,p in records},index=days)
    if not panel.empty:
        panel.columns=pd.MultiIndex.from_tuples(panel.columns,names=["kind","code"])
    benchmark=pd.Series(np.nan,index=days)
    if not market.empty and {"date","benchmark_close"}.issubset(market):
        m=market.copy()
        m["date"]=pd.to_datetime(m["date"]).dt.normalize()
        if not m["date"].duplicated().any():
            benchmark=pd.to_numeric(m.set_index("date")["benchmark_close"],errors="coerce").reindex(days)
            benchmark=benchmark.where(benchmark>0)
    return panel,benchmark

def index_structure(panel,benchmark,boards,replay_days=20):
    """20-session descriptive breadth; current surviving directory, not point-in-time backtest."""
    rows=[]; behavior=[]
    if panel.empty:
        return pd.DataFrame(columns=["date","kind","coverage","quality"]),pd.DataFrame(columns=["kind","code","index_behavior"])
    br=benchmark.pct_change(fill_method=None)
    b5=benchmark.pct_change(5,fill_method=None)*100
    for kind in ("industry","concept"):
        keys=[key for key in panel if key[0]==kind]
        total=int(boards["kind"].eq(kind).sum())
        n=len(keys)
        coverage=n/total if total else 0.
        quality="样本可比/目录未必完整" if coverage>=PARAMS["coverage"] and n>=PARAMS["min_peers"] else "覆盖不足/不可外推"
        if not keys:
            continue
        px=panel[keys]; r=px.pct_change(fill_method=None); r5=px.pct_change(5,fill_method=None)*100
        previous_leaders=None
        for day in panel.index[-replay_days:]:
            ret=r.loc[day]; five=r5.loc[day]
            rs=five-b5.loc[day]
            strong=(five>0)&(rs>=PARAMS["relative_strength_pp"]) if pd.notna(b5.loc[day]) else None
            top=five.nlargest(max(1,int(np.ceil(n*.1))))
            leaders=set(str(k) for k in five.index[strong]) if strong is not None else None
            retention=len(leaders & previous_leaders)/len(previous_leaders) if leaders is not None and previous_leaders else np.nan
            previous_leaders=leaders
            sample=r.loc[:day].tail(60); bm=br.loc[:day].tail(60)
            defensive_count=defensive_share=outperform_count=np.nan
            if len(bm.dropna())>=40 and bm.var()>0 and (bm<0).sum()>=10 and pd.notna(b5.loc[day]):
                beta=sample.apply(lambda v:v.cov(bm))/bm.var()
                vr=sample.std()/bm.std()
                down=sample.loc[bm<0].sub(bm[bm<0],axis=0)
                defensive=(beta.between(0,PARAMS["defensive_beta"]))&(vr<=PARAMS["defensive_vol_ratio"])&(down.mean()>0)&((down>0).mean()>=.6)&(rs>0)
                defensive_count=int(defensive.sum())
                outperform=(rs>0)
                outperform_count=int(outperform.sum())
                defensive_share=float((defensive & outperform).sum()/outperform.sum()*100) if outperform.any() else np.nan
            rows.append({"date":day.date().isoformat(),"kind":kind,"target_count":total,"matched_count":n,
                         "coverage":coverage,"quality":quality,"positive_board_pct":float((ret>0).mean()*100),
                         "positive_5d_board_pct":float((five>0).mean()*100),"median_5d_pct":float(five.median()),
                         "strong_board_pct":float(strong.mean()*100) if strong is not None else np.nan,
                         "top_decile_gap_pp":float(top.mean()-five.median()),"benchmark_5d_pct":b5.loc[day],
                         "leader_retention_pct":retention*100,"defensive_count":defensive_count,"outperform_count":outperform_count,"defensive_share_all_boards_pct":defensive_count/n*100,"defensive_share_of_outperformers_pct":defensive_share})
        for key in keys:
            rr=r[key].tail(60); bm=br.tail(60)
            pair=pd.concat([rr,bm],axis=1).dropna()
            beta=vol=down_excess=down_hit=np.nan
            down_n=0
            if len(pair)>=40 and pair.iloc[:,1].var()>0:
                a,b=pair.iloc[:,0],pair.iloc[:,1]
                beta=a.cov(b)/b.var(); vol=a.std()/b.std()
                falling=b<0; down_n=int(falling.sum())
                if down_n>=10:
                    diff=a[falling]-b[falling]
                    down_excess=float(diff.mean()*100); down_hit=float((diff>0).mean())
            excess=float(r5[key].iloc[-1]-b5.iloc[-1]) if pd.notna(b5.iloc[-1]) else np.nan
            defensive=bool(pd.notna(beta) and 0<=beta<=PARAMS["defensive_beta"] and vol<=PARAMS["defensive_vol_ratio"] and down_n>=10 and down_excess>0 and down_hit>=.6 and excess>0)
            behavior.append({"kind":key[0],"code":key[1],"beta60":beta,"vol_ratio60":vol,"down_sessions":down_n,
                             "down_excess_pp":down_excess,"down_hit_ratio":down_hit,"benchmark_excess5_pp":excess,
                             "index_behavior":"防御性相对强势候选" if defensive else "未确认防御性质" if pd.notna(beta) else "基准/样本不足"})
    out=pd.DataFrame(rows)
    if not out.empty:
        out["strong_width_change_5d_pp"]=out.groupby("kind")["strong_board_pct"].diff(5)
        out["gap_change_5d_pp"]=out.groupby("kind")["top_decile_gap_pp"].diff(5)
        out["defensive_share_change_5d_pp"]=out.groupby("kind")["defensive_share_of_outperformers_pct"].diff(5)
        out["defensive_count_change_5d"]=out.groupby("kind")["defensive_count"].diff(5)
        # Separate concentration from broad loss of participation. Falling head premium
        # cannot negate a broad collapse. Level and change are independent evidence.
        out["narrowing_watch"]=(out["strong_width_change_5d_pp"]<=-PARAMS["narrowing_pp"])&(out["gap_change_5d_pp"]>0)
        out["broad_weakness_watch"]=out["positive_5d_board_pct"].le(PARAMS["weak_positive_pct"])&out["median_5d_pct"].lt(0)&out["strong_board_pct"].le(PARAMS["weak_strong_pct"])
        out["collapse_watch"]=out["broad_weakness_watch"]&out["strong_width_change_5d_pp"].le(-PARAMS["narrowing_pp"])
        out["breadth_risk_state"]=np.select([out["collapse_watch"],out["broad_weakness_watch"],out["narrowing_watch"]],
            ["广泛强势瓦解","广泛弱势","头部集中/收窄"],default="未触发上述风险")
        out["collapse_watch"]=out["collapse_watch"].astype("boolean").where(out["strong_width_change_5d_pp"].notna())
        # A shrinking denominator alone does not establish defensive rotation.
        out["defensive_rotation_legacy_watch"]=out["defensive_share_change_5d_pp"].ge(10)&out["benchmark_5d_pct"].lt(0)
        out["defensive_rotation_watch"]=out["defensive_rotation_legacy_watch"]&out["defensive_count_change_5d"].gt(0)
        out["expansion_watch"]=out["strong_width_change_5d_pp"].ge(10)&out["positive_5d_board_pct"].ge(60)
        out["narrowing_watch"]=out["narrowing_watch"].astype("boolean").where(out["strong_width_change_5d_pp"].notna() & out["gap_change_5d_pp"].notna())
        out["defensive_rotation_watch"]=out["defensive_rotation_watch"].astype("boolean").where(out["defensive_share_change_5d_pp"].notna() & out["benchmark_5d_pct"].notna())
        out["expansion_watch"]=out["expansion_watch"].astype("boolean").where(out["strong_width_change_5d_pp"].notna())
        out["signal_quality"]=np.where(out["quality"].str.startswith("样本可比") & out["benchmark_5d_pct"].notna(),"研究可用/非全A个股广度","仅样本描述，不产生市场提示")
        for c in ("narrowing_watch","defensive_rotation_watch","defensive_rotation_legacy_watch","expansion_watch","broad_weakness_watch","collapse_watch"):
            out[c]=out[c].astype("boolean").where(out["signal_quality"].str.startswith("研究可用"))
        out.loc[~out["signal_quality"].str.startswith("研究可用"),"breadth_risk_state"]="数据不足/不判断"
        # Distinguish a persistent condition from its onset; unknown preceding days do not count as a transition.
        for col in ("collapse_watch","narrowing_watch","broad_weakness_watch"):
            previous=out.groupby("kind")[col].shift(1)
            out[col.replace("_watch","_onset")]=(out[col]&~previous).where(out[col].notna()&previous.notna())
    return out,pd.DataFrame(behavior)

def validate_structure(summary,benchmark,horizon=5):
    """Fixed-rule comparison against independent forward benchmark downside.
    Research only: overlapping windows, present-vintage cohort, no optimization.
    """
    result=[]
    if summary.empty: return result
    px=benchmark.sort_index()
    vol=px.pct_change(fill_method=None).rolling(20,min_periods=20).std()
    for kind,g in summary.groupby("kind"):
        samples=[]
        for row in g.to_dict("records"):
            if not str(row.get("signal_quality","")).startswith("研究可用"): continue
            day=pd.Timestamp(row["date"])
            if day not in px.index: continue
            i=px.index.get_loc(day)
            future=px.iloc[i+1:i+1+horizon]
            if len(future)!=horizon or future.isna().any() or not np.isfinite(px.iloc[i]) or not np.isfinite(vol.iloc[i]) or vol.iloc[i]<=0: continue
            old=row.get("narrowing_watch")
            collapse=row.get("collapse_watch")
            onset=row.get("collapse_onset")
            narrow_onset=row.get("narrowing_onset")
            if pd.isna(old) or pd.isna(collapse): continue
            # Compare on identical eligible days. A future closing decline of two
            # preceding daily standard deviations is independent of board labels.
            event=float(future.min()/px.iloc[i]-1)<=-PARAMS["forward_sigma"]*float(vol.iloc[i])
            samples.append((event,bool(old),bool(old or collapse or row["broad_weakness_watch"]),bool(old or collapse),True,None if pd.isna(onset) or pd.isna(narrow_onset) else bool(onset or narrow_onset)))
        for label,col in (("原收窄",1),("收窄+瓦解+广泛弱势",2),("收窄+瓦解（不含持续弱势）",3),("每日预警基准",4),("收窄/瓦解首次触发",5)):
            eligible=[x for x in samples if x[col] is not None]
            n=len(eligible); events=sum(x[0] for x in eligible); alerts=sum(x[col] for x in eligible)
            tp=sum(x[0] and x[col] for x in eligible)
            result.append({"kind":kind,"model":label,"eligible_days":n,"risk_days":events,
                           "alert_days":alerts,"correct_alert_days":tp,"false_alert_days":alerts-tp,
                           "precision":tp/alerts if alerts else None,"recall":tp/events if events else None,
                           "false_positive_rate":(alerts-tp)/(n-events) if n>events else None,
                           "alert_rate":alerts/n if n else None,
                           "risk_base_rate":events/n if n else None,"horizon":horizon})
    return result


def stock_code(value):
    """Explicit A-share exchange prefixes; no guessed index or B-share code."""
    s=str(value)
    if not re.fullmatch(r"\d{6}",s):
        return None
    if s.startswith(("600","601","603","605","688","689")): return "sh."+s
    if s.startswith(("000","001","002","003","300","301")): return "sz."+s
    if s.startswith(("43","83","87","88","92")): return "bj."+s
    return None

def _public_membership(provider,row,deadline=None):
    """Current provider directory, not an archived membership. Fail closed on ambiguous or incomplete pages."""
    namespace=str(row.get("目录来源",""))
    if namespace=="东方财富":
        fn=provider.ak.stock_board_industry_cons_em if row["kind"]=="industry" else provider.ak.stock_board_concept_cons_em
        raw=fn(symbol=str(row["code"]))
        col=next((c for c in ("代码","股票代码","code") if c in raw),None)
        if col is None or raw.empty:
            raise ValueError("东方财富无成分代码")
        codes=raw[col].astype(str).str.extract(r"^(\d{6})$",expand=False)
        if codes.isna().any() or codes.duplicated().any():
            raise ValueError("成分名单不完整或重复")
        return set(codes), "东方财富当前目录"
    if namespace=="同花顺" and row["kind"] in ("concept","industry"):
        # Require explicit total page count and distinct rows; do not infer a complete set from page one.
        import requests
        from bs4 import BeautifulSoup
        code=str(row["code"])
        if not re.fullmatch(r"\d{6}",code):
            raise ValueError("同花顺目录代码异常")
        base="https://q.10jqka.com.cn/"+("gn" if row["kind"]=="concept" else "thshy")+"/detail/"
        headers={"User-Agent":"Mozilla/5.0","Referer":base+"code/"+code+"/"}
        def page(n):
            if deadline is not None and time.monotonic()>=deadline:
                raise TimeoutError("成分分页超过本轮时间预算")
            # First use the public detail page; later pages must pass the same completeness check.
            url=base+"code/"+code+"/" if n==1 else base+"field/264648/order/desc/page/"+str(n)+"/ajax/1/code/"+code
            res=requests.get(url,headers=headers,timeout=10)
            res.raise_for_status()
            # A detail page may start with an unrelated index or summary table.
            body = res.content if getattr(res,"content",None) else res.text
            soup=BeautifulSoup(body,"lxml")
            candidates=[]
            for table in soup.find_all("table"):
                cols=[x.get_text(strip=True) for x in table.find_all("th")]
                ids=[j for j,c in enumerate(cols) if c in ("代码","股票代码")]
                if len(ids)==1 and any(c in ("名称","股票名称","股票简称","简称") for c in cols):
                    candidates.append((table,ids[0]))
            if len(candidates)!=1:
                raise ValueError("同花顺成分表缺失或不唯一")
            table,pos=candidates[0]
            codes=[]
            for tr in table.find_all("tr"):
                cells=tr.find_all("td")
                if not cells: continue
                if len(cells)<=pos or not re.fullmatch(r"\d{6}",cells[pos].get_text(strip=True)):
                    raise ValueError("同花顺成分行异常")
                codes.append(cells[pos].get_text(strip=True))
            pages=soup.select(".page_info")
            if len({x.get_text(strip=True) for x in pages}) > 1:
                raise ValueError("同花顺成分页数冲突")
            node=pages[0] if pages else None
            m=re.fullmatch(r"\s*(\d+)\s*/\s*(\d+)\s*",node.get_text(strip=True)) if node else None
            if not m or int(m[1])!=n:
                raise ValueError("未验证同花顺页数，拒绝部分名单")
            return codes,int(m[2])
        codes,total=page(1)
        if not codes or not 1<=total<=40:
            raise ValueError("同花顺页数超出本轮预算")
        for n in range(2,total+1):
            chunk,t=page(n)
            if t!=total or not chunk:
                raise ValueError("分页变化或空页")
            codes+=chunk
        if not codes or len(set(codes))!=len(codes):
            raise ValueError("名单为空或重复")
        return set(codes),"同花顺当前目录/分页完整性检查"
    raise ValueError("此目录命名空间暂未支持独立成分查询")


def membership(provider,row,deadline=None):
    """Prefer licensed same-provider members, then public detail page.
    A 401/403 opens a per-provider circuit; do not retry restricted pages.
    """
    namespace=str(row.get("目录来源",""))
    key=(str(row["kind"]),str(row["code"]))
    cache=getattr(provider,"_v4_member_cache",None)
    if cache is None:
        cache=provider._v4_member_cache={}
    if key in cache: return cache[key]
    errors=[]
    licensed=getattr(provider,"licensed_ths",None)
    if namespace=="同花顺" and licensed is not None and licensed.enabled:
        try:
            result=licensed.members(row["kind"],row["name"],index_code=getattr(provider,"_ths_index_ids",{}).get((str(row["kind"]),str(row["name"])),row["code"] if row["kind"]=="industry" else None))
            cache[key]=result
            return result
        except Exception as exc:
            errors.append(str(exc))
    route=(namespace,str(row["kind"]))
    if route in getattr(provider,"_v4_member_denied",set()):
        raise ValueError("供应商成分访问已拒绝，本轮停止重复请求；"+";".join(errors))
    try:
        result=_public_membership(provider,row,deadline)
        cache[key]=result
        return result
    except Exception as exc:
        status=getattr(getattr(exc,"response",None),"status_code",None)
        if status in (401,403):
            if not hasattr(provider,"_v4_member_denied"): provider._v4_member_denied=set()
            provider._v4_member_denied.add(route)
        raise ValueError(";".join(errors+[str(exc)])) from exc


def stock_history(bs,code,days):
    full=stock_code(code)
    if full is None: return None
    q=bs.query_history_k_data_plus(full,"date,pctChg,amount,tradestatus",start_date=days[0].strftime("%Y-%m-%d"),
                                 end_date=days[-1].strftime("%Y-%m-%d"),frequency="d",adjustflag="3")
    if q.error_code!="0": return None
    rows=[]
    while q.next(): rows.append(q.get_row_data())
    if q.error_code!="0" or not rows: return None
    f=pd.DataFrame(rows,columns=["date","return_pct","amount","trade_status"])
    f["date"]=pd.to_datetime(f["date"],errors="coerce").dt.normalize()
    if f["date"].duplicated().any(): return None
    f=f.set_index("date").reindex(days)
    for c in ("return_pct","amount","trade_status"):
        f[c]=pd.to_numeric(f[c],errors="coerce")
    # Suspensions are not observations of active trading or zero returns.
    return f.where(f.trade_status.eq(1),np.nan)

def member_structure(codes,histories,benchmark,day,market_breadth=None):
    """Core selected on previous five sessions, evaluated on next five; disjoint windows."""
    days=sessions_to(day,10)
    ret=pd.DataFrame({c:histories[c]["return_pct"].reindex(days) for c in sorted(codes) if c in histories})
    amount=pd.DataFrame({c:histories[c]["amount"].reindex(days) for c in ret})
    result={"member_count":len(codes),"valid_members":0,"member_coverage":0.,"member_type":"成分数据不足"}
    valid=ret.columns[ret.notna().all()]
    n=len(valid); coverage=n/len(codes) if codes else 0.
    result.update(valid_members=n,member_coverage=coverage)
    if n<PARAMS["min_members"] or coverage<PARAMS["min_stock_coverage"]: return result
    r=ret[valid]; a=amount[valid]
    past=((1+r.iloc[:5]/100).prod()-1)*100
    recent=((1+r.iloc[5:]/100).prod()-1)*100
    core=past.sort_values(ascending=False,kind="stable").head(max(PARAMS["core_min_count"],int(np.ceil(n*.1)))).index
    b=benchmark.reindex(days).pct_change(fill_method=None)*100
    b_recent=b.iloc[5:]
    b5=((1+b_recent/100).prod()-1)*100 if b_recent.notna().all() else np.nan
    breadth=float((recent>0).mean()); current=float((r.iloc[-1]>0).mean())
    previous=float((past>0).mean())
    core_ret=float(recent[core].mean()); median=float(recent.median())
    persistence=float((r.loc[days[5:],core].median(axis=1)>b_recent).mean()) if b_recent.notna().all() else np.nan
    rel_breadth=current-market_breadth if market_breadth is not None and np.isfinite(market_breadth) else np.nan
    conc=np.nan
    if a.notna().all().all() and (a>=0).all().all() and a.sum().sum()>0:
        now=a.iloc[5:]; old=a.iloc[:5]
        if now.sum().sum()>0 and old.sum().sum()>0:
            conc=float(now[core].sum().sum()/now.sum().sum()-old[core].sum().sum()/old.sum().sum())
    core_excess=core_ret-b5 if pd.notna(b5) else np.nan
    core_ok=bool(pd.notna(core_excess) and core_ret>0 and core_excess>=PARAMS["core_excess_pp"] and (recent[core]>0).mean()>=2/3 and persistence>=PARAMS["core_persistence"])
    broad=bool(breadth>=PARAMS["broad_positive"] and median>0 and pd.notna(b5) and median>b5)
    result.update(member_type="全面扩散候选" if broad else "核心抱团候选" if core_ok and core_ret-median>=3 else "未确认进攻性质",
                  member_breadth_1d=current,member_breadth_5d=breadth,member_breadth_prev5=previous,
                  member_breadth_change_pp=(breadth-previous)*100,relative_breadth_1d=rel_breadth,
                  median_return5_pct=median,core_return5_pct=core_ret,core_premium_pp=core_ret-median,
                  core_excess5_pp=core_excess,core_persistence=persistence,core_amount_share_change=conc,
                  strong_member_ratio=float((recent>=5).mean()),core_codes=",".join(core),core_signal=core_ok,
                  member_narrowing_watch=bool((previous-breadth)*100>=PARAMS["narrowing_pp"] and core_ret>median))
    return result

def sample_market_breadth(bs,day,days,deadline,size=80,licensed=None):
    """Random sample of active SH/SZ securities from dated list; not all-A breadth."""
    q=bs.query_all_stock(day=pd.Timestamp(day).strftime("%Y-%m-%d"))
    if q.error_code!="0": raise ValueError(q.error_msg)
    rows=[]
    while q.next(): rows.append(q.get_row_data())
    if q.error_code!="0": raise ValueError(q.error_msg)
    f=pd.DataFrame(rows,columns=q.fields)
    universe=sorted({str(c)[3:] for c in f.loc[f["tradeStatus"].astype(str).eq("1"),"code"] if stock_code(str(c)[3:])==str(c) and str(c).startswith(("sh.","sz."))})
    authorized_error=""
    if licensed is not None and licensed.enabled and time.monotonic()<deadline:
        try:
            date=pd.Timestamp(day).strftime("%Y%m%d")
            daily=licensed.call("daily",trade_date=date,fields="ts_code,trade_date,pct_chg")
            if not {"ts_code","trade_date","pct_chg"}.issubset(daily) or not daily["trade_date"].astype(str).eq(date).all() or len(daily)>=6000:
                raise ValueError("授权市场截面日期/行数异常")
            raw=daily["ts_code"].astype(str)
            if raw.duplicated().any():
                raise ValueError("授权市场截面代码重复")
            valid_format=raw.str.fullmatch(r"\\d{6}\\.(SH|SZ)")
            matches=raw.str.slice(0,6).map(stock_code).eq(raw.str.slice(7).str.lower()+"."+raw.str.slice(0,6))
            known=daily.loc[valid_format & matches & raw.str.slice(0,6).isin(universe)].copy()
            value=pd.to_numeric(known["pct_chg"],errors="coerce")
            value=value[np.isfinite(value)]
            coverage=len(value)/len(universe) if universe else 0.
            if len(value)<1000 or coverage<.95:
                raise ValueError(f"沪深活跃股覆盖不足 {coverage:.1%}")
            breadth=float((value>0).mean())
            return {"market_breadth_value":breadth,"market_breadth_basis":"授权日线/当日BaoStock沪深活跃股集合（非全A）",
                    "market_breadth_valid":len(value),"market_breadth_target":len(universe),"market_breadth_coverage":coverage},{}
        except Exception as exc:
            authorized_error=str(exc)
            LOG.warning("授权市场广度不可用，继续免费抽样: %s",exc)
    rng=np.random.default_rng(2026)
    # The RNG order is intentional: a timeout must not favor low ticker numbers.
    sample=list(rng.choice(universe,size=min(size,len(universe)),replace=False))
    valid=[]; cache={}; attempted=0
    today=days[-1:]
    for c in sample:
        if time.monotonic()>=deadline: break
        try:
            attempted+=1
            h=stock_history(bs,c,today)
            if h is not None and pd.notna(h["return_pct"].iloc[-1]):
                valid.append(float(h["return_pct"].iloc[-1]))
        except Exception as exc: LOG.warning("市场抽样失败 %s: %s",c,exc)
    coverage=len(valid)/len(sample) if len(sample) else 0.
    value=float(np.mean(np.array(valid)>0)) if coverage>=.8 and len(valid)>=60 else np.nan
    return {"market_breadth_value":value,"market_breadth_basis":"沪深随机样本估计/非全A","market_sample_breadth":value,"market_sample_valid":len(valid),"market_sample_attempted":attempted,"market_sample_target":len(sample),"market_sample_coverage":coverage,"market_sample_universe":len(universe),"market_authorized_error":authorized_error},cache


def enrich_v4(scored,boards,histories,market,day,provider,stock_budget=400,board_budget=20,time_budget=240):
    panel,benchmark=board_panel(boards,histories,market,day)
    full_summary,behavior=index_structure(panel,benchmark,boards,replay_days=40)
    summary=full_summary.groupby("kind",group_keys=False).tail(20).copy() if not full_summary.empty else full_summary
    summary.attrs["validation"]=validate_structure(full_summary,benchmark)
    out=scored.copy()
    if not behavior.empty:
        out=out.merge(behavior,on=["kind","code"],how="left",validate="one_to_one")
    else:
        out["index_behavior"]="基准/样本不足"
    # Multiple independent candidate routes; no keyword weights. Missing board history cannot be fixed by this shortlist.
    selected=[]; groups=[g for _,g in out.groupby("kind")]
    for rank in ("ret_5d","mainline_score","ignition_score"):
        for offset in range(5):
            for g in groups:
                ix=g.sort_values(rank,ascending=False,na_position="last").index
                if offset<len(ix) and ix[offset] not in selected: selected.append(ix[offset])
    selected=selected[:board_budget]
    out["member_type"]="未核查/非全市场覆盖"
    out["market_breadth_basis"]="尚未取得市场广度"
    out["member_count"]=np.nan
    out["member_coverage"]=np.nan
    out["valid_members"]=np.nan
    out["member_error"]=""
    out["member_mapping_basis"]=""
    out["mainline_nature"]=out["index_behavior"].fillna("性质未确认")
    if stock_budget<=0: return out,summary
    deadline=time.monotonic()+time_budget
    membership_deadline=deadline-min(120,max(0,time_budget/2))
    maps={}; cache={}; attempted=set()
    for idx in selected:
        if time.monotonic()>=membership_deadline:
            out.at[idx,"member_error"]="成分目录预算已用完"; continue
        try:
            codes,source=membership(provider,out.loc[idx],membership_deadline)
            out.at[idx,"member_mapping_basis"]=source+"；当前名单回溯日线，非历史成分存档"
            out.at[idx,"member_count"]=len(codes)
            if len(codes)>stock_budget:
                raise ValueError("板块超过股票预算，不以头部样本冒充完整广度")
            maps[idx]=codes
        except Exception as exc:
            out.at[idx,"member_error"]=str(exc)
    # Market breadth can be sampled independently even if every member endpoint fails.
    if not maps and stock_budget<=0: return out,summary
    if time.monotonic()>=deadline:
        out.loc[list(maps),"member_error"]="本轮时间预算已用完，未获取日线"
        return out,summary
    import baostock as bs
    login=bs.login()
    if login.error_code!="0":
        out.loc[list(maps),"member_error"]="BaoStock登录失败: "+str(login.error_msg)
        out["market_breadth_basis"]="BaoStock登录失败/市场广度缺失"
        if not summary.empty: summary.loc[summary["date"].eq(pd.Timestamp(day).date().isoformat()),"market_breadth_basis"]="BaoStock登录失败/市场广度缺失"
        return out,summary
    days=sessions_to(day,10)
    try:
        breadth=np.nan
        sample_info={}
        if not market.empty and {"date","market_breadth","price_coverage"}.issubset(market):
            row=market.loc[pd.to_datetime(market["date"]).dt.normalize().eq(pd.Timestamp(day).normalize())]
            if len(row)==1 and float(row["price_coverage"].iloc[0])>=.9 and 0<=float(row["market_breadth"].iloc[0])<=1:
                breadth=float(row["market_breadth"].iloc[0]); sample_info={"market_breadth_basis":"外部全市场文件/覆盖率>=90%","market_breadth_value":breadth,"market_breadth_coverage":float(row["price_coverage"].iloc[0])}
        if not np.isfinite(breadth):
            try:
                sample_info,sample_cache=sample_market_breadth(bs,day,days,min(deadline,time.monotonic()+(120 if maps else 180)),licensed=getattr(provider,"licensed_ths",None))
                breadth=sample_info["market_breadth_value"]
                cache.update(sample_cache)
            except Exception as exc:
                sample_info={"market_breadth_basis":"市场广度不可用","market_sample_error":str(exc)}
        if not np.isfinite(breadth):
            sample_info["market_breadth_basis"]="市场广度不可用/覆盖或接口不足"
        for k,v in sample_info.items(): out[k]=v
        if not summary.empty:
            latest=summary["date"].eq(pd.Timestamp(day).date().isoformat())
            for k,v in sample_info.items(): summary.loc[latest,k]=v
        for idx,codes in maps.items():
            if time.monotonic()>=deadline and not codes.issubset(cache):
                out.at[idx,"member_error"]="本轮时间预算已用完"; continue
            missing=sorted(codes-attempted-set(cache))
            if len(attempted)+len(missing)>stock_budget:
                out.at[idx,"member_error"]="股票预算不足，未以选择性样本计算"; continue
            for code in missing:
                if time.monotonic()>=deadline: break
                attempted.add(code)
                try:
                    h=stock_history(bs,code,days)
                    if h is not None: cache[code]=h
                except Exception as exc:
                    LOG.warning("V4个股日线失败 %s: %s",code,exc)
            vals=member_structure(codes,cache,benchmark,day,breadth)
            for k,v in vals.items(): out.at[idx,k]=v
            if vals["member_type"]=="成分数据不足":
                out.at[idx,"member_error"]="有效个股覆盖不足或历史交易不连续"
            else:
                nature=vals["member_type"]
                if nature in ("全面扩散候选","核心抱团候选"):
                    out.at[idx,"mainline_nature"]=nature
                elif out.at[idx,"index_behavior"]!="防御性相对强势候选":
                    out.at[idx,"mainline_nature"]=nature
    finally:
        bs.logout()
    return out,summary


def attach_member_summary(summary,scored,day):
    """Candidate-only counts, never extrapolate to the market or treat overlapping themes as independent."""
    out=summary.copy()
    if out.empty: return out
    for kind in ("industry","concept"):
        g=scored.loc[scored["kind"].eq(kind)]
        mask=out["date"].eq(pd.Timestamp(day).date().isoformat()) & out["kind"].eq(kind)
        types=g.get("member_type",pd.Series("",index=g.index))
        verified=types.isin(["全面扩散候选","核心抱团候选","未确认进攻性质"])
        out.loc[mask,"member_verified_candidate_count"]=int(verified.sum())
        out.loc[mask,"member_broad_candidate_count"]=int(types.eq("全面扩散候选").sum()) if verified.any() else np.nan
        out.loc[mask,"member_core_candidate_count"]=int(types.eq("核心抱团候选").sum()) if verified.any() else np.nan
        out.loc[mask,"member_narrowing_candidate_count"]=int(g.get("member_narrowing_watch",pd.Series(False,index=g.index)).eq(True).sum()) if verified.any() else np.nan
        out.loc[mask,"member_summary_scope"]="有限候选/当前成分回溯，不是全市场比例"
    return out


def apply_coverage_scope(scored,boards):
    """Keep score/lifecycle as observations, but do not confirm a low-coverage category."""
    out=scored.copy()
    targets=boards.groupby("kind")["code"].nunique()
    valid=out.loc[~out["history_source"].astype(str).str.contains("合成")].groupby("kind")["code"].nunique()
    out["category_target_count"]=out["kind"].map(targets)
    out["category_scored_count"]=out["kind"].map(valid).fillna(0)
    out["category_coverage"]=out["category_scored_count"]/out["category_target_count"].replace(0,np.nan)
    out["category_rank_eligible"]=out["category_coverage"].ge(PARAMS["coverage"])
    if "research_pool_before_coverage" not in out:
        out["research_pool_before_coverage"]=out["research_pool"]
    limited=~out["category_rank_eligible"]
    opportunity=out["research_pool"].isin(["当前主线","扩散强势观察","新主线形成","潜伏观察","强势调整/分歧"])
    out.loc[limited&opportunity,"research_pool"]="低覆盖样本观察"
    out["ranking_scope"]=np.where(limited,"覆盖不足/仅样本","本次目录样本/非全市场")
    verified=out.get("member_type",pd.Series("",index=out.index)).isin(["全面扩散候选","核心抱团候选","未确认进攻性质"])
    out["mainline_confirmation_scope"]=np.select([limited,verified],["覆盖不足/不可确认全类别","指数级/当前成分已核查"],default="指数级/成分广度未核实")
    return out


PERSISTENCE_PARAMS={"lookback_sessions":10,"baseline_sessions":20,"burst_sigma":1.5,
                    "quiet_sessions":3,"min_followup_sessions":2,"gain_retained_min":.5}

def persistence_evidence(scored,histories,market,day):
    """Independent dated index evidence, not a probability or a change to scoring.
    A burst is a positive day exceeding its prior volatility and benchmark.
    Follow-up begins on the NEXT day. No future observations or current stock memberships.
    """
    out=scored.copy()
    days=sessions_to(day,42)
    benchmark=pd.Series(np.nan,index=days)
    if not market.empty and {"date","benchmark_close"}.issubset(market):
        m=market.copy(); m["date"]=pd.to_datetime(m["date"]).dt.normalize()
        if not m["date"].duplicated().any():
            benchmark=pd.to_numeric(m.set_index("date")["benchmark_close"],errors="coerce").reindex(days)
    br=benchmark.pct_change(fill_method=None)*100
    records=[]
    for row in out.itertuples():
        key=(str(row.kind),str(row.code))
        h=histories.get(key)
        z={"kind":key[0],"code":key[1],"persistence_state":"日线/基准不足"}
        records.append(z)
        if h is None or h.empty: continue
        sources=h["data_source"].dropna().astype(str).unique() if "data_source" in h else []
        if len(sources)!=1 or "合成" in sources[0]: continue
        dates=pd.to_datetime(h["date"],errors="coerce").dt.normalize()
        if dates.duplicated().any(): continue
        p=pd.Series(pd.to_numeric(h["close"],errors="coerce").values,index=dates).reindex(days)
        if not np.isfinite(p).all() or (p<=0).any() or not np.isfinite(benchmark).all() or (benchmark<=0).any(): continue
        ret=p.pct_change(fill_method=None)*100
        excess=ret-br
        sigma=ret.shift(1).rolling(PERSISTENCE_PARAMS["baseline_sessions"]).std()
        burst=(ret>0)&(excess>0)&(ret>=PERSISTENCE_PARAMS["burst_sigma"]*sigma)&(sigma>0)
        quiet=PERSISTENCE_PARAMS["quiet_sessions"]
        onset=burst&~burst.shift(1,fill_value=False).rolling(quiet,min_periods=quiet).max().fillna(1).astype(bool)
        events=onset.iloc[-PERSISTENCE_PARAMS["lookback_sessions"]:]
        z.update(persistence_state="近期未见独立启动",excess_days5=int((excess.iloc[-5:]>0).sum()),
                 positive_days5=int((ret.iloc[-5:]>0).sum()))
        if not events.any(): continue
        # Earliest onset in the recent window: later spikes do not reset observation age.
        t=events.index[events][0]; i=days.get_loc(t); age=len(days)-1-i
        base=p.iloc[i-1]; peak=p.iloc[i:].max()
        gain=(p.iloc[-1]-base)/(p.iloc[i]-base)
        follow_absolute=float((p.iloc[-1]/p.iloc[i]-1)*100) if age else np.nan
        follow=(p.iloc[-1]/p.iloc[i]-benchmark.iloc[-1]/benchmark.iloc[i])*100 if age else np.nan
        follow_days=int((excess.iloc[i+1:]>0).sum()) if age else 0
        activity=np.nan
        if "amount" in h:
            a=pd.Series(pd.to_numeric(h["amount"],errors="coerce").values,index=dates).reindex(days)
            prev=a.iloc[i-20:i]
            if len(prev)==20 and prev.notna().all() and (prev>0).all() and a.iloc[i]>0:
                activity=float(a.iloc[i]/prev.median())
        state="启动当日/待验证" if age==0 else "回吐警惕" if gain<PERSISTENCE_PARAMS["gain_retained_min"] else "延续待验证"
        if age>=PERSISTENCE_PARAMS["min_followup_sessions"] and gain>=PERSISTENCE_PARAMS["gain_retained_min"] and follow>0 and follow_days>=int(np.ceil(age/2)):
            state="延续证据较强" if follow_absolute>0 else "相对抗跌/尚未续涨"
        z.update(persistence_state=state,burst_date=t.date().isoformat(),burst_age=age,
                 burst_return_pct=float(ret.loc[t]),burst_amount_ratio=activity,
                 follow_absolute_pct=follow_absolute,follow_excess_pp=follow,follow_excess_days=follow_days,
                 burst_gain_retained=float(gain),post_peak_drawdown_pct=float((p.iloc[-1]/peak-1)*100))
    if not records: return out
    return out.merge(pd.DataFrame(records),on=["kind","code"],how="left",validate="one_to_one")
