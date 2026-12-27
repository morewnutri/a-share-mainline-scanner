"""Optional overlap audit using today's cached membership, never historical membership."""
from pathlib import Path
import numpy as np
import pandas as pd

from .stock_structure import _codes


def build_theme_clusters(scored, histories, cache_dir, captured_at, max_per_pool=30):
    """Use membership Jaccard >= .5 AND 20+ aligned daily returns correlation >= .8.
    Connected components are overlap groups, not verified economic industry definitions.
    No network calls; missing membership stays unclustered.
    """
    pools=[]
    for label,score in [("当前主线","mainline_score"),("新主线形成","ignition_score"),("潜伏观察","ignition_score")]:
        g=scored[scored["research_pool"].eq(label)].nlargest(max_per_pool,score).copy()
        if not g.empty:
            g["_pool_score"]=g[score]
            pools.append(g)
    if not pools:
        return pd.DataFrame(columns=["kind","code","name","research_pool","overlap_group","mapping_status"]),pd.DataFrame(columns=["board_a","board_b","jaccard","correlation","aligned_days"])
    selected=pd.concat(pools,ignore_index=True).drop_duplicates(["kind","code"]).reset_index(drop=True)
    member_sets={}; returns={}; parents=list(range(len(selected))); pairs=[]
    root_dir=Path(cache_dir)/"constituents"/captured_at.date().isoformat()
    for idx,row in selected.iterrows():
        if str(row.get("目录来源","东方财富"))!="东方财富":
            continue
        path=root_dir/f"{row['kind']}_{row['code']}.csv.gz"
        if not path.is_file():
            continue
        try:
            members=pd.read_csv(path,dtype={"代码":str,"code":str,"股票代码":str})
            codes=set(_codes(members,("代码","code","股票代码")).dropna().astype(str))
            if not len(members) or len(codes)/len(members)<.7:
                continue
            h=histories[(str(row["kind"]),str(row["code"]))].sort_values("date")
            prices=pd.Series(pd.to_numeric(h["close"],errors="coerce").values,index=pd.to_datetime(h["date"]).dt.normalize())
            returns[idx]=prices.pct_change(fill_method=None).tail(60)
            member_sets[idx]=codes
        except (OSError,ValueError,KeyError,TypeError):
            continue
    def find(a):
        while parents[a]!=a:
            parents[a]=parents[parents[a]]
            a=parents[a]
        return a
    for a in member_sets:
        for b in member_sets:
            if b<=a:
                continue
            sa,sb=member_sets[a],member_sets[b]
            j=len(sa&sb)/len(sa|sb)
            if j<.5:
                continue
            aligned=pd.concat([returns[a],returns[b]],axis=1).dropna()
            corr=float(aligned.iloc[:,0].corr(aligned.iloc[:,1])) if len(aligned)>=20 else np.nan
            matched=bool(pd.notna(corr) and corr>=.8)
            if matched:
                parents[find(b)]=find(a)
            pairs.append({"board_a":selected.at[a,"name"],"board_b":selected.at[b,"name"],
                          "jaccard":j,"correlation":corr,"aligned_days":len(aligned),"linked":matched})
    sizes={}
    for idx in member_sets:
        sizes[find(idx)]=sizes.get(find(idx),0)+1
    result=[]
    for idx,row in selected.iterrows():
        verified=idx in member_sets
        group=find(idx)
        result.append({"kind":row["kind"],"code":row["code"],"name":row["name"],
                       "research_pool":row["research_pool"],"score":row["_pool_score"],
                       "overlap_group":f"G{group+1}" if verified and sizes[group]>1 else "",
                       "mapping_status":"当日缓存名单/仅研究" if verified else "未核实成分，不聚类",
                       "member_count":len(member_sets[idx]) if verified else np.nan,
                       "group_size":sizes.get(group,np.nan) if verified else np.nan})
    return pd.DataFrame(result),pd.DataFrame(pairs,columns=["board_a","board_b","jaccard","correlation","aligned_days","linked"])
