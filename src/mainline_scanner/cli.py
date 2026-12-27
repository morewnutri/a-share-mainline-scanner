from __future__ import annotations

import argparse
import logging
import inspect
import json
import re
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

from .analysis import build_metric_table, score_boards, calculate_board_metrics, daily_ignition, DAILY_IGNITION_WEIGHTS, IGNITION_THRESHOLDS
from .audit import build_completeness_audit
from .backtest import write_backtest, replay_daily_histories, replay_rotation_daily
from .data import EastmoneyAkshareProvider
from .report import write_outputs
from .market_metrics import enrich_market_history, load_market, automatic_benchmark
from .quant_scores import add_quant_radar, add_switch_signals, EXHAUSTION_WEIGHTS
from .manual_checklist import attach_manual_checklist
from .stock_structure import enrich_candidate_structure
from .limit_up_surge import enrich_limit_up_surge, surge_rule
from .theme_clusters import build_theme_clusters
from . import market_structure as v4
from .snapshot_store import SnapshotStore
from .trading_calendar import expected_close_session

DEFAULT_EXCLUDE = ""
# Audit-only queries: never influence rankings, scoring, or trade permissions.
FOCUS_QUERIES = {"华为昇腾/算力":["华为","昇腾","晟腾","算力","东数西算"],"量子科技":["量子"],"网络安全":["网络安全","数据安全","信息安全","信创"],"鸿蒙":["鸿蒙"]}


def build_focus_audit(audit, scored):
    cols = ["kind","code","name","research_pool","category_coverage","ranking_scope","mainline_confirmation_scope","lifecycle","legacy_lifecycle","pullback_evidence","prior_ret5_rank","lifecycle_support_break","lifecycle_relative_loss","lifecycle_displacement","mainline_nature","member_type","member_error","mainline_score","ignition_score","exhaustion_score","ret_1d","ret_5d","ret_10d","rs_5d","rs_market_5d","amount_ratio_1_prior20","amount_ratio_5_prior20","mainline_blockers","ignition_blockers"]
    base=audit[[c for c in ("kind","code","name","catalog_source","audit_status","history_source","行情获取路径","供应商目录代码","供应商指数代码","history_rows","history_end","fetch_error","in_final_scoring") if c in audit]].copy()
    fields=scored[[c for c in cols if c in scored]].drop(columns="name",errors="ignore")
    base=base.merge(fields,on=["kind","code"],how="left",validate="one_to_one") if not base.duplicated(["kind","code"]).any() else base.merge(fields,on=["kind","code"],how="left")
    groups=[]
    for label,terms in FOCUS_QUERIES.items():
        match=base["name"].astype(str).str.contains("|".join(re.escape(t) for t in terms),case=False,regex=True,na=False)
        selected=base.loc[match].copy()
        if selected.empty:
            selected=pd.DataFrame([{"name":"未发现目录关键词匹配","audit_status":"目录未命中；不能判定不存在"}])
        selected.insert(0,"关注主题",label)
        groups.append(selected)
    return pd.concat(groups,ignore_index=True)


def current_strength_table(scored):
    # Transparent descriptive view, not an alternative confirmation rule.
    cols=["kind","code","name","history_source","as_of","ret_1d","ret_5d","ret_10d","rs_5d","rs_market_5d","mainline_score","ignition_score","exhaustion_score","lifecycle","legacy_lifecycle","pullback_evidence","prior_ret5_rank","lifecycle_support_break","lifecycle_relative_loss","lifecycle_displacement","research_pool","mainline_nature","member_type","mainline_blockers","amount_ratio_1_prior20","amount_ratio_5_prior20"]
    return scored[[c for c in cols if c in scored]].sort_values(["ret_5d","ret_10d"],ascending=False,na_position="last")



def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="A股行业/概念主线生命周期与火种扫描器")
    p.add_argument("--board-types", nargs="+", choices=["industry", "concept"], default=["industry", "concept"])
    p.add_argument("--lookback-calendar-days", type=int, default=120, help="抓取自然日数；默认覆盖约80个交易日以计算60日成交占比基线")
    p.add_argument("--workers", type=int, default=3, help="并发抓取数；默认保守限速，接口稳定时可调到5-8")
    p.add_argument("--cache-dir", type=Path, default=Path("data/cache"))
    p.add_argument("--output-dir", type=Path, default=Path("reports/latest"))
    p.add_argument("--refresh", action="store_true", help="忽略当天缓存，重新抓取")
    p.add_argument("--cache-hours", type=float, default=24, help="历史日线缓存时长")
    p.add_argument("--snapshot-cache-minutes", type=float, default=5, help="实时板块列表/资金流缓存分钟数")
    p.add_argument("--snapshot-dir", type=Path, default=Path("data/snapshots"), help="评分历史快照目录")
    p.add_argument("--no-save-snapshot", action="store_true", help="不保存本次评分历史（不建议）")
    p.add_argument(
        "--baostock-mode", choices=["off", "industry", "all"], default="off",
        help="末级回退：off关闭；industry使用BaoStock行业分类；all还会按成分股合成概念（较慢）",
    )
    p.add_argument("--baostock-max-constituents", type=int, default=24, help="每个合成板块最多抽取的成分股数")
    p.add_argument("--backtest", action="store_true", help="基于已有快照输出火种发现能力回放评估")
    p.add_argument("--rotation-replay", action="store_true", help="日线重建近20日榜单并比较未来5/10日客观表现")
    p.add_argument("--rotation-replay-days", type=int, default=40, help="重建交易日数（至少30）")
    p.add_argument("--historical-replay", action="store_true", help="按历史日线逐交易日重建量化信号并回测（耗时较长）")
    p.add_argument("--exclude-regex", default=DEFAULT_EXCLUDE, help="可选的概念过滤正则；默认不主动过滤")
    p.add_argument("--research-signals", type=Path, help="已弃用：主观研究文件不参与自动评分")
    p.add_argument("--market-history", type=Path, help="独立全A成交额与可选基准指数日线 CSV")
    p.add_argument("--market-reconciliation-tolerance", type=float, default=.05, help="提供个股成交额总和时允许的最大对账误差")
    p.add_argument("--limit", type=int, default=0, help="仅调试：每类最多抓取N个板块，0为全部")
    p.add_argument("--v4-stock-budget",type=int,default=400,help="V4成分股独立日线查询预算，0禁用；另有市场抽样80只")
    p.add_argument("--v4-board-budget",type=int,default=20)
    p.add_argument("--v4-time-budget",type=int,default=240,help="V4软时间预算秒；不保证单个网络请求时限")
    p.add_argument("--structure-candidates", type=int, default=20, help="自动获取个股结构的每榜候选数；0为关闭")
    p.add_argument("--limit-up-min-today", type=int, default=3, help="涨停突增：当日最少涨停股票数")
    p.add_argument("--limit-up-min-increase", type=int, default=3, help="涨停突增：较前一交易日最少增加数")
    p.add_argument("--limit-up-min-ratio", type=float, default=2.0, help="涨停突增：前日非零时的最小倍数")
    p.add_argument("--verbose", action="store_true")
    return p


def _catalogues(provider,args):
    source_universes = []
    universes = []
    failed = []
    args.output_dir.mkdir(parents=True,exist_ok=True)
    for kind in args.board_types:
        try:
            u = provider.get_universe(kind)
            if u.empty or not {"kind","code","name"}.issubset(u):
                raise ValueError("板块目录为空或字段缺失")
        except (OSError,RuntimeError,ValueError,KeyError) as exc:
            logging.warning("%s 目录不可用，隔离本类，保留其他类别 · %s",kind,type(exc).__name__)
            failed.append({"kind":kind,"error":"目录获取失败 "+type(exc).__name__})
            continue
        source_universes.append(u.copy())
        if args.exclude_regex and kind == "concept":
            u = u[~u["name"].astype(str).str.contains(args.exclude_regex, regex=True, na=False)]
        if args.limit:
            u = u.head(args.limit)
        universes.append(u)
    pd.DataFrame(failed,columns=["kind","error"]).to_csv(
        args.output_dir/"板块目录失败.csv",index=False,encoding="utf-8-sig")
    if not universes:
        raise RuntimeError("所有请求的板块目录均不可用")
    return source_universes,universes


def run(args: argparse.Namespace) -> dict[str, Path]:
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    provider = EastmoneyAkshareProvider(
        args.cache_dir,
        refresh=args.refresh,
        ttl_hours=args.cache_hours,
        snapshot_ttl_minutes=args.snapshot_cache_minutes,
        baostock_mode=args.baostock_mode,
        baostock_max_constituents=args.baostock_max_constituents,
    )
    source_universes,universes = _catalogues(provider,args)
    boards = pd.concat(universes, ignore_index=True)
    source_boards = pd.concat(source_universes, ignore_index=True)
    captured_at = datetime.now(ZoneInfo("Asia/Shanghai")).replace(tzinfo=None)
    end = captured_at.date()
    start = end - timedelta(days=args.lookback_calendar_days)
    market_as_of = expected_close_session(pd.Timestamp(end), captured_at)
    logging.info("CLOSE_ONLY：本次仅使用完整交易日 %s；盘中不声称实时预测", market_as_of.date())
    logging.info("扫描 %d 个板块，日期 %s 至 %s", len(boards), start, end)
    # Freeze the completed session at scan start, even if downloading crosses 15:15.
    fetched = provider.get_histories(boards, start.strftime("%Y%m%d"), market_as_of.strftime("%Y%m%d"), args.workers)
    import exchange_calendars as xcals
    cal=xcals.get_calendar("XSHG")
    expected=pd.DatetimeIndex(cal.sessions_in_range(market_as_of-pd.Timedelta(days=100),market_as_of)).tz_localize(None).normalize()
    board_names={(str(row.kind),str(row.code)):str(row.name) for row in boards.itertuples()}
    for key,h in list(fetched.histories.items()):
        dates=pd.DatetimeIndex(pd.to_datetime(h["date"],errors="coerce")).normalize()
        required=expected[expected>=dates.min()][-60:]
        if len(required)<12 or not set(required).issubset(set(dates)) or dates.max()!=market_as_of:
            fetched.failures.append({"kind":key[0],"code":key[1],"name":board_names.get(key,key[1]),"error":"最近60日交易日缺口或截止日期异常"})
            del fetched.histories[key]
    # Keep stage diagnostics even when no board advances to scoring.
    args.output_dir.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(fetched.failures,columns=["kind","code","name","error"]).to_csv(
        args.output_dir/"板块日线失败.csv",index=False,encoding="utf-8-sig")
    if not fetched.histories:
        raise RuntimeError("全部板块日线未通过核验，详见板块日线失败.csv")
    flows = provider.get_fund_flows(args.board_types) if market_as_of.date() == captured_at.date() else pd.DataFrame()
    # Isolate indicative provider snapshots before any derived score or amount-share calculation.
    safe_boards=boards.drop(columns=["breadth","up_count","down_count","snapshot_return","snapshot_amount","snapshot_turnover","leader_stock"],errors="ignore")
    metrics = build_metric_table(safe_boards, fetched.histories, pd.DataFrame())
    if metrics.empty:
        raise RuntimeError("无有效日线，不能评分")
    if not flows.empty and "code" in flows:
        diagnostic=flows.drop(columns=["name"],errors="ignore").copy()
        diagnostic["code"]=diagnostic["code"].astype(str)
        diagnostic=diagnostic.drop_duplicates(["kind","code"]).rename(columns={c:"indicative_"+c for c in diagnostic if c not in ("kind","code")})
        metrics=metrics.merge(diagnostic,on=["kind","code"],how="left")
    market = load_market(args.market_history, args.market_reconciliation_tolerance)
    if market.empty:
        try:
            market=automatic_benchmark(start,market_as_of)
            logging.info("基准使用BaoStock沪深300；全市场成交额缺失，不计算真实成交份额")
        except Exception as exc:
            logging.warning("独立基准不可用，使用同源板块相对强度: %s",exc)
    metrics = enrich_market_history(metrics, fetched.histories, market)
    metrics["snapshot_alignment"]="目录/直接资金流未核实事件日期，核心模型仅用日线"
    metrics["scan_mode"]="CLOSE_ONLY"
    metrics["benchmark_source"]="用户市场日线" if args.market_history else ("BaoStock CSI300" if not market.empty else "同源板块中位数")
    if args.research_signals:
        logging.warning("--research-signals 已弃用，文件内容不参与任何分数或状态判断")
    if market_as_of.date() != captured_at.date():
        for column in ("breadth", "snapshot_return", "snapshot_amount", "snapshot_turnover"):
            if column in metrics:
                metrics[column] = float("nan")
        metrics["snapshot_alignment"] = "非当日收盘，实时字段禁用"
    elif "snapshot_return" in metrics:
        discrepancy = (pd.to_numeric(metrics["snapshot_return"], errors="coerce")
                       - pd.to_numeric(metrics["ret_1d"], errors="coerce")).abs()
        mismatched = discrepancy > .75
        for column in ("breadth", "snapshot_amount", "snapshot_turnover"):
            if column in metrics:
                metrics.loc[mismatched, column] = float("nan")
        metrics["snapshot_alignment"] = "一致"
        metrics.loc[mismatched, "snapshot_alignment"] = "实时涨跌幅与日线不一致，实时字段禁用"
    preliminary = add_quant_radar(score_boards(metrics))
    store = SnapshotStore(args.snapshot_dir)
    enriched = store.enrich(preliminary, captured_at)
    scored = add_switch_signals(add_quant_radar(score_boards(enriched)))
    scored = attach_manual_checklist(enrich_candidate_structure(scored, provider, args.structure_candidates, captured_at))
    # V4 is an independent research layer; preserve V3 rank/lifecycle.
    args.output_dir.mkdir(parents=True,exist_ok=True)
    for filename in ("market_structure_feedback.json","市场结构20日回放.csv","主线性质及核心股.csv","V4结构错误.txt","结构风险客观验证.csv"):
        (args.output_dir/filename).unlink(missing_ok=True)
    try:
        scored,structure=v4.enrich_v4(scored,boards,fetched.histories,market,market_as_of,provider,
            stock_budget=args.v4_stock_budget,board_budget=args.v4_board_budget,time_budget=args.v4_time_budget)
        validation=structure.attrs.get("validation",[])
        pd.DataFrame(validation,columns=["kind","model","eligible_days","risk_days","alert_days","correct_alert_days","false_alert_days","precision","recall","false_positive_rate","alert_rate","risk_base_rate","horizon"]).to_csv(args.output_dir/"结构风险客观验证.csv",index=False,encoding="utf-8-sig")
        scored=v4.apply_coverage_scope(scored,boards)
        structure=v4.attach_member_summary(structure,scored,market_as_of)
        structure.to_csv(args.output_dir/"市场结构20日回放.csv",index=False,encoding="utf-8-sig")
        cols=["kind","code","name","research_pool","category_coverage","ranking_scope","mainline_confirmation_scope","lifecycle","legacy_lifecycle","pullback_evidence","prior_ret5_rank","lifecycle_support_break","lifecycle_relative_loss","lifecycle_displacement","mainline_nature","index_behavior","member_type","ret_5d","mainline_score","ignition_score","exhaustion_score","beta60","vol_ratio60","down_excess_pp","down_hit_ratio","member_count","valid_members","member_coverage","member_breadth_1d","member_breadth_5d","member_breadth_change_pp","member_narrowing_watch","relative_breadth_1d","market_breadth_basis","market_breadth_value","market_breadth_coverage","market_sample_coverage","median_return5_pct","core_return5_pct","core_premium_pp","core_excess5_pp","core_persistence","core_amount_share_change","strong_member_ratio","core_codes","member_mapping_basis","member_error"]
        scored.reindex(columns=cols).sort_values("ret_5d",ascending=False).to_csv(args.output_dir/"主线性质及核心股.csv",index=False,encoding="utf-8-sig")
        latest=structure.loc[structure["date"].eq(market_as_of.date().isoformat())] if not structure.empty else structure
        # pandas converts missing values to JSON null; no NaN or stale carryover.
        payload={"schema_version":"4.0","as_of":market_as_of.date().isoformat(),"generated_at":datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
                 "scope":"CLOSE_ONLY_CURRENT_UNIVERSE","risk_overlay_authorized":False,"trade_authorized":False,
                 "quality_note":"固定当前目录的板块指数样本；行业/概念可能重叠，不是全A广度，不用于自动调整仓位",
                 "latest":json.loads(latest.to_json(orient="records",force_ascii=False))}
        (args.output_dir/"market_structure_feedback.json").write_text(json.dumps(payload,ensure_ascii=False,indent=2),encoding="utf-8")
    except Exception as exc:
        logging.exception("V4结构分析失败；V3评分保留，不发布结构反馈")
        (args.output_dir/"V4结构错误.txt").write_text(str(exc),encoding="utf-8")
    scored = v4.apply_coverage_scope(scored,boards)
    # Dated index-only persistence diagnostics; never changes existing scores or pools.
    try:
        scored=v4.persistence_evidence(scored,fetched.histories,market,market_as_of)
    except Exception as exc:
        logging.exception("持续性观察失败，不影响原始评分")
        scored["persistence_state"]="计算失败/见日志"
    persistence_cols=["kind","code","name","research_pool","lifecycle","category_rank_eligible","ret_1d","ret_5d","ret_10d","rs_market_5d","mainline_score","ignition_score","exhaustion_score","persistence_state","burst_date","burst_age","burst_return_pct","burst_amount_ratio","follow_absolute_pct","follow_excess_pp","follow_excess_days","burst_gain_retained","post_peak_drawdown_pct","excess_days5","positive_days5"]
    scored.reindex(columns=persistence_cols).to_csv(args.output_dir/"启动持续性观察.csv",index=False,encoding="utf-8-sig")
    scored = enrich_limit_up_surge(scored, provider, captured_at,
                                   args.limit_up_min_today, args.limit_up_min_increase,
                                   args.limit_up_min_ratio, args.workers)
    scored.attrs.update(limit_up_min_today=args.limit_up_min_today,
                        limit_up_min_increase=args.limit_up_min_increase,
                        limit_up_min_ratio=args.limit_up_min_ratio)
    scored["run_mode"] = "close" if market_as_of.date() == captured_at.date() else "historical_replay"
    if scored.empty:
        raise RuntimeError("没有获得足够的有效板块数据，请检查网络、日期或 AKShare 接口状态")
    failures = pd.DataFrame(fetched.failures)
    audit, audit_summary = build_completeness_audit(
        source_boards, boards, fetched.histories, fetched.failures, pd.DataFrame(), scored,
    )
    args.output_dir.mkdir(parents=True,exist_ok=True)
    build_focus_audit(audit,scored).to_csv(args.output_dir/"关注主题覆盖审计.csv",index=False,encoding="utf-8-sig")
    current_strength_table(scored).to_csv(args.output_dir/"板块实际强势排名.csv",index=False,encoding="utf-8-sig")
    paths = write_outputs(
        scored, fetched.histories, failures, args.output_dir, audit, audit_summary, market,
    )
    if not args.no_save_snapshot:
        paths["snapshot"] = store.save(scored, captured_at)
    if args.backtest:
        paths.update(write_backtest(args.snapshot_dir, args.output_dir / "backtest"))
    if args.historical_replay:
        paths.update(replay_daily_histories(boards, fetched.histories, market,
                                           args.output_dir / "historical_replay"))
    if args.rotation_replay:
        try:
            paths.update(replay_rotation_daily(boards,fetched.histories,market,args.output_dir,count=max(30,args.rotation_replay_days)))
        except Exception as exc:
            logging.exception("历史回放失败；当日扫描仍保留，不能声称通过历史验证")
            (args.output_dir/"历史回放错误.txt").write_text(str(exc),encoding="utf-8")
    pool_cols=[c for c in ("kind","code","name","research_pool","category_coverage","ranking_scope","mainline_confirmation_scope","lifecycle","legacy_lifecycle","pullback_evidence","prior_ret5_rank","lifecycle_support_break","lifecycle_relative_loss","lifecycle_displacement","mainline_score","ignition_score","exhaustion_score","exhaustion_coverage","risk_alert","ret_5d","ret_10d","mainline_blockers","research_permission") if c in scored]
    scored[pool_cols].sort_values(["research_pool","ignition_score"],ascending=[True,False]).to_csv(args.output_dir/"研究候选池.csv",index=False,encoding="utf-8-sig")
    try:
        clusters,pairs=build_theme_clusters(scored,fetched.histories,args.cache_dir,captured_at)
        clusters.to_csv(args.output_dir/"主题重叠分组.csv",index=False,encoding="utf-8-sig")
        pairs.to_csv(args.output_dir/"主题重叠证据.csv",index=False,encoding="utf-8-sig")
    except Exception as exc:
        logging.warning("主题重叠诊断失败，不影响核心评分: %s",exc)
    rules=pd.DataFrame([{"因子":k,"权重":v,"方向":"同源横截面高值更优"} for k,v in DAILY_IGNITION_WEIGHTS.items()])
    rules.to_csv(args.output_dir/"新主线计算权重.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame([{"参数":k,"值":v} for k,v in IGNITION_THRESHOLDS.items()]).to_csv(args.output_dir/"新主线参数.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame([{"因子":k,"权重":v} for k,v in EXHAUSTION_WEIGHTS.items()]).to_csv(args.output_dir/"退潮风险权重.csv",index=False,encoding="utf-8-sig")
    from .analysis import _weighted_score, _grouped_score, _rank01, _return, _log_slope, classify_pullback
    from .quant_scores import _combine
    functions=(_return,_log_slope,calculate_board_metrics,_rank01,_weighted_score,_grouped_score,daily_ignition,classify_pullback,score_boards,enrich_market_history,_combine,add_quant_radar,add_switch_signals,replay_rotation_daily,build_theme_clusters,build_focus_audit,current_strength_table)
    (args.output_dir/"实际计算函数.txt").write_text("\n\n".join(inspect.getsource(fn) for fn in functions)+"\n\n"+inspect.getsource(v4),encoding="utf-8")
    pd.DataFrame([{"参数":k,"值":value} for k,value in v4.PARAMS.items()]).to_csv(args.output_dir/"V4结构参数.csv",index=False,encoding="utf-8-sig")
    audit_cols=[c for c in scored if c in ("kind","code","name","lifecycle","legacy_lifecycle","pullback_evidence","prior_ret5_rank","lifecycle_support_break","lifecycle_relative_loss","lifecycle_displacement","research_pool","risk_alert","ignition_score","legacy_ignition_score","ignition_coverage","ignition_seed_gate","ignition_gate","ignition_absolute_gate","ignition_activity_gate","ignition_blockers","mainline_score","mainline_blockers","exhaustion_score","ret_5d","rs_5d","rs_accel_3d","historical_rank_change_3d","amount_ratio_1_prior20","amount_ratio_5_prior20","breakout_prior20_pct","drawdown_10d","price_efficiency_5d","switch_from","switch_reason","benchmark_source","scan_mode") or (c.startswith("ignition_") and c.endswith("_contribution"))]
    scored[audit_cols].sort_values("ignition_score",ascending=False).to_csv(args.output_dir/"新主线决策明细.csv",index=False,encoding="utf-8-sig")
    print("\n=== 数据完整性 ===")
    print(audit_summary.to_string(index=False))
    print("\n=== 主要筛选条件 ===")
    print("V4.2：行业与概念独立覆盖门槛80%；低覆盖候选单列，不改原始生命周期。rs_5d为同类别同源板块中位数超额，rs_market_5d为独立基准超额。")
    print("V4.1调整/分歧/退潮：前期5日涨幅同源排名前30%且5/10日上涨+短期转弱；确认退潮须价格跌破此前10日支撑和20日均价、相对强度转负且3日跌幅超过2倍此前20日波动率；旧标签保留。")
    print("V4主线性质：独立于V3生命周期；核心股以前5日排序确定、后5日检验；宽度使用固定可比板块集合，覆盖不足不触发预警；防御性根据60日beta、波动和下跌日超额；不授权仓位。")
    print("当前主线：lifecycle = Mainline；主线分 ≥ 80、覆盖率 ≥ 65%、5日趋势 > 0、10日收益 > 0，已知广度 ≥ 45%；排除合成指数，且同源可比板块 ≥ 3。")
    print("潜在主线：日线火种分≥60/72，覆盖≥75%，历史≥25，同源≥3，5日收益<8%、10日收益<18%，相对强度及短趋势改善；Ignition还要求绝对上行和成交活跃。无需历史快照。")
    print("新主线权重："+json.dumps(DAILY_IGNITION_WEIGHTS,ensure_ascii=False))
    print("量化火种榜：从 Seed/Ignition 中按 ignition_score 降序展示；不额外设置分数门槛。")
    print("市场确认主线榜：从 Mainline 中按 market_confirmation_rank_score 降序展示；不额外设置分数门槛。")
    print(f"结构强势榜：火种分与主线分各前 {args.structure_candidates} 个候选尝试当日成分股验证；structure_score 非空者按分数降序展示。")
    print("横盘火种：至少 40 个交易日、20日箱体振幅 ≤ 15%、20日斜率绝对值 ≤ 0.35、60日区间位置 ≤ 55%、距60日高点 ≤ -8%；横盘观察/火种分分别 ≥ 60/70。")
    print("涨停数异常增加：" + surge_rule(args.limit_up_min_today, args.limit_up_min_increase, args.limit_up_min_ratio))
    print("退潮/切换：旧领先板块相对强度和短趋势恶化，新候选满足点火且退潮分<60；无需快照；未证明资金迁移。")
    print("潜在漏检诊断：miss_diagnosis 非空者按 ignition_score 降序展示。")
    surge = scored[scored["limit_up_surge"]].sort_values(["limit_up_increase", "limit_up_today"], ascending=False)
    print("\n=== 涨停数异常增加的行业/概念 Top 30 ===")
    print(surge[["kind", "code", "name", "limit_up_today", "limit_up_previous", "limit_up_increase", "limit_up_ratio"]].head(30).to_string(index=False))
    print(f"核实成功 {scored['limit_up_status'].eq('已核实').sum()}/{len(scored)} 个板块；完整状态见 板块完整评分.csv。")
    show_cols = ["kind", "name", "lifecycle", "mainline_score", "ignition_score", "confirmation_score", "ret_5d", "ret_10d", "slope_5d", "acceleration"]
    print("\n=== 当前主线 Top 20 ===")
    current_mainline = scored[scored["lifecycle"].eq("Mainline")]
    print(current_mainline[show_cols].head(20).to_string(index=False, float_format=lambda x: f"{x:7.2f}"))
    print("\n=== 潜在主线 Top 20 ===")
    potential = scored[scored["lifecycle"].isin(["Seed", "Ignition"])]
    print(potential.sort_values("ignition_score", ascending=False)[show_cols].head(20).to_string(index=False, float_format=lambda x: f"{x:7.2f}"))
    sideways_cols = [
        "kind", "name", "sideways_seed_status", "sideways_seed_score", "box_range_20d_pct",
        "range_position_60d_pct", "distance_high_60d_pct", "slope_20d", "volatility_ratio_5_20",
    ]
    sideways = scored[scored["sideways_seed_status"].isin(["横盘火种", "横盘观察"])]
    print("\n=== 横盘火种 Top 20 ===")
    print(sideways.sort_values("sideways_seed_score", ascending=False)[sideways_cols].head(20).to_string(index=False, float_format=lambda x: f"{x:7.2f}"))
    print("\n=== 量化火种与漏检候选 Top 20 ===")
    research = scored.sort_values("ignition_score", ascending=False, na_position="last")
    print(research[["kind", "name", "ignition_score", "ignition_coverage", "mainline_blockers", "人工核查提醒"]].head(20).to_string(index=False))
    print("\n=== 退潮/切换监测 Top 20 ===")
    risk = scored.sort_values("exhaustion_rank_score", ascending=False, na_position="last")
    print(risk[["kind", "name", "exhaustion_rank_score", "exhaustion_score", "exhaustion_coverage", "switch_score", "switch_from"]].head(20).to_string(index=False))
    print(f"\n报告已写入: {args.output_dir.resolve()}")
    return paths


def main() -> None:
    run(parser().parse_args())


if __name__ == "__main__":
    main()
