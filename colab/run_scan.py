"""Google Colab runner with optional snapshot ZIP import/export."""
from __future__ import annotations

import subprocess
import hashlib
import sys
import os
import zipfile
from pathlib import Path

# ===== 可修改配置 =====
BOARD_TYPES = ["industry", "concept"]
WORKERS = 2
LOOKBACK_CALENDAR_DAYS = 150
ROTATION_REPLAY = True
ROTATION_REPLAY_DAYS = 40
V4_STOCK_BUDGET = 400
V4_BOARD_BUDGET = 20
V4_TIME_BUDGET = 240
RUN_TESTS = True
PRINT_CALCULATION_SOURCE = False
VERBOSE_DIAGNOSTICS = False  # True restores the full development report
MARKET_REGIME_FILE = Path("/content/a_share_risk_v22/output/market_regime.json")
REFRESH = False
SCAN_ALL_SOURCE_BOARDS = True
BAOSTOCK_MODE = "off"  # industry 较慢；all 还会合成概念，首次运行可能很慢
LIMIT_UP_MIN_TODAY = 3
LIMIT_UP_MIN_INCREASE = 3
LIMIT_UP_MIN_RATIO = 2.0
MARKET_HISTORY_FILE = Path("/content/market_daily.csv")  # 可选：独立全A成交额/基准
SNAPSHOT_ARCHIVE_IN = None  # 如 Path('/content/snapshots-in.zip')
SNAPSHOT_ARCHIVE_OUT = Path('/content/a-share-mainline-snapshots.zip')
# ====================


def readable_table(frame):
    """Scoped, explicit foreground/background colors; independent of Colab theme."""
    # Keep machine-readable CSV field names; translate only the notebook view.
    labels={"kind":"类别","code":"板块代码","name":"板块名称","history_source":"行情来源","catalog_source":"目录来源",
            "as_of":"行情日期","research_pool":"候选池","lifecycle":"生命周期","mainline_score":"主线分",
            "ignition_score":"火种分","legacy_ignition_score":"旧火种分","exhaustion_score":"退潮分",
            "ret_1d":"1日涨跌%","ret_5d":"5日涨跌%","ret_10d":"10日涨跌%","rs_5d":"5日同源板块中位数超额pp","rs_market_5d":"5日独立基准超额pp","category_coverage":"类别覆盖率(0-1)","ranking_scope":"排名适用范围","mainline_confirmation_scope":"主线确认口径","false_positive_rate":"误报率","alert_rate":"预警日比例","defensive_count":"防御板块数","outperform_count":"跑赢基准板块数","defensive_share_all_boards_pct":"防御占全部板块%","defensive_count_change_5d":"防御数量5日变化","market_sample_attempted":"实际查询样本数","collapse_onset":"首次瓦解","narrowing_onset":"首次收窄","broad_weakness_onset":"首次广泛弱势",
            "mainline_blockers":"主线未通过条件","ignition_blockers":"火种未通过条件",
            "amount_ratio_1_prior20":"当日成交活跃度","amount_ratio_5_prior20":"5日成交活跃度",
            "market_confirmation_rank_score":"市场确认排名分","exhaustion_rank_score":"退潮排名分",
            "audit_status":"数据状态","fetch_error":"取数失败原因","in_final_scoring":"是否参与评分",
            "history_end":"日线截止日","history_rows":"日线数","scan_target":"目标数","final_scored":"成功评分数",
            "target_coverage_pct":"覆盖率%","omitted_from_scoring":"遗漏数",
            "mainline_nature":"主线性质","index_behavior":"防御行为","member_type":"成分结构","member_error":"成分核查失败原因","member_mapping_basis":"成分口径","member_coverage":"成分覆盖率(0-1)","valid_members":"有效成分数","member_count":"名单数量","member_breadth_1d":"当日上涨比例(0-1)","member_breadth_5d":"5日上涨比例(0-1)","member_breadth_change_pp":"广度变化pp","relative_breadth_1d":"相对广度(0-1)","core_codes":"前期核心股代码","core_return5_pct":"核心股5日收益%","core_premium_pp":"核心股溢价pp","core_persistence":"核心持续性(0-1)","core_amount_share_change":"核心成交占比变化(0-1)","beta60":"60日贝塔","vol_ratio60":"60日波动比","strong_board_pct":"强势板块比例%","positive_board_pct":"上涨板块比例%","strong_width_change_5d_pp":"强势宽度5日变化pp","defensive_share_of_outperformers_pct":"跑赢板块中防御比例%","narrowing_watch":"收窄观察","defensive_rotation_watch":"防御轮动观察","quality":"覆盖质量","signal_quality":"提示可信度","leader_retention_pct":"领先集合留存%","top_decile_gap_pp":"头部与中位数差pp","date":"交易日","legacy_lifecycle":"旧版状态","pullback_evidence":"调整/退潮依据","breadth_risk_state":"宽度风险状态","broad_weakness_watch":"广泛弱势","collapse_watch":"广泛瓦解","expansion_watch":"扩散观察","eligible_days":"有效观察日","risk_days":"未来风险日","alert_days":"预警日","correct_alert_days":"正确预警","false_alert_days":"误报日","precision":"命中率","recall":"召回率","risk_base_rate":"风险基准比例","model":"模型","horizon":"未来交易日","target_count":"目标数","matched_count":"可比数","coverage":"覆盖率(0-1)","positive_5d_board_pct":"5日上涨板块%","median_5d_pct":"5日收益中位数%","benchmark_5d_pct":"基准5日收益%","gap_change_5d_pp":"头部溢价变化pp","defensive_share_change_5d_pp":"防御占比变化pp","limit_up_pool_source":"涨停池来源","limit_up_membership_source":"涨停成分口径"}
    table=frame.rename(columns=labels).to_html(index=False,escape=True,na_rep="—",float_format=lambda v:f"{v:.3f}",classes="ashare-table",border=0)
    return """<style>
    .ashare-readable {background:#ffffff !important;color:#172033 !important;color-scheme:light;max-width:100%;max-height:560px;overflow:auto;border:1px solid #cbd5e1;border-radius:8px;margin:8px 0 18px}
    .ashare-readable table {border-collapse:separate !important;border-spacing:0 !important;width:max-content !important;min-width:100%;font-family:Arial,sans-serif;font-size:13px !important;background:#ffffff !important;color:#172033 !important}
    .ashare-readable th,.ashare-readable td {padding:7px 10px !important;border-bottom:1px solid #d6dee8 !important;border-right:1px solid #e2e8f0 !important;text-align:left !important;white-space:normal !important;min-width:85px;max-width:420px;overflow-wrap:anywhere;color:#172033 !important;background:#ffffff !important}
    .ashare-readable tbody tr:nth-child(even) td {background:#eef3f8 !important;color:#172033 !important}
    .ashare-readable thead th {position:sticky;top:0;z-index:2;background:#24364b !important;color:#ffffff !important;font-weight:600}
    </style><div class="ashare-readable">"""+table+"</div>"


def compact_report(scored,root,font,display,Markdown,Image):
    """Daily research view. Full tables and source remain on disk."""
    import pandas as pd
    import json
    def md(t): display(Markdown(t))
    def read(file):
        p=root/file
        try: return pd.read_csv(p,dtype={"code":"string"}) if p.is_file() else pd.DataFrame()
        except pd.errors.EmptyDataError: return pd.DataFrame()
    names={"industry":"行业汇总","concept":"概念汇总"}
    states={"Mainline":"当前主线","Diffusion":"扩散观察","Pullback":"回撤整理","Divergence":"分歧","Decay":"确认退潮","Crowded":"拥挤","Seed":"潜伏","Ignition":"启动","Dormant":"普通"}
    labels={"kind":"类别","name":"板块","research_pool":"研究阶段","lifecycle":"生命周期","mainline_score":"主线分","ignition_score":"火种分","exhaustion_score":"退潮分","ret_1d":"当日%","ret_5d":"5日%","ret_10d":"10日%","rs_market_5d":"5日基准超额pp","persistence_state":"延续观察","burst_date":"近期启动日","burst_age":"启动后交易日","burst_return_pct":"启动日涨幅%","burst_amount_ratio":"启动日成交倍数","follow_absolute_pct":"启动后收益%","follow_excess_pp":"启动后超额pp","follow_excess_days":"后续跑赢日数","burst_gain_retained":"启动涨幅保留倍数","post_peak_drawdown_pct":"启动后回撤%","excess_days5":"近5日跑赢天数","member_type":"成分证据","member_error":"核查失败原因","member_coverage":"成分覆盖率","mainline_nature":"性质","pullback_evidence":"分歧/退潮依据","prior_ret5_rank":"前期强度分位"}
    def table(d,cols,limit=None):
        if d.empty: md("本次无符合条件的有效记录。"); return
        v=d.reindex(columns=cols).copy()
        if "kind" in v: v["kind"]=v["kind"].map({"industry":"行业","concept":"概念"}).fillna(v["kind"])
        if "lifecycle" in v: v["lifecycle"]=v["lifecycle"].map(states).fillna(v["lifecycle"])
        display(v.rename(columns=labels).head(limit) if limit else v.rename(columns=labels))
    md("# V4.3 每日板块研究报告")
    summary=read("市场结构20日回放.csv")
    audit=read("主线性质及核心股.csv")
    md("## 1. 市场结构与数据质量")
    md("- 行业/概念均为类别汇总，不是单个板块。强势宽度＝5日正收益且跑赢独立基准≥2pp的板块比例。\\n- 留存率＝昨日强势板块中今天仍强的比例；覆盖不足80%不作结构判断。\\n- 收窄、瓦解与防御轮动是市场状态观察，不授权开仓。")
    if not summary.empty:
        latest=summary.sort_values("date").groupby("kind",sort=False).tail(1).copy()
        latest["kind"]=latest["kind"].map(names)
        cols={"kind":"统计口径","date":"交易日","matched_count":"可比板块","target_count":"目录数量","positive_board_pct":"今日上涨%","strong_board_pct":"强势宽度%","strong_width_change_5d_pp":"宽度5日变化pp","leader_retention_pct":"强势留存%","defensive_count":"防御板块数","breadth_risk_state":"当前结构"}
        display(latest.reindex(columns=list(cols)).rename(columns=cols))
        row=latest.iloc[-1]
        if pd.notna(row.get("market_breadth_value")):
            md(f"沪深市场广度：**{float(row['market_breadth_value']):.1%}**（{row.get('market_breadth_basis','口径未标记')}；非全A）。")
        else: md("独立市场广度未取得有效数据。")
        try:
            import matplotlib.pyplot as plt
            from matplotlib.font_manager import FontProperties
            fp=FontProperties(fname=str(font))
            fig,ax=plt.subplots(figsize=(9,3.4))
            for k,g in summary.groupby("kind"):
                ax.plot(pd.to_datetime(g["date"]),g["strong_board_pct"].where(g["coverage"].ge(.8)),label=names.get(k,k),marker=".",linewidth=1.8)
            ax.set_ylim(0,100); ax.set_ylabel("强势宽度 %",fontproperties=fp)
            ax.legend(prop=fp); ax.grid(alpha=.2); fig.autofmt_xdate(); fig.tight_layout()
            p=root/"市场强势宽度20日.png"; fig.savefig(p,dpi=140,facecolor="white"); plt.close(fig)
            display(Image(filename=str(p)))
        except Exception as e: md("宽度图未生成："+str(e))
    else: md("市场结构数据缺失；不可判断。")
    if (root/"V4结构错误.txt").is_file(): md("**结构层计算失败：** "+(root/"V4结构错误.txt").read_text(encoding="utf-8"))
    verified=audit.get("member_type",pd.Series(dtype=str)).isin(["全面扩散候选","核心抱团候选","未确认进攻性质"]).sum()
    limits=scored.get("limit_up_status",pd.Series(dtype=str)).eq("已核实").sum()
    md(f"本次成功评分 **{len(scored)}** 个板块；成分结构核实 **{verified}** 个；涨停核实 **{limits}/{len(scored)}**。成分失败时不得确认抱团或全面扩散。")
    if not MARKET_REGIME_FILE.is_file(): md("市场环境报告未找到；不推导账户仓位。")
    else:
        try:
            m=json.loads(MARKET_REGIME_FILE.read_text(encoding="utf-8"))
            md(f"市场模块日期：{m.get('expected_completed_session')}；仅独立对照，不授权开仓。")
        except Exception: md("市场模块报告读取失败。")
    eligible=scored.get("category_rank_eligible",pd.Series(False,index=scored.index)).eq(True)
    md("## 2. 当前及前期主线")
    md("- 当前主线：主线分≥80、评分覆盖≥65%、5日趋势向上、10日正收益；已知广度≥45%。\\n- 分歧/回撤：前期强势、短期减速但未确认退潮；退潮要求独立支撑、相对强度和波动位移同时恶化。\\n- 按当前主线、扩散、分歧和风险分组展示；前期主线按10日收益排序，不因今日走弱而消失。")
    parts=[]
    for pool,sort,n in [("当前主线","mainline_score",10),("扩散强势观察","mainline_score",8),("强势调整/分歧","ret_10d",15),("风险观察","exhaustion_score",8)]:
        g=scored[scored["research_pool"].eq(pool)]
        if pool!="风险观察": g=g[eligible.reindex(g.index)]
        parts.append(g.sort_values(sort,ascending=False).head(n))
    main=pd.concat(parts)
    table(main,["kind","name","research_pool","ret_1d","ret_5d","ret_10d","rs_market_5d","mainline_score","exhaustion_score","persistence_state","mainline_nature"])
    md("## 3. 新启动方向：持续性观察")
    md("- 近期启动＝最近10日内，正收益且跑赢基准、涨幅≥此前20日日收益标准差的1.5倍，前三日无同类脉冲。\\n- 启动日不判断持续性；后续至少2日，保留启动涨幅≥50%、累计绝对收益为正、跑赢基准且至少半数交易日跑赢，标为延续证据较强；未续涨但相对抗跌单列，涨幅保留不足50%提示回吐。\\n- 火种沿用原评分；持续性标签不调整评分或代表预测概率。成交倍数为启动日相对前20日中位数；成分确认仍独立。")
    pool=scored["research_pool"].isin(["新主线形成","潜伏观察"])
    age=pd.to_numeric(scored.get("burst_age",pd.Series(float("nan"),index=scored.index)),errors="coerce")
    # Include recent impulses outside old leader pools; even failed impulses remain visible.
    pulse=age.notna() & ~scored["research_pool"].isin(["当前主线","扩散强势观察","强势调整/分歧","风险观察"])
    new=scored[eligible&(pool|pulse)].copy()
    new["_pulse"]=new["research_pool"].eq("新主线形成").astype(int)
    new=new.sort_values(["_pulse","ignition_score"],ascending=False)
    # Reserve space for actual continuation and failed bursts, not only high ignition scores.
    watch=new.get("persistence_state",pd.Series("",index=new.index))
    top=pd.concat([new.head(10),new[watch.eq("延续证据较强")].head(5),new[watch.eq("回吐警惕")].head(5)]).drop_duplicates(["kind","code"])
    table(top,["kind","name","research_pool","ignition_score","ret_5d","burst_date","burst_age","burst_return_pct","burst_amount_ratio","follow_absolute_pct","follow_excess_pp","follow_excess_days","burst_gain_retained","post_peak_drawdown_pct","persistence_state"],20)
    md("## 4. 成分核查明细")
    md("- 至少10只有效成分且覆盖≥80%；前5日选核心，后5日验证。全面扩散需要5日正收益成分≥60%；抱团需要核心超额≥3pp、核心收益差≥3pp及持续性≥60%。\\n- 未核查不是没有抱团。")
    if not audit.empty:
        checked=audit[audit["member_mapping_basis"].notna()|audit["member_error"].notna()]
        table(checked,["kind","name","research_pool","ret_5d","mainline_score","ignition_score","mainline_nature","member_type","member_coverage","member_error"],30)
    else: md("成分核查文件缺失。")
    md("## 5. 验证与完整文件")
    validation=read("结构风险客观验证.csv")
    if not validation.empty:
        original=validation[validation["model"].eq("原收窄")]
        for row in original.itertuples():
            md(f"- {names.get(row.kind,row.kind)}：原收窄命中 {row.correct_alert_days}/{row.alert_days}，有效样本 {row.eligible_days} 日；预测目标为未来5日基准收盘跌幅达到前20日波动率2倍。短样本、重叠窗口，不证明预测能力。")
    md("- 完整验证、参数、源码、关注主题覆盖审计和所有旧榜单均保存在结果目录；默认不展开。VERBOSE_DIAGNOSTICS=True 恢复开发报告。PRINT_CALCULATION_SOURCE=True 单独显示源码。")
    print("结果目录：",root)


def main() -> None:
    try:
        from IPython.display import Image, Markdown, Code, HTML, display as ipy_display
    except ImportError as exc:
        raise RuntimeError("此脚本用于 Google Colab；本地请直接运行 mainline-scanner") from exc

    import pandas as pd
    def display(value):
        return ipy_display(HTML(readable_table(value)) if isinstance(value,pd.DataFrame) else value)

    repo_root = Path(__file__).resolve().parents[1]
    # Keep dependencies isolated from the Colab notebook kernel and market engine.
    venv=Path("/content/a-share-mainline-v3-env")
    py=venv/"bin/python"
    if not py.exists():
        subprocess.run([sys.executable,"-m","venv","--without-pip",str(venv)],check=True)
    env=os.environ.copy()
    for key in ("PYTHONPATH","PYTHONHOME"):
        env.pop(key,None)
    env["PYTHONNOUSERSITE"]="1"
    env["PYTHONIOENCODING"]="utf-8"
    # Colab exports its inline backend to children; the isolated venv renders PNGs, not notebook widgets.
    env["MPLBACKEND"]="Agg"
    print("可选授权行情：已配置（不显示凭证）" if env.get("TUSHARE_TOKEN","").strip() else "免费行情模式；未配置可选Tushare授权")
    digest=hashlib.sha256((repo_root/"pyproject.toml").read_bytes()+str(repo_root).encode()).hexdigest()
    marker=venv/".dependencies_hash"
    if not marker.exists() or marker.read_text()!=digest:
        subprocess.run([sys.executable,"-m","pip","--python",str(py),"install","-q","-e",str(repo_root)+"[dev]"],check=True,env=env)
        subprocess.run([sys.executable,"-m","pip","--python",str(py),"check"],check=True,env=env)
        marker.write_text(digest)
    # Verify the actual CLI import path and noninteractive backend before requesting any market data.
    subprocess.run([str(py),"-c",
        "import matplotlib; import matplotlib.pyplot as plt; import mainline_scanner.cli; "
        "assert matplotlib.get_backend().lower() == 'agg'; "
        "from io import BytesIO; fig=plt.figure(); fig.savefig(BytesIO(),format='png'); plt.close(fig); "
        "print('CLI import and Agg PNG rendering: OK',flush=True)"],cwd=repo_root,check=True,env=env)
    if RUN_TESTS:
        subprocess.run([str(py),"-m","pytest","-q","tests/test_analysis.py","tests/test_research.py","tests/test_snapshot_store.py","tests/test_quant_v2_regressions.py","tests/test_rotation_v3.py","tests/test_colab_runners.py","tests/test_market_structure.py","tests/test_limit_up_surge.py"],cwd=repo_root,check=True,env=env)

    # Matplotlib 可能命中一个“声明支持中文但字形不完整”的字体；按文件绝对路径注册。
    font_candidates = [
        Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
        Path("/usr/share/fonts/opentype/noto/NotoSansCJKsc-Regular.otf"),
        Path("/usr/share/fonts/truetype/wqy/wqy-microhei.ttc"),
    ]
    if not any(path.is_file() for path in font_candidates):
        subprocess.run(["apt-get", "update", "-qq"], check=True)
        subprocess.run(["apt-get", "install", "-y", "-qq", "fonts-noto-cjk"], check=True)
        subprocess.run(["fc-cache", "-f"], check=True)
    chinese_font = next((path for path in font_candidates if path.is_file()), None)
    if chinese_font is None:
        raise RuntimeError("已安装 fonts-noto-cjk，但没有找到可用中文字体文件")
    os.environ["A_SHARE_CHINESE_FONT_PATH"] = str(chinese_font)
    print(f"中文绘图字体: {chinese_font}")
    revision_result = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=repo_root,
                                     capture_output=True, text=True, check=False)
    revision = revision_result.stdout.strip() if revision_result.returncode == 0 else "未识别（非 Git 检出）"
    print(f"扫描器提交: {revision}")

    cache_dir = Path("/content/a-share-mainline-cache")
    snapshot_dir = Path("/content/a-share-mainline-snapshots")
    output_dir = Path("/content/a-share-mainline-results")
    for path in (cache_dir, snapshot_dir, output_dir):
        path.mkdir(parents=True, exist_ok=True)
    if SNAPSHOT_ARCHIVE_IN and Path(SNAPSHOT_ARCHIVE_IN).is_file():
        with zipfile.ZipFile(SNAPSHOT_ARCHIVE_IN) as archive:
            for member in archive.infolist():
                if member.filename.endswith('.csv.gz') and Path(member.filename).name == member.filename:
                    (snapshot_dir / member.filename).write_bytes(archive.read(member))
    else:
        print("未导入快照：核心火种与切换候选仍可由日线计算。快照只作可选诊断。")

    command = [
        str(py), "-m", "mainline_scanner.cli",
        "--board-types", *BOARD_TYPES,
        "--workers", str(WORKERS),
        "--lookback-calendar-days", str(LOOKBACK_CALENDAR_DAYS),
        "--cache-dir", str(cache_dir),
        "--output-dir", str(output_dir),
        "--cache-hours", "24",
        "--snapshot-cache-minutes", "5",
        "--snapshot-dir", str(snapshot_dir),
        "--baostock-mode", BAOSTOCK_MODE,
        "--limit-up-min-today", str(LIMIT_UP_MIN_TODAY),
        "--limit-up-min-increase", str(LIMIT_UP_MIN_INCREASE),
        "--limit-up-min-ratio", str(LIMIT_UP_MIN_RATIO),
    ]
    if REFRESH:
        command.append("--refresh")
    command.extend(["--v4-stock-budget",str(V4_STOCK_BUDGET),"--v4-board-budget",str(V4_BOARD_BUDGET),"--v4-time-budget",str(V4_TIME_BUDGET)])
    if ROTATION_REPLAY:
        command.extend(["--rotation-replay","--rotation-replay-days",str(ROTATION_REPLAY_DAYS)])
    if SCAN_ALL_SOURCE_BOARDS:
        command.extend(["--exclude-regex", ""])
    if MARKET_HISTORY_FILE.is_file():
        command.extend(["--market-history", str(MARKET_HISTORY_FILE)])
    else:
        print("全A市场日线文件缺失：自动尝试独立沪深300基准；全A真实成交占比仍缺失。")
    env["A_SHARE_CHINESE_FONT_PATH"]=str(chinese_font)
    for filename in ("板块完整评分.csv","板块20日回放.csv","新主线客观验证汇总.csv","新主线客观验证明细.csv","实际计算函数.txt","新主线计算权重.csv","新主线参数.csv","退潮风险权重.csv","新主线决策明细.csv","历史回放错误.txt","研究候选池.csv","主题重叠分组.csv","主题重叠证据.csv","关注主题覆盖审计.csv","板块实际强势排名.csv","主线性质及核心股.csv","市场结构20日回放.csv","market_structure_feedback.json","V4结构错误.txt","V4结构参数.csv","结构风险客观验证.csv","启动持续性观察.csv"):
        (output_dir/filename).unlink(missing_ok=True)
    scan_result = subprocess.run(command, cwd=repo_root, text=True, capture_output=True,env=env)
    (output_dir/"运行日志.txt").write_text(scan_result.stdout+"\n--- stderr ---\n"+scan_result.stderr,encoding="utf-8")
    if scan_result.returncode:
        if scan_result.stdout:
            print(scan_result.stdout[-8000:])
        if scan_result.stderr:
            print(scan_result.stderr[-12000:], file=sys.stderr)
        raise RuntimeError(f"扫描器退出码 {scan_result.returncode}；上方是原始日志和异常。")
    score_file = output_dir / "板块完整评分.csv"
    if not score_file.is_file() or score_file.stat().st_size == 0:
        raise RuntimeError("扫描器未生成本次有效评分文件；请检查运行日志.txt，不读取旧结果。")
    rules = scan_result.stdout.split("=== 主要筛选条件 ===", 1)
    if len(rules) == 2 and VERBOSE_DIAGNOSTICS:
        print("=== 主要筛选条件 ===" + rules[1].split("===", 1)[0])
    with zipfile.ZipFile(SNAPSHOT_ARCHIVE_OUT, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
        for path in snapshot_dir.glob('*.csv.gz'):
            archive.write(path, path.name)
    print(f"可选快照ZIP：{SNAPSHOT_ARCHIVE_OUT}；无需保存或导入即可运行核心模型。")

    import pandas as pd

    scored = pd.read_csv(score_file,dtype={"code":"string"})
    if not VERBOSE_DIAGNOSTICS:
        compact_report(scored,output_dir,chinese_font,display,Markdown,Image)
        if PRINT_CALCULATION_SOURCE:
            display(Code((output_dir/"实际计算函数.txt").read_text(encoding="utf-8"),language="python"))
        return
    display(Markdown("## V4.2 数据口径与市场风险约束"))
    if (output_dir/"V4结构错误.txt").is_file():
        display(Markdown("**V4结构层失败，以下仅V3数据有效。**"))
        print((output_dir/"V4结构错误.txt").read_text(encoding="utf-8"))
    for file,title in [("市场结构20日回放.csv","市场结构：20日扩散/收窄与防御性轮动"),("主线性质及核心股.csv","主线性质：全面扩散、核心抱团、防御性"),("结构风险客观验证.csv","结构风险：相同观察日、未来5日独立基准下跌验证"),("V4结构参数.csv","V4结构模型规则参数")]:
        p=output_dir/file
        if not p.is_file(): continue
        display(Markdown("## "+title))
        try:
            table=pd.read_csv(p,dtype={"code":"string"})
            if file=="主线性质及核心股.csv":
                for nature in ("全面扩散候选","核心抱团候选","防御性相对强势候选"):
                    display(Markdown("### "+nature))
                    subset=table[table["mainline_nature"].eq(nature)]
                    display(subset.head(20))
                display(Markdown("### 成分核查明细（含失败，非全市场）"))
                display(table[table["member_mapping_basis"].notna() | table["member_error"].notna()].head(30))
            else: display(table)
        except pd.errors.EmptyDataError: print("本次没有可用数据")
    display(Markdown("结构反馈为收盘研究：样本覆盖不足时不输出有效预警；抽样广度不等于全A；不会自动改变仓位。"))
    audit_file=output_dir/"数据完整性审计.xlsx"
    if audit_file.is_file():
        coverage=pd.read_excel(audit_file,sheet_name="汇总")
        display(Markdown("### 数据覆盖率（先检查，再解释排名）"))
        display(coverage[[c for c in ("kind","scan_target","final_scored","omitted_from_scoring","target_coverage_pct") if c in coverage]])
        if "target_coverage_pct" in coverage and (coverage["target_coverage_pct"]<80).any():
            display(Markdown("**覆盖不足80%（研究警戒阈值）：所有榜单仅代表成功取数的样本，不可视为全市场主线确认。**"))
    focus_file=output_dir/"关注主题覆盖审计.csv"
    if focus_file.is_file():
        display(Markdown("## 关注主题覆盖审计（关键词仅用于查询，不参与评分）"))
        focus=pd.read_csv(focus_file,dtype={"code":"string"})
        display(focus)
    strength_file=output_dir/"板块实际强势排名.csv"
    if strength_file.is_file():
        display(Markdown("## 实际强势排名 Top 30（5日绝对收益排序；非主线确认）"))
        display(pd.read_csv(strength_file,dtype={"code":"string"}).head(30))
    display(scored[[c for c in ("as_of","scan_mode","benchmark_source","snapshot_alignment") if c in scored]].drop_duplicates())
    if MARKET_REGIME_FILE.is_file():
        import json
        m=json.loads(MARKET_REGIME_FILE.read_text(encoding="utf-8"))
        display(pd.DataFrame([{"市场报告状态":m.get("market_regime"),"市场研究上限%":m.get("market_position_cap_pct"),"市场数据日期":m.get("expected_completed_session"),"正式开仓授权":False,"用途":"仅供对照；不自动授权、不覆盖风险约束，需独立核验时效"}]))
    else:
        print("未找到市场环境报告；板块识别可运行，但不推导账户仓位或开仓授权。")
    for filename,title in [("新主线计算权重.csv","新主线计算权重"),("新主线参数.csv","新主线判定门槛"),("退潮风险权重.csv","退潮风险权重"),("新主线客观验证汇总.csv","新旧模型与客观收益基准对照")]:
        file=output_dir/filename
        if file.exists():
            display(Markdown("## "+title))
            try: display(pd.read_csv(file))
            except pd.errors.EmptyDataError: print("无完整可评估样本")
    pool_file=output_dir/"研究候选池.csv"
    if pool_file.exists():
        pools=pd.read_csv(pool_file,dtype={"code":"string"})
        for label,score in [("当前主线","mainline_score"),("扩散强势观察","mainline_score"),("强势调整/分歧","mainline_score"),("新主线形成","ignition_score"),("潜伏观察","ignition_score"),("低覆盖样本观察","mainline_score"),("风险观察","exhaustion_score")]:
            display(Markdown("## "+label+"（研究候选，不授权开仓）"))
            display(pools[pools["research_pool"].eq(label)].sort_values(score,ascending=False).head(20))
    cluster_file=output_dir/"主题重叠分组.csv"
    if cluster_file.exists():
        display(Markdown("## 主题重叠诊断（仅当日成分缓存，非历史成分）"))
        display(pd.read_csv(cluster_file,dtype={"code":"string"}).head(40))
    path=output_dir/"新主线决策明细.csv"
    if path.exists():
        d=pd.read_csv(path,dtype={"code":"string"})
        display(Markdown("## 新主线逐项决策明细（前30；完整表见CSV）"))
        front=["kind","code","name","lifecycle","research_pool","ret_5d","rs_5d","mainline_score","ignition_score","exhaustion_score","ignition_blockers","mainline_blockers"]
        display(d[[c for c in front if c in d]].head(30))
        display(Markdown("### 同一批候选的计算明细（可横向滚动）"))
        display(d.head(30))
    if (output_dir/"历史回放错误.txt").exists():
        display(Markdown("**历史回放失败：本次只能查看当日评分，不能评价预测效果。**"))
        print((output_dir/"历史回放错误.txt").read_text(encoding="utf-8"))
    path=output_dir/"板块20日回放.csv"
    if path.exists():
        display(Markdown("## 最近20个完整交易日板块回放（当前目录重建，非实盘记录）"))
        try: display(pd.read_csv(path,dtype={"板块代码":"string"}))
        except pd.errors.EmptyDataError: print("无符合条件的历史候选")
    display_scored = scored.copy()
    display_scored["_display_group"] = display_scored["name"].astype(str).str.replace(
        r"[ⅠⅡⅢⅣⅤⅰⅱⅲⅳⅴ]+$", "", regex=True,
    )

    def show_quant_rank(title: str, filename: str, rank_col: str, wanted: list[str]) -> None:
        display(Markdown(f"## {title}"))
        path = output_dir / filename
        if not path.is_file():
            display(Markdown(f"未生成 `{filename}`；请核对扫描器提交和运行日志。"))
            return
        table = pd.read_csv(path)
        if rank_col not in table or table[rank_col].notna().sum() == 0:
            reason = "未发现合格的旧强转弱、新强形成组合" if rank_col == "switch_score" else "当前无符合条件的观测数据"
            display(Markdown(f"本次无有效排名：{reason}。完整板块仍保留在 `{filename}`。"))
            return
        table["_display_group"] = table["name"].astype(str).str.replace(
            r"[ⅠⅡⅢⅣⅤⅰⅱⅲⅳⅴ]+$", "", regex=True,
        )
        table = table.drop_duplicates(["kind", "_display_group"])
        display(table[[col for col in wanted if col in table]].head(30))

    show_quant_rank("量化火种 Top 30", "量化火种.csv", "ignition_score", [
        "kind", "code", "name", "ignition_score", "ignition_coverage",
        "historical_rank_change_3d", "rs_accel_3d", "legacy_ignition_score", "ignition_blockers", "mainline_blockers", "人工核查提醒",
    ])
    show_quant_rank("市场确认主线 Top 30", "市场确认主线.csv", "market_confirmation_rank_score", [
        "kind", "code", "name", "quant_phase", "market_confirmation_rank_score",
        "market_confirmation_score", "market_confirmation_coverage", "top_rank_days_10",
        "turnover_share", "rs_market_5d", "breadth",
    ])
    show_quant_rank("主线切换 Top 30", "主线切换.csv", "switch_score", [
        "kind", "code", "name", "switch_score", "switch_from", "confirmation_change",
        "turnover_change", "market_confirmation_score",
    ])
    show_quant_rank("退潮风险 Top 30", "退潮风险.csv", "exhaustion_rank_score", [
        "kind", "code", "name", "exhaustion_rank_score", "exhaustion_score",
        "exhaustion_coverage", "risk_trend", "risk_relative", "risk_volume",
    ])
    show_quant_rank("结构强势 Top 30", "结构强势.csv", "structure_score", [
        "kind", "code", "name", "structure_score", "structure_status", "structure_coverage", "structure_breadth", "limit_up_density",
    ])
    display(Markdown("## 涨停数异常增加 Top 30"))
    surge_path = output_dir / "涨停数异常增加.csv"
    if surge_path.is_file():
        surge = pd.read_csv(surge_path, dtype={"code": "string"})
        if surge.empty:
            display(Markdown("本次无板块通过门槛；请查看完整评分中的 `limit_up_status` 核对数据是否可用。"))
        else:
            display(surge.head(30))
        print(f"涨停数核实成功：{scored['limit_up_status'].eq('已核实').sum()}/{len(scored)} 个板块")
    else:
        display(Markdown("未生成涨停数异常增加文件；请核对扫描器提交和运行日志。"))
    show_quant_rank("潜在漏检诊断 Top 30", "潜在漏检诊断.csv", "ignition_score", [
        "kind", "code", "name", "ignition_score", "lifecycle", "mainline_blockers", "人工核查提醒",
    ])
    columns = [
        "kind", "name", "lifecycle", "mainline_score", "ignition_score", "confirmation_score",
        "ret_1d", "ret_5d", "ret_10d", "slope_3d", "slope_5d",
        "acceleration", "flow_1d_pct", "flow_5d_pct", "breadth",
        "flow_1d_source", "flow_5d_source", "mainline_coverage", "mainline_blockers", "人工核查提醒",
    ]
    columns = [col for col in columns if col in scored]
    display(Markdown("## 当前主线 Top 30"))
    main_rank = display_scored[
        display_scored["lifecycle"].eq("Mainline")
    ].sort_values("mainline_score", ascending=False).drop_duplicates(["kind", "_display_group"])
    if main_rank.empty:
        display(Markdown("本次暂无满足确认条件的主线。"))
    else:
        display(main_rank[columns].head(30))
    display(Markdown("## 火种 / 点火 Top 30"))
    candidate_rank = display_scored[
        display_scored["lifecycle"].isin(["Seed", "Ignition"])
    ].sort_values("ignition_score", ascending=False).drop_duplicates(["kind", "_display_group"])
    display(candidate_rank[columns].head(30))

    sideways_columns = [
        "kind", "name", "sideways_seed_status", "sideways_seed_score",
        "box_range_20d_pct", "range_position_60d_pct", "distance_high_60d_pct",
        "slope_20d", "volatility_ratio_5_20",
    ]
    sideways_columns = [col for col in sideways_columns if col in display_scored]
    display(Markdown("## 横盘火种（低位箱体）Top 30"))
    sideways_rank = display_scored[
        display_scored["sideways_seed_status"].isin(["横盘火种", "横盘观察"])
    ].sort_values("sideways_seed_score", ascending=False).drop_duplicates(["kind", "_display_group"])
    if len(sideways_rank):
        display(sideways_rank[sideways_columns].head(30))
    else:
        display(Markdown("本次没有板块同时通过低位、窄箱体、低斜率和波动收缩门槛。"))

    audit_file = output_dir / "数据完整性审计.xlsx"
    summary = pd.read_excel(audit_file, sheet_name="汇总")
    audit = pd.read_excel(audit_file, sheet_name="全部板块审计")
    display(Markdown("## 数据完整性汇总"))
    display(summary)
    display(Markdown(
        "`flow_*_match_pct` 是核心评分采用的直接资金数据命中率（V3未核实日期故不采用）；"
        "`flow_*_available_pct` 包含明确标注的 CMF 量价代理可用率。"
    ))
    display(Markdown("## 失败原因分布"))
    display(audit.groupby(["audit_status", "history_source"], dropna=False).size().rename("数量").reset_index())
    display(Markdown("## 已成功行情的数据源分布"))
    display(
        audit[audit["history_rows"] > 0]
        .groupby(["kind", "history_source"], dropna=False)
        .size().rename("板块数").reset_index()
    )
    missing = audit[audit["is_omitted"] == True]  # noqa: E712
    if len(missing):
        display(Markdown(f"## 遗漏板块（{len(missing)} 个，显示前100个）"))
        missing_columns = [
            "kind", "code", "name", "audit_status", "history_source",
            "fetch_error", "history_rows", "history_end",
        ]
        display(missing[missing_columns].head(100))

    display(Markdown("## 主线雷达"))
    display(Image(filename=str(output_dir / "主线雷达.png")))
    sideways_chart = output_dir / "横盘火种雷达.png"
    if sideways_chart.is_file():
        display(Markdown("## 横盘火种雷达"))
        display(Image(filename=str(sideways_chart)))
    display(Markdown("## 领先板块近30日走势"))
    display(Image(filename=str(output_dir / "领先板块走势.png")))
    print(f"\n结果已在上方直接显示；临时报告目录：{output_dir}（Colab 会话结束后清除，不自动下载）")
    print(f"横盘火种明细：{output_dir / '横盘火种.csv'}")
    print(f"估值连接文件：{output_dir / '板块完整评分.csv'}")
    if PRINT_CALCULATION_SOURCE:
        display(Markdown("## 当前版本实际计算函数源码（默认显示）"))
        display(Code((output_dir/"实际计算函数.txt").read_text(encoding="utf-8"),language="python"))


if __name__ == "__main__":
    main()
