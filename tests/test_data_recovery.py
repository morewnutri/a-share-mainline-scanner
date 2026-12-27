import json
from types import SimpleNamespace
from datetime import timedelta
from unittest.mock import Mock
import exchange_calendars as xc
import pandas as pd
import pytest
from mainline_scanner.data import EastmoneyAkshareProvider, _reconcile_ths
from mainline_scanner.market_structure import _public_membership

DAY = "20261225"
START = "20260801"
DAYS = xc.get_calendar("XSHG").sessions_in_range(pd.Timestamp(START),pd.Timestamp(DAY))
COLUMNS = ["日期","开盘","最高","最低","收盘","成交量","成交额"]


def bars():
    return pd.DataFrame([[x.strftime("%Y%m%d"),"10","12","9","11","100","1100"]
                         for x in DAYS],columns=COLUMNS)


def provider(tmp_path):
    p = object.__new__(EastmoneyAkshareProvider)
    p.cache_dir = tmp_path
    p.refresh = False
    p.ttl = timedelta(hours=24)
    p._eastmoney_history_available = True
    p._load_ths_map = lambda kind: {"示例":"881001"}
    p._ths_catalogs = {"industry":{"示例":"881001"}}
    p._sessions = DAYS[-60:]
    return p


def test_short_recent_payload_with_verified_overlap(tmp_path,monkeypatch):
    def fetch(url,**kwargs):
        rows = bars().tail(45) if url.endswith("last.js") else bars().iloc[:-1]
        body = ";".join(",".join(r) for r in rows.values)
        return SimpleNamespace(text="foo("+json.dumps({"data":body})+")",raise_for_status=lambda: None)
    monkeypatch.setattr("requests.get",fetch)
    p=provider(tmp_path)
    result=p._ths_history_direct("industry","示例",START,DAY)
    assert result["日期"].tolist()==bars()["日期"].tolist()
    assert "核对" in result["行情获取路径"].iloc[-1]


@pytest.mark.parametrize("bad",["gap","conflict","no_overlap","duplicate","stale"])
def test_cannot_fabricate_history(bad):
    a, r = bars().iloc[:-1].copy(), bars().tail(40).copy()
    if bad=="gap": a=a.drop(index=3)
    if bad=="conflict": r.iloc[1,4]="10.5"
    if bad=="no_overlap": r=r.tail(2)
    if bad=="duplicate": r=pd.concat([r,r.tail(1)])
    if bad=="stale": r=r.iloc[:-1]
    with pytest.raises(ValueError):
        _reconcile_ths(a,r,DAYS)


def test_damaged_cache_and_gappy_primary_retry_valid_alternative(tmp_path):
    p=provider(tmp_path)
    broken=bars().drop(index=len(DAYS)-3)
    path=p._history_path("industry","BK1","示例")
    p._write_history_cache(broken,path,START,DAY)
    assert not p._history_cache_valid(path,START,DAY)
    p._direct_history=Mock(return_value=broken)
    p._ths_history=Mock(return_value=bars().assign(数据源="同花顺"))
    got=p.get_history("industry","BK1","示例",START,DAY)
    assert len(got)==len(DAYS)
    assert p._history_cache_valid(path,START,DAY)
    assert got.data_source.eq("同花顺").all()
    p.get_history("industry","BK1","示例",START,DAY)
    assert p._ths_history.call_count==1


def test_invalid_ohlc_never_cached(tmp_path):
    p=provider(tmp_path)
    p._direct_history=Mock(return_value=bars().assign(最高="8"))
    p._ths_history=Mock(return_value=bars().assign(最高="8"))
    p._sw_history=Mock(side_effect=RuntimeError("unavailable"))
    with pytest.raises(RuntimeError):
        p.get_history("industry","BK1","示例",START,DAY)
    assert not p._history_path("industry","BK1","示例").exists()


def test_member_table_must_be_identifiable_and_pages_proven(monkeypatch):
    row={"目录来源":"同花顺","kind":"industry","code":"881001"}
    head="<table><tr><th>指数</th></tr></table>"
    table="<table><tr><th>股票代码</th><th>名称</th></tr><tr><td>000001</td><td>示例</td></tr></table>"
    tail='<span class="page_info">1/1</span>'
    def load(page):
        monkeypatch.setattr("requests.get",lambda *a,**kw:SimpleNamespace(text=page,raise_for_status=lambda:None))
        return _public_membership(None,row)
    assert load(head+table+tail)[0]=={"000001"}
    for page in (head+table,head+table+table+tail,head+tail):
        with pytest.raises(ValueError): load(page)


def test_catalogue_failure_isolated_per_kind(tmp_path):
    from mainline_scanner.cli import _catalogues
    industry = pd.DataFrame([{"kind":"industry","code":"881001","name":"测试"}])
    p = SimpleNamespace(get_universe=Mock(side_effect=[RuntimeError("unavailable"),industry]))
    args = SimpleNamespace(output_dir=tmp_path,board_types=["concept","industry"],limit=0,exclude_regex="")
    _, selected = _catalogues(p,args)
    assert len(selected)==1 and selected[0].equals(industry)
    failed=pd.read_csv(tmp_path/"板块目录失败.csv")
    assert failed.kind.tolist()==["concept"]
    p.get_universe=Mock(side_effect=RuntimeError("unavailable"))
    with pytest.raises(RuntimeError):
        _catalogues(p,args)
