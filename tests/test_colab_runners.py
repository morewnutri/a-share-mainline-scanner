from pathlib import Path


ROOT = Path(__file__).parents[1]


def test_colab_runners_do_not_mount_google_drive():
    scan = (ROOT / "colab" / "run_scan.py").read_text(encoding="utf-8")
    valuation = (ROOT / "colab" / "run_valuation.py").read_text(encoding="utf-8")
    root_valuation = (ROOT / "run_valuation.py").read_text(encoding="utf-8")
    for runner in (scan, valuation, root_valuation):
        assert "google.colab import drive" not in runner
        assert "drive.mount" not in runner


def test_colab_scan_displays_sideways_seed_table_and_chart():
    scan = (ROOT / "colab" / "run_scan.py").read_text(encoding="utf-8")
    assert "横盘火种（低位箱体）Top 30" in scan
    assert "sideways_seed_status" in scan
    assert "横盘火种雷达.png" in scan


def test_colab_scan_displays_quant_radars_and_snapshot_archive():
    scan = (ROOT / "colab" / "run_scan.py").read_text(encoding="utf-8")
    for title in ("量化火种", "市场确认主线", "主线切换", "退潮风险", "结构强势", "潜在漏检诊断"):
        assert f"{title}.csv" in scan
    assert "--market-history" in scan
    assert "SNAPSHOT_ARCHIVE_IN" in scan
    assert "SNAPSHOT_ARCHIVE_OUT" in scan


def test_colab_valuation_uses_scan_output():
    valuation = (ROOT / "colab" / "run_valuation.py").read_text(encoding="utf-8")
    assert "/content/a-share-mainline-results/板块完整评分.csv" in valuation
    assert "--mainline-csv" in valuation


def test_readable_table_has_explicit_colors_and_escaped_cells():
    import runpy
    import pandas as pd
    ns=runpy.run_path(str(ROOT/"colab"/"run_scan.py"))
    result=ns["readable_table"](pd.DataFrame({"name":["<测试>"],"mainline_score":[81.123456]}))
    assert "#24364b" in result and "#172033" in result and "#ffffff" in result
    assert "板块名称" in result and "主线分" in result
    assert "&lt;测试&gt;" in result and "81.123" in result


def test_focus_audit_preserves_failed_board_without_promoting_it():
    import pandas as pd
    from mainline_scanner.cli import build_focus_audit
    audit=pd.DataFrame({"kind":["concept","concept"],"code":["A","B"],
                        "name":["华为昇腾","量子科技"],"audit_status":["日线抓取失败","代理数据"],
                        "in_final_scoring":[False,True],"fetch_error":["network",""]})
    scored=pd.DataFrame({"kind":["concept"],"code":["B"],"name":["量子科技"],
                         "lifecycle":["Mainline"],"mainline_score":[81.]})
    out=build_focus_audit(audit,scored)
    failed=out.loc[out["name"].eq("华为昇腾")].iloc[0]
    assert pd.isna(failed["mainline_score"]) and not bool(failed["in_final_scoring"])
    assert out.loc[out["name"].eq("量子科技"),"mainline_score"].iloc[0]==81
    assert out["audit_status"].str.contains("目录未命中",na=False).any()


def test_ths_history_adapter_rescues_named_concept_without_guessing(monkeypatch):
    import pandas as pd
    import pytest
    from types import SimpleNamespace
    from mainline_scanner.data import EastmoneyAkshareProvider
    p=EastmoneyAkshareProvider.__new__(EastmoneyAkshareProvider)
    p._ths_catalogs={"concept":{"华为昇腾":"309090","东数西算(算力)":"308828"}}
    def fail(*args):
        raise RuntimeError("direct endpoint unavailable")
    p._ths_history_direct=fail
    calls=[]
    def adapter(**kw):
        calls.append(kw)
        return pd.DataFrame({"日期":["2025-05-30"],"收盘价":[100.]})
    p.ak=SimpleNamespace(stock_board_concept_index_ths=adapter)
    result=p._ths_history("concept","华为昇腾","20250501","20250530")
    assert result["数据源"].iloc[0]=="同花顺"
    assert calls[0]["symbol"]=="华为昇腾"
    with pytest.raises(RuntimeError):
        p._ths_history("concept","未知概念","20250501","20250530")
    assert len(calls)==1
    with pytest.raises(RuntimeError):
        p._ths_history("concept","华为昇腾","20250501","20250606")
