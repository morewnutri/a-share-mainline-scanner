from __future__ import annotations

import json
import logging
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Iterable

import pandas as pd
import requests
from .trading_calendar import expected_close_session
from .licensed_data import LicensedTHS
from tenacity import retry, stop_after_attempt, wait_exponential
from tqdm import tqdm

LOG = logging.getLogger(__name__)


def _safe_name(value: str) -> str:
    return re.sub(r'[\\/:*?"<>|]', "_", str(value))


def _find_col(columns: Iterable[str], *needles: str) -> str | None:
    cols = [str(c) for c in columns]
    for needle in needles:
        if needle in cols:
            return needle
    for needle in needles:
        for col in cols:
            if needle in col:
                return col
    return None


def _parse_market_dates(values: pd.Series) -> pd.Series:
    """解析行情日期，避免把整数 YYYYMMDD 当成 1970 起算的纳秒。"""
    text = values.astype("string").str.strip().str.replace(r"\.0$", "", regex=True)
    compact = text.str.fullmatch(r"\d{8}", na=False)
    parsed = pd.to_datetime(text.where(~compact), errors="coerce")
    parsed.loc[compact] = pd.to_datetime(text.loc[compact], format="%Y%m%d", errors="coerce")
    return parsed


def _reconcile_ths(annual, recent, expected):
    """Same request and index only. Require matching overlap and a complete calendar."""
    def dated(frame):
        days = _parse_market_dates(frame["日期"])
        d = frame.set_index(days).loc[days.isin(expected).to_numpy()]
        if d.index.has_duplicates:
            raise ValueError("同指数日线日期冲突")
        return d
    a, r = dated(annual), dated(recent)
    common = a.index.intersection(r.index)
    if len(common) < 5:
        raise ValueError("年度与近期日线重叠不足5日")
    for field in ["开盘","最高","最低","收盘","成交量","成交额"]:
        x = pd.to_numeric(a.loc[common,field],errors="coerce")
        y = pd.to_numeric(r.loc[common,field],errors="coerce")
        if not x.eq(y).all():
            raise ValueError(f"同指数重叠日{field}冲突")
    joint = pd.concat([a.loc[~a.index.isin(r.index)], r]).sort_index()
    if not joint.index.equals(expected):
        raise ValueError("同指数核对后交易日仍有缺口")
    return joint.reset_index(drop=True)


@dataclass
class FetchResult:
    histories: dict[tuple[str, str], pd.DataFrame]
    failures: list[dict[str, str]]


class EastmoneyAkshareProvider:
    """通过 AKShare 获取东方财富行业/概念数据，并做本地缓存。"""

    def __init__(
        self,
        cache_dir: Path,
        refresh: bool = False,
        ttl_hours: float = 24,
        snapshot_ttl_minutes: float = 5,
        baostock_mode: str = "off",
        baostock_max_constituents: int = 24,
    ):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.refresh = refresh
        self.ttl = timedelta(hours=ttl_hours)
        self.snapshot_ttl = timedelta(minutes=snapshot_ttl_minutes)
        if baostock_mode not in {"off", "industry", "all"}:
            raise ValueError("baostock_mode 必须是 off/industry/all")
        self.baostock_mode = baostock_mode
        self.baostock_max_constituents = baostock_max_constituents
        try:
            import akshare as ak
        except ImportError as exc:
            raise RuntimeError("缺少 akshare，请先执行 pip install -e .") from exc
        self.ak = ak
        self._eastmoney_history_available: bool | None = None
        self._fallback_lock = threading.Lock()
        self._ths_maps: dict[str, dict[str, str]] = {}
        self._ths_only_keys: set[tuple[str,str]] = set()
        self._ths_catalogs: dict[str, dict[str, str]] = {}
        self._ths_index_ids: dict[tuple[str,str],str] = {}
        self._sw_unavailable_reason = None
        self._sw_map: dict[str, str] = {}
        self._sw_history_lock = threading.Lock()
        self._baostock_provider = None
        self.licensed_ths = LicensedTHS()

    def _fresh(self, path: Path, ttl: timedelta | None = None) -> bool:
        if self.refresh or not path.exists():
            return False
        return datetime.now() - datetime.fromtimestamp(path.stat().st_mtime) <= (ttl or self.ttl)

    def _fresh_snapshot(self, path: Path) -> bool:
        return self._fresh(path, getattr(self, "snapshot_ttl", timedelta(minutes=5)))

    def _read_cache(self, path: Path) -> pd.DataFrame:
        return pd.read_csv(path, encoding="utf-8-sig")

    def _write_cache(self, df: pd.DataFrame, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=False, encoding="utf-8-sig")

    def _eastmoney_json(self, endpoint: str, params: dict, timeout: int = 15) -> dict:
        """实时域名优先；延迟域名只在实时端点不可用时兜底。"""
        hosts = ["https://push2.eastmoney.com", "https://push2delay.eastmoney.com"]
        last_error: Exception | None = None
        headers = {"User-Agent": "Mozilla/5.0", "Referer": "https://quote.eastmoney.com/"}
        for host in hosts:
            try:
                response = requests.get(host + endpoint, params=params, headers=headers, timeout=timeout)
                response.raise_for_status()
                payload = response.json()
                if payload.get("data") is not None:
                    return payload
            except Exception as exc:
                last_error = exc
        raise RuntimeError(f"东方财富域名均不可用: {last_error}")

    def _direct_universe(self, kind: str) -> pd.DataFrame:
        fs = "m:90 t:2 f:!50" if kind == "industry" else "m:90 t:3 f:!50"
        fields = "f2,f3,f4,f6,f8,f12,f14,f20,f104,f105,f128,f136"
        rows: list[dict] = []
        page = 1
        while True:
            params = {
                "pn": page, "pz": 100, "po": 1, "np": 1,
                "ut": "bd1d9ddb04089700cf9c27f6f7426281", "fltt": 2, "invt": 2,
                "fid": "f3", "fs": fs, "fields": fields,
            }
            payload = self._eastmoney_json("/api/qt/clist/get", params)
            data = payload["data"]
            rows.extend(data.get("diff") or [])
            if len(rows) >= int(data.get("total") or 0) or not data.get("diff"):
                break
            page += 1
        raw = pd.DataFrame(rows)
        raw.rename(columns={
            "f14": "板块名称", "f12": "板块代码", "f2": "最新价", "f4": "涨跌额",
            "f3": "涨跌幅", "f6": "成交额", "f20": "总市值", "f8": "换手率", "f104": "上涨家数",
            "f105": "下跌家数", "f128": "领涨股票", "f136": "领涨股票-涨跌幅",
        }, inplace=True)
        raw.insert(0, "排名", range(1, len(raw) + 1))
        return raw

    def _direct_history(self, code: str, start: str, end: str) -> pd.DataFrame:
        params = {
            "secid": f"90.{code}", "fields1": "f1,f2,f3,f4,f5,f6",
            "fields2": "f51,f52,f53,f54,f55,f56,f57,f58,f59,f60,f61",
            "klt": "101", "fqt": "0", "beg": start, "end": end,
            "smplmt": "10000", "lmt": "1000000",
        }
        headers = {"User-Agent": "Mozilla/5.0", "Referer": "https://quote.eastmoney.com/"}
        last_error: Exception | None = None
        for host in ["https://push2his.eastmoney.com", "https://7.push2his.eastmoney.com", "https://91.push2his.eastmoney.com"]:
            try:
                response = requests.get(host + "/api/qt/stock/kline/get", params=params, headers=headers, timeout=15)
                response.raise_for_status()
                data = response.json().get("data")
                if data is None:
                    continue
                lines = data.get("klines") or []
                columns = ["日期", "开盘", "收盘", "最高", "最低", "成交量", "成交额", "振幅", "涨跌幅", "涨跌额", "换手率"]
                result = pd.DataFrame([line.split(",") for line in lines], columns=columns)
                result["数据源"] = "东方财富"
                if not self._raw_has_expected_session(result,end):
                    raise ValueError("此域名没有预期收盘日，继续尝试其他域名")
                return result
            except Exception as exc:
                last_error = exc
        raise RuntimeError(f"板块 {code} 日线域名均不可用: {last_error}")

    @staticmethod
    def _normalize_board_name(name: str) -> str:
        text = str(name).strip().lower()
        text = re.sub(r"[\s_（）()\-—·]", "", text)
        text = re.sub(r"(概念|板块)$", "", text)
        text = re.sub(r"[ⅠⅡⅢⅣⅤⅰⅱⅲⅳⅴ]+$", "", text)
        return text

    def _load_ths_map(self, kind: str) -> dict[str, str]:
        """只加载一次同花顺名称-代码映射，供东方财富日线失败时使用。"""
        if kind in self._ths_maps:
            return self._ths_maps[kind]
        with self._fallback_lock:
            if kind in self._ths_maps:
                return self._ths_maps[kind]
            from bs4 import BeautifulSoup

            headers = {"User-Agent": "Mozilla/5.0", "Referer": "https://q.10jqka.com.cn/"}
            url = "https://q.10jqka.com.cn/thshy/" if kind == "industry" else "https://q.10jqka.com.cn/gn/"
            mapping: dict[str, str] = {}
            try:
                response = requests.get(url, headers=headers, timeout=20)
                response.raise_for_status()
                soup = BeautifulSoup(response.text, features="lxml")
                containers = soup.find_all("div", attrs={"class": "cate_inner"})
            except Exception as exc:
                LOG.warning("同花顺网页目录失败，继续尝试独立目录接口: %s", exc)
                containers = []
            for container in containers:
                for item in container.find_all("a"):
                    href = item.get("href", "")
                    match = re.search(r"/code/(\d+)(?:/|$)", href)
                    if match and item.get_text(strip=True):
                        mapping[item.get_text(strip=True)] = match.group(1)
            if kind in ("concept","industry"):
                try:
                    fn = self.ak.stock_board_concept_name_ths if kind == "concept" else self.ak.stock_board_industry_name_ths
                    extra = fn()
                    if {"name", "code"}.issubset(extra.columns):
                        for n,c in zip(extra["name"].astype(str),extra["code"].astype(str)):
                            mapping.setdefault(n,c)
                except Exception as exc:
                    LOG.warning("同花顺新增概念目录补充失败，使用静态目录: %s", exc)
            if not mapping:
                raise RuntimeError(f"同花顺 {kind} 目录无有效映射")
            candidates: dict[str,set[str]] = {}
            for name, code in mapping.items():
                candidates.setdefault(self._normalize_board_name(name),set()).add(str(code))
            normalized = {name:next(iter(codes)) for name,codes in candidates.items() if len(codes)==1}
            self._ths_maps[kind] = normalized
            self._ths_catalogs[kind] = mapping
            LOG.info("同花顺备用目录已加载: %s %d 个", kind, len(normalized))
            return normalized

    def _ths_universe(self, kind: str) -> pd.DataFrame:
        """Use the independent THS catalog when both Eastmoney catalogs fail."""
        self._load_ths_map(kind)
        catalog = self._ths_catalogs.get(kind, {})
        if not catalog:
            raise RuntimeError(f"同花顺 {kind} 板块目录为空")
        rows = [{"板块名称": name, "板块代码": code, "目录来源": "同花顺"}
                for name, code in catalog.items()]
        return pd.DataFrame(rows).drop_duplicates("板块代码").reset_index(drop=True)

    @staticmethod
    def _actual_end(raw):
        col=_find_col(raw.columns,"日期","date")
        dates=_parse_market_dates(raw[col]).dropna() if col else pd.Series(dtype="datetime64[ns]")
        return str(dates.max().date()) if not dates.empty else "无有效日期"

    def _ths_history(self, kind: str, name: str, start: str, end: str) -> pd.DataFrame:
        """Use the direct endpoint first, then the maintained AKShare adapter."""
        try:
            result=self._ths_history_direct(kind,name,start,end)
            if not self._raw_has_expected_session(result,end):
                raise ValueError(f"同花顺直连缺少预期收盘交易日，实际截止={self._actual_end(result)}，预期={end}")
            return result
        except LookupError:
            raise  # never guess a different concept by fuzzy matching
        except Exception as direct_error:
            if getattr(getattr(direct_error,"response",None),"status_code",None) in (401,403,429):
                raise
            catalog=self._ths_catalogs.get(kind,{})
            names=[n for n in catalog if self._normalize_board_name(n)==self._normalize_board_name(name)]
            exact=name if name in catalog else (names[0] if len(names)==1 else None)
            if exact is None:
                raise RuntimeError(f"同花顺直连失败且无唯一目录名称: {direct_error}") from direct_error
            try:
                fn=self.ak.stock_board_concept_index_ths if kind=="concept" else self.ak.stock_board_industry_index_ths
                result=fn(symbol=exact,start_date=start,end_date=end).copy()
                if not self._raw_has_expected_session(result,end):
                    raise ValueError(f"AKShare同花顺缺少预期收盘交易日，实际截止={self._actual_end(result)}，预期={end}")
                self._normalize(result, kind, name, end)
                result["数据源"]="同花顺"
                result["行情获取路径"]="AKShare同花顺指数接口"
                LOG.info("%s 同花顺直连失败，AKShare指数接口成功",name)
                return result
            except Exception as adapter_error:
                raise RuntimeError(f"同花顺直连失败: {direct_error}; AKShare同花顺失败: {adapter_error}") from adapter_error

    def _ths_history_direct(self, kind: str, name: str, start: str, end: str) -> pd.DataFrame:
        """同花顺板块指数日线直连。"""
        from bs4 import BeautifulSoup

        mapping = self._load_ths_map(kind)
        normalized_name = self._normalize_board_name(name)
        exact = getattr(self,"_ths_catalogs",{}).get(kind,{}).get(str(name))
        if exact is None and normalized_name not in mapping:
            raise LookupError(f"同花顺无唯一同名板块: {name}")
        outer_code = exact if exact is not None else mapping[normalized_name]
        headers = {"User-Agent": "Mozilla/5.0", "Referer": "https://q.10jqka.com.cn/"}
        inner_code = outer_code
        if kind == "concept":
            detail_url = f"https://q.10jqka.com.cn/gn/detail/code/{outer_code}/"
            detail = requests.get(detail_url, headers=headers, timeout=20)
            detail.raise_for_status()
            node = BeautifulSoup(detail.text, features="lxml").find("input", attrs={"id": "clid"})
            if node is None or not str(node.get("value","")).isdigit():
                raise ValueError(f"同花顺概念网页未返回可信指数代码: {name}/{outer_code}")
            inner_code = str(node["value"])
        if not hasattr(self,"_ths_index_ids"): self._ths_index_ids={}
        self._ths_index_ids[(kind,name)]=inner_code

        rows: list[list[str]] = []
        annual_error=""
        for year in range(int(start[:4]), int(end[:4]) + 1):
            url = f"https://d.10jqka.com.cn/v4/line/bk_{inner_code}/01/{year}.js"
            try:
                response = requests.get(url, headers=headers, timeout=20)
                response.raise_for_status()
                text = response.text
                left, right = text.find("{"), text.rfind("}")
                if left < 0 or right <= left:
                    continue
                payload = json.loads(text[left : right + 1])
                for line in str(payload.get("data", "")).split(";"):
                    values = line.split(",")
                    if len(values) >= 7:
                        rows.append(values[:7])
            except Exception as exc:
                if getattr(getattr(exc,"response",None),"status_code",None) in (401,403,429):
                    raise
                annual_error=str(exc)
                break
        columns=["日期","开盘","最高","最低","收盘","成交量","成交额"]
        result=pd.DataFrame(rows,columns=columns)
        route="同花顺年度日线"
        try:
            self._normalize(result,kind,name,end)
        except ValueError as exc:
            annual_error = annual_error or str(exc)
        if annual_error or not self._raw_has_expected_session(result,end):
            # Both payloads use the same verified bk_ index ID and /01/ series.
            url=f"https://d.10jqka.com.cn/v4/line/bk_{inner_code}/01/last.js"
            try:
                response=requests.get(url,headers=headers,timeout=15)
                response.raise_for_status()
                body=response.text
                payload=json.loads(body[body.find("{"):body.rfind("}")+1])
                recent=[line.split(",")[:7] for line in str(payload.get("data","")).split(";") if len(line.split(","))>=7]
                candidate=pd.DataFrame(recent,columns=columns)
                dates=pd.to_datetime(candidate["日期"],format="%Y%m%d",errors="coerce")
                candidate=candidate.loc[dates.between(pd.Timestamp(start),pd.Timestamp(end))].copy()
                import exchange_calendars as xcals
                cal=xcals.get_calendar("XSHG")
                expected=cal.sessions_in_range(pd.Timestamp(start),pd.Timestamp(end))
                expected=pd.DatetimeIndex(expected).tz_localize(None).normalize()
                actual=pd.DatetimeIndex(pd.to_datetime(candidate["日期"],format="%Y%m%d",errors="coerce")).normalize()
                if actual.duplicated().any() or not self._raw_has_expected_session(candidate,end):
                    raise ValueError(f"近期序列重复或仍未更新，实际截止={self._actual_end(candidate)}")
                route="同花顺近期完整日线"
                if not set(expected).issubset(set(actual)):
                    candidate = _reconcile_ths(result, candidate, expected)
                    route="同花顺同指数年度及近期日线核对"
                self._normalize(candidate,kind,name,end)
                result=candidate
            except Exception as exc:
                if getattr(getattr(exc,"response",None),"status_code",None) in (401,403,429):
                    raise
                raise RuntimeError(f"年度日线截止={self._actual_end(result)}；年度请求={annual_error or '完成'}；近期完整日线失败: {exc}") from exc
        if result.empty:
            raise RuntimeError(f"同花顺未返回日线: {name}")
        dates = pd.to_datetime(result["日期"], format="%Y%m%d", errors="coerce")
        begin, finish = pd.to_datetime(start), pd.to_datetime(end)
        result = result.loc[dates.between(begin, finish)].copy()
        result["数据源"] = "同花顺"
        result["行情获取路径"]=route
        result["供应商目录代码"]=outer_code
        result["供应商指数代码"]=inner_code
        return result.reset_index(drop=True)

    @staticmethod
    def _compact_board_name(name: str) -> str:
        """保留申万层级后缀的精确名称键。"""
        return re.sub(r"[\s_（）()\-—·]", "", str(name).strip().lower())

    def _load_sw_map(self) -> dict[str, str]:
        """加载申万官方一级/二级行业指数目录。"""
        if getattr(self,"_sw_unavailable_reason",None):
            raise RuntimeError(self._sw_unavailable_reason)
        if self._sw_map:
            return self._sw_map
        with self._fallback_lock:
            if self._sw_map:
                return self._sw_map
            url = "https://www.swsresearch.com/institute-sw/api/index_publish/current/"
            headers = {"User-Agent": "Mozilla/5.0", "Referer": "https://www.swsresearch.com/"}
            mapping: dict[str, str] = {}
            for level in ("一级行业", "二级行业"):
                response = requests.get(
                    url, params={"page": 1, "page_size": 1000, "indextype": level},
                    headers=headers, timeout=30,
                )
                response.raise_for_status()
                rows = ((response.json().get("data") or {}).get("results") or [])
                for row in rows:
                    item_name = str(row.get("swindexname", ""))
                    item_code = str(row.get("swindexcode", ""))
                    if not item_name or not item_code:
                        continue
                    mapping[self._compact_board_name(item_name)] = item_code
                    mapping.setdefault(self._normalize_board_name(item_name), item_code)
            if not mapping:
                raise RuntimeError("申万官方目录为空")
            self._sw_map = mapping
            LOG.info("申万官方备用目录已加载: %d 个名称键", len(mapping))
            return mapping

    def _sw_history(self, name: str, start: str, end: str) -> pd.DataFrame:
        """申万官方一级/二级行业指数日线备用源。"""
        if getattr(self,"_sw_unavailable_reason",None):
            raise RuntimeError(self._sw_unavailable_reason)
        try:
            mapping = self._load_sw_map()
        except requests.exceptions.SSLError:
            self._sw_unavailable_reason="申万TLS证书验证失败，本轮停止请求；未关闭证书验证"
            raise RuntimeError(self._sw_unavailable_reason) from None
        code = mapping.get(self._compact_board_name(name)) or mapping.get(self._normalize_board_name(name))
        if not code:
            raise LookupError(f"申万无同名一级/二级行业: {name}")
        path = self.cache_dir / "fallback_indexes" / "sws" / f"{code}.csv"
        # 同一申万指数可能对应东方财富的多个层级名称；串行化可避免重复下载。
        with self._sw_history_lock:
            if self._fresh(path):
                result = self._read_cache(path)
            else:
                response = requests.get(
                    "https://www.swsresearch.com/institute-sw/api/index_publish/trend/",
                    params={"swindexcode": code, "period": "DAY"},
                    headers={"User-Agent": "Mozilla/5.0", "Referer": "https://www.swsresearch.com/"},
                    timeout=60,
                )
                response.raise_for_status()
                result = pd.DataFrame(response.json().get("data") or []).rename(columns={
                    "bargaindate": "日期", "openindex": "开盘", "maxindex": "最高",
                    "minindex": "最低", "closeindex": "收盘", "bargainamount": "成交量",
                    "bargainsum": "成交额", "markup": "涨跌幅",
                })
                if result.empty:
                    raise RuntimeError(f"申万未返回日线: {name}")
                result["数据源"] = "申万研究"
                self._write_cache(result, path)
        dates = pd.to_datetime(result["日期"], errors="coerce")
        begin, finish = pd.to_datetime(start), pd.to_datetime(end)
        return result.loc[dates.between(begin, finish)].reset_index(drop=True)

    def _constituent_codes(self, kind: str, name: str) -> list[str]:
        """为 BaoStock 合成回退解析成分股；失败时由调用方记录完整原因。"""
        func = self.ak.stock_board_industry_cons_em if kind == "industry" else self.ak.stock_board_concept_cons_em
        raw = self._call(func, symbol=name)
        code_col = _find_col(raw.columns, "代码", "股票代码")
        if code_col is None:
            raise ValueError(f"{name} 成分股字段异常: {list(raw.columns)}")
        return raw[code_col].dropna().astype(str).tolist()

    def _baostock_history(self, kind: str, name: str, start: str, end: str) -> pd.DataFrame:
        mode = getattr(self, "baostock_mode", "off")
        if mode == "off" or (mode == "industry" and kind != "industry"):
            raise RuntimeError("未为该板块类型启用 BaoStock 回退")
        with self._fallback_lock:
            if self._baostock_provider is None:
                from .baostock_fallback import BaoStockSyntheticProvider

                self._baostock_provider = BaoStockSyntheticProvider(
                    self.cache_dir,
                    self._constituent_codes,
                    max_constituents=getattr(self, "baostock_max_constituents", 24),
                )
        return self._baostock_provider.get_history(kind, name, start, end)

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=0.8, min=1, max=6), reraise=True)
    def _call(self, func, **kwargs) -> pd.DataFrame:
        df = func(**kwargs)
        if not isinstance(df, pd.DataFrame):
            raise TypeError(f"接口返回类型异常: {type(df)}")
        return df

    def get_universe(self, kind: str) -> pd.DataFrame:
        path = self.cache_dir / f"universe_{kind}.csv"
        if self._fresh_snapshot(path):
            raw = pd.read_csv(path, encoding="utf-8-sig", dtype={"板块代码": str, "代码": str})
        else:
            try:
                raw = self._direct_universe(kind)
            except Exception as direct_error:
                LOG.warning("直连板块列表失败，回退 AKShare: %s", direct_error)
                func = self.ak.stock_board_industry_name_em if kind == "industry" else self.ak.stock_board_concept_name_em
                try:
                    raw = self._call(func)
                except Exception as ak_error:
                    LOG.warning("AKShare 板块列表失败，回退同花顺: %s", ak_error)
                    try:
                        raw = self._ths_universe(kind)
                        # THS codes belong to a different namespace; never pass them to Eastmoney history.
                        # Source namespace is tracked per board below; do not disable other categories.
                    except Exception as ths_error:
                        raise RuntimeError(
                            f"{kind} 板块列表获取失败: 直连东方财富={direct_error}; "
                            f"AKShare/东方财富={ak_error}; 同花顺={ths_error}"
                        ) from ths_error
            self._write_cache(raw, path)
        mapping = {
            _find_col(raw.columns, "板块名称", "名称"): "name",
            _find_col(raw.columns, "板块代码", "代码"): "code",
            _find_col(raw.columns, "涨跌幅"): "snapshot_return",
            _find_col(raw.columns, "成交额"): "snapshot_amount",
            _find_col(raw.columns, "换手率"): "snapshot_turnover",
            _find_col(raw.columns, "上涨家数"): "up_count",
            _find_col(raw.columns, "下跌家数"): "down_count",
            _find_col(raw.columns, "领涨股票"): "leader_stock",
        }
        mapping = {k: v for k, v in mapping.items() if k is not None}
        out = raw.rename(columns=mapping).copy()
        if "name" not in out or "code" not in out:
            raise ValueError(f"板块列表字段不符合预期: {list(raw.columns)}")
        out["code"] = out["code"].astype(str)
        out["kind"] = kind
        out["目录来源"] = out.get("目录来源", pd.Series("东方财富",index=out.index)).fillna("东方财富")
        # Supplement the primary catalogue with independently named THS boards.
        # Exact normalized names only; do not equate related themes (e.g. computing and cybersecurity).
        if not out["目录来源"].eq("同花顺").all():
            try:
                secondary = self._ths_universe(kind)
                known = set(out["name"].map(self._normalize_board_name))
                extra = secondary.loc[~secondary["板块名称"].map(self._normalize_board_name).isin(known)].rename(columns={"板块名称":"name","板块代码":"code"}).copy()
                extra["kind"] = kind
                extra["code"] = extra["code"].astype(str)
                extra = extra.loc[~extra["code"].isin(out["code"])]
                out = pd.concat([out,extra],ignore_index=True)
                LOG.info("%s 同花顺独有目录补充 %d 个板块",kind,len(extra))
            except Exception as exc:
                LOG.warning("%s 同花顺目录补充失败（全集不完整）: %s",kind,exc)
        if not hasattr(self,"_ths_only_keys"):
            self._ths_only_keys=set()
        self._ths_only_keys.update((kind,str(code)) for code in out.loc[out["目录来源"].eq("同花顺"),"code"])
        for col in ["snapshot_return", "snapshot_amount", "snapshot_turnover", "up_count", "down_count"]:
            out[col] = pd.to_numeric(out[col], errors="coerce") if col in out else float("nan")
        if {"up_count", "down_count"}.issubset(out.columns):
            denom = out["up_count"] + out["down_count"]
            out["breadth"] = out["up_count"] / denom.where(denom > 0)
        if "leader_stock" not in out:
            out["leader_stock"] = ""
        return out

    def _history_path(self, kind: str, code: str, name: str) -> Path:
        return self.cache_dir / "histories" / kind / f"{code}_{_safe_name(name)}.csv"

    def _history_cache_valid(self, path: Path, start: str, end: str) -> bool:
        if not self._fresh(path):
            return False
        meta_path = path.with_suffix(".json")
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            raw = self._read_cache(path)
            date_col = _find_col(raw.columns, "日期", "date")
            dates = _parse_market_dates(raw[date_col]).dropna() if date_col else pd.Series(dtype="datetime64[ns]")
            expected = expected_close_session(pd.Timestamp(end))
            self._normalize(raw, path.parent.name, path.stem, end)
            return (meta["requested_start"] <= start
                    and meta["expected_trade_date"] == str(expected.date())
                    and meta.get("adjustment") == "none"
                    and meta.get("source") and not dates.empty
                    and meta.get("last_actual_date") == str(dates.max().date())
                    and dates.max().normalize() == expected)
        except (OSError, KeyError, ValueError, TypeError):
            return False

    @staticmethod
    def _raw_has_expected_session(raw: pd.DataFrame, end: str) -> bool:
        if raw.empty:
            return False
        date_col = _find_col(raw.columns, "日期", "date")
        if date_col is None:
            return False
        dates = _parse_market_dates(raw[date_col]).dropna()
        expected = expected_close_session(pd.Timestamp(end))
        return bool((dates <= expected).any() and dates[dates <= expected].max().normalize() == expected)

    def _write_history_cache(self, raw: pd.DataFrame, path: Path, start: str, end: str) -> None:
        self._write_cache(raw, path)
        source = str(raw["数据源"].iloc[-1]) if "数据源" in raw else "东方财富"
        date_col = _find_col(raw.columns, "日期", "date")
        dates = _parse_market_dates(raw[date_col]).dropna() if date_col else pd.Series(dtype="datetime64[ns]")
        meta = {"requested_start": start, "requested_end": end,
                "expected_trade_date": str(expected_close_session(pd.Timestamp(end)).date()),
                "last_actual_date": str(dates.max().date()) if not dates.empty else "",
                "adjustment": "none", "source": source}
        path.with_suffix(".json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")

    def get_history(self, kind: str, code: str, name: str, start: str, end: str) -> pd.DataFrame:
        path = self._history_path(kind, code, name)
        if self._history_cache_valid(path, start, end):
            raw = self._read_cache(path)
        else:
            eastmoney_error: Exception | None = None
            raw = pd.DataFrame()
            ths_only = (kind,str(code)) in getattr(self,"_ths_only_keys",set())
            if not ths_only and self._eastmoney_history_available is not False:
                try:
                    raw = self._direct_history(code, start, end)
                    self._normalize(raw,kind,name,end)
                except Exception as exc:
                    eastmoney_error = exc
                    raw = pd.DataFrame()
            if raw.empty:
                try:
                    raw = self._ths_history(kind, name, start, end)
                    self._normalize(raw,kind,name,end)
                except Exception as ths_error:
                    raw = pd.DataFrame()
                    sw_error: Exception | str = "仅行业板块适用"
                    licensed_error = "未配置授权数据"
                    licensed = getattr(self,"licensed_ths",None)
                    if licensed is not None and licensed.enabled and ths_only:
                        try:
                            raw=licensed.history(kind,name,start,end,index_code=getattr(self,"_ths_index_ids",{}).get((kind,name),code if kind=="industry" else None))
                            self._normalize(raw,kind,name,end)
                            if not self._raw_has_expected_session(raw,end):
                                raise ValueError(f"授权数据截止={self._actual_end(raw)}，预期={end}")
                        except Exception as exc:
                            licensed_error=str(exc)
                            raw=pd.DataFrame()
                    if raw.empty and kind == "industry":
                        try:
                            raw = self._sw_history(name, start, end)
                            self._normalize(raw,kind,name,end)
                            if not self._raw_has_expected_session(raw, end):
                                raise ValueError("申万缺少预期收盘交易日")
                        except Exception as exc:
                            sw_error = exc
                            raw = pd.DataFrame()
                    baostock_error: Exception | str = "未启用"
                    if raw.empty and getattr(self, "baostock_mode", "off") != "off":
                        try:
                            raw = self._baostock_history(kind, name, start, end)
                            self._normalize(raw,kind,name,end)
                            if not self._raw_has_expected_session(raw, end):
                                raise ValueError("BaoStock缺少预期收盘交易日")
                        except Exception as exc:
                            baostock_error = exc
                            raw = pd.DataFrame()
                    if raw.empty:
                        raise RuntimeError(
                            f"东方财富失败: {eastmoney_error or ('同花顺目录/不使用错误代码' if ths_only else '端点探测已判定不可用')}; "
                            f"同花顺失败: {ths_error}; 申万失败: {sw_error}; "
                            f"BaoStock失败: {baostock_error}; 授权数据: {licensed_error}"
                        ) from ths_error
            checked = self._normalize(raw, kind, name, end)
            self._write_history_cache(raw, path, start, end)
            return checked
        return self._normalize(raw, kind, name, end)

    def _normalize(self, raw, kind, name, end):
        if raw.empty:
            raise ValueError("空日线")
        rename = {}
        aliases = {
            "date": ("日期", "date"), "open": ("开盘", "开盘价", "open"),
            "close": ("收盘", "收盘价", "close"), "high": ("最高", "最高价", "high"),
            "low": ("最低", "最低价", "low"), "pct_change": ("涨跌幅",),
            "volume": ("成交量",), "amount": ("成交额",), "turnover": ("换手率",),
            "data_source": ("数据源", "data_source"),
        }
        for target, candidates in aliases.items():
            col = _find_col(raw.columns, *candidates)
            if col:
                rename[col] = target
        out = raw.rename(columns=rename).copy()
        if not {"date", "close"}.issubset(out.columns):
            raise ValueError(f"{kind}/{name} 历史字段异常: {list(raw.columns)}")
        out["date"] = _parse_market_dates(out["date"])
        for col in ["open", "close", "high", "low", "pct_change", "volume", "amount", "turnover"]:
            if col in out:
                out[col] = pd.to_numeric(out[col], errors="coerce")
        out = out[out["date"] <= expected_close_session(pd.Timestamp(end))]
        out = out.dropna(subset=["date", "close"]).sort_values("date").reset_index(drop=True)
        if out["date"].duplicated().any() or (out["close"] <= 0).any() or out.close.isin([float("inf")]).any():
            raise ValueError(f"{kind}/{name} 历史日线日期或价格异常")
        if {"high", "low"}.issubset(out):
            invalid = (out["high"] < out["low"]) | (out["close"] > out["high"]) | (out["close"] < out["low"])
            if "open" in out:
                invalid |= (out["open"] > out["high"]) | (out["open"] < out["low"])
            if invalid.any():
                raise ValueError(f"{kind}/{name} 历史OHLC异常")
        if "amount" in out and (out["amount"] < 0).any():
            raise ValueError(f"{kind}/{name} 成交额为负")
        if out.empty or out["date"].max() != expected_close_session(pd.Timestamp(end)):
            raise ValueError(f"{kind}/{name} 缺少预期收盘交易日 {expected_close_session(pd.Timestamp(end)).date()}")
        if getattr(self, "_sessions", None) is not None:
            observed = pd.DatetimeIndex(out["date"]).normalize()
            required = self._sessions[self._sessions >= observed.min()][-60:]
            gaps = required.difference(observed)
            if len(required) < 12 or len(gaps):
                raise ValueError(f"最近60日交易日缺口 {len(gaps)}，可核验窗口 {len(required)} 日")
        return out

    def get_histories(self, boards: pd.DataFrame, start: str, end: str, max_workers: int = 8) -> FetchResult:
        import exchange_calendars as xcals
        day = expected_close_session(pd.Timestamp(end))
        self._sessions = pd.DatetimeIndex(xcals.get_calendar("XSHG").sessions_in_range(
            day-pd.Timedelta(days=100), day)).tz_localize(None).normalize()
        histories: dict[tuple[str, str], pd.DataFrame] = {}
        failures: list[dict[str, str]] = []
        rows = boards[["kind", "code", "name"]].to_dict("records")
        uncached = [
            r for r in rows
            if not self._history_cache_valid(self._history_path(str(r["kind"]), str(r["code"]), str(r["name"])), start, end)
        ]
        probes = [r for r in uncached if (str(r["kind"]),str(r["code"])) not in getattr(self,"_ths_only_keys",set())]
        if probes and self._eastmoney_history_available is None:
            probe_errors = []
            # Spread probes across categories. An individual late board is not an endpoint outage.
            for probe in probes[::max(1,len(probes)//3)][:3]:
                try:
                    raw = self._direct_history(str(probe["code"]), start, end)
                    if raw.empty:
                        raise RuntimeError("端点返回空日线")
                    if not self._raw_has_expected_session(raw, end):
                        raise RuntimeError("端点缺少预期收盘交易日")
                    self._normalize(raw,probe["kind"],probe["name"],end)
                    self._eastmoney_history_available = True
                    self._write_history_cache(raw, self._history_path(str(probe["kind"]), str(probe["code"]), str(probe["name"])), start, end)
                    LOG.info("东方财富板块日线端点可用")
                    break
                except Exception as exc:
                    probe_errors.append(exc)
            if self._eastmoney_history_available is not True:
                self._eastmoney_history_available = any(
                    any(word in str(e) for word in ("预期收盘","交易日缺口","OHLC")) for e in probe_errors)
                LOG.warning("东方财富板块日线连续 %d 次探测失败，准备备用源: %s", len(probe_errors), probe_errors[-1])
                for kind in boards["kind"].astype(str).unique():
                    try:
                        self._load_ths_map(kind)
                    except Exception as map_error:
                        LOG.warning("同花顺 %s 备用目录加载失败: %s", kind, map_error)
                if "industry" in set(boards["kind"].astype(str)):
                    try:
                        self._load_sw_map()
                    except Exception as map_error:
                        LOG.warning("申万行业备用目录加载失败: %s", map_error)
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = {
                pool.submit(self.get_history, str(r["kind"]), str(r["code"]), str(r["name"]), start, end): r
                for r in rows
            }
            for future in tqdm(as_completed(futures), total=len(futures), desc="下载板块日线", unit="板块"):
                row = futures[future]
                key = (str(row["kind"]), str(row["code"]))
                try:
                    frame = future.result()
                    if len(frame) >= 12:
                        histories[key] = frame
                    else:
                        failures.append({**row, "error": f"有效日线不足: {len(frame)}"})
                except Exception as exc:  # 单板块失败不终止全局扫描
                    failures.append({**row, "error": str(exc)[:1800]})
        return FetchResult(histories=histories, failures=failures)

    def get_fund_flows(self, kinds: Iterable[str]) -> pd.DataFrame:
        pieces = []
        direct_unavailable = False
        for kind in kinds:
            sector_type = "行业资金流" if kind == "industry" else "概念资金流"
            for indicator, window in [("今日", 1), ("5日", 5), ("10日", 10)]:
                path = self.cache_dir / f"flow_{kind}_{window}.csv"
                try:
                    if self._fresh_snapshot(path):
                        raw = self._read_cache(path)
                    else:
                        if direct_unavailable:
                            continue
                        raw = self._direct_fund_flow(kind, window)
                        self._write_cache(raw, path)
                    name_col = _find_col(raw.columns, "名称")
                    amount_col = _find_col(raw.columns, "主力净流入-净额")
                    pct_col = _find_col(raw.columns, "主力净流入-净占比")
                    if not all([name_col, amount_col, pct_col]):
                        raise ValueError(f"资金流字段异常: {list(raw.columns)}")
                    code_col = _find_col(raw.columns, "板块代码", "f12")
                    x = raw[[*([code_col] if code_col else []), name_col, amount_col, pct_col]].copy()
                    x.columns = [*(["code"] if code_col else []), "name", f"flow_{window}d_amount", f"flow_{window}d_pct"]
                    if code_col:
                        x["code"] = x["code"].astype(str)
                    x["kind"] = kind
                    x[f"flow_{window}d_amount"] = pd.to_numeric(x[f"flow_{window}d_amount"], errors="coerce")
                    x[f"flow_{window}d_pct"] = pd.to_numeric(x[f"flow_{window}d_pct"], errors="coerce")
                    pieces.append(x)
                except Exception as exc:
                    LOG.warning("%s %s 获取失败，将以缺失值继续: %s", sector_type, indicator, exc)
                    if not self._fresh_snapshot(path):
                        direct_unavailable = True
                time.sleep(0.15)
        if not pieces:
            return pd.DataFrame(columns=["kind", "name"])
        result = pieces[0]
        for piece in pieces[1:]:
            keys = ["kind", "code"] if "code" in result and "code" in piece else ["kind", "name"]
            result = result.merge(piece.drop(columns=["name"]) if "code" in keys else piece,
                                  on=keys, how="outer")
        return result

    def _direct_fund_flow(self, kind: str, window: int) -> pd.DataFrame:
        field_map = {
            1: ("f62", "f184", "f62", "1"),
            5: ("f164", "f165", "f164", "5"),
            10: ("f174", "f175", "f174", "10"),
        }
        amount_field, pct_field, sort_field, stat = field_map[window]
        rows: list[dict] = []
        page = 1
        while True:
            params = {
                "pn": page, "pz": 100, "po": 1, "np": 1,
                "ut": "b2884a393a59ad64002292a3e90d46a5", "fltt": 2, "invt": 2,
                "fid0": sort_field, "fid": sort_field,
                "fs": f"m:90 t:{'2' if kind == 'industry' else '3'}", "stat": stat,
                "fields": f"f12,f14,{amount_field},{pct_field}", "_": int(time.time() * 1000),
            }
            payload = self._eastmoney_json("/api/qt/clist/get", params)
            data = payload["data"]
            rows.extend(data.get("diff") or [])
            if len(rows) >= int(data.get("total") or 0) or not data.get("diff"):
                break
            page += 1
        raw = pd.DataFrame(rows).rename(columns={
            "f12": "板块代码", "f14": "名称", amount_field: f"{window}日主力净流入-净额",
            pct_field: f"{window}日主力净流入-净占比",
        })
        return raw
