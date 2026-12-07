"""Optional, user-authorized Tushare adapter. No token is required for the default free scan."""
from __future__ import annotations
import os
import re
import threading
import pandas as pd

class LicensedTHS:
    def __init__(self, api=None):
        self._api=api
        self._catalog=None
        self._lock=threading.RLock()

    @property
    def enabled(self):
        return self._api is not None or bool(os.getenv("TUSHARE_TOKEN","").strip())

    def call(self, name, **params):
        # Serialize SDK calls; credentials never enter diagnostics or cache.
        with self._lock:
            try:
                if self._api is not None:
                    frame=getattr(self._api,name)(**params)
                else:
                    # Official REST HTTPS endpoint; do not install an SDK or log the token.
                    import requests
                    token=os.getenv("TUSHARE_TOKEN","").strip()
                    if not token: raise RuntimeError("未配置可选授权数据")
                    fields=params.pop("fields","")
                    response=requests.post("https://api.tushare.pro",json={"api_name":name,"token":token,"params":params,"fields":fields},
                                           timeout=(8,25),allow_redirects=False)
                    if response.status_code!=200:
                        raise RuntimeError("HTTP "+str(response.status_code))
                    payload=response.json()
                    if payload.get("code")!=0:
                        raise RuntimeError("授权服务返回错误码 "+str(payload.get("code")))
                    data=payload["data"]
                    frame=pd.DataFrame(data["items"],columns=data["fields"])
            except Exception as exc:
                raise RuntimeError(f"Tushare {name} 请求失败（{type(exc).__name__}；请检查授权/额度）") from None
            if not isinstance(frame,pd.DataFrame) or frame.empty:
                raise ValueError(f"Tushare {name} 返回空数据")
            return frame

    def resolve(self,kind,name,index_code=None):
        with self._lock:
            if self._catalog is None:
                frame=self.call("ths_index",exchange="A",fields="ts_code,name,count,type,exchange")
                if not {"ts_code","name","count","type","exchange"}.issubset(frame):
                    raise ValueError("授权目录字段不全")
                self._catalog=frame
            f=self._catalog
            eligible=f.loc[f["exchange"].eq("A")&f["type"].eq("I" if kind=="industry" else "N")]
            # Exact provider name only, and verify known index identifier when available.
            found=eligible.loc[eligible["name"].astype(str).str.strip().eq(str(name).strip())]
            if index_code:
                found=found.loc[found["ts_code"].astype(str).eq(str(index_code).removesuffix(".TI")+".TI")]
            if len(found)!=1:
                raise LookupError("授权目录无唯一同名同类型指数，拒绝猜测")
            row=found.iloc[0]
            return str(row["ts_code"]),int(row["count"])

    def history(self,kind,name,start,end,index_code=None):
        code,_=self.resolve(kind,name,index_code)
        f=self.call("ths_daily",ts_code=code,start_date=start,end_date=end,fields="ts_code,trade_date,open,high,low,close,vol,turnover_rate")
        if not {"ts_code","trade_date","open","high","low","close"}.issubset(f) or not f["ts_code"].eq(code).all():
            raise ValueError("授权行情指数标识或字段异常")
        f=f.rename(columns={"trade_date":"日期","open":"开盘","high":"最高","low":"最低","close":"收盘","vol":"成交量","turnover_rate":"换手率"})
        # API supplies volume, not turnover amount. Never turn volume into yuan.
        f["数据源"]="Tushare同花顺"
        f["行情获取路径"]="Tushare授权板块日线"
        f["供应商指数代码"]=code.removesuffix(".TI")
        return f

    def members(self,kind,name,index_code=None):
        code,count=self.resolve(kind,name,index_code)
        f=self.call("ths_member",ts_code=code,fields="ts_code,con_code")
        if not {"ts_code","con_code"}.issubset(f) or not f["ts_code"].eq(code).all():
            raise ValueError("授权成分指数标识异常")
        raw=f["con_code"].astype(str)
        if not raw.str.fullmatch(r"\d{6}\.(SH|SZ|BJ)").all() or raw.duplicated().any():
            raise ValueError("授权成分含无效或重复代码")
        codes=set(raw.str.slice(0,6))
        if count<=0 or len(codes)!=count:
            raise ValueError(f"授权目录成分数与返回名单不一致: {count}/{len(codes)}")
        return codes,"Tushare授权同花顺当前目录/目录数量一致"
