import pandas as pd
import requests

from hcv_tde import data
from hcv_tde.data import _Throttle


def test_throttle_backs_off_and_recovers():
    t = _Throttle(gap=0.1, min_gap=0.05, max_gap=1.0)
    t.too_many(None)
    t.too_many(None)
    assert t.gap == 0.4 and t.n_429 == 2
    for _ in range(200):
        t.ok()
    assert t.gap == 0.05
    for _ in range(10):
        t.too_many(None)
    assert t.gap == 1.0


class _Resp:
    def __init__(self, code, text="", headers=None):
        self.status_code, self.text, self.headers = code, text, headers or {}

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(str(self.status_code))


def test_get_csv_retries_through_rate_limits(monkeypatch):
    replies = [_Resp(429), _Resp(429, headers={"Retry-After": "0"}), _Resp(200, "a,b\n1,2\n")]
    monkeypatch.setattr(data.requests, "get", lambda *a, **k: replies.pop(0))
    monkeypatch.setattr(data, "THROTTLE", _Throttle(gap=0.0, min_gap=0.0, max_gap=0.0))
    df = data._get_csv("http://x", {})
    assert df.equals(pd.DataFrame({"a": [1], "b": [2]}))
    assert data.THROTTLE.n_429 == 2
