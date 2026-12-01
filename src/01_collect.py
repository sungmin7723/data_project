"""공공데이터포털 일반음식점 인허가 API로 서울 데이터를 구별로 수집해 SQLite에 저장한다.

API: 행정안전부_식품_일반음식점 조회서비스 (1회 최대 100행, 개발계정 하루 10,000회)
인증키는 프로젝트 폴더의 .env 파일(DATA_GO_KR_KEY=...) 또는 환경변수에서 읽는다.
중간에 끊겨도 다시 실행하면 받은 페이지는 건너뛴다.

사용법: python src/01_collect.py [--test]
"""

import argparse
import os
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
import requests

from common import DB_PATH, ROOT, SEOUL_GU

BASE_URL = "https://apis.data.go.kr/1741000/general_restaurants/info"
PAGE_SIZE = 100
RAW_TABLE = "restaurant_raw"
LOG_TABLE = "collect_log"        # 받은 (구, 페이지) 기록
WORKERS = 4
DAILY_LIMIT = 10_000

_lock = threading.Lock()
_calls = 0


def load_key():
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text(encoding="utf-8").splitlines():
            if line.startswith("DATA_GO_KR_KEY="):
                os.environ.setdefault("DATA_GO_KR_KEY", line.split("=", 1)[1].strip())
    key = os.environ.get("DATA_GO_KR_KEY", "")
    if not key:
        raise SystemExit("인증키가 없습니다. .env 파일에 DATA_GO_KR_KEY=인증키 를 넣어 주세요.")
    return key


def fetch(key, code, page, retries=4):
    """한 페이지를 받아 (전체 건수, 행 목록)을 반환. 실패하면 None."""
    global _calls
    params = {"serviceKey": key, "pageNo": page, "numOfRows": PAGE_SIZE,
              "returnType": "json", "cond[OPN_ATMY_GRP_CD::EQ]": code}
    for attempt in range(1, retries + 1):
        with _lock:
            if _calls >= DAILY_LIMIT:
                raise RuntimeError("오늘 호출 한도에 도달했습니다. 내일 다시 실행하면 이어서 받습니다.")
            _calls += 1
        try:
            body = requests.get(BASE_URL, params=params, timeout=120).json()["response"]["body"]
            items = body["items"]["item"] if body.get("items") else []
            return int(body.get("totalCount") or 0), items
        except Exception as e:
            print(f"  [{code} p{page}] 실패 {attempt}/{retries}: {str(e)[:80]}")
            time.sleep(5 * attempt)
    return None


def save_page(conn, code, gu, page, items):
    """페이지 저장과 수집 기록을 한 트랜잭션으로 처리해 중복 저장을 막는다."""
    df = pd.DataFrame(items).astype(str)
    df["gu"] = gu
    with _lock:
        if len(df):
            df.to_sql(RAW_TABLE, conn, if_exists="append", index=False)
        conn.execute(f"INSERT OR REPLACE INTO {LOG_TABLE} VALUES (?,?,?)", (code, page, len(df)))
        conn.commit()


def collect_gu(conn, key, code, gu, test=False):
    first = fetch(key, code, 1)
    if first is None:
        print(f"{gu}: 첫 페이지 실패, 다음 실행 때 다시 시도")
        return
    total, items = first
    done = {p for (p,) in conn.execute(f"SELECT page FROM {LOG_TABLE} WHERE code=?", (code,))}
    if 1 not in done:
        save_page(conn, code, gu, 1, items)
    n_pages = -(-total // PAGE_SIZE)
    todo = [p for p in range(2, n_pages + 1) if p not in done]
    print(f"{gu}({code}): {total:,}건 / {n_pages}페이지, 남은 페이지 {len(todo)}")
    if test:
        print(pd.DataFrame(items).head(3).T)
        return

    failed = 0
    with ThreadPoolExecutor(WORKERS) as ex:
        futures = {ex.submit(fetch, key, code, p): p for p in todo}
        for i, f in enumerate(as_completed(futures), 1):
            res = f.result()
            if res is None:
                failed += 1
                continue
            save_page(conn, code, gu, futures[f], res[1])
            if i % 50 == 0:
                print(f"  {gu} {i}/{len(todo)} (오늘 호출 {_calls}회)")
    if failed:
        print(f"  {gu}: {failed}페이지 실패, 다시 실행하면 그 페이지만 받습니다")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true", help="강남구 1페이지만 받아 응답 구조 확인")
    args = ap.parse_args()

    key = load_key()
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.execute(f"CREATE TABLE IF NOT EXISTS {LOG_TABLE} "
                 "(code TEXT, page INTEGER, n INTEGER, PRIMARY KEY (code, page))")
    targets = {"3220000": "강남구"} if args.test else SEOUL_GU
    t0 = time.time()
    for code, gu in targets.items():
        collect_gu(conn, key, code, gu, test=args.test)
    print(f"\n총 API 호출 {_calls}회, {(time.time() - t0) / 60:.1f}분")
    print(pd.read_sql(f"SELECT gu, COUNT(*) AS n FROM {RAW_TABLE} GROUP BY gu ORDER BY n DESC", conn))
    conn.close()


if __name__ == "__main__":
    main()
