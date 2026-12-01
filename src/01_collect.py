# -*- coding: utf-8 -*-
"""
01_collect.py  —  서울 일반음식점 인허가 데이터 수집 → SQLite 저장

데이터: 공공데이터포털 「행정안전부_식품_일반음식점 조회서비스」 (JSON)
  - 요청주소: https://apis.data.go.kr/1741000/general_restaurants/info
  - 한 페이지 최대 100행, 호출 1회 약 10초 (2026-12-01 실측)
  - 전국 2,314,263건 → 하루 한도(10,000회)로는 전국 수집 불가 → 서울 25개 구만 수집
  - 구별 조회: cond[OPN_ATMY_GRP_CD::EQ] = 개방자치단체코드 (예: 강남구 3220000)
    ※ 도로명주소 LIKE 조건은 도로명주소가 없는 옛 폐업 기록이 빠지므로 쓰지 않음

중간에 끊겨도 다시 실행하면 받은 페이지는 건너뛰고 이어서 받습니다(collect_log 테이블).
"""

from pathlib import Path
import os
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
import requests

# ---------------------------------------------------------------- 설정
SERVICE_KEY = ""   # 실행 시 _load_key()로 채움
BASE_URL = "https://apis.data.go.kr/1741000/general_restaurants/info"

PAGE_SIZE = 100              # API 최대값
# 프로젝트 폴더 기준 경로 (어디서 실행해도 같은 위치를 씀)
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
DB_PATH = DATA_DIR / "restaurant.db"

# 인증키는 코드에 넣지 않음: 환경변수 DATA_GO_KR_KEY 또는 프로젝트 폴더의 .env 파일에서 읽음
# (Colab: 왼쪽 열쇠(Secrets)에 DATA_GO_KR_KEY 저장 → os.environ["DATA_GO_KR_KEY"] = userdata.get("DATA_GO_KR_KEY"))
def _load_key():
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text(encoding="utf-8").splitlines():
            if line.startswith("DATA_GO_KR_KEY="):
                os.environ.setdefault("DATA_GO_KR_KEY", line.split("=", 1)[1].strip())
    return os.environ.get("DATA_GO_KR_KEY", "")
RAW_TABLE = "restaurant_raw"
LOG_TABLE = "collect_log"    # 받은 (구, 페이지) 기록 → 이어받기용

# 서울 25개 구 개방자치단체코드 (종로구 3000000 ~ 강동구 3240000)
SEOUL_GU = {
    "종로구": "3000000", "중구": "3010000", "용산구": "3020000", "성동구": "3030000",
    "광진구": "3040000", "동대문구": "3050000", "중랑구": "3060000", "성북구": "3070000",
    "강북구": "3080000", "도봉구": "3090000", "노원구": "3100000", "은평구": "3110000",
    "서대문구": "3120000", "마포구": "3130000", "양천구": "3140000", "강서구": "3150000",
    "구로구": "3160000", "금천구": "3170000", "영등포구": "3180000", "동작구": "3190000",
    "관악구": "3200000", "서초구": "3210000", "강남구": "3220000", "송파구": "3230000",
    "강동구": "3240000",
}

WORKERS = 4                  # 동시 요청 수 (서버 부담을 생각해 늘리지 마세요)
DAILY_LIMIT = 10_000         # 개발계정 하루 한도
TEST_MODE = False            # True → 강남구 1페이지만 받아서 구조 확인

call_count = 0
lock = threading.Lock()


# ---------------------------------------------------------------- 함수
def fetch(code, page, retries=4):
    """한 페이지 호출 → (전체 건수, 행 리스트). 실패하면 None."""
    global call_count
    params = {
        "serviceKey": SERVICE_KEY,
        "pageNo": page,
        "numOfRows": PAGE_SIZE,
        "returnType": "json",
        "cond[OPN_ATMY_GRP_CD::EQ]": code,
    }
    for attempt in range(1, retries + 1):
        with lock:
            if call_count >= DAILY_LIMIT:
                raise RuntimeError("오늘 호출 한도 도달 → 내일 다시 실행하면 이어받습니다.")
            call_count += 1
        try:
            r = requests.get(BASE_URL, params=params, timeout=120)
            body = r.json()["response"]["body"]
            items = body["items"]["item"] if body.get("items") else []
            return int(body.get("totalCount") or 0), items
        except Exception as e:  # 타임아웃, 504, JSON 아님 등
            print(f"  [{code} p{page}] 실패 {attempt}/{retries}: {str(e)[:80]}")
            time.sleep(5 * attempt)
    return None


def init_db(conn):
    conn.execute(f"CREATE TABLE IF NOT EXISTS {LOG_TABLE} (code TEXT, page INTEGER, n INTEGER, "
                 f"PRIMARY KEY (code, page))")
    conn.commit()


def done_pages(conn, code):
    return {p for (p,) in conn.execute(f"SELECT page FROM {LOG_TABLE} WHERE code=?", (code,))}


def save(conn, code, gu, page, items):
    """페이지 저장과 로그 기록을 한 트랜잭션으로 → 중복 저장 방지."""
    df = pd.DataFrame(items).astype(str)
    df["gu"] = gu
    with lock:
        if df.shape[0]:
            df.to_sql(RAW_TABLE, conn, if_exists="append", index=False)
        conn.execute(f"INSERT OR REPLACE INTO {LOG_TABLE} VALUES (?,?,?)", (code, page, len(df)))
        conn.commit()


def collect_gu(gu, code, conn):
    first = fetch(code, 1)
    if first is None:
        print(f"{gu}: 첫 페이지 실패 → 다음 실행 때 다시 시도")
        return 0
    total, items = first
    n_pages = -(-total // PAGE_SIZE)
    done = done_pages(conn, code)
    if 1 not in done:
        save(conn, code, gu, 1, items)
        done.add(1)
    todo = [p for p in range(2, n_pages + 1) if p not in done]
    print(f"{gu}({code}): {total:,}건 / {n_pages}페이지, 남은 페이지 {len(todo)}")
    if TEST_MODE:
        print(pd.DataFrame(items).head(3).T)
        return len(items)

    failed = 0
    with ThreadPoolExecutor(WORKERS) as ex:
        futs = {ex.submit(fetch, code, p): p for p in todo}
        for i, f in enumerate(as_completed(futs), 1):
            p, res = futs[f], f.result()
            if res is None:
                failed += 1
                continue
            save(conn, code, gu, p, res[1])
            if i % 50 == 0:
                print(f"  {gu} {i}/{len(todo)}  (오늘 호출 {call_count})")
    if failed:
        print(f"  {gu}: {failed}페이지 실패 → 다시 실행하면 그 페이지만 받습니다")
    return total


# ---------------------------------------------------------------- 실행
if __name__ == "__main__":
    SERVICE_KEY = _load_key()
    if not SERVICE_KEY:
        raise SystemExit("인증키가 없습니다. .env 파일에 DATA_GO_KR_KEY=인증키 를 넣어 주세요.")
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    init_db(conn)
    t0 = time.time()
    targets = {"강남구": SEOUL_GU["강남구"]} if TEST_MODE else SEOUL_GU
    for gu, code in targets.items():
        collect_gu(gu, code, conn)
    print(f"\n총 API 호출 {call_count}회, {(time.time() - t0) / 60:.1f}분")

    # 수집 결과 확인 (SQL로 추출)
    print(pd.read_sql(f"SELECT gu, COUNT(*) AS n FROM {RAW_TABLE} GROUP BY gu ORDER BY n DESC", conn))
    print(pd.read_sql(f"SELECT SALS_STTS_NM, COUNT(*) AS n FROM {RAW_TABLE} GROUP BY 1", conn))
    conn.close()
