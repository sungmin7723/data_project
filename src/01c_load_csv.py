# -*- coding: utf-8 -*-
"""
01c_load_csv.py  —  공공데이터포털 일반음식점 전체 CSV → 서울만 골라 SQLite 저장

데이터: 공공데이터포털 「행정안전부_식품_일반음식점」 파일데이터 (CSV, cp949)
  https://www.data.go.kr/data/15045016/fileData.do
  - 전국 2,314,263행 (API 전체 건수와 동일), 2026-11-30 갱신본
  - API는 한 번에 100행·하루 1만 회 제한 → 서울 54만 건을 받는 데 하루 가까이 걸려
    분석은 CSV 전체본을 사용하고, 01_collect.py(API)는 수집 방법 검증용으로 둠

CSV의 한글 컬럼명을 API 컬럼명으로 바꿔 저장 → 02_preprocess.py를 그대로 사용
"""

import sqlite3
from pathlib import Path

import pandas as pd

# 프로젝트 폴더 기준 경로 (어디서 실행해도 같은 위치를 씀)
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
DB_PATH = DATA_DIR / "restaurant.db"

# 원본 CSV: data/raw/ 에 넣어 두면 그걸 쓰고, 없으면 다운로드 폴더에서 찾음
CSV_PATH = DATA_DIR / "raw" / "식품_일반음식점.csv"
if not CSV_PATH.exists():
    CSV_PATH = Path.home() / "Downloads" / "식품_일반음식점.csv"
OUT_TABLE = "restaurant_raw_csv"
CHUNK = 20_000           # 나눠서 저장 (DB를 오래 잠그지 않도록)

# CSV 한글 컬럼 → API 컬럼명 (02_preprocess.py의 COL과 맞춤)
RENAME = {
    "개방자치단체코드": "OPN_ATMY_GRP_CD", "관리번호": "MNG_NO", "인허가일자": "LCPMT_YMD",
    "영업상태명": "SALS_STTS_NM", "영업상태코드": "SALS_STTS_CD", "상세영업상태명": "DTL_SALS_STTS_NM",
    "폐업일자": "CLSBIZ_YMD", "소재지면적": "LCTN_AREA", "시설총규모": "FCLT_TOTAL_SCL",
    "사업장명": "BPLC_NM", "업태구분명": "BZSTAT_SE_NM", "도로명주소": "ROAD_NM_ADDR",
    "지번주소": "LOTNO_ADDR", "좌표정보(X)": "CRD_INFO_X", "좌표정보(Y)": "CRD_INFO_Y",
}

# 서울 25개 구 개방자치단체코드 (01_collect.py와 동일)
SEOUL_GU = {
    "3000000": "종로구", "3010000": "중구", "3020000": "용산구", "3030000": "성동구",
    "3040000": "광진구", "3050000": "동대문구", "3060000": "중랑구", "3070000": "성북구",
    "3080000": "강북구", "3090000": "도봉구", "3100000": "노원구", "3110000": "은평구",
    "3120000": "서대문구", "3130000": "마포구", "3140000": "양천구", "3150000": "강서구",
    "3160000": "구로구", "3170000": "금천구", "3180000": "영등포구", "3190000": "동작구",
    "3200000": "관악구", "3210000": "서초구", "3220000": "강남구", "3230000": "송파구",
    "3240000": "강동구",
}

if __name__ == "__main__":
    conn = sqlite3.connect(DB_PATH, timeout=60)
    conn.execute(f"DROP TABLE IF EXISTS {OUT_TABLE}")
    total, kept = 0, 0
    reader = pd.read_csv(CSV_PATH, encoding="cp949", dtype=str, usecols=list(RENAME),
                         chunksize=200_000)
    for chunk in reader:
        total += len(chunk)
        s = chunk[chunk["개방자치단체코드"].isin(SEOUL_GU)].rename(columns=RENAME)
        s["gu"] = s["OPN_ATMY_GRP_CD"].map(SEOUL_GU)
        for i in range(0, len(s), CHUNK):
            s.iloc[i:i + CHUNK].to_sql(OUT_TABLE, conn, if_exists="append", index=False)
        kept += len(s)
        print(f"  읽음 {total:,} / 서울 {kept:,}")

    print(f"\n전국 {total:,}행 중 서울 25개 구 {kept:,}행 → {OUT_TABLE} 저장")
    print(pd.read_sql(f"SELECT gu, COUNT(*) n, SUM(SALS_STTS_NM='폐업') closed "
                      f"FROM {OUT_TABLE} GROUP BY gu ORDER BY n DESC", conn).to_string(index=False))
    conn.close()
