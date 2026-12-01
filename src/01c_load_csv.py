"""공공데이터포털 일반음식점 전체 CSV를 읽어 SQLite에 저장한다.

데이터: 「행정안전부_식품_일반음식점」 파일데이터 (cp949, 전국 약 231만 행)
        https://www.data.go.kr/data/15045016/fileData.do → data/raw/식품_일반음식점.csv
한글 컬럼명을 API 컬럼명으로 바꾸고, 주소 앞 두 단어로 시도·시군구를 붙인다.

사용법: python src/01c_load_csv.py [--seoul]
"""

import argparse
import sqlite3

import pandas as pd

from common import DB_PATH, RAW_CSV, SEOUL_GU

OUT_TABLE = "restaurant_raw_csv"
RENAME = {
    "개방자치단체코드": "OPN_ATMY_GRP_CD", "관리번호": "MNG_NO", "인허가일자": "LCPMT_YMD",
    "영업상태명": "SALS_STTS_NM", "영업상태코드": "SALS_STTS_CD", "상세영업상태명": "DTL_SALS_STTS_NM",
    "폐업일자": "CLSBIZ_YMD", "소재지면적": "LCTN_AREA", "시설총규모": "FCLT_TOTAL_SCL",
    "사업장명": "BPLC_NM", "업태구분명": "BZSTAT_SE_NM", "도로명주소": "ROAD_NM_ADDR",
    "지번주소": "LOTNO_ADDR", "좌표정보(X)": "CRD_INFO_X", "좌표정보(Y)": "CRD_INFO_Y",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seoul", action="store_true", help="서울 25개 구만 저장")
    args = ap.parse_args()

    conn = sqlite3.connect(DB_PATH, timeout=60)
    conn.execute(f"DROP TABLE IF EXISTS {OUT_TABLE}")
    total = kept = 0
    for chunk in pd.read_csv(RAW_CSV, encoding="cp949", dtype=str, usecols=list(RENAME), chunksize=200_000):
        total += len(chunk)
        if args.seoul:
            chunk = chunk[chunk["개방자치단체코드"].isin(SEOUL_GU)]
        s = chunk.rename(columns=RENAME)
        addr = s["ROAD_NM_ADDR"].fillna(s["LOTNO_ADDR"]).fillna("").str.split()
        s["sido"], s["gu"] = addr.str[0], addr.str[1]
        s = s[s["sido"].str.endswith(("시", "도"), na=False)]     # 주소가 번지로 시작하는 오류 행 제외
        s.to_sql(OUT_TABLE, conn, if_exists="append", index=False, chunksize=20_000)
        kept += len(s)
        print(f"  읽음 {total:,} / 저장 {kept:,}")

    print(pd.read_sql(f"SELECT sido, COUNT(*) n, SUM(SALS_STTS_NM='폐업') closed "
                      f"FROM {OUT_TABLE} GROUP BY sido ORDER BY n DESC", conn).to_string(index=False))
    conn.close()


if __name__ == "__main__":
    main()
