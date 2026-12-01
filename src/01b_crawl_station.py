"""위키백과에서 전철·도시철도역의 좌표와 개업일을 크롤링하고, 음식점에 역 변수를 붙인다.

- 수도권: 「수도권 전철역 목록」 표의 첫 칸 링크
- 지방(부산·대구·광주·대전): 노선 문서 표의 모든 칸 링크 (개업일이 확인된 역만 사용)
- 크롤링 결과는 data/station.csv, data/station_regional.csv에 저장하고, 있으면 재사용한다.

사용법: python src/01b_crawl_station.py [--crawl-only] [--table restaurant_features]
"""

import argparse
import re
import sqlite3
import time
from urllib.parse import unquote, urljoin

import numpy as np
import pandas as pd
import requests
from bs4 import BeautifulSoup
from sklearn.neighbors import BallTree

from common import DATA_DIR, DB_PATH

BASE = "https://ko.wikipedia.org"
CAPITAL_LIST = f"{BASE}/wiki/수도권_전철역_목록"
REGIONAL_LINES = [
    "부산_도시철도_1호선", "부산_도시철도_2호선", "부산_도시철도_3호선", "부산_도시철도_4호선",
    "부산-김해_경전철", "동해선_(광역철도)",
    "대구_도시철도_1호선", "대구_도시철도_2호선", "대구_도시철도_3호선",
    "광주_도시철도_1호선", "대전_도시철도_1호선",
]
CAPITAL_CSV = DATA_DIR / "station.csv"
REGIONAL_CSV = DATA_DIR / "station_regional.csv"
HEADERS = {"User-Agent": "Mozilla/5.0 (student data-analysis project)"}
SLEEP_SEC = 1.0          # 위키백과 서버 부담을 줄이기 위한 요청 간격
EARTH_R = 6_371_000


# ---------------------------------------------------------------- 크롤링
def station_title(a):
    """링크가 역 문서(예: 가락시장역, 양평역_(서울))면 문서 제목, 아니면 None."""
    if "/wiki/" not in a["href"]:
        return None
    title = unquote(a["href"].split("/wiki/")[1].split("#")[0])
    if ":" in title or not re.search(r"역(_\(.+\))?$", title):
        return None
    return title


def get_station_links(list_url, any_cell=False):
    """표(wikitable)의 역 링크를 모은다. any_cell=False면 각 행의 첫 칸만 본다."""
    soup = BeautifulSoup(requests.get(list_url, headers=HEADERS, timeout=30).text, "lxml")
    links = {}
    for tr in soup.select("table.wikitable tr"):
        if any_cell:
            anchors = tr.find_all("a", href=True)
        else:
            cell = tr.find(["td", "th"])
            a = cell.find("a", href=True) if cell else None
            anchors = [a] if a else []
        for a in anchors:
            title = station_title(a)
            if title:
                links[title] = urljoin(BASE, a["href"])
    return links


def dms_to_dec(d, m=0, s=0, hemi="N"):
    v = float(d) + float(m or 0) / 60 + float(s or 0) / 3600
    return -v if hemi in ("S", "W") else v


def parse_coords(soup):
    """(위도, 경도). span.geo → span.latitude/longitude → geohack 링크 순서로 찾는다."""
    geo = soup.select_one("span.geo")
    if geo:
        nums = re.findall(r"-?\d+\.\d+", geo.get_text())
        if len(nums) >= 2:
            return float(nums[0]), float(nums[1])

    lat, lon = soup.select_one("span.latitude"), soup.select_one("span.longitude")
    if lat and lon:
        try:
            return float(lat.get_text()), float(lon.get_text())
        except ValueError:
            pass

    a = soup.find("a", href=re.compile("geohack"))
    m = re.search(r"params=([^&]+)", a["href"]) if a else None
    if m:
        p = unquote(m.group(1))
        dms = re.match(r"([\d.]+)_([\d.]+)?_?([\d.]+)?_?([NS])_([\d.]+)_([\d.]+)?_?([\d.]+)?_?([EW])", p)
        if dms:
            g = dms.groups()
            return dms_to_dec(*g[:4]), dms_to_dec(*g[4:])
        nums = re.findall(r"-?\d+\.\d+", p)
        if len(nums) >= 2:
            return float(nums[0]), float(nums[1])
    return None, None


def parse_open_date(soup):
    """정보상자의 개업·개통일. 여러 노선이 지나면 가장 이른 날짜."""
    dates = []
    for th in soup.select("table.infobox th"):
        if re.search("개업|개통|개역", th.get_text()):
            td = th.find_next_sibling("td")
            for y, mo, d in re.findall(r"(\d{4})년\s*(\d{1,2})월\s*(\d{1,2})일", td.get_text(" ") if td else ""):
                dates.append(pd.Timestamp(int(y), int(mo), int(d)))
    return min(dates) if dates else pd.NaT


def crawl(list_urls, any_cell, out_csv, limit=None):
    links = {}
    for u in list_urls:
        links.update(get_station_links(u, any_cell=any_cell))
        time.sleep(SLEEP_SEC)
    items = list(links.items())[:limit]
    print(f"역 링크 {len(links)}개")

    rows = []
    for i, (title, url) in enumerate(items, 1):
        try:
            soup = BeautifulSoup(requests.get(url, headers=HEADERS, timeout=30).text, "lxml")
            lat, lon = parse_coords(soup)
            rows.append({"station": title, "lat": lat, "lon": lon,
                         "open_date": parse_open_date(soup), "url": url})
            print(f"[{i}/{len(items)}] {title}: {lat}, {lon}, 개업 {rows[-1]['open_date']}")
        except Exception as e:
            print(f"[{i}] {title} 실패: {e}")
        time.sleep(SLEEP_SEC)

    st = pd.DataFrame(rows).dropna(subset=["lat", "lon"])
    st = st[st["lat"].between(33, 39) & st["lon"].between(124, 132)]
    st = st.drop_duplicates(subset=["lat", "lon"])          # 환승역 중복 제거
    if any_cell:                                             # 노선 문서에는 계획 중인 역도 있음
        st = st[st["open_date"].notna() & (st["open_date"] <= pd.Timestamp.today())]
    if limit is None:
        st.to_csv(out_csv, index=False, encoding="utf-8-sig")
    print(f"좌표·개업일 확보 {len(st)}개")
    return st


def load_stations():
    """저장된 역 CSV를 읽고, 없으면 크롤링한다."""
    if CAPITAL_CSV.exists():
        capital = pd.read_csv(CAPITAL_CSV, parse_dates=["open_date"])
    else:
        capital = crawl([CAPITAL_LIST], any_cell=False, out_csv=CAPITAL_CSV)
    if REGIONAL_CSV.exists():
        regional = pd.read_csv(REGIONAL_CSV, parse_dates=["open_date"])
    else:
        regional = crawl([f"{BASE}/wiki/{t}" for t in REGIONAL_LINES], any_cell=True, out_csv=REGIONAL_CSV)
    st = pd.concat([capital, regional], ignore_index=True).drop_duplicates(subset=["lat", "lon"])
    print(f"역 {len(st)}개 (수도권 {len(capital)} + 지방 {len(regional)}, 중복 제거)")
    return st.reset_index(drop=True)


# ---------------------------------------------------------------- 음식점에 역 변수 결합
def add_station_features(df, st, radius_m=500, max_m=3000):
    """개업일에 이미 개통한 역만 사용해 최근접 역 거리(3km 상한)와 반경 500m 역 수를 계산."""
    tree = BallTree(np.radians(st[["lat", "lon"]].values), metric="haversine")
    st_open = pd.to_datetime(st["open_date"], errors="coerce").values
    ind, dist = tree.query_radius(np.radians(df[["lat", "lon"]].values), r=max_m / EARTH_R,
                                  return_distance=True, sort_results=True)
    opened = pd.to_datetime(df["open_date"]).values
    nearest, n_near = [], []
    for i, (idx, d) in enumerate(zip(ind, dist)):
        o = st_open[idx]
        d_m = d[pd.isna(o) | (o <= opened[i])] * EARTH_R
        nearest.append(float(d_m[0]) if len(d_m) else float(max_m))
        n_near.append(int((d_m <= radius_m).sum()))
    df["dist_station_m"] = nearest
    df["n_station_500m"] = n_near
    df["station_area"] = (df["dist_station_m"] <= radius_m).astype(int)
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--crawl-only", action="store_true", help="크롤링만 하고 DB는 건드리지 않음")
    ap.add_argument("--test", type=int, metavar="N", help="수도권 역 N개만 크롤링해 파싱 확인")
    ap.add_argument("--table", default="restaurant_features", help="역 변수를 붙일 테이블")
    args = ap.parse_args()

    if args.test:
        print(crawl([CAPITAL_LIST], any_cell=False, out_csv=None, limit=args.test))
        return
    stations = load_stations()
    if args.crawl_only:
        return

    conn = sqlite3.connect(DB_PATH)
    stations.assign(open_date=stations["open_date"].astype(str)).to_sql(
        "station", conn, if_exists="replace", index=False)
    rest = pd.read_sql(f"SELECT * FROM {args.table}", conn, parse_dates=["open_date", "close_date"])
    rest = add_station_features(rest, stations)
    rest.to_sql(args.table, conn, if_exists="replace", index=False)
    conn.close()
    print(rest[["dist_station_m", "n_station_500m", "station_area"]].describe().round(1).T)


if __name__ == "__main__":
    main()
