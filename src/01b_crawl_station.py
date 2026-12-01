# -*- coding: utf-8 -*-
"""
01b_crawl_station.py  —  위키백과 지하철역 페이지 크롤링 → 역 좌표·개업일 → SQLite 저장
                          + 음식점별 '가장 가까운 역까지 거리' 변수 생성

흐름
  1) 역 목록 페이지(HTML)에서 표(wikitable) 안의 역 링크를 모두 수집
  2) 역 페이지를 하나씩 방문해서 좌표(위도·경도)와 개업일을 추출  ← 실제 웹 크롤링 단계
  3) station 테이블로 저장
  4) 음식점 데이터와 결합: 개업 당시 이미 있던 역 중 가장 가까운 역까지 거리, 반경 500m 역 수

★ 실행 순서
  - TEST_N = 3 으로 먼저 역 3개만 받아서 좌표·개업일이 제대로 뽑히는지 확인
  - 좌표가 비어 있으면 출력된 HTML 일부를 보고 parse_coords()를 조정
  - 잘 되면 TEST_N = None 으로 전체 실행
  - 위키백과 서버에 부담을 주지 않도록 요청 간격(SLEEP_SEC)을 줄이지 마세요
"""

from pathlib import Path
import re
import sqlite3
import time
from urllib.parse import unquote, urljoin

import numpy as np
import pandas as pd
import requests
from bs4 import BeautifulSoup

# ---------------------------------------------------------------- 설정
LIST_URL = "https://ko.wikipedia.org/wiki/수도권_전철역_목록"
BASE = "https://ko.wikipedia.org"
HEADERS = {"User-Agent": "Mozilla/5.0 (student data-analysis project)"}
SLEEP_SEC = 1.0
TEST_N = None         # 시험할 때는 3
# 프로젝트 폴더 기준 경로 (어디서 실행해도 같은 위치를 씀)
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
DB_PATH = DATA_DIR / "restaurant.db"
STATION_TABLE = "station"
STATION_CSV = DATA_DIR / "station.csv"   # 크롤링 결과 백업 → 있으면 다시 크롤링하지 않고 재사용


# ---------------------------------------------------------------- 1. 역 목록 수집
def get_station_links(list_url=LIST_URL):
    """목록 페이지의 표에서 각 행 첫 번째 칸의 링크(역 문서)를 모음."""
    html = requests.get(list_url, headers=HEADERS, timeout=30).text
    soup = BeautifulSoup(html, "lxml")
    links = {}
    for table in soup.select("table.wikitable"):
        for tr in table.select("tr"):
            cell = tr.find(["td", "th"])
            a = cell.find("a", href=True) if cell else None
            # 링크가 '/wiki/역' 또는 'https://ko.wikipedia.org/wiki/역' 두 형식으로 올 수 있음
            if not a or "/wiki/" not in a["href"]:
                continue
            title = unquote(a["href"].split("/wiki/")[1].split("#")[0])
            if ":" in title:          # 분류:, 파일: 같은 특수 문서 제외
                continue
            # 역 문서만 (예: 가락시장역, 양평역_(서울)) — 병합된 행의 노선 링크 등 제외
            if not re.search(r"역(_\(.+\))?$", title):
                continue
            links[title] = urljoin(BASE, a["href"])
    print(f"역 링크 {len(links)}개 수집")
    return links


# ---------------------------------------------------------------- 2. 역 페이지 파싱
def dms_to_dec(d, m=0, s=0, hemi="N"):
    v = float(d) + float(m or 0) / 60 + float(s or 0) / 3600
    return -v if hemi in ("S", "W") else v


def parse_coords(soup):
    """좌표를 여러 방식으로 시도해서 (위도, 경도) 반환. 못 찾으면 (None, None)."""
    # (a) <span class="geo">37.5; 127.0</span>  또는  geo-dec
    geo = soup.select_one("span.geo")
    if geo:
        nums = re.findall(r"-?\d+\.\d+", geo.get_text())
        if len(nums) >= 2:
            return float(nums[0]), float(nums[1])

    # (b) <span class="latitude">37.5</span> <span class="longitude">127.0</span>
    lat, lon = soup.select_one("span.latitude"), soup.select_one("span.longitude")
    if lat and lon:
        try:
            return float(lat.get_text()), float(lon.get_text())
        except ValueError:
            pass

    # (c) geohack 링크의 params=37_29_48_N_127_7_7_E  또는 params=37.49;127.11
    a = soup.find("a", href=re.compile("geohack"))
    if a:
        m = re.search(r"params=([^&]+)", a["href"])
        if m:
            p = unquote(m.group(1))
            dms = re.match(r"([\d.]+)_([\d.]+)?_?([\d.]+)?_?([NS])_([\d.]+)_([\d.]+)?_?([\d.]+)?_?([EW])", p)
            if dms:
                g = dms.groups()
                return dms_to_dec(g[0], g[1], g[2], g[3]), dms_to_dec(g[4], g[5], g[6], g[7])
            nums = re.findall(r"-?\d+\.\d+", p)
            if len(nums) >= 2:
                return float(nums[0]), float(nums[1])
    return None, None


def parse_open_date(soup):
    """정보상자에서 '개업/개통' 행의 첫 날짜를 찾음. 여러 노선이면 가장 이른 날짜."""
    dates = []
    for th in soup.select("table.infobox th"):
        if re.search("개업|개통|개역", th.get_text()):
            td = th.find_next_sibling("td")
            text = td.get_text(" ") if td else ""
            for y, mo, d in re.findall(r"(\d{4})년\s*(\d{1,2})월\s*(\d{1,2})일", text):
                dates.append(pd.Timestamp(int(y), int(mo), int(d)))
    return min(dates) if dates else pd.NaT


def crawl_station(title, url):
    html = requests.get(url, headers=HEADERS, timeout=30).text
    soup = BeautifulSoup(html, "lxml")
    lat, lon = parse_coords(soup)
    return {"station": title, "lat": lat, "lon": lon, "open_date": parse_open_date(soup), "url": url}, html


# ---------------------------------------------------------------- 3. 실행 + 저장
def crawl_all(list_urls=(LIST_URL,)):
    """목록 페이지에서 링크가 0개면, 노선 문서(예: '서울_지하철_2호선')들의
       역 목록 표를 대신 쓰도록 list_urls에 여러 주소를 넣으면 됨."""
    links = {}
    for u in list_urls:
        links.update(get_station_links(u))
        time.sleep(SLEEP_SEC)
    items = list(links.items())[:TEST_N] if TEST_N else list(links.items())
    rows = []
    for i, (title, url) in enumerate(items, 1):
        try:
            row, html = crawl_station(title, url)
            rows.append(row)
            print(f"[{i}/{len(items)}] {title}: {row['lat']}, {row['lon']}, 개업 {row['open_date']}")
            if TEST_N and row["lat"] is None:
                print("  좌표를 못 찾음 → HTML 일부:\n", html[:1500])
        except Exception as e:
            print(f"[{i}] {title} 실패: {e}")
        time.sleep(SLEEP_SEC)

    st = pd.DataFrame(rows)
    st = st.dropna(subset=["lat", "lon"])
    st = st[st["lat"].between(33, 39) & st["lon"].between(124, 132)]
    st = st.drop_duplicates(subset=["lat", "lon"])      # 환승역 중복 제거
    if not TEST_N:
        st.to_csv(STATION_CSV, index=False, encoding="utf-8-sig")
    print(f"\n좌표 확보 역 {len(st)}개 / 개업일 확보 {st['open_date'].notna().sum()}개")
    return st


def save_station(st):
    conn = sqlite3.connect(DB_PATH)
    st.assign(open_date=st["open_date"].astype(str)).to_sql(STATION_TABLE, conn, if_exists="replace", index=False)
    conn.close()


# ---------------------------------------------------------------- 4. 음식점과 결합 (02_preprocess 이후 실행)
def add_station_features(df, st, radius_m=500, max_m=3000):
    """각 음식점의 개업일 기준으로
       - 그때 이미 영업 중이던 역 중 가장 가까운 역까지 거리(m)  (3km 넘으면 3000으로 고정)
       - 반경 500m 안의 역 수
       역 개업일이 없으면 그 역은 항상 있었던 것으로 간주(한계로 보고서에 기재)."""
    from sklearn.neighbors import BallTree
    R = 6_371_000
    tree = BallTree(np.radians(st[["lat", "lon"]].values), metric="haversine")
    st_open = pd.to_datetime(st["open_date"], errors="coerce").values

    ind, dist = tree.query_radius(np.radians(df[["lat", "lon"]].values), r=max_m / R,
                                  return_distance=True, sort_results=True)
    nearest, n_near = [], []
    for i, (idx, d) in enumerate(zip(ind, dist)):
        t = df["open_date"].iat[i].to_datetime64()
        o = st_open[idx]
        existed = pd.isna(o) | (o <= t)
        d_m = d[existed] * R
        nearest.append(float(d_m[0]) if len(d_m) else float(max_m))
        n_near.append(int((d_m <= radius_m).sum()))
    df["dist_station_m"] = nearest
    df["n_station_500m"] = n_near
    df["station_area"] = (df["dist_station_m"] <= radius_m).astype(int)   # 역세권 여부
    return df


if __name__ == "__main__":
    import os
    import sys
    if os.path.exists(STATION_CSV) and not TEST_N:
        stations = pd.read_csv(STATION_CSV, parse_dates=["open_date"])
        print(f"{STATION_CSV} 재사용: 역 {len(stations)}개 (다시 크롤링하려면 파일 삭제)")
    else:
        stations = crawl_all()
    if TEST_N or "--crawl-only" in sys.argv:      # 시험 실행이나 크롤링만 할 때는 DB를 건드리지 않음
        sys.exit()
    save_station(stations)

    # 음식점과 결합 (02_preprocess.py로 restaurant_features를 만든 뒤)
    conn = sqlite3.connect(DB_PATH)
    try:
        rest = pd.read_sql("SELECT * FROM restaurant_features", conn, parse_dates=["open_date", "close_date"])
        rest = add_station_features(rest, stations)
        rest.to_sql("restaurant_features", conn, if_exists="replace", index=False)
        print("역 거리 변수 추가 완료:", rest[["dist_station_m", "n_station_500m", "station_area"]].describe().T)
    except Exception as e:
        print("음식점 테이블이 아직 없거나 결합 실패:", e)
    conn.close()
