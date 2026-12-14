"""news/ 平级独立新闻/公告与情绪模块单元测试（纯离线 mock + SQLite 归档 + 零依赖隔离）。"""

from __future__ import annotations

from datetime import datetime, time
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from urllib.parse import parse_qs

from core.config import load_settings
from core.market import SHANGHAI
from core.models import DataResult, PlanResult, TextEvidence
from entry.workspace import init_workspace
from news import (
    HARD_TOTAL_LIMIT,
    MAX_PAGES,
    PAGE_SIZE,
    NewsItem,
    archive_stats,
    build_cninfo_pdf_url,
    build_sentiment_brief,
    classify_time_precision,
    collect_news,
    deduplicate_items,
    extract_encoded_seq,
    fetch_cninfo_announcements,
    fetch_fuyao_article_detail,
    fetch_fuyao_flash,
    fetch_fuyao_hot_topics,
    fetch_fuyao_stock_news,
    fetch_tushare_major_news,
    filter_items_pit,
    filter_noise_items,
    get_news_brief,
    is_item_available_pit,
    items_to_text_evidences,
    load_cninfo_stock_map,
    make_evidence_extractor,
    normalize_title_key,
    query_news_items,
    resolve_cninfo_org_id,
    score_item_sentiment,
    upsert_news_items,
)
from strategies.runner import StrategyContext


def _json_bytes(obj: object) -> bytes:
    return json.dumps(obj, ensure_ascii=False).encode("utf-8")


def _ms(year: int, month: int, day: int, hour: int = 0, minute: int = 0, second: int = 0) -> int:
    dt = datetime(year, month, day, hour, minute, second, tzinfo=SHANGHAI)
    return int(dt.timestamp() * 1000)


class CninfoTests(unittest.TestCase):
    def test_stock_map_cache_and_top_search_fallback(self) -> None:
        calls: list[str] = []

        def fake_http(url: str, **kwargs):
            calls.append(url)
            now_dt = datetime(2026, 11, 27, 10, 0, tzinfo=SHANGHAI)
            if "szse_stock.json" in url:
                return (
                    _json_bytes(
                        {
                            "stockList": [
                                {"code": "000001", "orgId": "gssz0000001", "zwjc": "平安银行", "category": "A股"},
                                {"code": "688981", "orgId": "gshk0000981", "zwjc": "中芯国际", "category": "A股"},
                            ]
                        }
                    ),
                    now_dt,
                )
            if "topSearch/query" in url:
                form = parse_qs(kwargs["body"].decode("utf-8"))
                kw = form["keyWord"][0]
                if kw == "000005":
                    return (
                        _json_bytes(
                            [{"code": "000005", "orgId": "gssz0000005", "zwjc": "世纪星源", "delisted": "true"}]
                        ),
                        now_dt,
                    )
                return _json_bytes([]), now_dt
            raise AssertionError(f"unexpected url: {url}")

        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp) / "priv"
            init_workspace(ws)
            settings = load_settings(ws)

            fixed_now = datetime(2026, 11, 27, 10, 5, tzinfo=SHANGHAI)
            with patch("news.cninfo.now_shanghai", return_value=fixed_now):
                # 首次加载下载并缓存到 <private>/data/news/cninfo_stock_map.json
                code, org_id, name = resolve_cninfo_org_id("000001.SZ", settings, http=fake_http, min_interval=0)
                self.assertEqual((code, org_id, name), ("000001", "gssz0000001", "平安银行"))
                cache_file = ws / "data" / "news" / "cninfo_stock_map.json"
                self.assertTrue(cache_file.is_file())
                self.assertEqual(len(calls), 1)

                # 第二次命中 24h 缓存，不再请求网络
                code2, org2, _ = resolve_cninfo_org_id("688981.SH", settings, http=fake_http, min_interval=0)
                self.assertEqual((code2, org2), ("688981", "gshk0000981"))
                self.assertEqual(len(calls), 1)

                # 映射表缺失股票（含退市股）自动回退 topSearch/query 并写回缓存
                code3, org3, name3 = resolve_cninfo_org_id("000005.SZ", settings, http=fake_http, min_interval=0)
                self.assertEqual((code3, org3, name3), ("000005", "gssz0000005", "世纪星源"))
                self.assertEqual(len(calls), 2)
                cached = load_cninfo_stock_map(settings, http=fake_http, min_interval=0)
                self.assertIn("000005", cached)
                self.assertTrue(cached["000005"]["delisted"])
                self.assertEqual(len(calls), 2)

            # 超过 24h 缓存有效期后自动重新拉取映射表
            expired_now = datetime(2026, 11, 28, 11, 0, tzinfo=SHANGHAI)
            with patch("news.cninfo.now_shanghai", return_value=expired_now):
                refreshed = load_cninfo_stock_map(settings, http=fake_http, min_interval=0)
                self.assertIn("000001", refreshed)
                self.assertEqual(len(calls), 3)

    def test_page_101_wraparound_defense_and_max_pages_cap(self) -> None:
        requested_pages: list[int] = []
        requested_page_sizes: list[int] = []

        def fake_http(url: str, **kwargs):
            form = parse_qs(kwargs["body"].decode("utf-8"))
            page_num = int(form["pageNum"][0])
            page_size = int(form["pageSize"][0])
            requested_pages.append(page_num)
            requested_page_sizes.append(page_size)
            recv = datetime(2026, 11, 27, 10, 5, tzinfo=SHANGHAI)

            # 模拟第 3 页静默回卷返回第 1 页内容且 hasMore=True
            effective_p = 1 if page_num >= 3 else page_num
            anns = [
                {
                    "announcementId": f"ann_{effective_p}_{i}",
                    "secCode": "000001",
                    "secName": "平安银行",
                    "orgId": "gssz0000001",
                    "announcementTitle": f"公告 {effective_p}-{i}",
                    "announcementTime": _ms(2026, 11, 26, 0, 0, 0),
                    "adjunctUrl": f"finalpage/2026-11-26/ann_{effective_p}_{i}.PDF",
                    "adjunctType": "PDF",
                }
                for i in range(PAGE_SIZE)
            ]
            return (
                _json_bytes({"totalAnnouncement": 120, "hasMore": True, "announcements": anns}),
                recv,
            )

        res = fetch_cninfo_announcements(
            start_date="2026-11-26",
            end_date="2026-11-26",
            plate="sz",
            max_pages=150,  # 故意超 100，验证内部截断为 <=100
            http=fake_http,
            min_interval=0,
        )
        # 固定 pageSize=30，且第 3 页检测到 0 新增 ID 后立即止停
        self.assertTrue(all(ps == PAGE_SIZE for ps in requested_page_sizes))
        self.assertEqual(requested_pages, [1, 2, 3])
        self.assertEqual(len(res.items), PAGE_SIZE * 2)
        self.assertTrue(any(g.code == "POSSIBLY_TRUNCATED" for g in res.gaps))
        self.assertTrue(any("回卷" in note for note in res.notes))

    def test_hard_100_page_cap_never_requests_page_101(self) -> None:
        requested_pages: list[int] = []

        def fake_http(url: str, **kwargs):
            form = parse_qs(kwargs["body"].decode("utf-8"))
            page_num = int(form["pageNum"][0])
            requested_pages.append(page_num)
            anns = [
                {
                    "announcementId": f"unique_{page_num}_{i}",
                    "secCode": "600000",
                    "secName": "浦发银行",
                    "orgId": "gssh0600000",
                    "announcementTitle": f"测试公告 {page_num}-{i}",
                    "announcementTime": _ms(2026, 11, 26, 0, 0, 0),
                    "adjunctUrl": f"finalpage/2026-11-26/{page_num}_{i}.PDF",
                }
                for i in range(PAGE_SIZE)
            ]
            return (
                _json_bytes({"totalAnnouncement": 3500, "hasMore": True, "announcements": anns}),
                datetime(2026, 11, 27, 10, 0, tzinfo=SHANGHAI),
            )

        res = fetch_cninfo_announcements(
            start_date="2026-11-26",
            end_date="2026-11-26",
            plate="sh",
            max_pages=120,
            http=fake_http,
            min_interval=0,
        )
        self.assertEqual(max(requested_pages), MAX_PAGES)
        self.assertNotIn(101, requested_pages)
        self.assertEqual(len(res.items), HARD_TOTAL_LIMIT)
        self.assertTrue(any(g.code == "POSSIBLY_TRUNCATED" for g in res.gaps))

    def test_auto_slice_by_plate_and_date_plus_indivisible_truncation_gap(self) -> None:
        seen_queries: list[tuple[str, str]] = []

        def fake_http(url: str, **kwargs):
            form = parse_qs(kwargs["body"].decode("utf-8"))
            plate = form.get("plate", [""])[0]
            se_date = form["seDate"][0]
            seen_queries.append((plate, se_date))
            recv = datetime(2026, 11, 27, 11, 0, tzinfo=SHANGHAI)

            # 全市场 2 天 > 3000 -> 拆 plate
            if plate == "":
                return _json_bytes({"totalAnnouncement": 5200, "hasMore": True, "announcements": []}), recv
            # sh 2 天 > 3000 -> 拆单日
            if plate == "sh" and se_date == "2026-11-25~2026-11-26":
                return _json_bytes({"totalAnnouncement": 3600, "hasMore": True, "announcements": []}), recv
            # sh 11-25 单日仍 > 3000 -> 不可再分，抓取并标 POSSIBLY_TRUNCATED
            if plate == "sh" and se_date == "2026-11-25~2026-11-25":
                return (
                    _json_bytes(
                        {
                            "totalAnnouncement": 3100,
                            "hasMore": False,
                            "announcements": [
                                {
                                    "announcementId": "sh_25_1",
                                    "secCode": "600000",
                                    "secName": "浦发银行",
                                    "orgId": "gssh0600000",
                                    "announcementTitle": "浦发银行公告",
                                    "announcementTime": _ms(2026, 11, 25, 0, 0, 0),
                                    "adjunctUrl": "finalpage/2026-11-25/1.PDF",
                                }
                            ],
                        }
                    ),
                    recv,
                )
            # 其余切片 <= 3000
            return (
                _json_bytes(
                    {
                        "totalAnnouncement": 1,
                        "hasMore": False,
                        "announcements": [
                            {
                                "announcementId": f"{plate}_{se_date}",
                                "secCode": "300750" if plate == "sz" else ("920001" if plate == "bj" else "600000"),
                                "secName": "样例股",
                                "orgId": "org1",
                                "announcementTitle": f"公告 {plate} {se_date}",
                                "announcementTime": _ms(2026, 11, 26, 22, 0, 10) if plate == "sz" else _ms(2026, 11, 26, 0, 0, 0),
                                "adjunctUrl": f"finalpage/2026-11-26/{plate}.PDF",
                            }
                        ],
                    }
                ),
                recv,
            )

        res = fetch_cninfo_announcements(
            start_date="2026-11-25",
            end_date="2026-11-26",
            auto_slice=True,
            http=fake_http,
            min_interval=0,
        )
        self.assertIn(("", "2026-11-25~2026-11-26"), seen_queries)
        self.assertIn(("sh", "2026-11-25~2026-11-25"), seen_queries)
        self.assertIn(("sh", "2026-11-26~2026-11-26"), seen_queries)
        self.assertIn(("sz", "2026-11-25~2026-11-26"), seen_queries)
        self.assertIn(("bj", "2026-11-25~2026-11-26"), seen_queries)
        self.assertEqual(len(res.items), 4)
        self.assertTrue(any(g.code == "POSSIBLY_TRUNCATED" for g in res.gaps))

        by_id = {it.upstream_id: it for it in res.items}
        self.assertEqual(by_id["sh_25_1"].time_precision, "date_only")
        self.assertEqual(
            by_id["sh_25_1"].pdf_url,
            "https://static.cninfo.com.cn/finalpage/2026-11-25/1.PDF",
        )
        self.assertEqual(by_id["sz_2026-11-25~2026-11-26"].time_precision, "exact")

    def test_pit_filter_date_only_and_post_close_rules(self) -> None:
        recv = datetime(2026, 11, 27, 9, 0, tzinfo=SHANGHAI)
        # 1) 00:00:00 即使构造时传 exact 也会被强标为 date_only
        midnight_ann = NewsItem(
            source="cninfo",
            upstream_id="a1",
            category="announcement",
            title="沪市零点公告",
            summary="沪市零点公告",
            published_at=datetime(2026, 11, 26, 0, 0, 0, tzinfo=SHANGHAI),
            received_at=recv,
            time_precision="exact",
            symbols=("600000.SH",),
        )
        self.assertEqual(midnight_ann.time_precision, "date_only")
        self.assertEqual(classify_time_precision(midnight_ann.published_at), "date_only")

        # 2) 当日盘前精确公告 08:30
        pre_open_ann = NewsItem(
            source="cninfo",
            upstream_id="a2",
            category="announcement",
            title="创业板盘前精确公告",
            summary="创业板盘前精确公告",
            published_at=datetime(2026, 11, 26, 8, 30, 0, tzinfo=SHANGHAI),
            received_at=recv,
            time_precision="exact",
            symbols=("300750.SZ",),
        )
        # 3) 当日盘中精确公告 11:44
        intraday_ann = NewsItem(
            source="cninfo",
            upstream_id="a3",
            category="announcement",
            title="创业板午间精确公告",
            summary="创业板午间精确公告",
            published_at=datetime(2026, 11, 26, 11, 44, 29, tzinfo=SHANGHAI),
            received_at=recv,
            time_precision="exact",
            symbols=("300750.SZ",),
        )
        # 4) 当日盘后精确公告 15:00 & 22:00
        post_close_ann = NewsItem(
            source="cninfo",
            upstream_id="a4",
            category="announcement",
            title="创业板盘后精确公告",
            summary="创业板盘后精确公告",
            published_at=datetime(2026, 11, 26, 15, 0, 0, tzinfo=SHANGHAI),
            received_at=recv,
            time_precision="exact",
            symbols=("300750.SZ",),
        )
        # 5) 次日未来公告
        future_ann = NewsItem(
            source="cninfo",
            upstream_id="a5",
            category="announcement",
            title="次日公告",
            summary="次日公告",
            published_at=datetime(2026, 11, 27, 8, 0, 0, tzinfo=SHANGHAI),
            received_at=recv,
            time_precision="exact",
            symbols=("300750.SZ",),
        )

        # 在 2026-11-26 盘前 09:25 观察：仅 pre_open_ann 可用；date_only、11:44、15:00+、未来全不可用
        avail_0925 = filter_items_pit(
            [midnight_ann, pre_open_ann, intraday_ann, post_close_ann, future_ann],
            "2026-11-26",
            cutoff_time=time(9, 25),
        )
        self.assertEqual([it.upstream_id for it in avail_0925], ["a2"])

        # 在 2026-11-26 尾盘 14:50 观察：a2 与 a3 可用；00:00:00 (date_only) 与 15:00+ 仍严禁可用
        avail_1450 = filter_items_pit(
            [midnight_ann, pre_open_ann, intraday_ann, post_close_ann, future_ann],
            "2026-11-26",
            cutoff_time=time(14, 50),
        )
        self.assertEqual([it.upstream_id for it in avail_1450], ["a2", "a3"])

        # 在 2026-11-27 观察：2026-11-26 全部公告（含 date_only 与盘后）均满足 announcement_date < trade_date，可用
        self.assertTrue(is_item_available_pit(midnight_ann, "2026-11-27"))
        self.assertTrue(is_item_available_pit(post_close_ann, "2026-11-27"))
        self.assertEqual(build_cninfo_pdf_url("/finalpage/x.PDF"), "https://static.cninfo.com.cn/finalpage/x.PDF")


class FuyaoAndTushareNewsTests(unittest.TestCase):
    def test_fuyao_endpoints_and_missing_credential(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp) / "priv"
            init_workspace(ws)
            settings = load_settings(ws)

            # 缺 FUYAO_API_KEY 显式报 MISSING_CREDENTIAL
            res_missing = fetch_fuyao_flash(settings)
            self.assertEqual(res_missing.status, "error")
            self.assertEqual(res_missing.gaps[0].code, "MISSING_CREDENTIAL")
            self.assertEqual(fetch_fuyao_stock_news(settings, "000001.SZ").gaps[0].code, "MISSING_CREDENTIAL")
            self.assertEqual(fetch_fuyao_hot_topics(settings).gaps[0].code, "MISSING_CREDENTIAL")
            self.assertEqual(fetch_fuyao_article_detail(settings, "abc123").gaps[0].code, "MISSING_CREDENTIAL")

            # 模拟全部 4 个扶摇新闻端点
            def fake_http(url: str, **kwargs):
                self.assertEqual(kwargs["headers"]["X-api-key"], "TEST_FY_KEY_123456")
                recv = datetime(2026, 11, 27, 13, 0, tzinfo=SHANGHAI)
                if "/api/news/flash/list" in url:
                    return (
                        _json_bytes(
                            {
                                "code": 0,
                                "data": {
                                    "item": [
                                        {
                                            "id": "fl_1",
                                            "seq": 1001,
                                            "title": "工信部推进算力基础设施升级",
                                            "summary": "国产算力订单饱满",
                                            "encoded_url": "https://news.10jqka.com.cn/field/sn/20261127/enc_hash_999.shtml",
                                            "tags": ["算力", "AI"],
                                            "type": "flash",
                                            "create_time_ms": _ms(2026, 11, 27, 12, 30, 5),
                                        }
                                    ]
                                },
                            }
                        ),
                        recv,
                    )
                if "/api/news/stock/timeline-list" in url:
                    return (
                        _json_bytes(
                            {
                                "code": 0,
                                "data": {
                                    "item": [
                                        {
                                            "seq": "st_1",
                                            "title": "平安银行新签重大战略合作协议",
                                            "summary": "深化金融科技合作",
                                            "source": "证券时报",
                                            "jump_url": "https://example.com/a?encoded_seq=enc_stock_1",
                                            "publish_time_ms": _ms(2026, 11, 27, 9, 15, 0),
                                        }
                                    ]
                                },
                            }
                        ),
                        recv,
                    )
                if "/api/news/topic/hot-list" in url:
                    return (
                        _json_bytes(
                            {
                                "code": 0,
                                "data": {
                                    "item": [
                                        {
                                            "id": "tp_1",
                                            "title": "固态电池产业链催化",
                                            "propagation_chain": ["政策补贴", "正极材料涨价", "电池厂扩产"],
                                            "important_flag": 1,
                                            "source_created_at": _ms(2026, 11, 27, 10, 0, 0),
                                        }
                                    ]
                                },
                            }
                        ),
                        recv,
                    )
                if "/api/news/article/detail" in url:
                    return (
                        _json_bytes(
                            {
                                "code": 0,
                                "data": {
                                    "title": "算力专题正文",
                                    "content": "<p>上游光模块与液冷需求<b>大幅增长</b>。</p>",
                                    "source": "同花顺财经",
                                    "publish_time_ms": _ms(2026, 11, 27, 12, 31, 0),
                                    "is_kuaixun": False,
                                },
                            }
                        ),
                        recv,
                    )
                raise AssertionError(f"unexpected url: {url}")

            flash_res = fetch_fuyao_flash(settings, credential="TEST_FY_KEY_123456", http=fake_http, min_interval=0)
            self.assertEqual(flash_res.status, "ok")
            self.assertEqual(len(flash_res.items), 1)
            self.assertEqual(flash_res.items[0].extra["encoded_seq"], "enc_hash_999")
            self.assertEqual(extract_encoded_seq("https://example.com/a?encoded_seq=enc_stock_1"), "enc_stock_1")

            stock_res = fetch_fuyao_stock_news(
                settings, "000001.SZ", credential="TEST_FY_KEY_123456", http=fake_http, min_interval=0
            )
            self.assertEqual(stock_res.items[0].symbols, ("000001.SZ",))

            topic_res = fetch_fuyao_hot_topics(settings, credential="TEST_FY_KEY_123456", http=fake_http, min_interval=0)
            self.assertIn("政策补贴 -> 正极材料涨价 -> 电池厂扩产", topic_res.items[0].summary)
            self.assertEqual(topic_res.items[0].extra["important_flag"], 1)

            art_res = fetch_fuyao_article_detail(
                settings,
                flash_res.items[0].url or "",
                credential="TEST_FY_KEY_123456",
                http=fake_http,
                min_interval=0,
            )
            self.assertIn("上游光模块与液冷需求 大幅增长", art_res.items[0].content or "")

    def test_tushare_major_news_and_truncation_gap(self) -> None:
        import os

        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp) / "priv"
            init_workspace(ws)
            with patch.dict(
                os.environ,
                {"TUSHARE_TOKEN": "", "FUYAO_API_KEY": "", "TUSHARE_API_URL": "https://ts-mirror.example.com/"},
                clear=False,
            ):
                settings = load_settings(ws)

                miss = fetch_tushare_major_news(settings)
                self.assertEqual(miss.status, "error")
                self.assertEqual(miss.gaps[0].code, "MISSING_CREDENTIAL")

                def fake_http(url: str, **kwargs):
                    self.assertEqual(url, "https://ts-mirror.example.com")
                    payload = json.loads(kwargs["body"].decode("utf-8"))
                    self.assertEqual(payload["api_name"], "major_news")
                    self.assertEqual(payload["params"]["limit"], 800)
                return (
                    _json_bytes(
                        {
                            "code": 0,
                            "data": {
                                "fields": ["title", "pub_time", "src", "url", "content"],
                                "items": [
                                    [
                                        "半导体设备行业业绩预增明显",
                                        "2026-11-27 10:20:00",
                                        "新浪财经",
                                        "https://finance.sina.com.cn/a/1",
                                        "<p>多家龙头公司新签订单超预期。</p>",
                                    ]
                                ],
                                "has_more": True,
                            },
                        }
                    ),
                    datetime(2026, 11, 27, 11, 0, tzinfo=SHANGHAI),
                )

            res = fetch_tushare_major_news(
                settings,
                start_date="2026-11-26",
                end_date="2026-11-27",
                include_content=True,
                limit=1200,  # 超过 800 会自动钳位至 800
                token="TEST_TS_TOKEN_123456",
                http=fake_http,
                min_interval=0,
            )
            self.assertEqual(res.status, "partial")
            self.assertEqual(len(res.items), 1)
            self.assertEqual(res.items[0].time_precision, "exact")
            self.assertIn("新签订单超预期", res.items[0].content or "")
            self.assertEqual(res.gaps[0].code, "POSSIBLY_TRUNCATED")


class SentimentDedupAndStoreTests(unittest.TestCase):
    def _mk_item(
        self,
        title: str,
        *,
        source: str = "cninfo",
        uid: str = "1",
        summary: str = "",
        symbol: str | None = "000001.SZ",
        pub_dt: datetime | None = None,
        pdf_url: str | None = None,
    ) -> NewsItem:
        return NewsItem(
            source=source,
            upstream_id=uid,
            category="announcement" if source == "cninfo" else "flash",
            title=title,
            summary=summary or title,
            url="https://example.com/item",
            pdf_url=pdf_url,
            symbols=(symbol,) if symbol else (),
            published_at=pub_dt or datetime(2026, 11, 26, 10, 0, tzinfo=SHANGHAI),
            received_at=datetime(2026, 11, 26, 10, 5, tzinfo=SHANGHAI),
        )

    def test_reversal_guard_prevents_false_negatives(self) -> None:
        positive_reversal_titles = [
            "关于控股股东承诺未来12个月不减持公司股份的公告",
            "关于股东提前终止减持计划的公告",
            "关于控股股东部分股份解除质押的公告",
            "大股东已解押500万股公司股份",
            "公司收到证监会免于处罚决定书",
            "关于申请撤销其他风险警示的公告",
            "重大诉讼进展公告：公司收到一审胜诉判决书",
            "关于诉讼案件原告撤诉的公告",
            "公司预计2026年实现扭亏为盈",
        ]
        for idx, title in enumerate(positive_reversal_titles):
            scored = score_item_sentiment(self._mk_item(title, uid=f"pos_{idx}"))
            self.assertEqual(
                scored.sentiment,
                "positive",
                msg=f"反义反转护栏失效，标题 {title!r} 被误判为 {scored.sentiment} ({scored.sentiment_reasons})",
            )
            self.assertGreater(scored.sentiment_score or 0.0, 0.0)

        # 负面反转：终止回购/业绩不及预期 必须为 negative
        neg_rev = score_item_sentiment(self._mk_item("公司宣布取消回购股份方案且业绩不及预期", uid="neg_rev"))
        self.assertEqual(neg_rev.sentiment, "negative")

        # 真实利空：清仓式减持、行政处罚、立案调查 必须为 negative
        real_neg = score_item_sentiment(self._mk_item("公司因涉嫌违规收到证监会立案调查及行政处罚事先告知书", uid="real_neg"))
        self.assertEqual(real_neg.sentiment, "negative")

        # 复杂边界：解除质押并再质押 -> 不可错误压制新增质押风险
        mixed = score_item_sentiment(self._mk_item("控股股东部分股份解除质押并再质押", uid="mixed"))
        self.assertIn("负向词(-): 「质押」", mixed.sentiment_reasons)

    def test_noise_filter_two_level_dedup_and_text_evidence_caps(self) -> None:
        items = [
            self._mk_item("公司在互动易平台回复投资者提问称业务正常", source="fuyao_flash", uid="n1"),
            self._mk_item("融资融券信息显示该股昨日融资净买入1200万元", source="fuyao_flash", uid="n2"),
            self._mk_item("平安银行：11月26日获融资买入1.41亿元", source="fuyao_stock", uid="n3"),
            # 同一源相同 upstream_id 重复
            self._mk_item("平安银行2026年业绩预增公告", source="cninfo", uid="c1", pdf_url="https://static.cninfo.com.cn/a.PDF"),
            self._mk_item("平安银行2026年业绩预增公告", source="cninfo", uid="c1"),
            # 跨源同标题二级去重（带媒体前缀与标点差异）
            self._mk_item("【快讯】平安银行：2026年业绩预增公告！", source="fuyao_flash", uid="f1"),
            # 另一条独立条目
            self._mk_item("宁德时代中标海外大型储能项目", source="fuyao_stock", uid="s1", symbol="300750.SZ"),
        ]
        cleaned, noise_dropped = filter_noise_items(items)
        self.assertEqual(noise_dropped, 3)
        deduped, dedup_dropped = deduplicate_items(cleaned)
        self.assertEqual(dedup_dropped, 2)
        self.assertEqual(len(deduped), 2)
        # 跨源保留优先级更高的 cninfo 官方公告（含 pdf_url）
        self.assertEqual(deduped[0].source, "cninfo")
        self.assertEqual(deduped[0].pdf_url, "https://static.cninfo.com.cn/a.PDF")
        self.assertEqual(normalize_title_key("【快讯】平安银行：2026年业绩预增公告！"), normalize_title_key("平安银行2026年业绩预增公告"))

        # TextEvidence 条数与字符上限，以及默认零 LLM 调用与可选 llm_extractor 注入
        brief, scored = build_sentiment_brief(items, as_of_date="2026-11-26", max_evidence_items=1, max_evidence_chars=500)
        self.assertEqual(brief.filtered_noise_count, 3)
        self.assertEqual(brief.dedup_dropped_count, 2)
        self.assertEqual(len(brief.evidences), 1)
        self.assertIsInstance(brief.evidences[0], TextEvidence)
        self.assertIn("https://", brief.evidences[0].quote)

        # 可选 llm_extractor 注入
        llm_calls: list[str] = []

        def fake_llm(query: str, texts: list[dict], *, symbol: str | None = None) -> list[TextEvidence]:
            llm_calls.append(query)
            return [
                TextEvidence(
                    topic="业绩催化",
                    summary="LLM 摘要：业绩预增",
                    sentiment="positive",
                    source="llm_mock",
                    quote="平安银行2026年业绩预增公告",
                    published_at=datetime(2026, 11, 26, 10, 0, tzinfo=SHANGHAI),
                    received_at=datetime(2026, 11, 26, 10, 5, tzinfo=SHANGHAI),
                    symbol=symbol or "000001.SZ",
                )
            ]

        evs_llm = items_to_text_evidences(scored, llm_extractor=fake_llm, query="提取盈利催化")
        self.assertEqual(llm_calls, ["提取盈利催化"])
        self.assertEqual(evs_llm[0].source, "llm_mock")

    def test_sqlite_archive_pit_query_service_and_strategy_integration(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp) / "priv"
            init_workspace(ws)
            (ws / ".env").write_text("FUYAO_API_KEY=SECRET_FY_TOKEN_XYZ987\n", encoding="utf-8")
            settings = load_settings(ws)

            it_prev = self._mk_item(
                "平安银行解除质押并发布业绩预增",
                uid="prev_1",
                pub_dt=datetime(2026, 11, 25, 0, 0, 0, tzinfo=SHANGHAI),
            )
            it_same_midnight = self._mk_item(
                "平安银行当日零点公告（不得提前可见）",
                uid="same_00",
                pub_dt=datetime(2026, 11, 26, 0, 0, 0, tzinfo=SHANGHAI),
            )
            it_same_post_close = self._mk_item(
                "平安银行盘后重大亏损预警（不得提前可见）",
                uid="same_18",
                pub_dt=datetime(2026, 11, 26, 18, 0, 0, tzinfo=SHANGHAI),
            )

            st1 = upsert_news_items(settings, [score_item_sentiment(x) for x in (it_prev, it_same_midnight, it_same_post_close)])
            self.assertEqual(st1, {"inserted": 3, "updated": 0, "total": 3})
            # 重复写入走幂等更新
            st2 = upsert_news_items(settings, [score_item_sentiment(it_prev)])
            self.assertEqual(st2, {"inserted": 0, "updated": 1, "total": 1})

            stats = archive_stats(settings)
            self.assertEqual(stats["total"], 3)

            # 严格 PIT 查询：2026-11-26 仅允许 prev_1，屏蔽 same_00 (date_only) 与 same_18 (>=15:00)
            pit_rows = query_news_items(settings, symbol="000001.SZ", as_of_trade_date="2026-11-26")
            self.assertEqual([r.upstream_id for r in pit_rows], ["prev_1"])

            # 简报脱敏：不包含工作区本地路径或 .env 凭据
            brief_res = get_news_brief(settings, symbol="000001.SZ", as_of_date="2026-11-26")
            self.assertEqual(brief_res["brief"]["total_count"], 1)
            self.assertNotIn(str(ws), brief_res["text_summary"])
            self.assertNotIn("SECRET_FY_TOKEN_XYZ987", brief_res["text_summary"])

            # 直接对接 strategies.runner.StrategyContext 的 ai_extractor
            extractor = make_evidence_extractor(settings, as_of_date="2026-11-26")
            ctx = StrategyContext(
                as_of_date="2026-11-26",
                stage="draft",
                strategy_id="test_ai_strat",
                strategy_version="1.0.0",
                strategy_sha256="abc",
                uses_ai_evidence=True,
                stock_list_rows=[],
                stock_by_symbol={},
                bars_by_symbol={},
                quote_by_symbol={},
                snapshot_by_symbol={},
                metrics_by_symbol={},
                factor_values={},
                datasets={},
                gaps=[],
                ai_extractor=extractor,
            )
            evs = ctx.extract_ai_evidence(
                "核查重大利空",
                [
                    {
                        "upstream_id": "ext_midnight",
                        "title": "平安银行当日零点外部公告（必须拦截）",
                        "published_at": "2026-11-26T00:00:00+08:00",
                    },
                    {
                        "upstream_id": "ext_post_close",
                        "title": "平安银行当日盘后外部快讯（必须拦截）",
                        "published_at": "2026-11-26T18:30:00+08:00",
                    },
                    {
                        "upstream_id": "ext_future",
                        "title": "平安银行次日未来外部快讯（必须拦截）",
                        "published_at": "2026-11-27T09:00:00+08:00",
                    },
                    {
                        "upstream_id": "ext_valid_morning",
                        "title": "平安银行盘前签订重大合同",
                        "published_at": "2026-11-26T08:45:00+08:00",
                    },
                ],
                symbol="000001.SZ",
            )
            self.assertEqual(ctx.ai_calls, 1)
            self.assertEqual(len(evs), 2)
            summaries = " | ".join(ev.summary for ev in evs)
            self.assertIn("平安银行盘前签订重大合同", summaries)
            self.assertIn("平安银行解除质押并发布业绩预增", summaries)
            self.assertNotIn("必须拦截", summaries)
            self.assertTrue(all(ev.sentiment == "positive" for ev in evs))

            # collect_news 多源聚合（cninfo mock + 缺 TUSHARE_TOKEN 不崩溃）
            def fake_collect_http(url: str, **kwargs):
                return (
                    _json_bytes(
                        {
                            "totalAnnouncement": 1,
                            "hasMore": False,
                            "announcements": [
                                {
                                    "announcementId": "col_1",
                                    "secCode": "000001",
                                    "secName": "平安银行",
                                    "orgId": "gssz0000001",
                                    "announcementTitle": "平安银行解除质押公告",
                                    "announcementTime": _ms(2026, 11, 25, 0, 0, 0),
                                    "adjunctUrl": "finalpage/2026-11-25/col_1.PDF",
                                }
                            ],
                        }
                    ),
                    datetime(2026, 11, 26, 16, 0, tzinfo=SHANGHAI),
                )

            col = collect_news(
                settings,
                sources=("cninfo", "tushare_major"),
                start_date="2026-11-25",
                end_date="2026-11-25",
                plate="sz",
                http=fake_collect_http,
                min_interval=0,
            )
            self.assertEqual(col["source_statuses"]["cninfo"], "ok")
            self.assertEqual(col["source_statuses"]["tushare_major"], "error")
            self.assertEqual(col["stored"]["inserted"], 1)


class NewsIsolationTests(unittest.TestCase):
    def test_import_news_loads_neither_polars_nor_apprise(self) -> None:
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys, news; assert 'polars' not in sys.modules; assert 'apprise' not in sys.modules",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)


if __name__ == "__main__":
    unittest.main()
