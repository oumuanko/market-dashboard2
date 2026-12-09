"""Nasdaqの業種・セクター名（英語）を日本語にする。

訳語は、Nasdaqスクリーナーに出てくる業種名（約150種）を一覧にして対応させたもの。
一覧にない名前（Nasdaqが名前を足した・変えたとき）は英語のまま表示し、
breadth.json の meta.untranslated に名前を残す。ページの下部に出るので、見つけたら
下の INDUSTRY に1行足せば日本語になる。

大文字小文字・記号・空白の違いは無視して照合する（"Programming, Data Processing" と
"Programming Data Processing" は同じ扱い）。
"""
from __future__ import annotations

import re

# 英語名 → 日本語名。同じ日本語名にまとめたものは、Nasdaqの表記ゆれ（同じ業種の別名）
INDUSTRY: list[tuple[str, str]] = [
    # --- IT・ソフトウェア・半導体 ---
    ("Semiconductors", "半導体"),
    ("Computer Software: Prepackaged Software", "パッケージソフトウェア"),
    ("Computer Software: Programming Data Processing", "ソフトウェア開発・データ処理"),
    ("EDP Services", "情報処理サービス"),
    ("Internet and Information Services", "インターネット・情報サービス"),
    ("Computer Manufacturing", "コンピューター製造"),
    ("Computer peripheral equipment", "コンピューター周辺機器"),
    ("EDP Peripherals", "情報処理周辺機器"),
    ("Computer Communications Equipment", "ネットワーク機器"),
    ("Telecommunications Equipment", "通信機器"),
    ("Radio And Television Broadcasting And Communications Equipment", "放送・無線通信機器"),
    ("Electronic Components", "電子部品"),
    ("Electronics Distribution", "電子部品商社"),
    ("Diversified Electronic Products", "電子機器（多角）"),
    ("Precision Instruments", "精密機器"),
    ("Professional and commerical equipment", "業務用機器"),
    ("Professional and commercial equipment", "業務用機器"),
    ("Retail: Computer Software & Peripheral Equipment", "ソフト・PC周辺機器小売"),
    ("Security Systems Services", "セキュリティサービス"),
    # --- ヘルスケア・バイオ ---
    ("Biotechnology: Pharmaceutical Preparations", "バイオ・医薬品"),
    ("Biotechnology: Biological Products (No Diagnostic Substances)", "バイオ（生物学的製剤）"),
    ("Biotechnology: Laboratory Analytical Instruments", "バイオ（分析機器）"),
    ("Biotechnology: Commercial Physical & Biological Resarch", "バイオ（受託研究）"),
    ("Biotechnology: Commercial Physical & Biological Research", "バイオ（受託研究）"),
    ("Biotechnology: Electromedical & Electrotherapeutic Apparatus", "バイオ（電子医療機器）"),
    ("Biotechnology: In Vitro & In Vivo Diagnostic Substances", "バイオ（診断薬）"),
    ("Pharmaceuticals and Biotechnology", "医薬・バイオ"),
    ("Major Pharmaceuticals", "大手製薬"),
    ("Other Pharmaceuticals", "その他医薬品"),
    ("Medicinal Chemicals and Botanical Products", "医薬用化学品・植物製品"),
    ("Medical Specialities", "医療専門"),
    ("Medical/Dental Instruments", "医療・歯科機器"),
    ("Medical Electronics", "医療用電子機器"),
    ("Medical/Nursing Services", "医療・看護サービス"),
    ("Hospital/Nursing Management", "病院・介護運営"),
    ("Assisted Living Services", "介護施設"),
    ("Managed Health Care", "マネージドケア（医療保険）"),
    ("Service to the Health Industry", "ヘルスケア関連サービス"),
    ("Misc Health and Biotechnology Services", "医療・バイオ関連サービス"),
    ("Ophthalmic Goods", "眼科用品"),
    # --- 金融・不動産 ---
    ("Major Banks", "大手銀行"),
    ("Commercial Banks", "商業銀行"),
    ("Banks", "銀行"),
    ("Savings Institutions", "貯蓄金融機関"),
    ("Finance: Consumer Services", "消費者金融"),
    ("Finance Companies", "ファイナンス会社"),
    ("Finance/Investors Services", "金融・投資家サービス"),
    ("Diversified Financial Services", "総合金融サービス"),
    ("Investment Bankers/Brokers/Service", "投資銀行・証券"),
    ("Investment Managers", "資産運用"),
    ("Property-Casualty Insurers", "損害保険"),
    ("Life Insurance", "生命保険"),
    ("Specialty Insurers", "専門保険"),
    ("Trusts Except Educational Religious and Charitable", "信託"),
    ("Real Estate Investment Trusts", "REIT"),
    ("Real Estate", "不動産"),
    ("Building operators", "ビル運営"),
    ("Blank Checks", "SPAC（白紙小切手会社）"),
    # --- エネルギー・素材 ---
    ("Integrated oil Companies", "総合石油"),
    ("Oil & Gas Production", "石油・ガス生産"),
    ("Oil Refining/Marketing", "石油精製・販売"),
    ("Oil/Gas Transmission", "石油・ガス輸送"),
    ("Oilfield Services/Equipment", "油田サービス・機器"),
    ("Oil and Gas Field Machinery", "油田・ガス田機械"),
    ("Coal Mining", "石炭"),
    ("Power Generation", "発電"),
    ("Metal Mining", "金属鉱業"),
    ("Precious Metals", "貴金属"),
    ("Steel/Iron Ore", "鉄鋼・鉄鉱石"),
    ("Aluminum", "アルミ"),
    ("Other Metals and Minerals", "その他金属・鉱物"),
    ("Mining & Quarrying of Nonmetallic Minerals (No Fuels)", "非金属鉱業"),
    ("Major Chemicals", "大手化学"),
    ("Specialty Chemicals", "特殊化学"),
    ("Agricultural Chemicals", "農業化学"),
    ("Paints/Coatings", "塗料"),
    ("Plastic Products", "プラスチック製品"),
    ("Paper", "紙・パルプ"),
    ("Forest Products", "林産品"),
    ("Containers/Packaging", "容器・包装"),
    ("Metal Fabrications", "金属加工"),
    ("Textiles", "繊維"),
    # --- 公益・インフラ ---
    ("Electric Utilities: Central", "電力"),
    ("Natural Gas Distribution", "ガス供給"),
    ("Water Supply", "水道"),
    ("Environmental Services", "環境サービス"),
    ("Pollution Control Equipment", "公害防止機器"),
    ("Water Sewer Pipeline Comm & Power Line Construction", "水道・パイプライン・送電工事"),
    # --- 資本財・建設・運輸 ---
    ("Aerospace", "航空宇宙"),
    ("Military/Government/Technical", "防衛・政府・技術サービス"),
    ("Ordnance And Accessories", "兵器・関連品"),
    ("Industrial Machinery/Components", "産業機械・部品"),
    ("Industrial Specialties", "産業特殊品"),
    ("Electrical Products", "電気製品"),
    ("Fluid Controls", "流体制御機器"),
    ("Tools/Hardware", "工具・金物"),
    ("Construction/Ag Equipment/Trucks", "建機・農機・トラック"),
    ("Diversified Manufacture", "多角製造"),
    ("Miscellaneous manufacturing industries", "その他製造"),
    ("Engineering & Construction", "エンジニアリング・建設"),
    ("General Bldg Contractors - Nonresidential Bldgs", "非住宅建設"),
    ("Building Materials", "建材"),
    ("Building Products", "建築資材"),
    ("Homebuilding", "住宅建設"),
    ("Railroads", "鉄道"),
    ("Marine Transportation", "海運"),
    ("Air Freight/Delivery Services", "航空貨物・配送"),
    ("Trucking Freight/Courier Services", "トラック輸送・宅配"),
    ("Integrated Freight & Logistics", "総合物流"),
    ("Transportation Services", "運輸サービス"),
    ("Other Transportation", "その他運輸"),
    ("Rental/Leasing Companies", "レンタル・リース"),
    ("Misc Corporate Leasing Services", "法人向けリース"),
    ("Professional Services", "専門サービス"),
    ("Business Services", "ビジネスサービス"),
    ("Diversified Commercial Services", "総合商業サービス"),
    ("Office Equipment/Supplies/Services", "事務機器・用品"),
    ("Wholesale Distributors", "卸売"),
    ("Multi-Sector Companies", "複合企業"),
    ("Miscellaneous Multi-Sector Companies", "複合企業"),
    # --- 自動車 ---
    ("Auto Manufacturing", "自動車製造"),
    ("Motor Vehicles", "自動車"),
    ("Auto Parts:O.E.M.", "自動車部品"),
    ("Automotive Aftermarket", "自動車アフターマーケット"),
    ("Auto & Home Supply Stores", "自動車・住宅用品小売"),
    ("Retail-Auto Dealers and Gas Stations", "自動車販売・ガソリンスタンド"),
    # --- 消費・小売・メディア ---
    ("Restaurants", "外食"),
    ("Hotels/Resorts", "ホテル・リゾート"),
    ("Services-Misc. Amusement & Recreation", "娯楽・レジャー"),
    ("Other Consumer Services", "その他消費者サービス"),
    ("Educational Services", "教育"),
    ("Recreational Games/Products/Toys", "玩具・レジャー用品"),
    ("Recreational Products/Toys", "玩具・レジャー用品"),
    ("Consumer Electronics/Appliances", "家電"),
    ("Consumer Electronics/Video Chains", "家電・映像小売"),
    ("Consumer Specialties", "消費者向け特殊品"),
    ("Durable Goods", "耐久財"),
    ("Home Furnishings", "家具・インテリア"),
    ("Apparel", "アパレル"),
    ("Garments and Clothing", "衣料品"),
    ("Shoe Manufacturing", "靴製造"),
    ("Clothing/Shoe/Accessory Stores", "衣料・靴小売"),
    ("Department/Specialty Retail Stores", "百貨店・専門小売"),
    ("Other Specialty Stores", "その他専門小売"),
    ("Catalog/Specialty Distribution", "カタログ・専門流通"),
    ("RETAIL: Building Materials", "建材小売"),
    ("Retail-Drug Stores and Proprietary Stores", "ドラッグストア"),
    ("Food Chains", "食品小売チェーン"),
    ("Package Goods/Cosmetics", "日用品・化粧品"),
    ("Beverages (Production/Distribution)", "飲料"),
    ("Packaged Foods", "加工食品"),
    ("Specialty Foods", "特殊食品"),
    ("Meat/Poultry/Fish", "食肉・水産"),
    ("Farming/Seeds/Milling", "農業・種子・製粉"),
    ("Tobacco", "たばこ"),
    ("Advertising", "広告"),
    ("Broadcasting", "放送"),
    ("Television Services", "テレビサービス"),
    ("Cable & Other Pay Television Services", "ケーブル・有料放送"),
    ("Movies/Entertainment", "映画・エンタメ"),
    ("Publishing", "出版"),
    ("Books", "書籍"),
    ("Newspapers/Magazines", "新聞・雑誌"),
    ("Miscellaneous", "その他"),
]

SECTOR: list[tuple[str, str]] = [
    # 現行のNasdaqスクリーナー
    ("Technology", "テクノロジー"),
    ("Health Care", "ヘルスケア"),
    ("Finance", "金融"),
    ("Real Estate", "不動産"),
    ("Consumer Discretionary", "一般消費財"),
    ("Consumer Staples", "生活必需品"),
    ("Industrials", "資本財・産業"),
    ("Basic Materials", "素材"),
    ("Energy", "エネルギー"),
    ("Utilities", "公益"),
    ("Telecommunications", "通信"),
    ("Miscellaneous", "その他"),
    # 旧分類
    ("Consumer Services", "消費者サービス"),
    ("Public Utilities", "公益"),
    ("Capital Goods", "資本財"),
    ("Basic Industries", "素材"),
    ("Transportation", "運輸"),
    ("Consumer Non-Durables", "消費財（非耐久）"),
    ("Consumer Durables", "消費財（耐久）"),
]


def _key(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", (text or "").lower())


_IND = {_key(en): ja for en, ja in INDUSTRY}
_SEC = {_key(en): ja for en, ja in SECTOR}


def industry_ja(name: str) -> str | None:
    """英語の業種名を日本語にする。一覧にないときは None。空・n/a は空文字。"""
    k = _key(name)
    if k in ("", "na"):
        return ""
    return _IND.get(k)


def sector_ja(name: str) -> str | None:
    k = _key(name)
    if k in ("", "na"):
        return ""
    return _SEC.get(k)
