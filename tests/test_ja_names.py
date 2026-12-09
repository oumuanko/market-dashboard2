"""業種・セクターの日本語対応表のテスト。"""
from __future__ import annotations

import re
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import ja_names as J  # noqa: E402

# Nasdaqスクリーナーで確認できた業種名（2026年に取得した一覧）。これが全部日本語になること
SEEN = """Computer Software: Programming Data Processing; Semiconductors; Computer Software: Prepackaged Software; Biotechnology: Pharmaceutical Preparations; Computer Manufacturing; Major Banks; Catalog/Specialty Distribution; Business Services; Auto Manufacturing; Commercial Banks; Integrated oil Companies; Industrial Machinery/Components; Department/Specialty Retail Stores; Real Estate Investment Trusts; Oil & Gas Production; Investment Bankers/Brokers/Service; Beverages (Production/Distribution); Electric Utilities: Central; Biotechnology: Biological Products (No Diagnostic Substances); Telecommunications Equipment; Package Goods/Cosmetics; Property-Casualty Insurers; Finance: Consumer Services; Medical Specialities; Electronic Components; Computer Communications Equipment; EDP Services; Natural Gas Distribution; RETAIL: Building Materials; Consumer Electronics/Appliances; Aerospace; Medical/Dental Instruments; Precious Metals; Investment Managers; Restaurants; Medicinal Chemicals and Botanical Products; Railroads; Computer peripheral equipment; Power Generation; Military/Government/Technical; Services-Misc. Amusement & Recreation; Specialty Insurers; Metal Mining; Radio And Television Broadcasting And Communications Equipment; Cable & Other Pay Television Services; Hotels/Resorts; Life Insurance; Diversified Commercial Services; Metal Fabrications; Electrical Products; Major Chemicals; Savings Institutions; Industrial Specialties; Construction/Ag Equipment/Trucks; Packaged Foods; Marine Transportation; Air Freight/Delivery Services; Steel/Iron Ore; Consumer Electronics/Video Chains; Other Pharmaceuticals; Clothing/Shoe/Accessory Stores; Environmental Services; Trucking Freight/Courier Services; Coal Mining; Retail-Auto Dealers and Gas Stations; Transportation Services; Biotechnology: Laboratory Analytical Instruments; Oil/Gas Transmission; Hospital/Nursing Management; Broadcasting; Real Estate; Homebuilding; Engineering & Construction; Building operators; Containers/Packaging; Mining & Quarrying of Nonmetallic Minerals (No Fuels); Biotechnology: Electromedical & Electrotherapeutic Apparatus; Auto & Home Supply Stores; Garments and Clothing; Building Materials; Biotechnology: Commercial Physical & Biological Resarch; Oilfield Services/Equipment; Retail-Drug Stores and Proprietary Stores; Other Specialty Stores; Auto Parts:O.E.M.; Oil and Gas Field Machinery; Shoe Manufacturing; Other Consumer Services; Apparel; Retail: Computer Software & Peripheral Equipment; Fluid Controls; Biotechnology: In Vitro & In Vivo Diagnostic Substances; Water Supply; Professional Services; Medical Electronics; Office Equipment/Supplies/Services; Food Chains; Agricultural Chemicals; Ophthalmic Goods; Farming/Seeds/Milling; Meat/Poultry/Fish; Publishing; Specialty Foods; Medical/Nursing Services; Home Furnishings; Integrated Freight & Logistics; Paints/Coatings; Miscellaneous; Plastic Products; Newspapers/Magazines; Diversified Financial Services; Wholesale Distributors; Finance/Investors Services; Other Metals and Minerals; Advertising; Rental/Leasing Companies; Recreational Games/Products/Toys; Ordnance And Accessories; Paper; Misc Health and Biotechnology Services; Water Sewer Pipeline Comm & Power Line Construction; Forest Products; Misc Corporate Leasing Services; Miscellaneous manufacturing industries; Pollution Control Equipment; Trusts Except Educational Religious and Charitable; Finance Companies; Automotive Aftermarket; Specialty Chemicals; Precision Instruments; Books; Movies/Entertainment; Banks; Multi-Sector Companies; Electronics Distribution; Aluminum; Consumer Specialties; Building Products; Tools/Hardware; Motor Vehicles; Durable Goods; Oil Refining/Marketing; General Bldg Contractors - Nonresidential Bldgs; Professional and commerical equipment; Textiles; Tobacco; Blank Checks; Pharmaceuticals and Biotechnology; Managed Health Care; Major Pharmaceuticals; Other Transportation; Television Services; Recreational Products/Toys; Internet and Information Services; Service to the Health Industry; EDP Peripherals; Educational Services; Security Systems Services; Diversified Manufacture; Diversified Electronic Products; Assisted Living Services; Computer Software: Programming, Data Processing; Miscellaneous Multi-Sector Companies; Specialty Foods"""
SEEN_SECTORS = "Finance, Consumer Services, Technology, Public Utilities, Capital Goods, Basic Industries, Health Care, Energy, Transportation, Consumer Non-Durables, Consumer Durables, Miscellaneous, Technology, Health Care, Finance, Real Estate, Consumer Discretionary, Consumer Staples, Industrials, Basic Materials, Utilities, Telecommunications"


class Mapping(unittest.TestCase):
    def test_every_seen_industry_has_a_japanese_name(self):
        names = [x.strip() for x in SEEN.split(";") if x.strip()]
        self.assertGreater(len(names), 140)
        missing = [n for n in names if J.industry_ja(n) is None]
        self.assertEqual(missing, [])

    def test_every_seen_sector_has_a_japanese_name(self):
        missing = [n for n in (x.strip() for x in SEEN_SECTORS.split(",")) if J.sector_ja(n) is None]
        self.assertEqual(missing, [])

    def test_output_is_japanese_not_english(self):
        for en, ja in J.INDUSTRY + J.SECTOR:
            self.assertTrue(ja, en)
            if ja != "REIT" and not ja.startswith("SPAC"):
                self.assertTrue(re.search(r"[぀-ヿ一-鿿]", ja), f"{en} → {ja}")

    def test_no_accidental_merging_of_distinct_industries(self):
        """同じ日本語名になる英語名は、同じ業種の表記ゆれとして意図したものだけ。"""
        groups = {}
        for en, ja in J.INDUSTRY:
            groups.setdefault(ja, set()).add(J._key(en))
        multi = {ja: ks for ja, ks in groups.items() if len(ks) > 1}
        allowed = {
            "バイオ（受託研究）",  # Resarch の誤記と正しい綴り
            "業務用機器",  # commerical の誤記と正しい綴り
            "複合企業",
            "玩具・レジャー用品",
        }
        self.assertEqual(set(multi), allowed)

    def test_matching_ignores_case_and_punctuation(self):
        self.assertEqual(J.industry_ja("computer software: programming, data processing"), J.industry_ja("Computer Software: Programming Data Processing"))
        self.assertEqual(J.industry_ja("  SEMICONDUCTORS "), "半導体")

    def test_empty_and_na_are_empty_and_unknown_is_none(self):
        self.assertEqual(J.industry_ja(""), "")
        self.assertEqual(J.industry_ja("n/a"), "")
        self.assertEqual(J.sector_ja("N/A"), "")
        self.assertIsNone(J.industry_ja("Something New"))
        self.assertIsNone(J.sector_ja("Something New"))


if __name__ == "__main__":
    unittest.main()
