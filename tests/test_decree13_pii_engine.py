"""Unit tests for Nghị định 13/2023/NĐ-CP PII masking and span offset matching."""

import base64
import io
import unittest
from unittest.mock import patch
from PIL import Image
import pytesseract
from gateway.app.core.presidio_engine import presidio_engine


class TestDecree13PIIEngine(unittest.TestCase):
    def test_basic_personal_data_masking(self) -> None:
        """Test Điều 2 Khoản 3 NĐ 13/2023/NĐ-CP basic personal data masking."""
        prompt = (
            "Khách hàng có CCCD 079123456789, Hộ chiếu B1234567, "
            "GPLX: 079095001234, MST: 0312345678, BHXH: 7912345678, "
            "BHYT: DN4797931234567, Biển số: 29A-888.88, SĐT: 0912345678, "
            "Email: test@company.com, IP: 192.168.1.1, MAC: 00:1A:2B:3C:4D:5E."
        )
        masked, mapping, count = presidio_engine.mask_text(prompt)

        self.assertEqual(count, 11)
        self.assertIn("<CITIZEN_ID_1>", masked)
        self.assertIn("<PASSPORT_VN_1>", masked)
        self.assertIn("<DRIVER_LICENSE_1>", masked)
        self.assertIn("<TAX_ID_1>", masked)
        self.assertIn("<SOCIAL_SECURITY_ID_1>", masked)
        self.assertIn("<HEALTH_INSURANCE_ID_1>", masked)
        self.assertIn("<LICENSE_PLATE_1>", masked)
        self.assertIn("<PHONE_NUMBER_1>", masked)
        self.assertIn("<EMAIL_1>", masked)
        self.assertIn("<IP_ADDRESS_1>", masked)
        self.assertIn("<MAC_ADDRESS_1>", masked)
        self.assertEqual(presidio_engine.unmask_text(masked, mapping), prompt)

    def test_sensitive_personal_data_masking(self) -> None:
        """Test Điều 2 Khoản 4 NĐ 13/2023/NĐ-CP sensitive personal data masking."""
        prompt = (
            "Giao dịch thẻ 4111222233334444, STK: 1903456789012, "
            "CVV: 888, OTP: 123456, Vị trí GPS: 10.762622, 106.660172, "
            "Bệnh án: BA-987654."
        )
        masked, mapping, _ = presidio_engine.mask_text(prompt)

        self.assertIn("<CREDIT_CARD_1>", masked)
        self.assertIn("<BANK_ACCOUNT_1>", masked)
        self.assertIn("<CVV_CVC_1>", masked)
        self.assertIn("<OTP_PIN_1>", masked)
        self.assertIn("<GPS_LOCATION_1>", masked)
        self.assertIn("<MEDICAL_RECORD_ID_1>", masked)
        self.assertEqual(presidio_engine.unmask_text(masked, mapping), prompt)

    def test_no_substring_collision(self) -> None:
        """Check that a 12-digit CCCD is not split by the 6-digit OTP pattern."""
        prompt = "CCCD 079123456789 với số tiền 5000000 VND và OTP: 654321"
        masked, mapping, _ = presidio_engine.mask_text(prompt)

        self.assertIn("<CITIZEN_ID_1>", masked)
        self.assertIn("<OTP_PIN_1>", masked)
        self.assertEqual(mapping["<CITIZEN_ID_1>"], "079123456789")
        self.assertEqual(mapping["<OTP_PIN_1>"], "654321")

    def test_shared_entity_counters_prevent_multi_turn_collision(self) -> None:
        """Verify shared entity_counters assigns unique indices across multiple mask_text calls."""
        counters: dict[str, int] = {}
        merged_mapping: dict[str, str] = {}

        masked_turn1, map_turn1, _ = presidio_engine.mask_text(
            "CCCD người gửi 079111111111", entity_counters=counters
        )
        merged_mapping.update(map_turn1)

        masked_turn2, map_turn2, _ = presidio_engine.mask_text(
            "CCCD người nhận 079222222222", entity_counters=counters
        )
        merged_mapping.update(map_turn2)

        self.assertIn("<CITIZEN_ID_1>", masked_turn1)
        self.assertIn("<CITIZEN_ID_2>", masked_turn2)
        self.assertEqual(merged_mapping["<CITIZEN_ID_1>"], "079111111111")
        self.assertEqual(merged_mapping["<CITIZEN_ID_2>"], "079222222222")
        self.assertEqual(
            presidio_engine.unmask_text("Gửi <CITIZEN_ID_1> tới <CITIZEN_ID_2>", merged_mapping),
            "Gửi 079111111111 tới 079222222222",
        )

    def test_c5_regex_edge_cases_and_no_currency_false_positives(self) -> None:
        """Verify +84, 11-digit landlines, negative GPS, entity priorities, and currency non-masking."""
        phones_masked, phones_map, _ = presidio_engine.mask_text(
            "SDT: +84912345678 va 02838234567 va +842439123456"
        )
        self.assertEqual(phones_masked, "SDT: <PHONE_NUMBER_1> va <PHONE_NUMBER_2> va <PHONE_NUMBER_3>")
        self.assertEqual(phones_map["<PHONE_NUMBER_1>"], "+84912345678")
        self.assertEqual(phones_map["<PHONE_NUMBER_2>"], "02838234567")
        self.assertEqual(phones_map["<PHONE_NUMBER_3>"], "+842439123456")

        gps_masked, gps_map, _ = presidio_engine.mask_text("GPS: -33.8688, 151.2093")
        self.assertEqual(gps_masked, "GPS: <GPS_LOCATION_1>")
        self.assertEqual(gps_map["<GPS_LOCATION_1>"], "-33.8688, 151.2093")

        prio_masked, _, _ = presidio_engine.mask_text(
            "GPLX: 079095001234, STK: 1903456789012, MST: 0312345678-001"
        )
        self.assertEqual(prio_masked, "GPLX: <DRIVER_LICENSE_1>, STK: <BANK_ACCOUNT_1>, MST: <TAX_ID_1>")

        safe_text = "Chuyen 100000000 VND cho ba 5000000"
        unchanged, empty_map, cnt = presidio_engine.mask_text(safe_text)
        self.assertEqual(unchanged, safe_text)
        self.assertEqual(empty_map, {})
        self.assertEqual(cnt, 0)

        mixed_masked, mixed_map, _ = presidio_engine.mask_text(
            "CCCD 079123456789 đầu tháng và Bệnh án: BA-987654."
        )
        self.assertIn("<CITIZEN_ID_1>", mixed_masked)
        self.assertIn("<MEDICAL_RECORD_ID_1>", mixed_masked)
        self.assertEqual(mixed_map["<MEDICAL_RECORD_ID_1>"], "BA-987654")

    def _build_b64_image(self) -> str:
        img = Image.new("RGB", (200, 80), color=(255, 255, 255))
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return f"data:image/png;base64,{base64.b64encode(buf.getvalue()).decode('utf-8')}"

    def test_ocr_blackout_matches_all_decree13_entities_and_falls_back_eng(self) -> None:
        """Verify OCR blackout matches Email/GPS entities and falls back to lang='eng' when 'vie' is missing."""
        raw_img = self._build_b64_image()
        eng_ocr = {
            "text": ["Email:", "user@bank.vn", "GPS:", "10.7626,", "106.6601"],
            "left": [10, 50, 10, 45, 100],
            "top": [10, 10, 35, 35, 35],
            "width": [35, 80, 30, 50, 55],
            "height": [12, 12, 12, 12, 12],
            "block_num": [1, 1, 1, 1, 1],
            "par_num": [1, 1, 1, 1, 1],
            "line_num": [1, 1, 2, 2, 2],
        }
        calls = []

        def fake_image_to_data(*args, **kwargs):
            calls.append(kwargs.get("lang"))
            if kwargs.get("lang") == "vie+eng":
                raise pytesseract.TesseractError(1, "Error opening data file vie.traineddata")
            return eng_ocr

        with patch("gateway.app.core.presidio_engine.pytesseract.image_to_data", side_effect=fake_image_to_data):
            redacted_b64, masked_text, ocr_map, count = presidio_engine.process_multimodal_ocr(raw_img)

        self.assertEqual(calls, ["vie+eng", "eng"])
        self.assertGreaterEqual(count, 2)
        self.assertTrue(redacted_b64.startswith("data:image/png;base64,"))
        self.assertNotEqual(redacted_b64.split(",", 1)[1], raw_img.split(",", 1)[1])
        self.assertIn("<OCR_EMAIL_1>", masked_text)
        self.assertIn("<OCR_GPS_LOCATION_1>", masked_text)
        self.assertEqual(ocr_map["<OCR_EMAIL_1>"], "user@bank.vn")

    def test_ocr_error_fails_closed_without_returning_raw_image(self) -> None:
        """Verify OCR failures fail closed and never return the unredacted original base64 image."""
        raw_img = self._build_b64_image()
        with patch(
            "gateway.app.core.presidio_engine.pytesseract.image_to_data",
            side_effect=RuntimeError("tesseract crashed"),
        ):
            redacted_b64, masked_text, ocr_map, count = presidio_engine.process_multimodal_ocr(raw_img)

        self.assertEqual(redacted_b64, "")
        self.assertEqual(masked_text, "")
        self.assertEqual(ocr_map, {})
        self.assertEqual(count, 0)
