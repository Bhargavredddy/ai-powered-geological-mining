"""Automated unit and live HTTP integration tests for the CMPDI/CIL AI Reporting Solution."""

import io
import socket
import threading
import time
import unittest

from unittest.mock import patch

import requests
import uvicorn

from backend.domain_logic import (
    calculate_fixed_carbon,
    classify_coal_grade,
    estimate_unfc_tonnage_mt,
    evaluate_dgms_safety_rules,
    mazumdar_gcv_estimate,
)
from backend.llm_client import resolve_api_key_and_provider
from backend.main import ML_ENGINE, app


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class TestDomainLogic(unittest.TestCase):
    def test_coal_grading_bands(self):
        self.assertEqual(classify_coal_grade(7150)["grade"], "G1")
        self.assertEqual(classify_coal_grade(5300)["grade"], "G7")
        self.assertEqual(classify_coal_grade(4100)["grade"], "G11")
        self.assertEqual(classify_coal_grade(1900)["grade"], "Ungraded")

    def test_proximate_and_mazumdar(self):
        fc = calculate_fixed_carbon(4.0, 26.0, 28.0)
        self.assertEqual(fc, 42.0)
        gcv = mazumdar_gcv_estimate(4.0, 26.0)
        self.assertGreater(gcv, 5000.0)
        self.assertLess(gcv, 6000.0)

    def test_unfc_tonnage(self):
        mt = estimate_unfc_tonnage_mt(area_sq_km=2.0, avg_thickness_m=10.0, avg_ash_pct=30.0)
        self.assertGreater(mt, 25.0)
        self.assertLess(mt, 35.0)

    def test_dgms_rules(self):
        danger = evaluate_dgms_safety_rules(
            rmr_score=28.0, methane_pct=1.4, co_ppm=55.0, water_seepage_lpm=900.0, slope_angle_deg=55.0
        )
        self.assertFalse(danger["compliant"])
        self.assertGreaterEqual(len(danger["alerts"]), 4)

    def test_llm_provider_detection_and_mocked_call(self):
        self.assertEqual(resolve_api_key_and_provider("AIzaSampleKey"), ("AIzaSampleKey", "gemini"))
        self.assertEqual(resolve_api_key_and_provider("gsk_SampleKey"), ("gsk_SampleKey", "groq"))
        self.assertEqual(resolve_api_key_and_provider("sk-SampleKey"), ("sk-SampleKey", "openai"))

        with patch("backend.ml_engine.call_llm", return_value=("Adapted API answer for SECL", "Gemini (gemini-2.5-flash) + Adaptive CSV RAG")):
            res = ML_ENGINE.answer_copilot_query("How safe is SECL right now?", llm_api_key="AIzaTest")
            self.assertEqual(res["answer"], "Adapted API answer for SECL")
            self.assertIn("Gemini", res["mode"])


class TestLiveHTTPAPI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.port = _find_free_port()
        cls.base_url = f"http://127.0.0.1:{cls.port}"
        config = uvicorn.Config(app, host="127.0.0.1", port=cls.port, log_level="warning")
        cls.server = uvicorn.Server(config)
        cls.thread = threading.Thread(target=cls.server.run, daemon=True)
        cls.thread.start()

        for _ in range(40):
            try:
                r = requests.get(f"{cls.base_url}/api/health", timeout=1)
                if r.status_code == 200:
                    break
            except Exception:
                time.sleep(0.15)

    @classmethod
    def tearDownClass(cls):
        cls.server.should_exit = True
        cls.thread.join(timeout=3)

    def test_frontend_and_overview(self):
        home = requests.get(f"{self.base_url}/", timeout=5)
        self.assertEqual(home.status_code, 200)
        self.assertIn("CMPDI &amp; CIL AI Reporting Platform", home.text)

        r = requests.get(f"{self.base_url}/api/health", timeout=5)
        self.assertEqual(r.status_code, 200)
        data = r.json()
        self.assertEqual(data["status"], "ok")
        self.assertGreater(data["datasets_loaded"]["boreholes"], 100)

        ov = requests.get(f"{self.base_url}/api/overview?subsidiary=SECL", timeout=5)
        self.assertEqual(ov.status_code, 200)
        self.assertEqual(ov.json()["selected_subsidiary"], "SECL")

    def test_ml_predictions(self):
        gcv_resp = requests.post(
            f"{self.base_url}/api/predict/gcv",
            json={
                "moisture_pct": 3.5,
                "ash_pct": 24.0,
                "volatile_matter_pct": 26.0,
                "depth_m": 150.0,
                "seam_thickness_m": 6.0,
            },
            timeout=5,
        )
        self.assertEqual(gcv_resp.status_code, 200)
        self.assertIn("coal_grade", gcv_resp.json())

        sf_resp = requests.post(
            f"{self.base_url}/api/predict/safety",
            json={
                "rmr_score": 32.0,
                "methane_pct": 1.35,
                "co_ppm": 35.0,
                "depth_m": 320.0,
                "water_seepage_lpm": 400.0,
                "slope_angle_deg": 45.0,
            },
            timeout=5,
        )
        self.assertEqual(sf_resp.status_code, 200)
        self.assertFalse(sf_resp.json()["dgms_compliant"])

        fc_resp = requests.post(
            f"{self.base_url}/api/predict/forecast",
            json={"subsidiary": "MCL", "quarters_ahead": 3},
            timeout=5,
        )
        self.assertEqual(fc_resp.status_code, 200)
        self.assertEqual(len(fc_resp.json()["forecasts"]), 3)

    def test_copilot_and_report_exports(self):
        cop_safety = requests.post(
            f"{self.base_url}/api/copilot/query",
            json={"question": "What is CMR 2017 methane threshold?"},
            timeout=5,
        )
        self.assertEqual(cop_safety.status_code, 200)
        self.assertIn("1.25%", cop_safety.json()["answer"])

        cop_cmp = requests.post(
            f"{self.base_url}/api/copilot/query",
            json={"question": "Compare SECL and BCCL borehole GCV and ash"},
            timeout=5,
        )
        self.assertEqual(cop_cmp.status_code, 200)
        self.assertIn("Comparison (BCCL vs SECL)", cop_cmp.json()["answer"])

        cop_rank = requests.post(
            f"{self.base_url}/api/copilot/query",
            json={"question": "Which subsidiary has the highest coal production?"},
            timeout=5,
        )
        self.assertEqual(cop_rank.status_code, 200)
        self.assertIn("Highest Coal Production Ranking", cop_rank.json()["answer"])
        self.assertNotEqual(cop_cmp.json()["answer"], cop_rank.json()["answer"])

        cop_miss = requests.post(
            f"{self.base_url}/api/copilot/query",
            json={"question": "xyzzyqwerty999"},
            timeout=5,
        )
        self.assertEqual(cop_miss.status_code, 200)
        self.assertIn("No exact match", cop_miss.json()["answer"])

        cop_nl_safe = requests.post(
            f"{self.base_url}/api/copilot/query",
            json={"question": "Is BCCL safe?"},
            timeout=5,
        )
        self.assertEqual(cop_nl_safe.status_code, 200)
        self.assertIn("Safety Status", cop_nl_safe.json()["answer"])

        cop_nl_count = requests.post(
            f"{self.base_url}/api/copilot/query",
            json={"question": "How many critical alerts in SECL?"},
            timeout=5,
        )
        self.assertEqual(cop_nl_count.status_code, 200)
        self.assertIn("Critical", cop_nl_count.json()["answer"])

        for rtype in ("geological", "operations", "safety", "environmental"):
            rep = requests.post(
                f"{self.base_url}/api/reports/generate",
                json={"report_type": rtype, "subsidiary": "ALL", "include_ai_forecast": True},
                timeout=10,
            )
            self.assertEqual(rep.status_code, 200)
            rep_id = rep.json()["report_id"]

            docx_dl = requests.get(f"{self.base_url}/api/reports/{rep_id}/download/docx", timeout=10)
            self.assertEqual(docx_dl.status_code, 200)
            self.assertGreater(len(docx_dl.content), 5000)

            xlsx_dl = requests.get(f"{self.base_url}/api/reports/{rep_id}/download/xlsx", timeout=10)
            self.assertEqual(xlsx_dl.status_code, 200)
            self.assertGreater(len(xlsx_dl.content), 3000)

    def test_csv_upload_and_retrain(self):
        csv_text = (
            "borehole_id,subsidiary,moisture_pct,ash_pct,volatile_matter_pct\n"
            "BH-TEST-1,BCCL,2.1,19.5,24.0\n"
            "BH-TEST-2,SECL,5.2,33.0,27.0\n"
            "BH-TEST-3,MCL,6.1,36.5,28.0\n"
            "BH-TEST-4,ECL,2.8,21.0,25.5\n"
            "BH-TEST-5,CCL,4.4,28.5,26.0\n"
            "BH-TEST-6,NCL,5.5,31.0,27.2\n"
            "BH-TEST-7,WCL,4.9,29.0,26.5\n"
            "BH-TEST-8,CMPDI,3.9,25.0,25.8\n"
            "BH-TEST-9,BCCL,2.0,18.0,23.5\n"
            "BH-TEST-10,SECL,6.0,38.0,28.5\n"
        )
        files = {"file": ("test_bh.csv", io.BytesIO(csv_text.encode("utf-8")), "text/csv")}
        res = requests.post(
            f"{self.base_url}/api/datasets/upload",
            data={"dataset_type": "boreholes"},
            files=files,
            timeout=10,
        )
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.json()["rows"], 10)

        reset_res = requests.post(f"{self.base_url}/api/datasets/reset", timeout=10)
        self.assertEqual(reset_res.status_code, 200)
        self.assertGreater(reset_res.json()["datasets_loaded"]["boreholes"], 100)

    def test_flexible_arbitrary_csv_adaptation(self):
        # Missing all 5 canonical column names + small row count + custom columns
        weird_csv = (
            "Company,District,Ash%,Moisture%,Sulfur_Pct,CustomNote\n"
            "BCCL,Dhanbad,21.5%,2.4%,0.85,Good coking seam\n"
            "SECL,Korba,34.0%,5.8%,1.45,Thick thermal seam\n"
        )
        files = {"file": ("custom.csv", io.BytesIO(weird_csv.encode("utf-8")), "text/csv")}
        res = requests.post(
            f"{self.base_url}/api/datasets/upload",
            data={"dataset_type": "boreholes"},
            files=files,
            timeout=10,
        )
        self.assertEqual(res.status_code, 200)
        payload = res.json()
        self.assertEqual(payload["rows"], 2)
        self.assertIn("Company", payload["adaptation"]["mapped_columns"])
        self.assertIn("gcv_kcal_kg", payload["adaptation"]["derived_columns"])
        self.assertIn("borehole_id", payload["adaptation"]["defaulted_columns"])
        uploaded_ctx = payload["uploaded_context"]

        ds = requests.get(f"{self.base_url}/api/datasets/boreholes", timeout=5).json()
        self.assertIn("CustomNote", ds["columns"])

        # Verify Copilot adapts dynamically to the uploaded CSV's custom columns & row values
        q_sum = requests.post(
            f"{self.base_url}/api/copilot/query",
            json={"question": "Summarize the uploaded CSV"},
            timeout=5,
        ).json()
        self.assertIn("custom.csv", q_sum["answer"])
        self.assertIn("Sulfur_Pct", q_sum["answer"])

        q_col = requests.post(
            f"{self.base_url}/api/copilot/query",
            json={"question": "What is the average Sulfur_Pct?"},
            timeout=5,
        ).json()
        self.assertIn("1.15", q_col["answer"])

        q_row = requests.post(
            f"{self.base_url}/api/copilot/query",
            json={"question": "Tell me about Dhanbad"},
            timeout=5,
        ).json()
        self.assertIn("Good coking seam", q_row["answer"])

        # Reset backend datasets, then verify stateless uploaded_context still answers from custom CSV
        requests.post(f"{self.base_url}/api/datasets/reset", timeout=10)
        q_stateless = requests.post(
            f"{self.base_url}/api/copilot/query",
            json={"question": "Tell me about Dhanbad", "uploaded_context": uploaded_ctx},
            timeout=5,
        ).json()
        self.assertIn("Good coking seam", q_stateless["answer"])


if __name__ == "__main__":
    unittest.main()
