"""Headless Streamlit AppTest coverage for the single-page prototype."""

import sys
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from streamlit.testing.v1 import AppTest  # noqa: E402


APP_PATH = PROJECT_ROOT / "src" / "app.py"


def make_app():
    return AppTest.from_file(str(APP_PATH), default_timeout=45).run()


class StreamlitAppTests(unittest.TestCase):
    def test_home_is_single_page_with_restricted_options(self):
        app = make_app()
        self.assertFalse(app.exception)
        self.assertEqual(app.selectbox(key="country").value, "Eritrea")
        self.assertEqual(app.selectbox(key="crop").value, "Maize")
        self.assertEqual(app.selectbox(key="year").value, 2009)
        self.assertEqual(len(app.selectbox(key="country").options), 100)
        self.assertNotIn("Sudan", app.selectbox(key="country").options)
        self.assertEqual(len(app.selectbox(key="crop").options), 10)
        self.assertEqual(len(app.selectbox(key="year").options), 21)
        self.assertNotIn(2003, app.selectbox(key="year").options)
        self.assertNotIn(2012, app.selectbox(key="year").options)
        self.assertEqual(len(app.metric), 0)
        self.assertEqual(len(app.error), 0)

    def test_normal_submit_renders_probability_cluster_and_rule(self):
        app = make_app()
        app.form_submit_button[0].click().run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.metric), 3)
        self.assertEqual(app.metric[0].value, "99.6%")
        self.assertEqual(app.metric[1].value, "0.68")
        self.assertEqual(app.metric[2].value, "低产风险相对较高")
        self.assertEqual(len(app.success), 1)
        self.assertEqual(len(app.warning), 0)
        self.assertEqual(len(app.error), 0)
        markdown = "\n".join(item.value for item in app.markdown)
        self.assertIn("少药偏暖·低产组", markdown)
        self.assertIn("不是因果关系", markdown)
        self.assertEqual(len(app.dataframe), 1)
        self.assertIn("R09", app.dataframe[0].value.to_string())

    def test_extreme_submit_shows_extrapolation_warning_and_still_results(self):
        app = make_app()
        app.number_input(key="rainfall").set_value(5000.0)
        app.number_input(key="pesticides").set_value(500000.0)
        app.number_input(key="avg_temp").set_value(35.0)
        app.selectbox(key="country").set_value("Brazil")
        app.selectbox(key="crop").set_value("Cassava")
        app.selectbox(key="year").set_value(2011)
        app.form_submit_button[0].click().run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.warning), 1)
        self.assertIn("3 项", app.warning[0].value)
        self.assertEqual(len(app.metric), 3)
        self.assertEqual(app.metric[0].value, "3.5%")
        self.assertEqual(app.metric[2].value, "未识别为低产风险")
        self.assertEqual(len(app.error), 0)
        self.assertIn("R13", app.dataframe[0].value.to_string())
        markdown = "\n".join(item.value for item in app.markdown)
        self.assertIn("高温多雨·中产组", markdown)

    def test_negative_rainfall_is_rejected_without_partial_result(self):
        app = make_app()
        app.number_input(key="rainfall").set_value(-1.0)
        app.form_submit_button[0].click().run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.error), 1)
        self.assertIn("NEGATIVE_VALUE_NOT_ALLOWED", app.error[0].value)
        self.assertEqual(len(app.metric), 0)
        self.assertEqual(len(app.dataframe), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
