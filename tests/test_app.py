from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parent.parent / "streamlit_app.py")


def run():
    at = AppTest.from_file(APP, default_timeout=120).run()
    assert not at.exception
    return at


def test_boot_with_sample():
    at = run()
    assert len(at.metric) >= 4 and at.metric[0].value == "2,000"
    assert len(at.tabs) == 8


def test_topic_slider_and_ai_without_key():
    at = run()
    at.slider[0].set_value(4).run()
    assert not at.exception
    btn = [b for b in at.button if b.key == "sum0"][0]
    btn.click().run()
    assert any("No API key" in w.value for w in at.warning)


def test_search_tab():
    at = run()
    at.text_input[0].set_value("battery").run()
    assert not at.exception
    assert any("matching reviews" in m.value for m in at.markdown)


def test_new_tabs_present():
    at = run()
    assert len(at.tabs) == 8
