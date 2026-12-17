"""
tests/test_cli.py

The `limnex-detector` command: argument parsing, the plain-text and JSON output of
`check`, the error messages when the model files are not there, and `download` and
`serve` wiring. `check` runs end to end on the tiny bundle of conftest.py.

Run with: pytest tests/test_cli.py
"""

import json

import pytest

from limnex_detector import cli
from limnex_detector.model_files import MODEL_VERSION

from conftest import PLAIN, RISKY


def test_the_parser_knows_the_three_commands():
    parser = cli.build_parser()
    args = parser.parse_args(["check", "example-bank-login.test/verify", "--explain", "--json"])
    assert (args.command, args.url, args.explain, args.json) == ("check", "example-bank-login.test/verify", True, True)
    args = parser.parse_args(["serve"])
    assert (args.host, args.port) == ("127.0.0.1", 8000)
    args = parser.parse_args(["serve", "--host", "0.0.0.0", "--port", "9000"])
    assert (args.host, args.port) == ("0.0.0.0", 9000)
    args = parser.parse_args(["download", "--force", "--revision", "abc"])
    assert (args.force, args.revision) == (True, "abc")
    with pytest.raises(SystemExit):
        parser.parse_args([])


def test_version(capsys):
    with pytest.raises(SystemExit) as exc:
        cli.main(["--version"])
    assert exc.value.code == 0
    assert MODEL_VERSION in capsys.readouterr().out


# --------------------------------------------------------------------------- #
# format_result                                                               #
# --------------------------------------------------------------------------- #

def _scored(**over):
    data = {"status": "scored", "url_input": "example-bank-login.test/verify", "probability": 0.91,
            "decision": True, "decision_source": "model", "level": "red", "scheme_assumed": True,
            "reasons": [{"title": "Login words", "detail": "The link asks you to log in.",
                         "direction": "toward_phishing"},
                        {"title": "Short link", "detail": "The link is short.",
                         "direction": "toward_legitimate"}],
            "member_contributions": [{"member": "cnn", "contribution": 0.12},
                                     {"member": "rf", "contribution": -0.03}]}
    data.update(over)
    return data


def test_a_red_result_reads_plainly():
    text = "\n".join(cli.format_result(_scored()))
    assert "Likely phishing" in text and "Risk level:   red" in text and "0.9100" in text
    assert "https:// was assumed" in text
    assert "Reasons" not in text                     # only with --explain


@pytest.mark.parametrize("level, words", [("amber", "Suspicious, be careful"),
                                          ("none", "No warning signs found")])
def test_amber_and_none(level, words):
    assert words in "\n".join(cli.format_result(_scored(level=level, scheme_assumed=False)))


def test_explain_lists_reasons_and_each_models_share():
    lines = cli.format_result(_scored(), explain=True)
    assert "  + Login words: The link asks you to log in." in lines
    assert "  - Short link: The link is short." in lines
    text = "\n".join(lines)
    assert "Character CNN" in text and "+0.120" in text and "Random forest" in text and "-0.030" in text


def test_an_allow_listed_result_has_no_probability():
    text = "\n".join(cli.format_result(_scored(probability=None, decision=False,
                                               decision_source="allowlist", level="none")))
    assert "not computed (decided by the allowlist policy)" in text


def test_an_invalid_link_says_why():
    lines = cli.format_result({"status": "invalid", "url_input": "not a link", "detail": "no host"})
    assert lines[1] == "Verdict:      not checked (invalid)" and lines[2].endswith("no host")


# --------------------------------------------------------------------------- #
# commands                                                                    #
# --------------------------------------------------------------------------- #

def test_check_without_model_files_explains_what_to_do(packaged_tiny, model_cache, capsys):
    assert cli.main(["check", RISKY[0]]) == cli.EXIT_FAILED
    assert "limnex-detector download" in capsys.readouterr().err


def test_download_then_check(packaged_tiny, model_cache, fake_hub, capsys):
    assert cli.main(["download"]) == cli.EXIT_OK
    assert "verified" in capsys.readouterr().out

    assert cli.main(["check", RISKY[0], "--explain"]) == cli.EXIT_OK
    out = capsys.readouterr().out
    assert out.startswith("Link:") and "Verdict:" in out and "Probability:" in out and "Reasons" in out

    assert cli.main(["check", PLAIN[0], "--json"]) == cli.EXIT_OK
    data = json.loads(capsys.readouterr().out)
    assert data["status"] == "scored" and data["model_version"] == MODEL_VERSION
    assert data["level"] in ("red", "amber", "none")

    assert cli.main(["check", "not a link at all"]) == cli.EXIT_NOT_SCORED


def test_a_failed_download_is_reported(packaged_tiny, model_cache, fake_hub, capsys):
    fake_hub.corrupt.add("cnn_s1337_char_cnn.pt")
    assert cli.main(["download"]) == cli.EXIT_FAILED
    assert "does not match" in capsys.readouterr().err


def test_serve_runs_one_worker_on_the_given_address(monkeypatch):
    import uvicorn

    import limnex_detector.api.main as api_main

    seen = {}
    monkeypatch.setattr(api_main, "create_app", lambda: "app")
    monkeypatch.setattr(uvicorn, "run", lambda app, **kw: seen.update(app=app, **kw))
    assert cli.main(["serve", "--port", "8123"]) == cli.EXIT_OK
    assert seen == {"app": "app", "host": "127.0.0.1", "port": 8123, "workers": 1}
