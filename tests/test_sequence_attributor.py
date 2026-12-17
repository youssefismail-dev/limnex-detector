"""
tests/test_sequence_attributor.py

SequenceAttributor (explanation/sequence_attributor.py): salient substrings
from the character members via the `char_saliency` capability.

Uses a fake member exposing `char_saliency(url)` in the real shape
([{position, char, score}]), so span-grouping, capability gating, and
fail-open are tested without a trained network.

Run with: pytest tests/test_sequence_attributor.py
"""


from limnex_detector.explanation.sequence_attributor import SequenceAttributor


class _SalientMember:
    """char_saliency with a controllable per-position profile."""

    def __init__(self, profile):
        self._profile = profile        # list[float], aligned to url

    def char_saliency(self, url):
        return [{"position": i, "char": url[i], "score": self._profile[i]}
                for i in range(min(len(url), len(self._profile)))]


class _BrokenMember:
    def char_saliency(self, url):
        raise RuntimeError("saliency exploded")


class _NoSaliencyMember:
    pass                                # no char_saliency attribute


def test_groups_contiguous_high_saliency_into_a_span():
    url = "abcPAYPALxyz"
    #      0123456789...   spike on positions 3..8 (PAYPAL)
    profile = [0.0, 0.0, 0.0, 5, 5, 5, 5, 5, 5, 0.0, 0.0, 0.0]
    attr = SequenceAttributor({"t": _SalientMember(profile)})
    spans = attr.attribute(url)
    assert spans and spans[0].text == "PAYPAL"
    assert (spans[0].start, spans[0].end) == (3, 9)


def test_top_span_ranked_first_by_score():
    url = "aaBBBccDDDDDee"
    profile = [0, 0, 3, 3, 3, 0, 0, 9, 9, 9, 9, 9, 0, 0]
    attr = SequenceAttributor({"t": _SalientMember(profile)}, z=0.5)
    spans = attr.attribute(url)
    assert spans[0].text == "DDDDD"      # higher aggregate saliency wins


def test_capability_gating_excludes_members_without_saliency():
    attr = SequenceAttributor({"cnn": _NoSaliencyMember()})
    assert not attr.participates
    assert attr.attribute("http://a.test") == []


def test_fail_open_on_member_error():
    attr = SequenceAttributor({"t": _BrokenMember()})
    assert attr.participates                 # it has the capability...
    assert attr.attribute("http://a.test") == []   # ...but errors degrade to []


def test_empty_url_yields_no_spans():
    attr = SequenceAttributor({"t": _SalientMember([1, 2, 3])})
    assert attr.attribute("") == []


def test_max_spans_caps_output():
    url = "aXbXcXdXeXfX"          # many isolated spikes
    profile = [0, 9, 0, 9, 0, 9, 0, 9, 0, 9, 0, 9]
    attr = SequenceAttributor({"t": _SalientMember(profile)}, z=0.1, max_spans=2)
    assert len(attr.attribute(url)) == 2
