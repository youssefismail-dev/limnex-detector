"""The popular-homepage policy answers ONLY the exact home page of a listed site; everything else goes to the model."""
import pytest

from limnex_detector.serving.popular_homepages import DEFAULT_POPULAR_PATH, PopularHomepages


@pytest.fixture(scope="module")
def policy():
    return PopularHomepages.load(DEFAULT_POPULAR_PATH)


def test_list_is_the_first_1000_and_well_formed(policy):
    assert len(policy) == 1000


@pytest.mark.parametrize("url", ["microsoft.com", "microsoft.com/", "https://www.microsoft.com/", "http://google.com",
                                 "WWW.Amazon.com/", "apple.com."])
def test_exact_home_pages_are_answered(policy, url):
    v = policy.decide(url)
    assert v is not None and v.benign and v.source == "popular_homepage"


@pytest.mark.parametrize("url", [
    "sites.google.com/view/secure-login",     # another subdomain: user-made pages live here
    "docs.google.com/forms/d/x",
    "microsoft.com/login",                    # any path
    "microsoft.com/?a=1",                     # any query
    "microsoft.com/#x",                       # any fragment
    "user@microsoft.com",                     # user info
    "microsoft.com:8080/",                    # a port
    "micrsoft.com/",                          # a look-alike is not the site
    "microsoft.com.evil.example/",            # the name as a subdomain of another site
    "www2.microsoft.com/",                    # only www. counts as the home page
])
def test_everything_else_goes_to_the_model(policy, url):
    assert policy.decide(url) is None


def test_bad_entries_are_refused(tmp_path):
    bad = tmp_path / "p.json"
    bad.write_text('{"domains": ["example.com/login"]}', encoding="utf-8")
    with pytest.raises(ValueError):
        PopularHomepages.load(bad)
