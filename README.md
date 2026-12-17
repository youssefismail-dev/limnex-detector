<p align="center">
  <img src="docs/limnex-detector.png" alt="Limnex Detector" width="640">
</p>

# Limnex Detector

Limnex Detector decides whether a web link looks like phishing. It reads the link only. It never opens the page.

Version 3.9.4 uses four models together: a random forest, CatBoost, a character CNN and a character Transformer. Their scores are fused and calibrated into one probability. Each result can come with reasons that explain it.

This is an early version of V3. The full V3 will also check domain records: registration date, DNS and the site's certificate.

## Install

You need Python 3.12 or newer.

```bash
git clone https://github.com/youssefismail-dev/limnex-detector.git
cd limnex-detector
pip install .
```

On Linux, `pip` installs PyTorch with GPU support, which is a large download. The detector runs on the CPU. To get the smaller CPU-only PyTorch, install it first:

```bash
pip install torch==2.13.0 --index-url https://download.pytorch.org/whl/cpu
pip install .
```

## Download the model

The model files are not in this repository. They are on Hugging Face at [YoussefIsmail396/limnex-detector](https://huggingface.co/YoussefIsmail396/limnex-detector). Download them once:

```bash
limnex-detector download
```

The command checks the SHA-256 of every file against the values in this package. A file that does not match is deleted and refused.

The files go to your user cache folder (`~/.cache/limnex-detector` on Linux). To use another folder, set `LIMNEX_DETECTOR_CACHE`. If Hugging Face asks you to log in, set `HF_TOKEN`.

## Check a link

```bash
limnex-detector check "example-bank-login.test/verify-account"
```

This prints the verdict, the risk level and the probability. Add `--explain` to see the reasons and how much each of the four models pushed the result. Add `--json` to get the full result as JSON.

The link does not need `https://`. If it has none, `https://` is assumed and the output says so.

From Python:

```python
from limnex_detector import load_scorer

scorer = load_scorer()
result = scorer.score("example-bank-login.test/verify-account", include_explanation=True)
print(result.level, result.probability)
for reason in result.reasons:
    print(reason["title"], "-", reason["detail"])
```

## Run the API

```bash
limnex-detector serve --host 127.0.0.1 --port 8000
```

Then ask it about a link:

```bash
curl -s http://127.0.0.1:8000/v1/predict \
  -H "Content-Type: application/json" \
  -d '{"url": "example-bank-login.test/verify-account", "include_explanation": true}'
```

Other routes: `POST /v1/predict/batch` (several links at once, `{"urls": [...]}`), `GET /v1/version`, `GET /v1/info`, `GET /health/live`, `GET /health/ready` and `GET /metrics`. Settings are read from environment variables that start with `PHISH_`, for example `PHISH_MAX_BATCH=50`.

## What the result means

The **probability** is the model's estimate that the link is phishing, from 0 to 1.

The **risk level** turns the probability into one of three answers:

| Level | Verdict | Meaning |
|---|---|---|
| `red` | Likely phishing | The probability is above a strict line. Do not open the link. |
| `amber` | Suspicious, be careful | The probability is above the model's normal decision line, but below the strict line. Check the link before you trust it. |
| `none` | No warning signs found | The model found nothing that looks like phishing. This does not mean the site is safe. |

A small list of large company domains is always answered with `none` without asking the model. Then the probability is empty and `decision_source` is `allowlist`.

The **home page** of one of the 1,000 most visited sites (for example `microsoft.com` or `www.apple.com`) is also answered with `none` without asking the model, with `decision_source` = `popular_homepage`. Only the exact home page counts: any path, query, other subdomain, user name or port is checked by the model as usual, so `sites.google.com/...` or `microsoft.com/login` are still scored. This rule exists because bare famous domains are one of the model's known weak spots (see Limits).

A link that cannot be read as a web address gets the status `invalid` and no level.

The **reasons** explain the result in plain words. Each reason says what the detector noticed in the link, such as a brand name in an odd place, login words, or an unusual ending of the domain name, and whether it points toward phishing or away from it. `threat_level` (benign, low, suspicious, high, critical) is a finer label that comes with the reasons.

## Limits

- It reads the link only. It does not see the page, its text, its images or its forms.
- A phishing link that looks ordinary can pass without a warning.
- Links on free hosting platforms, and bare home pages with no path, are harder to judge. A big brand's own name counts as a suspicious word, so a brand's real site can look suspicious to the model; the home pages of the most visited sites are answered by the rule above, but other pages of those sites are not.
- Adding or removing `www.` can change the result for the same site.
- A look-alike domain on its own (for example one letter missing from a brand name, with no path) can pass without a warning.
- A real site with an unusual link can get a warning.
- Treat the result as a second opinion, not a guarantee. A `none` result does not mean a link is safe.

## Licence

The code and the model files are under the [PolyForm Noncommercial License 1.0.0](LICENSE).

In plain words: you may use, copy and change Limnex Detector for free for personal use, research, education and other non-commercial purposes. Commercial use needs a separate licence from the author. To ask for one, open an issue in this repository titled "Commercial licence".

Third-party parts and their licences are listed in [NOTICE](NOTICE).

## Tests

```bash
pip install ".[test]"
pytest
```

The tests need no model files. One smoke test uses the real model and is skipped until you run `limnex-detector download`.
