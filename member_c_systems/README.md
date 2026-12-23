# Member C: API, playbook sidecar, UI and demo

Scores one link or a CSV of links on this computer, then looks up matching safety notes.
Nothing is sent to the internet and no link is ever opened.

## Run it

Windows, from this folder:

```powershell
powershell -ExecutionPolicy Bypass -File .\run_member_c.ps1
```

Any system, by hand (Python 3.10+):

```bash
pip install -r ../requirements.txt
python -m scanner.cli serve          # then open http://127.0.0.1:8000
```

The install needs internet once. After that you can turn Wi-Fi off.

## Command line

```bash
python -m scanner.cli scan "http://192.168.10.5:8080/bank/login"
python -m scanner.cli batch samples/demo_urls.csv results.csv
python -m scanner.cli firewall       # playbook on / off / missing / crashing / hostile
python -m scanner.cli bench          # speed against the plan's targets
python -m scanner.cli build-kb       # after editing playbook/cards
python -m pytest tests -q
```

## How it fits together

```
link text -> Member A url_features -> Train scaler -> Member B NumPy model -> frozen Verdict
                                                                                  | copy, no URL
                                                                                  v
                                                            playbook sidecar (BM25 + template)
```

| File | Job |
|---|---|
| `scanner/teammates.py` | Imports Member A's and Member B's code unchanged |
| `scanner/engine.py` | URL to immutable `Verdict`. Does not know the sidecar exists |
| `scanner/sidecar.py` | Card index, BM25 search, template text, and the firewall |
| `scanner/csv_io.py` | CSV limits, column detection, ranking, formula escaping |
| `scanner/api.py`, `scanner/cli.py`, `static/` | Local API, command line, web page |
| `scanner/build_bundle.py` | Trains the bundle in `model_bundle/` with corrected labels |
| `playbook/cards/` | 16 Markdown cards |

## Read this first: the labels were reversed

See `docs/LABEL_FIX.md`. The app uses its own correctly labelled bundle in `model_bundle/`.

## Known limits

- All 134,850 safe links in PhiUSIIL are plain `https://www.<site>` home pages. Links with a path,
  or without `www.`, therefore often score High even when they are safe
  (`https://github.com/numpy/numpy` does). The app shows a warning when this may be the cause.
- The risk limits come from Member B's rule (false-positive rate of 5% and 1% on validation), so
  High starts near 0.09 for the neural network, not at 0.65. Scores are not calibrated percentages.
- Shorteners are not expanded, and hacked real sites can look clean.
- Excel can drop the protective `'` if an exported CSV is saved again and reopened.
