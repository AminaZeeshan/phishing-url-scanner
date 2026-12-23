# Member C viva notes

**What did you build?**
The local API, command line and web page; CSV checking and safe export; 16 playbook cards with BM25
search; and the tests that prove the playbook cannot change a verdict.

**Is this just a RAG or LLM wrapper?**
No. There is no LLM. Our NumPy model gives the verdict first. The playbook runs afterwards and only
finds notes. Switch it off and the score is the same.

**How does the firewall work?**
1. `Verdict` is a frozen dataclass, so changing a field raises an error.
2. The sidecar gets a fresh copy without the URL, not the verdict itself.
3. Only five explanation fields are accepted back. A returned `score` is dropped.
4. Any sidecar error becomes "Explanations unavailable".
5. `engine.py` never imports the sidecar, and a test checks that.

**How was it tested?**
Six links, two models and five playbook states: on, off, missing, crashing, and a hostile one that tries to
set the score to 0. The verdict must be identical each time.

**What is BM25?**
A keyword ranking formula. A card scores higher when it contains the query words, rare words count more
(IDF), repeated words add less each time (k1 = 1.5), and long cards are adjusted for length (b = 0.75).
We wrote it by hand. It needs no internet or embeddings and we can explain every match.

**What is the search query?**
The risk tier, the top features that raised the score, and warning codes such as `ip_address`.
The link itself is never sent.

**How do you know it is offline?**
A test blocks all outgoing sockets and runs the full flow. The page allows connections only to
itself through its Content-Security-Policy. The demo video was recorded with networking removed.

**Why escape CSV cells?**
A cell that starts with `=`, `+`, `-` or `@` can run as a formula in Excel. We put `'` in front. This is
called CSV injection. OWASP notes that Excel can lose the mark after saving again, so it lowers the risk
but does not remove it.

**Why are links not clickable?**
So nobody opens a phishing site by accident. The page writes them with `textContent`, so HTML inside a
link cannot run either.

**Why is a safe GitHub link High Risk?**
Every safe link in our training data is a home page starting with `https://www.`. The model learned that
paths are suspicious. This is dataset bias. We show a warning, and the fix is more varied safe data.

**Why does High start near 0.09?**
Limits were chosen on validation data: Medium starts at a 5% false-positive rate and High at 1%. The
scores are not percentages of certainty.

**What problem did you find while connecting the parts?**
Three. The dataset labels were reversed. The features only match when `tldextract` is absent. A link
typed without `http://` looked safe because it had fewer slashes than any training link, so we add
`http://` before scoring.

**How fast is it?**
Run `python -m scanner.cli bench` on your laptop. Targets: under 50 ms per link, 1,000 links per second.
