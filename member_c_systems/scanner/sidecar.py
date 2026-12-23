"""Secondary playbook lookup (offline RAG, no LLM). Runs only AFTER scoring.

Contract 3. Input: risk_tier, predicted_label, score, top 5 features, warnings (no raw URL).
Output: explanation_status, mode, summary_text, citations[], recommended_actions[].
Everything here works on a copy, so nothing it does can reach the verdict.
"""
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re

from .engine import HIGH, INVALID, LOW, MEDIUM, Verdict

PLAYBOOK_DIR = Path(__file__).resolve().parents[1] / "playbook"
CARDS_DIR = PLAYBOOK_DIR / "cards"
INDEX_PATH = PLAYBOOK_DIR / "index.json"
TOP_CARDS = 3
MIN_RELEVANCE = 4.0      # below this a card only shares a stray word with the query
WARNING_WEIGHT = 3       # a named trick (IP, @, shortener) matters more than link length
UNAVAILABLE_TEXT = "Explanations unavailable."

# Plain words that describe each clue; these become the search query.
QUERY_WORDS = {
    "is_https": "http unencrypted https padlock", "raw_length": "long link length",
    "host_length": "long site name hyphens", "path_length": "long path folders deep",
    "path_depth": "path folders deep", "slash_count": "path folders deep",
    "query_length": "query parameters tracking", "query_param_count": "query parameters tracking",
    "subdomain_count": "subdomain registered domain", "dot_count": "subdomain dots registered domain",
    "hyphen_count": "hyphens brand imitation", "underscore_count": "random characters",
    "digit_count": "digits random characters", "digit_ratio": "digits random characters",
    "special_char_ratio": "encoded special characters", "host_entropy": "random site name",
    "path_entropy": "random path characters deep", "is_ip_literal": "ip address numeric host",
    "has_non_standard_port": "port number", "has_at_symbol": "at sign userinfo",
    "has_double_slash_redirect": "redirect embedded link",
    "has_punycode_or_non_ascii": "punycode lookalike letters",
    "percent_encoded_count": "percent encoded special characters",
    "is_shortener": "shortener short link hidden destination",
    "suspicious_keyword_count": "login verify account words", "has_embedded_http": "redirect embedded link",
}
WARNING_WORDS = {
    "shortener": "is_shortener shortener", "ip_address": "is_ip_literal ip address",
    "at_sign": "has_at_symbol at sign", "lookalike_letters": "has_punycode_or_non_ascii punycode",
    "hidden_link": "has_embedded_http redirect", "unusual_port": "has_non_standard_port port",
    "login_words": "suspicious_keyword_count login verify",
    "shape_only": "false positive uncertain", "models_disagree": "false positive uncertain",
}
TIER_WORDS = {LOW: "low risk limits still careful", MEDIUM: "uncertain manual check",
              HIGH: "high risk report"}
TIER_ACTION = {
    LOW: "A low score is not proof of safety. Check that you expected this link.",
    MEDIUM: "Do not sign in or pay through this link until you have checked it another way.",
    HIGH: "Do not open this link. Reach the site by typing its address yourself.",
}
STOP = set("a an and are as at be by can do for from has have if in into is it its not of on or "
           "so that the then this to was when with you your".split())


def tokenize(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9_]+", text.lower()) if w not in STOP]


# ---------- building the index ----------
def parse_card(path: Path) -> dict:
    """Read one Markdown card: simple 'key: value' front matter, body, '## Safe steps' bullets."""
    text = path.read_text(encoding="utf-8")
    _, head, body = text.split("---\n", 2)
    meta = {k.strip(): v.strip() for k, v in
            (line.split(":", 1) for line in head.strip().splitlines())}
    meaning, steps = body.split("## Safe steps", 1)
    actions = [line[2:].strip() for line in steps.splitlines() if line.startswith("- ")]
    card = {"id": meta["id"], "title": meta["title"], "signals": meta["signals"].split(),
            "source": meta["source"], "text": " ".join(meaning.split()), "actions": actions}
    if not card["text"] or not actions:
        raise ValueError(f"Card {path.name} is missing text or safe steps.")
    return card


def cards_fingerprint(cards: list[dict]) -> str:
    return hashlib.sha256(json.dumps(cards, sort_keys=True).encode()).hexdigest()


def build_index(cards_dir: Path = CARDS_DIR, index_path: Path = INDEX_PATH) -> dict:
    cards = [parse_card(p) for p in sorted(Path(cards_dir).glob("*.md"))]
    if not cards or len({c["id"] for c in cards}) != len(cards):
        raise ValueError("Playbook needs at least one card and unique card ids.")
    documents = []
    for card in cards:
        # Title and signal names count three times: they say what the card is about.
        words = 3 * tokenize(card["title"]) + 3 * card["signals"] + tokenize(card["text"])
        documents.append(dict(Counter(words)))
    index = {"fingerprint": cards_fingerprint(cards), "cards": cards, "documents": documents}
    Path(index_path).write_text(json.dumps(index, indent=1), encoding="utf-8")
    return index


# ---------- searching ----------
class BM25:
    """Okapi BM25 ranking written out by hand (k1 = 1.5, b = 0.75)."""

    def __init__(self, documents: list[dict], k1: float = 1.5, b: float = 0.75):
        self.documents, self.k1, self.b = documents, k1, b
        self.lengths = [sum(d.values()) for d in documents]
        self.average = sum(self.lengths) / len(self.lengths)
        counts = Counter(word for d in documents for word in d)
        n = len(documents)
        self.idf = {w: math.log(1 + (n - c + 0.5) / (c + 0.5)) for w, c in counts.items()}

    def rank(self, query: list[str]) -> list[tuple[int, float]]:
        results = []
        for i, (doc, length) in enumerate(zip(self.documents, self.lengths)):
            norm = self.k1 * (1 - self.b + self.b * length / self.average)
            score = sum(self.idf[w] * doc[w] * (self.k1 + 1) / (doc[w] + norm)
                        for w in query if w in doc)
            if score > 0:
                results.append((i, score))
        return sorted(results, key=lambda r: (-r[1], r[0]))


class Playbook:
    def __init__(self, index_path: Path = INDEX_PATH):
        index = json.loads(Path(index_path).read_text(encoding="utf-8"))
        self.cards = index["cards"]
        if cards_fingerprint(self.cards) != index["fingerprint"]:
            raise ValueError("Playbook index is damaged. Run: python -m scanner.cli build-kb")
        self.search = BM25(index["documents"])

    @staticmethod
    def query(summary: dict) -> list[str]:
        words = tokenize(TIER_WORDS[summary["risk_tier"]])
        for item in summary["top_contributions"]:
            name, absent = item["feature"], item["value"] in ("0", "no", "0%")
            if item["direction"] != "raises" or (absent and name != "is_https"):
                continue  # only look up clues that are present and pushed the score up
            if name == "dot_count" and int(item["value"]) < 3:
                continue  # one or two dots is normal, so the subdomain card would not help
            words += [name] + tokenize(QUERY_WORDS.get(name, ""))
        for code in summary["warnings"]:
            words += WARNING_WEIGHT * tokenize(WARNING_WORDS.get(code, ""))
        return words

    def explain(self, summary: dict) -> dict:
        hits = [h for h in self.search.rank(self.query(summary))
                if h[1] >= MIN_RELEVANCE][:TOP_CARDS]
        cards = [self.cards[i] for i, _ in hits]
        clues = [f"{c['label'].lower()} ({c['value']})" for c in summary["top_contributions"]
                 if c["direction"] == "raises"][:3]
        text = f"The model rated this link {summary['risk_tier']}."
        if clues and summary["risk_tier"] != LOW:
            text += f" The clues that raised the score most: {', '.join(clues)}."
        text += (" These notes explain common warning signs. They are guidance, not proof of who "
                 "owns the site.")
        actions = [TIER_ACTION[summary["risk_tier"]]]
        for card in cards:
            actions += [a for a in card["actions"][:1] if a not in actions]
        return {
            "explanation_status": "ok", "mode": "template_bm25", "summary_text": text,
            "citations": [{"card_id": c["id"], "title": c["title"], "text": c["text"],
                           "source": c["source"], "relevance": round(s, 2)}
                          for c, (_, s) in zip(cards, hits)],
            "recommended_actions": actions,
        }


# ---------- the firewall ----------
OUTPUT_KEYS = ("explanation_status", "mode", "summary_text", "citations", "recommended_actions")


def empty_explanation(status: str, text: str) -> dict:
    return {"explanation_status": status, "mode": "none", "summary_text": text,
            "citations": [], "recommended_actions": []}


def summary_for_sidecar(verdict: Verdict) -> dict:
    """Build the only thing the sidecar ever sees: a fresh plain copy without the URL."""
    data = verdict.to_dict()
    return {"risk_tier": data["risk_tier"], "predicted_label": data["predicted_label"],
            "score": data["score"], "top_contributions": list(data["top_contributions"]),
            "warnings": [w["code"] for w in data["warnings"]]}


def load_playbook(index_path: Path = INDEX_PATH) -> Playbook | None:
    try:
        return Playbook(index_path)
    except Exception:
        return None


def explain_safely(verdict: Verdict, playbook, enabled: bool = True) -> dict:
    """Return an explanation, or a harmless note. Never raises and never returns a verdict."""
    if not enabled:
        return empty_explanation("disabled", "Playbook is switched off.")
    if verdict.risk_tier == INVALID:
        return empty_explanation("not_applicable", "There is no score to explain.")
    try:
        answer = playbook.explain(summary_for_sidecar(verdict))
        return {key: answer[key] for key in OUTPUT_KEYS}  # any extra key is dropped
    except Exception:
        return empty_explanation("unavailable", UNAVAILABLE_TEXT)
