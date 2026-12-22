"""Offline URL parsing and lexical feature extraction (Member A).

Member C can import `extract_url_features` and `parse_domain_safe` directly
for single-URL scoring so training and inference always use the exact same logic.

No network calls are ever made by this module.
"""

from collections import Counter
import ipaddress
import math
import re
from urllib.parse import urlsplit

# Guard against huge inputs slowing down parsing or regex checks.
MAX_URL_LENGTH = 8192

# Fixed offline list of common URL shortener domains (eTLD+1).
SHORTENER_DOMAINS = {
    "bit.ly",
    "tinyurl.com",
    "t.co",
    "goo.gl",
    "ow.ly",
    "is.gd",
    "buff.ly",
    "rebrand.ly",
    "cutt.ly",
    "shorturl.at",
    "rb.gy",
    "tiny.cc",
    "lnkd.in",
    "db.tt",
    "qr.ae",
}

# Small, auditable list of words commonly seen in phishing URLs.
SUSPICIOUS_KEYWORDS = (
    "login",
    "signin",
    "verify",
    "secure",
    "update",
    "account",
    "bank",
    "password",
    "confirm",
    "wallet",
    "paypal",
    "support",
    "billing",
    "suspended",
    "unlock",
)

# Common multi-part public suffixes for the offline fallback eTLD+1 parser.
MULTI_PART_SUFFIXES = {
    "co.uk",
    "org.uk",
    "gov.uk",
    "ac.uk",
    "net.uk",
    "com.au",
    "net.au",
    "org.au",
    "edu.au",
    "gov.au",
    "co.jp",
    "ne.jp",
    "or.jp",
    "ac.jp",
    "go.jp",
    "co.in",
    "net.in",
    "org.in",
    "gov.in",
    "ac.in",
    "com.pk",
    "edu.pk",
    "gov.pk",
    "org.pk",
    "net.pk",
    "com.br",
    "net.br",
    "org.br",
    "co.za",
    "co.nz",
    "org.nz",
    "com.cn",
    "net.cn",
    "org.cn",
    "com.mx",
    "com.sg",
    "com.tr",
    "com.my",
    "co.kr",
    "co.id",
    "com.ph",
    "com.vn",
    "co.th",
}

# Ordered list of all 28 features. Keep this order synced with X_*.npy and scaler_params.json.
FEATURE_NAMES = [
    "raw_length",
    "had_scheme",
    "is_https",
    "host_length",
    "path_length",
    "query_length",
    "path_depth",
    "query_param_count",
    "subdomain_count",
    "dot_count",
    "hyphen_count",
    "underscore_count",
    "slash_count",
    "digit_count",
    "digit_ratio",
    "upper_ratio",
    "special_char_ratio",
    "host_entropy",
    "path_entropy",
    "is_ip_literal",
    "has_non_standard_port",
    "has_at_symbol",
    "has_double_slash_redirect",
    "has_punycode_or_non_ascii",
    "percent_encoded_count",
    "is_shortener",
    "suspicious_keyword_count",
    "has_embedded_http",
]

_SCHEME_PREFIX_RE = re.compile(r"^([a-zA-Z][a-zA-Z0-9+.-]*):")
_PERCENT_ENC_RE = re.compile(r"%[0-9a-fA-F]{2}")

# Build an offline-only tldextract extractor if the package is installed.
# Setting suffix_list_urls=() guarantees tldextract never makes HTTP requests.
try:
    import tldextract as _tldextract_mod

    _OFFLINE_EXTRACTOR = _tldextract_mod.TLDExtract(suffix_list_urls=())
except Exception:
    _OFFLINE_EXTRACTOR = None


def _is_ip_address(host: str) -> bool:
    """Return True if host is a valid IPv4 or IPv6 literal (no DNS lookup)."""
    if not host:
        return False
    try:
        ipaddress.ip_address(host)
        return True
    except ValueError:
        return False


def _shannon_entropy(text: str) -> float:
    """Compute Shannon entropy in bits per character (0.0 for empty text).

    Higher entropy often indicates random generated domains or obfuscated paths.
    """
    if not text:
        return 0.0
    counts = Counter(text)
    length = len(text)
    entropy = 0.0
    for count in counts.values():
        p = count / length
        entropy -= p * math.log2(p)
    return float(entropy)


def _split_etld1_fallback(hostname: str) -> tuple[str, str, str]:
    """Offline fallback splitting hostname into (subdomain, etld1, suffix)."""
    clean_host = hostname.strip(".").lower()
    if not clean_host:
        return "", "", ""
    parts = clean_host.split(".")
    if len(parts) == 1:
        return "", clean_host, ""

    # Check whether the last two labels form a known multi-part suffix (e.g., co.uk).
    if len(parts) >= 3 and f"{parts[-2]}.{parts[-1]}" in MULTI_PART_SUFFIXES:
        suffix = f"{parts[-2]}.{parts[-1]}"
        etld1 = ".".join(parts[-3:])
        subdomain = ".".join(parts[:-3])
        return subdomain, etld1, suffix

    suffix = parts[-1]
    etld1 = ".".join(parts[-2:])
    subdomain = ".".join(parts[:-2])
    return subdomain, etld1, suffix


def _detect_scheme(raw_url: str) -> tuple[str, bool, bool]:
    """Inspect the start of raw_url without modifying it.

    Returns (scheme_lower, had_scheme_with_slashes, is_unsupported_non_http).
    Careful: 'example.com:8080/path' has a colon for a port, NOT a scheme.
    """
    match = _SCHEME_PREFIX_RE.match(raw_url)
    if not match:
        return "http", False, False

    candidate = match.group(1).lower()
    rest = raw_url[match.end() :]

    if rest.startswith("//"):
        if candidate in ("http", "https"):
            return candidate, True, False
        return candidate, True, True

    # Schemes like javascript:, data:, mailto: do not use '//'.
    # If what follows the colon is digits (e.g., example.com:8080), it is a port.
    port_like = re.match(r"^\d+([/?#]|$)", rest)
    if port_like:
        return "http", False, False

    return candidate, False, True


def _safe_parse(url: str) -> dict:
    """Validate and parse a URL string strictly offline.

    Preserves raw pre-normalization clues (raw_length, had_scheme) before adding
    an assumed 'http://' prefix for bare domains like 'login-bank.xyz/auth'.
    """
    if not isinstance(url, str):
        return {"status": "invalid", "error_reason": "not_a_string", "warnings": []}

    raw_stripped = url.strip()
    if not raw_stripped:
        return {"status": "invalid", "error_reason": "empty_url", "warnings": []}

    # Reject ASCII control characters inside URLs (common malformed/injection input).
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in raw_stripped):
        return {"status": "invalid", "error_reason": "control_chars", "warnings": []}

    raw_length = len(raw_stripped)
    warnings = []
    if raw_length > MAX_URL_LENGTH:
        parse_input = raw_stripped[:MAX_URL_LENGTH]
        warnings.append("very_long_url_truncated_for_parsing")
    else:
        parse_input = raw_stripped

    scheme, had_scheme, is_unsupported = _detect_scheme(parse_input)
    if is_unsupported:
        return {
            "status": "unsupported_scheme",
            "error_reason": f"unsupported_scheme:{scheme}",
            "scheme": scheme,
            "raw_url": parse_input,
            "raw_length": raw_length,
            "had_scheme": had_scheme,
            "warnings": warnings + [f"non_http_scheme:{scheme}"],
        }

    if not had_scheme:
        warnings.append("scheme_assumed_http")
        url_for_split = f"http://{parse_input}"
    else:
        url_for_split = parse_input

    try:
        parts = urlsplit(url_for_split)
        hostname = parts.hostname  # Automatically lowercased; strips IPv6 brackets.
        port = parts.port  # Raises ValueError for invalid ports like ':abc'.
    except ValueError:
        return {
            "status": "invalid",
            "error_reason": "malformed_url",
            "warnings": warnings,
        }

    if not hostname:
        return {
            "status": "invalid",
            "error_reason": "missing_host",
            "warnings": warnings,
        }

    is_ip = _is_ip_address(hostname)
    if not is_ip:
        # Reject obviously broken hostnames (e.g., spaces or empty labels like 'a..b').
        if " " in hostname or ".." in hostname.strip("."):
            return {
                "status": "invalid",
                "error_reason": "malformed_host",
                "warnings": warnings,
            }

    return {
        "status": "ok",
        "error_reason": None,
        "warnings": warnings,
        "raw_url": parse_input,
        "raw_length": raw_length,
        "had_scheme": had_scheme,
        "scheme": scheme,
        "hostname": hostname,
        "port": port,
        "path": parts.path or "",
        "query": parts.query or "",
        "fragment": parts.fragment or "",
        "is_ip": is_ip,
    }


def parse_domain_safe(url: str) -> dict:
    """Extract hostname and registrable domain (eTLD+1) strictly offline.

    Used for domain-aware train/val/test splitting (Member A) and domain grouping
    in batch audit summaries (Member C). Never makes network requests.
    """
    parsed = _safe_parse(url)
    if parsed["status"] != "ok":
        return {
            "status": parsed["status"],
            "error_reason": parsed["error_reason"],
            "hostname": "",
            "etld1": "",
            "subdomain": "",
            "suffix": "",
            "is_ip": False,
        }

    hostname = parsed["hostname"]
    if parsed["is_ip"]:
        # Group IP-literal URLs by the exact IP address string.
        return {
            "status": "ok",
            "error_reason": None,
            "hostname": hostname,
            "etld1": hostname,
            "subdomain": "",
            "suffix": "",
            "is_ip": True,
        }

    subdomain = ""
    etld1 = ""
    suffix = ""

    if _OFFLINE_EXTRACTOR is not None:
        try:
            ext = _OFFLINE_EXTRACTOR(hostname)
            if ext.domain and ext.suffix:
                subdomain = ext.subdomain
                etld1 = f"{ext.domain}.{ext.suffix}".lower()
                suffix = ext.suffix.lower()
        except Exception:
            # Fall back to the local suffix table if tldextract cannot run offline.
            etld1 = ""

    if not etld1:
        subdomain, etld1, suffix = _split_etld1_fallback(hostname)

    return {
        "status": "ok",
        "error_reason": None,
        "hostname": hostname,
        "etld1": etld1,
        "subdomain": subdomain,
        "suffix": suffix,
        "is_ip": False,
    }


def canonicalize_url(url: str) -> str:
    """Return a canonical URL string used ONLY for duplicate detection.

    Normalizes scheme/host case, removes default ports (:80 / :443), strips the
    #fragment, and trims trailing '/' on the bare root path. Keeps path case and
    query string intact so genuinely different pages stay distinct.
    """
    parsed = _safe_parse(url)
    if parsed["status"] != "ok":
        return ""

    scheme = parsed["scheme"]
    hostname = parsed["hostname"]
    port = parsed["port"]
    path = parsed["path"]
    query = parsed["query"]

    # Format IPv6 hosts in brackets for a valid canonical string.
    host_str = f"[{hostname}]" if ":" in hostname else hostname

    is_default_port = (scheme == "http" and port == 80) or (
        scheme == "https" and port == 443
    )
    port_str = f":{port}" if (port is not None and not is_default_port) else ""

    if path == "/":
        path = ""

    canon = f"{scheme}://{host_str}{port_str}{path}"
    if query:
        canon += f"?{query}"
    return canon


def extract_url_features(url: str) -> dict:
    """Extract all 28 offline lexical/structural features from one URL string.

    Returns a plain dict:
      {
        "status": "ok" | "invalid" | "unsupported_scheme",
        "error_reason": str | None,
        "canonical_url": str,
        "etld1": str,
        "warnings": list[str],
        "features": dict[str, float] | None,
      }
    """
    parsed = _safe_parse(url)
    if parsed["status"] != "ok":
        return {
            "status": parsed["status"],
            "error_reason": parsed["error_reason"],
            "canonical_url": "",
            "etld1": "",
            "warnings": parsed["warnings"],
            "features": None,
        }

    raw_url = parsed["raw_url"]
    raw_length = parsed["raw_length"]
    had_scheme = parsed["had_scheme"]
    scheme = parsed["scheme"]
    hostname = parsed["hostname"]
    port = parsed["port"]
    path = parsed["path"]
    query = parsed["query"]
    is_ip = parsed["is_ip"]

    domain_info = parse_domain_safe(url)
    etld1 = domain_info["etld1"]
    subdomain = domain_info["subdomain"]

    denom = float(max(len(raw_url), 1))
    digit_count = sum(ch.isdigit() for ch in raw_url)
    upper_count = sum("A" <= ch <= "Z" for ch in raw_url)
    special_count = sum(
        (not ch.isalnum()) and ch not in (".", "/") for ch in raw_url
    )

    path_segments = [seg for seg in path.split("/") if seg]
    query_params = [seg for seg in query.split("&") if seg]
    subdomain_labels = [lbl for lbl in subdomain.split(".") if lbl] if subdomain else []

    # Check '//' AFTER the initial 'scheme://' prefix (e.g., open-redirect trick).
    if had_scheme and "://" in raw_url:
        after_scheme = raw_url.split("://", 1)[1]
    else:
        after_scheme = raw_url
    has_double_slash_redirect = 1.0 if "//" in after_scheme else 0.0

    is_default_port = (scheme == "http" and port == 80) or (
        scheme == "https" and port == 443
    )
    has_non_standard_port = 1.0 if (port is not None and not is_default_port) else 0.0

    has_non_ascii = any(ord(ch) > 127 for ch in raw_url)
    has_punycode_or_non_ascii = (
        1.0 if ("xn--" in hostname or has_non_ascii) else 0.0
    )

    # Check phishing words inside host + path + query (lowercased).
    combined_lower = f"{hostname}{path}?{query}".lower()
    suspicious_keyword_count = float(
        sum(1 for word in SUSPICIOUS_KEYWORDS if word in combined_lower)
    )

    path_and_query_lower = f"{path}?{query}".lower()
    has_embedded_http = (
        1.0
        if ("http://" in path_and_query_lower or "https://" in path_and_query_lower)
        else 0.0
    )

    features = {
        "raw_length": float(raw_length),
        "had_scheme": 1.0 if had_scheme else 0.0,
        "is_https": 1.0 if (had_scheme and scheme == "https") else 0.0,
        "host_length": float(len(hostname)),
        "path_length": float(len(path)),
        "query_length": float(len(query)),
        "path_depth": float(len(path_segments)),
        "query_param_count": float(len(query_params)),
        "subdomain_count": float(len(subdomain_labels)),
        "dot_count": float(raw_url.count(".")),
        "hyphen_count": float(raw_url.count("-")),
        "underscore_count": float(raw_url.count("_")),
        "slash_count": float(raw_url.count("/")),
        "digit_count": float(digit_count),
        "digit_ratio": float(digit_count / denom),
        "upper_ratio": float(upper_count / denom),
        "special_char_ratio": float(special_count / denom),
        "host_entropy": _shannon_entropy(hostname),
        "path_entropy": _shannon_entropy(path),
        "is_ip_literal": 1.0 if is_ip else 0.0,
        "has_non_standard_port": has_non_standard_port,
        "has_at_symbol": 1.0 if "@" in raw_url else 0.0,
        "has_double_slash_redirect": has_double_slash_redirect,
        "has_punycode_or_non_ascii": has_punycode_or_non_ascii,
        "percent_encoded_count": float(len(_PERCENT_ENC_RE.findall(raw_url))),
        "is_shortener": 1.0 if etld1 in SHORTENER_DOMAINS else 0.0,
        "suspicious_keyword_count": suspicious_keyword_count,
        "has_embedded_http": has_embedded_http,
    }

    return {
        "status": "ok",
        "error_reason": None,
        "canonical_url": canonicalize_url(url),
        "etld1": etld1,
        "warnings": parsed["warnings"],
        "features": features,
    }


def feature_vector(feature_dict: dict[str, float]) -> list[float]:
    """Convert a feature dict into a list following FEATURE_NAMES order."""
    return [float(feature_dict[name]) for name in FEATURE_NAMES]
