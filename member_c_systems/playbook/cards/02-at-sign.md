---
id: PB-02
title: @ sign that hides the real site
signals: has_at_symbol
source: RFC 3986, section 7.6 (Semantic Attacks)
---
In a web address, text before an @ sign is treated as a user name. The browser visits whatever comes after it. A link can therefore begin with a famous brand and still open an unrelated site. An @ later in the path, for example in a profile link, is usually harmless.

## Safe steps
- Read the site name that comes after the @ sign, because that is where the link goes.
- Type the official address yourself instead of using this link.
