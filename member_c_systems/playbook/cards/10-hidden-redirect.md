---
id: PB-10
title: Another link hidden inside
signals: has_embedded_http has_double_slash_redirect
source: OWASP, Unvalidated Redirects and Forwards Cheat Sheet
---
The link carries a second address in its path or query. Some sites use this to send visitors onward after a click. If the first site does not check the target, an attacker can borrow its good name to deliver people to a harmful page.

## Safe steps
- Look at the second address inside the link, because you may end up there.
- Go to the final site directly rather than through the redirect.
