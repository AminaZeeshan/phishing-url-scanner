---
id: PB-11
title: Encoded and special characters
signals: percent_encoded_count special_char_ratio
source: RFC 3986, section 2.1 (Percent-Encoding)
---
A percent sign followed by two characters stands for another character, for example %20 for a space. This is normal in search links. Heavy use can also hide words or addresses that a reader would otherwise notice.

## Safe steps
- Be careful when most of the link is unreadable codes.
- Ask the sender what the link is supposed to open.
