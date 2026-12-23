---
id: PB-03
title: Punycode and lookalike letters
signals: has_punycode_or_non_ascii
source: RFC 3492 (Punycode); Unicode Technical Standard 39 (Security Mechanisms)
---
Site names can contain letters from many alphabets. Some look the same as English letters, so a fake name can imitate a real one. Browsers may show such names in a coded form that starts with xn--. Many real sites in other languages also use this system.

## Safe steps
- Compare the name letter by letter with the official one, or type the address yourself.
- If you see xn-- in a link that claims to be an English brand, do not sign in.
