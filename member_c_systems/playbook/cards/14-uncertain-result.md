---
id: PB-14
title: Uncertain results and false positives
signals: false_positive uncertain manual
source: Team notes, model limits
---
The model reads only the text of the link and learned from one frozen dataset whose safe examples were all plain home pages. Ordinary links with a path, or sites without www, can receive a score that is too high. An uncertain or shape-based result needs a person to decide.

## Safe steps
- Check the link another way: ask the sender, or find the page from the official site.
- Do not accuse a site of phishing on the basis of this score alone.
