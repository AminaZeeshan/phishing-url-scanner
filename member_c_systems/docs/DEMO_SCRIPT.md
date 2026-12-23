# Demo script (about 4 minutes)

Before: run `run_member_c.ps1` once with internet, then turn on Airplane Mode and run it again.

1. **Show Airplane Mode is on.** Open http://127.0.0.1:8000.
2. **Home page** example: Low Risk. Say that low is not proof of safety.
3. **@ trick** example: watch the shark eat it. Note that the link begins with paypal.com, but the page shows the real owner, evil-site.xyz.
4. Switch **Playbook** off (top right). The notes disappear and the score stays the same. Switch it on again.
5. **Safe link that scores high** example: a false positive. Read the warning and explain dataset bias.
   The shark is decoration and follows the verdict.
   Showing this yourself is stronger than waiting for the examiner to find it.
6. **A CSV of links**: upload `samples/demo_urls.csv`. Show the ranking, the invalid rows with reasons, and
   the downloaded file.
7. Terminal: `python -m scanner.cli firewall`, then `python -m pytest tests -q`.

If something fails, play `docs/backup_demo.mp4`. It has captions and no sound.
