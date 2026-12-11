# Security

## Report a problem privately

Please don't open a public issue for a security problem. Go to the **Security** tab of this repository and click
**Report a vulnerability**. Only the maintainer sees it. Say what you found, how to make it happen, and what an attacker
could do with it. You'll get a reply as soon as I can manage, and credit in the fix's release notes if you want it.

## Which versions get fixes

Only the latest release. A fix ships as a new release (for example 1.0.1), with new start scripts.

## What icecore promises (so you know what counts as a security problem)

- The helper only listens on `127.0.0.1`, and refuses requests from other websites.
- Every file the start script downloads is pinned to an exact version and checked against its sha256 before it's used.
- After the first run's downloads it makes no connections to the internet unless you click a download button (today
  only the tapes on floor 9, whose files are pinned by sha256 in `helper/icecore/replay.py` and checked the same way),
  and every connection it does make is written to `logs/connections.log`.
- It reads your model files and never changes them.

Anything that breaks one of these is a security problem. So is anything that lets a web page or another program run
code through icecore.
