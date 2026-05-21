# Contributing

This is maintained on the side, so reviews can be slow — open an issue before a
big PR so we don't both waste time.

A few things that help:

- Keep changes generic. Anything specific to one audience (a vertical's
  categories, a customer model, billing) belongs downstream, not here.
- Don't commit secrets, real feed credentials, or scraped data.
- Run `python -m py_compile` on what you touched before pushing.

Useful areas if you're looking for something to do: scraper configs for sites
without RSS (`html_scraper.py`), other vector-store backends, better JSON-repair
for flaky LLM output, and tests — the pipeline doesn't have many.

Dev setup is the same as the README; point `LLM_BASE_URL` at a local Ollama to
work for free.

Contributions are under AGPL-3.0.
