"""Reference: the classification schema the LLM produces per article.

This module documents the output contract. The live prompts are assembled in
`tasks.py` (single-article extraction) and `article_merger.py` (group analysis),
and are framed by the configurable `ENGINE_PERSONA` (see config.py / .env).

Per-article LLM output:

    {
      "title":          "<concise English title>",
      "summary":        "<6-10 sentence English summary, 2-3 paragraphs>",
      "tags":           ["tag1", ... up to 5],
      "tech_category":  "<one of CATEGORIES>",
      "action_signal":  "urgent" | "claude-update" | "release"
                        | "next-sprint" | "good-to-know" | "skip",
      "relevance_score": <int 0-10>,
      "tldr_for_dev":   "<1-2 sentence takeaway, max 280 chars>",
      "key_changes":    ["4-8 specific factual points"],
      "what_to_do_now": "<concrete imperative action, or null if skip>",
      "customer_impact": ["<audience segment>", ...]  # optional, advisory
    }

action_signal semantics:
    urgent         security/CVE/breaking-change/regulatory — act now
    claude-update  any LLM / AI-dev change (model, SDK, agent framework)
    release        new non-AI product/tool launch
    next-sprint    major breaking version in an existing tool
    good-to-know   trends, case studies, substantive industry news
    skip           hype, fluff, basic tutorials, irrelevant

The persona that frames all of this is one config value:

    ENGINE_PERSONA = "an engineering team that wants to know what changed
                      in their stack today"

Change it to retarget the whole engine at a different audience.
"""
