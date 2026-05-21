import os
import logging
from pathlib import Path
import re
import json
from datetime import datetime
import pytz

class AINewsScorer:
    def __init__(self):
        self.setup_logging()

        # Tech-oriented quality metrics that drive final_score.
        # Each maps a 1-10 rating to a score contribution. Both 'technical_relevance'
        # (canonical) and 'stack_relevance' (legacy alias) are accepted.

        _tech_relevance_scale = {1: 0.02, 2: 0.04, 3: 0.06, 4: 0.08, 5: 0.10, 6: 0.13, 7: 0.16, 8: 0.20, 9: 0.24, 10: 0.30}
        self.quality_score_mapping = {
            'technical_relevance': _tech_relevance_scale,
            'stack_relevance':     _tech_relevance_scale,  # legacy alias
            'actionability':       {1: 0.01, 2: 0.03, 3: 0.05, 4: 0.07, 5: 0.10, 6: 0.12, 7: 0.14, 8: 0.16, 9: 0.18, 10: 0.20},
            'technical_depth':     {1: 0.01, 2: 0.02, 3: 0.03, 4: 0.04, 5: 0.06, 6: 0.07, 7: 0.08, 8: 0.10, 9: 0.12, 10: 0.14},
            'breaking_change':     {1: 0.01, 2: 0.02, 3: 0.03, 4: 0.04, 5: 0.06, 6: 0.08, 7: 0.10, 8: 0.13, 9: 0.16, 10: 0.20},
        }
        _freshness_scale = {1: 0.01, 2: 0.02, 3: 0.03, 4: 0.04, 5: 0.05, 6: 0.06, 7: 0.07, 8: 0.08, 9: 0.09, 10: 0.10}
        self.relevance_score_mapping = {
            'production_impact': {1: 0.02, 2: 0.04, 3: 0.06, 4: 0.08, 5: 0.10, 6: 0.13, 7: 0.16, 8: 0.20, 9: 0.24, 10: 0.30},
            'freshness':         _freshness_scale,
            'aktualitet':        _freshness_scale,  # legacy alias
            'cve_severity':      {1: 0.02, 2: 0.04, 3: 0.06, 4: 0.08, 5: 0.10, 6: 0.13, 7: 0.16, 8: 0.20, 9: 0.24, 10: 0.30},
        }

        # Stack-config: deterministisk pre-LLM scoring + auto-skip
        try:
            from stack_loader import get_stack_config
            self.stack_cfg = get_stack_config()
            self.logger.info(
                f"AINewsScorer: stack-config loaded "
                f"({len(self.stack_cfg.stack_terms)} stack, "
                f"{len(self.stack_cfg.skip_terms)} skip, "
                f"{len(self.stack_cfg.customer_terms)} customer-aggregate)"
            )
        except Exception as e:
            self.logger.warning(f"AINewsScorer: stack-config FAILED, running without: {e}")
            self.stack_cfg = None

    def setup_logging(self):
        """Setup logging configuration"""
        log_dir = Path("logs")
        log_dir.mkdir(exist_ok=True)

        scoring_log = log_dir / "article_scoring.log"

        self.logger = logging.getLogger('article_scorer')
        self.logger.setLevel(logging.DEBUG)
        
        # Create a clear handler to avoid duplicated logs
        if self.logger.handlers:
            self.logger.handlers.clear()

        # Use a simpler formatter without the article_id field
        file_handler = logging.FileHandler(scoring_log)
        file_handler.setLevel(logging.DEBUG)
        file_formatter = logging.Formatter(
            '%(asctime)s - %(levelname)s\n'
            '%(message)s\n'
            '----------------------------------------'
        )
        file_handler.setFormatter(file_formatter)

        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging.INFO)
        console_formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
        console_handler.setFormatter(console_formatter)

        self.logger.addHandler(file_handler)
        self.logger.addHandler(console_handler)

    def evaluate_with_llm(self, articles, together_client):
        """
        Evaluate news quality using LLM to detect promotional content and assess news value.
        Also performs sentiment analysis on the article content.
        
        Args:
            articles: List of article objects to evaluate
            together_client: Initialized Together client for API calls
            
        Returns:
            Dictionary with quality assessment results and sentiment analysis
        """
        if not articles or not together_client:
            return None
            
        # Use primary article for evaluation
        primary_article = articles[0]
        article_title = primary_article.title
        article_summary = primary_article.summary or ""
        
        # Extract source titles for analysis
        source_titles = []
        
        # Handle grouped_original_titles if available
        if hasattr(primary_article, 'grouped_original_titles') and primary_article.grouped_original_titles:
            grouped_titles = primary_article.grouped_original_titles
            if isinstance(grouped_titles, str):
                try:
                    grouped_titles = json.loads(grouped_titles)
                except:
                    grouped_titles = {}
                    
            if isinstance(grouped_titles, dict):
                for source, entries in grouped_titles.items():
                    if isinstance(entries, list):
                        for entry in entries[:2]:  # Sample up to 2 entries per source
                            if isinstance(entry, dict) and 'title' in entry:
                                source_titles.append(f"{source}: {entry['title']}")
        
        # If we have multiple articles, get their titles too
        for article in articles[1:4]:  # Sample up to 3 more articles
            source_titles.append(f"{getattr(article, 'source', 'Unknown')}: {article.title}")
            
        # General SMB-tech prompt — Allsikt serves all engineering teams,
        # not just one niche. Each metric should score the article
        # on a universal axis that applies to any tech-team persona (SaaS,
        # MSP, agency, data engineering, mobile dev, security, etc.).
        prompt = f"""You are evaluating a tech article for Allsikt, a daily intelligence feed
for engineering teams (SaaS startups, MSPs, agencies, dev consultancies,
data engineering, mobile, game studios — any tech SMB).

TITLE: {article_title}

CONTENT: {article_summary[:1500]}

SOURCES/RELATED TITLES:
{chr(10).join(source_titles[:8])}

Score the article on each criterion on a 1-10 scale. Score generously when
the article is a real tech event — most engineering teams care about most
tech news. Reserve low scores (1-3) for vendor fluff, opinion pieces, and
restated old content.

1. TECHNICAL_RELEVANCE: Is this useful for ANY engineering team?
   Concrete signals: covers a widely-used framework/lib/service (React, K8s,
   Postgres, Stripe, Rails, Unity, AWS...), a CVE, an LLM update, a release.
   (10 = broad-impact tech event; 5 = niche but real; 1 = irrelevant fluff)

2. ACTIONABILITY: Does the article hint at a concrete action?
   (10 = patch/upgrade/deprecation deadline; 5 = "consider this approach";
    1 = no action implied)

3. TECHNICAL_DEPTH: Is there substance — code, benchmarks, architecture?
   (10 = deep technical post with details; 5 = informative but high-level;
    1 = marketing fluff or restated obvious)

4. BREAKING_CHANGE: Does the article describe a breaking change or deprecation?
   (10 = major version with breaking changes; 5 = minor breakage in edge cases;
    1 = no breakage at all)

5. PRODUCTION_IMPACT: Could this affect production systems?
   (10 = security patch / production bug / vendor outage; 5 = could affect prod
    soon; 1 = no production impact)

6. FRESHNESS: Is this new or recycled?
   (10 = breaking news today; 5 = a few days old but still relevant;
    1 = re-publication of old content)

7. CVE_SEVERITY: If it's a security article — CVSS level (otherwise 0).
   (10 = CVSS 9-10 critical; 5 = CVSS 5-6 moderate; 0 = no CVE)

Also assess:
- VENDOR_BIAS: Is this a vendor writing about their own product in a
  promotional way (true) or a substantive technical writeup (false)?
  Note: technical posts from vendor engineering blogs (e.g. GitHub
  Engineering, Datadog Blog) are NOT vendor-biased if they contain real
  technical content.
- LEGITIMATE: Is this real technical/engineering news (true) or marketing
  fluff with no technical substance (false)? Releases, CVEs, framework
  updates, architecture posts, technical blog posts = LEGITIMATE.
  Pure marketing announcements, sales pitches, generic "X is dead" hot
  takes = JUNK.

Respond EXACTLY in this format (one value per line, no extra text):
TECHNICAL_RELEVANCE: [1-10]
ACTIONABILITY: [1-10]
TECHNICAL_DEPTH: [1-10]
BREAKING_CHANGE: [1-10]
PRODUCTION_IMPACT: [1-10]
FRESHNESS: [1-10]
CVE_SEVERITY: [0-10]
VENDOR_BIAS: [true/false]
SENTIMENT: [positive/negative/neutral]
SENTIMENT_SCORE: [0.0-1.0]
VERDICT: [LEGITIMATE NEWS or JUNK CONTENT]"""
        
        try:
            # Use the same model as in tasks.py (env-driven; gpt-oss-120b is serverless)
            import os as _os
            model = _os.getenv("LLM_MODEL", "openai/gpt-oss-120b")
            
            response = together_client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=500,
                temperature=0.1  # Low temperature for consistent evaluation
            )
            
            from llm_client import strip_reasoning
            result = strip_reasoning(response.choices[0].message.content).strip()
            self.logger.info(f"LLM quality assessment response: {result}")
            
            # Parse metric scores. Default lowered from 5 → 3 so parse-failures
            # don't artificially cluster ai_score at exactly 0.5 (when all
            # five metrics default to 5 → quality_score = 25/50 = 0.5).
            # Accept both TECHNICAL_RELEVANCE (new, SMB-tech) and STACK_RELEVANCE
            # (legacy alias) so we don't break on transition.
            def _safe_int(pattern, default=3, mn=0, mx=10):
                try:
                    m = re.search(pattern, result, re.IGNORECASE)
                    return max(mn, min(mx, int(m.group(1)))) if m else default
                except (AttributeError, ValueError):
                    return default
            stack_relevance   = _safe_int(r'(?:TECHNICAL_RELEVANCE|STACK_RELEVANCE):\s*(\d+)')
            actionability    = _safe_int(r'ACTIONABILITY:\s*(\d+)')
            technical_depth  = _safe_int(r'TECHNICAL_DEPTH:\s*(\d+)')
            breaking_change  = _safe_int(r'BREAKING_CHANGE:\s*(\d+)')
            production_impact = _safe_int(r'PRODUCTION_IMPACT:\s*(\d+)')
            # Accept both English (FRESHNESS) and legacy Swedish (AKTUALITET)
            timeliness       = _safe_int(r'(?:FRESHNESS|AKTUALITET):\s*(\d+)')
            cve_severity     = _safe_int(r'CVE_SEVERITY:\s*(\d+)', default=0)
            try:
                vendor_bias_match = re.search(r'VENDOR_BIAS:\s*(true|false)', result, re.IGNORECASE)
                vendor_bias = bool(vendor_bias_match and vendor_bias_match.group(1).lower() == 'true')
            except Exception:
                vendor_bias = False
            # Backward-compat: keep the old local names so the rest of the function still works
            news_value = stack_relevance
            public_interest = production_impact
            info_value = technical_depth
            content_variation = breaking_change
            
            # Extract sentiment analysis (accepts both English and legacy Swedish labels)
            try:
                sentiment_match = re.search(r'SENTIMENT:\s*(\w+)', result, re.IGNORECASE)
                sentiment = sentiment_match.group(1).strip().lower() if sentiment_match else "neutral"
                # Normalize sentiment values
                if sentiment.startswith("pos") or "positiv" in sentiment:
                    sentiment = "positive"
                elif sentiment.startswith("neg") or "negativ" in sentiment:
                    sentiment = "negative"
                else:
                    sentiment = "neutral"
            except (AttributeError, ValueError):
                sentiment = "neutral"
                
            try:
                sentiment_score_match = re.search(r'SENTIMENT_SCORE:\s*([\d\.]+)', result, re.IGNORECASE)
                sentiment_score = float(sentiment_score_match.group(1)) if sentiment_score_match else 0.5
                # Ensure score is between 0 and 1
                sentiment_score = max(0.0, min(1.0, sentiment_score))
            except (AttributeError, ValueError):
                sentiment_score = 0.5
                
            # Determine if legitimate news from the VERDICT line.
            verdict_match = re.search(r'VERDICT:\s*(.+)', result, re.IGNORECASE)
            if verdict_match:
                assessment = verdict_match.group(1).strip().upper()
                is_legitimate = "LEGITIMATE NEWS" in assessment and "JUNK CONTENT" not in assessment
            else:
                # Fallback check if no VERDICT line
                upper_result = result.upper()
                is_legitimate = "LEGITIMATE NEWS" in upper_result and "JUNK CONTENT" not in upper_result

            # Calculate normalized quality score (0-1 scale)
            quality_score = (news_value + public_interest + info_value + timeliness + content_variation) / 50.0

            # Apply promotional content detection (English + legacy Swedish keywords)
            promotional_keywords = [
                "update your app", "update the app", "new app", "app update",
                "uppdatera din app", "uppdatera appen", "ny app", "app-uppdatering",
            ]
            if any(keyword in article_title.lower() for keyword in promotional_keywords) or \
               any(keyword in article_summary.lower() for keyword in promotional_keywords):
                # Double-check for promotional content
                if news_value < 6 and public_interest < 6:
                    is_legitimate = False
            
            self.logger.info(f"Quality assessment: legitimate={is_legitimate}, score={quality_score:.2f}, sentiment={sentiment} ({sentiment_score:.2f})")
            
            # Store sentiment data in the primary article
            if primary_article and hasattr(primary_article, 'sentiment_label') and hasattr(primary_article, 'sentiment_score'):
                try:
                    primary_article.sentiment_label = sentiment
                    primary_article.sentiment_score = sentiment_score
                    self.logger.info(f"Added sentiment analysis to article {getattr(primary_article, 'id', 'unknown')}: {sentiment} ({sentiment_score:.2f})")
                except Exception as e:
                    self.logger.error(f"Error saving sentiment to article: {e}")
            
            return {
                "is_legitimate_news": is_legitimate,
                "quality_score": quality_score,
                # Tech-rubriker (kanonisk)
                "stack_relevance": stack_relevance,
                "actionability": actionability,
                "technical_depth": technical_depth,
                "breaking_change": breaking_change,
                "production_impact": production_impact,
                "cve_severity": cve_severity,
                "timeliness": timeliness,
                "vendor_bias": vendor_bias,
                # Backward-compat (old metric names mapped to tech values)
                "news_value": stack_relevance,
                "public_interest": production_impact,
                "info_value": technical_depth,
                "content_variation": breaking_change,
                "sentiment": sentiment,
                "sentiment_score": sentiment_score,
                "assessment_date": datetime.now(pytz.UTC).isoformat()
            }
            
        except Exception as e:
            self.logger.error(f"Error in LLM quality assessment: {e}")
            return None
    
    def score_group(self, articles, gpt_scores=None, gpt_relevance=None, together_client=None):
        """Calculate the importance score for a group of articles with LLM quality assessment"""
        if not articles:
            return 0.0

        # Count unique sources
        unique_sources = set()
        for article in articles:
            source = getattr(article, 'source', None)
            if source:
                unique_sources.add(source)

        source_count = len(unique_sources) if unique_sources else len(articles)

        # 1. Base score calculation
        # Start with a small base score
        base_score = 0.05

        # 2. Source count contribution
        # Modified to be more granular - smaller increments per source
        if source_count == 1:
            source_bonus = 0.0
        elif source_count == 2:
            source_bonus = 0.05
        else:
            # 0.05 for first two sources, then 0.07 for each additional source
            source_bonus = 0.05 + min(0.5, (source_count - 2) * 0.07)

        # 3. Content quality from GPT scores
        quality_contribution = 0.0
        if gpt_scores:
            for metric, score in gpt_scores.items():
                if metric in self.quality_score_mapping:
                    # Get the exact mapping from our predefined ranges
                    quality_contribution += self.quality_score_mapping[metric].get(score, 0)

        # 4. Relevance contribution from GPT scores
        relevance_contribution = 0.0
        if gpt_relevance:
            for metric, score in gpt_relevance.items():
                if metric in self.relevance_score_mapping:
                    # Get the exact mapping from our predefined ranges
                    relevance_contribution += self.relevance_score_mapping[metric].get(score, 0)

        # 5. Content quality check
        content_quality_bonus = 0.0

        # Check for substantial content in articles
        has_good_content = True
        for article in articles:
            summary = getattr(article, 'summary', '')
            title = getattr(article, 'title', '')

            # Check for default/empty content (English + legacy Swedish placeholders)
            if not summary or "No summary available" in str(summary) or "No summary available" in str(summary):
                has_good_content = False
            if not title or title in ("Aggregated news", "Aggregated story") or len(str(title)) < 10:
                has_good_content = False

        if has_good_content:
            content_quality_bonus = 0.1

        # Since all articles are recent (< 6 hours old), we don't need freshness adjustment
        freshness_adjustment = 0.0
        
        # 6. NEW: LLM quality assessment
        llm_quality_adjustment = 0.0
        llm_assessment = None
        
        if together_client:
            try:
                llm_assessment = self.evaluate_with_llm(articles, together_client)
                
                if llm_assessment:
                    # Store the assessment in the primary article
                    if articles and hasattr(articles[0], 'context_data'):
                        try:
                            # Initialize or update context_data 
                            if articles[0].context_data is None:
                                articles[0].context_data = {}
                            elif isinstance(articles[0].context_data, str):
                                try:
                                    articles[0].context_data = json.loads(articles[0].context_data)
                                except:
                                    articles[0].context_data = {}
                            
                            # Create a working copy
                            context_data = articles[0].context_data.copy() if isinstance(articles[0].context_data, dict) else {}
                                
                            # Add quality assessment to context data
                            context_data['quality_assessment'] = llm_assessment
                            
                            # Update the article with our working copy
                            articles[0].context_data = context_data
                        except Exception as e:
                            self.logger.error(f"Error updating article context data: {e}")
                    
                    # Apply quality adjustment based on LLM assessment
                    # NOTE: vendor blogs can still be relevant even when "promotional" —
                    # disable the penalty with ALLOW_PROMO=1.
                    _allow_promo = os.getenv("ALLOW_PROMO", "1") == "1"
                    if not llm_assessment.get('is_legitimate_news', True) and not _allow_promo:
                        # Significant penalty for promotional/non-news content
                        llm_quality_adjustment = -0.5
                        self.logger.warning(f"Applied -0.5 penalty to article score: {articles[0].title} (Promotional content)")
                        
                        # Store that this is promotional content to ensure it's blocked
                        if articles and hasattr(articles[0], 'context_data'):
                            try:
                                if isinstance(articles[0].context_data, dict):
                                    if 'quality_assessment' in articles[0].context_data:
                                        articles[0].context_data['quality_assessment']['is_promotional'] = True
                                else:
                                    # If it's a string or None, update via the context_data variable we already set
                                    if context_data and 'quality_assessment' in context_data:
                                        context_data['quality_assessment']['is_promotional'] = True
                            except Exception as e:
                                self.logger.error(f"Error marking article as promotional: {e}")
                    else:
                        # Small bonus for high-quality legitimate news
                        quality_score = llm_assessment.get('quality_score', 0)
                        if quality_score > 0.7:
                            llm_quality_adjustment = 0.1
                            self.logger.info(f"Applied +0.1 bonus to article score: {articles[0].title} (High quality news)")
            except Exception as e:
                self.logger.error(f"Error applying LLM quality assessment: {e}")

        # 7a. Stack modifier (deterministic, from config/stack.yaml)
        stack_modifier = 0.0
        stack_reasons = []
        if self.stack_cfg and articles:
            try:
                article_text = (articles[0].title or "") + " " + (articles[0].summary or "")
                # Hours since fetched (best-effort)
                fa = getattr(articles[0], 'fetched_at', None)
                if fa is not None:
                    try:
                        delta_h = (datetime.now(pytz.UTC) - fa).total_seconds() / 3600
                    except Exception:
                        delta_h = 999
                else:
                    delta_h = 999
                stack_result = self.stack_cfg.stack_modifier(article_text, fetched_hours_ago=delta_h)
                stack_modifier = stack_result['modifier']
                stack_reasons = stack_result['reasons']
            except Exception as e:
                self.logger.warning(f"Stack-modifier fail: {e}")

        # 7b. Vendor-bias penalty (om LLM detekterat det)
        vendor_bias_penalty = 0.0
        if llm_assessment and llm_assessment.get('vendor_bias'):
            vendor_bias_penalty = self.stack_cfg.weights.get('vendor_bias_penalty', -0.2) if self.stack_cfg else -0.2

        # 8. Combine all factors
        final_score = (
            base_score + source_bonus + quality_contribution + relevance_contribution
            + content_quality_bonus + freshness_adjustment + llm_quality_adjustment
            + stack_modifier + vendor_bias_penalty
        )

        # Hard cap for promotional content - ensure it can never exceed approval threshold
        if llm_assessment and not llm_assessment.get('is_legitimate_news', True):
            final_score = min(0.45, final_score)  # Force below approval threshold (0.60)
            self.logger.warning(f"Applied hard cap (0.45) to promotional content: {articles[0].title}, Final score: {final_score}")

        # 8. Special case handling for compatibility with existing system
        # If we have no GPT scores and less than 3 sources, keep the original behavior
        # — but still count stack_modifier (otherwise we lose all signal)
        if not gpt_scores and not gpt_relevance and source_count < 3 and not llm_assessment:
            final_score = 0.10 + stack_modifier + vendor_bias_penalty

        # Ensure score is within bounds
        final_score = max(0.05, min(1.0, final_score))

        # Round to 2 decimal places for consistency
        final_score = round(final_score, 2)

        # Log the detailed breakdown
        self.logger.info(
            f"\nScoring Details:\n"
            f"Base score: {base_score}\n"
            f"Source count: {source_count} (bonus: {source_bonus})\n"
            f"Quality contribution: {quality_contribution}\n"
            f"Relevance contribution: {relevance_contribution}\n"
            f"Content quality bonus: {content_quality_bonus}\n"
            f"Freshness adjustment: {freshness_adjustment}\n"
            f"LLM quality adjustment: {llm_quality_adjustment}\n"
            f"Stack modifier: {stack_modifier:+.2f} ({', '.join(stack_reasons) if stack_reasons else 'no match'})\n"
            f"Vendor-bias penalty: {vendor_bias_penalty:+.2f}\n"
            f"Final score: {final_score}"
        )

        return final_score