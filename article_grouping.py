from difflib import SequenceMatcher
import os
import spacy
from datetime import datetime, timedelta, time
import pytz
import uuid
import json
import re
import time
import math
from datetime import datetime, timedelta
import pytz
from sqlalchemy.exc import OperationalError
from core.rag_engine import RAGEngine
from core.entity_extractor import EntityExtractor
from grouping_logger import grouping_logger
from config import config
from models import Article, MainCategory
from utils import get_source_criticism, chat_gpt
from constants import SIMILARITY_THRESHOLDS, PRIORITY_ENTITY_TYPES, TIME_WINDOW_HOURS, MIN_SHARED_ENTITIES
from constants import (
    MAX_TITLE_LENGTH,
    MAX_SUMMARY_LENGTH,
    TIME_WINDOW_HOURS,
    MIN_SHARED_ENTITIES,
    SIMILARITY_THRESHOLDS, 
    PRIORITY_ENTITY_TYPES,
    CONTENT_TYPE_ADJUSTMENTS,
    DEFAULT_BASE_THRESHOLD
)
import logging
logger = logging.getLogger(__name__)

# Optional YouTube enrichment — attaches a matching YouTube video to a story
# group. Off unless YOUTUBE_API_KEY is set (and google-api-python-client is
# installed). The pipeline runs fine without it.
youtube_handler = None
if os.getenv("YOUTUBE_API_KEY"):
    try:
        from youtube_handler import YoutubeHandler
        youtube_handler = YoutubeHandler(api_key=os.getenv("YOUTUBE_API_KEY"))
    except Exception as _e:
        logger.warning(f"YouTube enrichment disabled: {_e}")

# Initialize RAG Engine (lazy — workers run in forks, ChromaDB SQLite deadlocks
# under concurrent forks. Set WORKER_ENABLE_RAG=1 to enable in workers.)
def _is_flask_context():
    """Heuristic: are we running inside the Flask app process (not an rq worker fork)?"""
    import sys as _sys
    argv0 = os.path.basename(_sys.argv[0]) if _sys.argv else ""
    return not argv0.startswith(("worker", "fetch_worker", "news_aggregator", "rq"))


class _LazyRAGEngine:
    """Defers RAGEngine init until first use, and returns a no-op stub if disabled."""
    _instance = None
    _attempted = False

    def _resolve(self):
        if self._attempted:
            return self._instance
        self._attempted = True
        if not _is_flask_context() and os.getenv("WORKER_ENABLE_RAG", "0") != "1":
            self._instance = None
            return None
        try:
            self._instance = RAGEngine()
        except Exception as e:
            print(f"RAGEngine init failed: {e}")
            self._instance = None
        return self._instance

    def __getattr__(self, name):
        target = self._resolve()
        if target is None:
            def _noop(*a, **k):
                return None
            return _noop
        return getattr(target, name)

rag_engine = _LazyRAGEngine()

# Initialize Entity Extractor
# Using dslim/bert-base-NER for improved entity recognition
entity_extractor = EntityExtractor(api_url=os.getenv("NER_API_URL", "http://localhost:8011"),
                                  model_id="dslim/bert-base-NER")

class ArticleBuffer:
    def __init__(self, session, ai_scorer, together_client, similarity_matcher):
        self._articles = []
        self._grouped_articles = set()
        self._batch_size = 50  # Set the batch size to 50
        self.session = session
        self.ai_scorer = ai_scorer
        self.together_client = together_client
        self.similarity_matcher = similarity_matcher

    def add_article(self, article):
        if article not in self._articles:
            self._articles.append(article)
            if len(self.get_all_articles()) >= self._batch_size:
                self.process_batch()

    def get_all_articles(self):
        return [a for a in self._articles if a not in self._grouped_articles]

    def mark_as_grouped(self, article):
        self._grouped_articles.add(article)

    def clear(self):
        self._articles = []
        self._grouped_articles.clear()


    def process_batch(self):
        ungrouped_articles = self.get_all_articles()
        if ungrouped_articles:
            process_buffer_articles(
                self.session,
                self.ai_scorer,
                self.together_client,
                self.similarity_matcher,
                ungrouped_articles,
                self
            )
            for article in ungrouped_articles:
                self.mark_as_grouped(article)

# Load Swedish language model
nlp = spacy.load('en_core_web_md')  # Medium model (English)
print("Loading spaCy NLP model")

# Get Swedish stop words from spaCy
swedish_stop_words = list(nlp.Defaults.stop_words)
print("Loading NLP stop words")

def extract_main_entities(text):
    """
    Extract key entities with improved filtering and weighting using BERT-based NER model.
    Falls back to spaCy if the NER service is unavailable.
    """
    # Try to use the dslim/bert-base-NER model first
    try:
        # Use our BERT-based NER model for better entity recognition
        entities = entity_extractor.extract_entities(text)
        
        if entities:
            # Log the types of entities found
            entity_types = set(info['type'] for info in entities.values())
            print(f"Extracted {len(entities)} entities with types: {entity_types}")
            return entities
    except Exception as e:
        print(f"Error using BERT NER model: {e}")
        print("Falling back to spaCy for entity extraction")
    
    # Fall back to spaCy if the BERT model fails
    try:
        doc = nlp(text)
        main_entities = {}  # Changed to dict to track entity types and counts

        # 1. First pass: collect entities with their context
        for ent in doc.ents:
            if len(ent.text.strip()) <= 2:
                continue

            if ent.text.lower() in {'en', 'ett', 'det', 'den', 'de', 'denna', 'detta'}:
                continue

            clean_text = ent.text.strip()
            if ' ' in clean_text:
                entity_key = clean_text
            else:
                entity_key = clean_text.lower()

            # Store entity with type and count
            if entity_key not in main_entities:
                main_entities[entity_key] = {
                    'type': ent.label_,
                    'count': 1,
                    'contexts': [],
                    'importance': 0.5  # Default importance for spaCy entities
                }
            else:
                main_entities[entity_key]['count'] += 1

            # Store surrounding context (5 tokens before and after)
            start_idx = max(0, ent.start - 5)
            end_idx = min(len(doc), ent.end + 5)
            context = doc[start_idx:end_idx].text
            main_entities[entity_key]['contexts'].append(context)

        # 2. Filter out likely false positives
        filtered_entities = {}
        for entity, info in main_entities.items():
            # Skip if it's a common word in Swedish
            if entity.lower() in swedish_stop_words:
                continue

            # Skip date-like entities unless they're specific events
            if info['type'] == 'DATE' and info['count'] == 1:
                continue

            # Require multiple mentions for general entities
            if info['type'] in ['ORG', 'LOC', 'GPE'] and info['count'] == 1:
                # Check contexts for significance
                contexts = info['contexts']
                significant = any(
                    re.search(r'\b(decided|announced|according to|said|reports|stated)\b', context.lower())
                    for context in contexts
                )
                if not significant:
                    continue

            # Add to filtered results
            filtered_entities[entity] = info

        # spaCy fallback-loggen var spammig (en rad per artikel) — tagit bort.
        return filtered_entities
    except Exception as e:
        print(f"Error in spaCy entity extraction: {e}")
        return {}  # Return empty dict if all methods fail

def get_matching_entities(entities1, entities2):
    """
    Enhanced entity matching with context-aware weighting.
    Uses BERT-based entity importance scores when available.
    """
    # First check if we're using BERT entities with our enhanced matcher
    # (note: previous code wrapped this in all(...) which received a bool and crashed)
    if (
        entities1
        and entities2
        and 'importance' in next(iter(entities1.values()))
        and 'importance' in next(iter(entities2.values()))
    ):
        try:
            # Use the enhanced entity matcher from our EntityExtractor
            return entity_extractor.get_matching_entities(
                entities1, 
                entities2, 
                similarity_threshold=SIMILARITY_THRESHOLDS['ENTITY_MATCH']
            )
        except Exception as e:
            print(f"Error using enhanced entity matcher: {e}")
            print("Falling back to basic entity matching")
    
    # Fallback to basic entity matching
    matching_entities = set()
    weighted_matches = 0

    for ent1, info1 in entities1.items():
        for ent2, info2 in entities2.items():
            # Skip if entity types are incompatible (handle different entity schemas)
            if not are_compatible_entity_types(info1['type'], info2['type']):
                continue

            # Calculate base similarity
            similarity = SequenceMatcher(None, ent1.lower(), ent2.lower()).ratio()

            # Special case for person names (handle initials, partial names)
            if is_person_type(info1['type']) and is_person_type(info2['type']):
                name1_parts = set(ent1.lower().split())
                name2_parts = set(ent2.lower().split())
                
                # Check for subset relationship (e.g., "Joe Biden" vs "Biden")
                if name1_parts and name2_parts:
                    if name1_parts.issubset(name2_parts) or name2_parts.issubset(name1_parts):
                        similarity = max(similarity, 0.85)
                    else:
                        name_overlap = len(name1_parts & name2_parts) / max(len(name1_parts), len(name2_parts))
                        similarity = max(similarity, name_overlap)

            if similarity >= SIMILARITY_THRESHOLDS['ENTITY_MATCH']:
                # Apply priority weighting
                entity_type = normalize_entity_type(info1['type'])
                weight = PRIORITY_ENTITY_TYPES.get(entity_type, 1.0)
                
                # Apply importance-based weighting if available
                if 'importance' in info1 and 'importance' in info2:
                    importance_factor = (info1['importance'] + info2['importance']) / 2
                    weight *= importance_factor
                
                weighted_matches += weight
                matching_entities.add((ent1, ent2, similarity))
                print(f"Entity match: '{ent1}' ≈ '{ent2}' (similarity: {similarity:.2f}, type: {entity_type}, weight: {weight:.2f})")

    return matching_entities, weighted_matches

def are_compatible_entity_types(type1, type2):
    """
    Check if two entity types are compatible for matching.
    Handles different entity type schemas (spaCy vs BERT).
    """
    # Normalize entity types for comparison
    type1 = normalize_entity_type(type1)
    type2 = normalize_entity_type(type2)
    
    # Types are compatible if they're the same after normalization
    return type1 == type2

def normalize_entity_type(entity_type):
    """
    Normalize entity types from different systems to a common format.
    Maps BERT and spaCy entity types to our internal schema.
    """
    # BERT NER types: PER, ORG, LOC, MISC, EVN, WRK, TME, MSR
    # spaCy types: PERSON, ORG, GPE, LOC, DATE, EVENT, etc.
    
    type_mapping = {
        # BERT NER types
        'PER': 'PERSON',
        'LOC': 'GPE',
        'EVN': 'EVENT',
        'WRK': 'WORK',
        'TME': 'DATE',
        'MSR': 'MEASURE',
        
        # spaCy types
        'PERSON': 'PERSON',
        'GPE': 'GPE',
        'LOC': 'GPE',
        'NORP': 'ORG',
        'FAC': 'LOC',
        'EVENT': 'EVENT',
        'DATE': 'DATE',
        'TIME': 'DATE',
        'WORK_OF_ART': 'WORK',
        'PRODUCT': 'WORK',
        'MONEY': 'MEASURE',
        'QUANTITY': 'MEASURE'
    }
    
    # Return normalized type or original if not found
    return type_mapping.get(entity_type, entity_type)

def is_person_type(entity_type):
    """Check if an entity type represents a person."""
    normalized_type = normalize_entity_type(entity_type)
    return normalized_type == 'PERSON'

def is_within_time_window(date1, date2):
    """Check if two dates are within the allowed time window"""
    date1 = date1 if date1.tzinfo else date1.replace(tzinfo=pytz.UTC)
    date2 = date2 if date2.tzinfo else date2.replace(tzinfo=pytz.UTC)
    return abs(date1 - date2) <= timedelta(hours=TIME_WINDOW_HOURS)

def get_or_create_main_category(session, category_name):
    """Get existing or create new main category"""
    # Import MAIN_CATEGORY_TAGS at the top of the file
    from constants import MAIN_CATEGORY_TAGS

    # Validate the category name
    if category_name not in MAIN_CATEGORY_TAGS:
        category_name = "other"  # Default to a safe category

    existing_category = session.query(MainCategory).filter(
        MainCategory.name == category_name
    ).first()

    if existing_category:
        return existing_category

    try:
        new_category = MainCategory(name=category_name)
        session.add(new_category)
        session.flush()
        return new_category
    except Exception as e:
        session.rollback()
        return session.query(MainCategory).filter(
            MainCategory.name == category_name
        ).first()

def get_adaptive_threshold(article, existing_group=None, base_threshold=None):
    """
    Calculate an adaptive threshold for article similarity based on:
    1. Group size (if adding to existing group)
    2. Article age
    3. Content type/category
    
    Args:
        article: The Article object being considered
        existing_group: Existing Article object representing a group (or None if new group)
        base_threshold: Base similarity threshold (defaults to value in constants)
        
    Returns:
        float: Adjusted similarity threshold
    """
    if base_threshold is None:
        # Use your current SBERT threshold from constants
        base_threshold = SIMILARITY_THRESHOLDS.get('SBERT', DEFAULT_BASE_THRESHOLD)
    
    # Start with adjustments at 1.0 (no change)
    size_adjustment = 1.0
    age_adjustment = 1.0
    content_adjustment = 1.0
    
    # 1. Size adjustment - larger groups need higher thresholds for coherence
    if existing_group and hasattr(existing_group, 'grouped_original_titles'):
        # Count total articles in group
        if isinstance(existing_group.grouped_original_titles, dict):
            # Count articles in each source
            group_size = sum(
                len(entries) for source, entries in existing_group.grouped_original_titles.items()
                if source != 'youtube_videos'
            )
        else:
            # If it's not a dict (might be a string representation or None)
            group_size = 1
            
        # Logarithmic scaling - larger groups need more coherence
        # Increases threshold by:
        # - ~3% for 1 article
        # - ~8% for 5 articles
        # - ~12% for 10 articles
        # - Maximum 15% for very large groups (20+ articles)
        size_factor = min(0.15, math.log(1 + group_size) / 20)
        
        # Increase threshold for larger groups (more strict)
        size_adjustment = 1.0 + size_factor
    
    # 2. Age adjustment - older articles get stricter thresholds
    current_time = datetime.now(pytz.UTC)
    if hasattr(article, 'fetched_at') and article.fetched_at:
        article_age = current_time - article.fetched_at
        age_hours = article_age.total_seconds() / 3600
        
        # Fresher news (0-6 hours) gets 5% more lenient thresholds
        if age_hours <= 6:
            age_adjustment = 0.95  # 5% more lenient
        # Very old news (>12 hours) gets 5% stricter thresholds
        elif age_hours > 12:
            age_adjustment = 1.05  # 5% stricter
    
    # 3. Content type adjustment - based on category
    category_name = None
    if hasattr(article, 'main_category') and article.main_category:
        category_name = article.main_category.name
    elif hasattr(article, 'main_category_id') and article.main_category_id:
        # Try to get category name from CATEGORY_ID_TO_NAME mapping
        from constants import CATEGORY_ID_TO_NAME
        category_name = CATEGORY_ID_TO_NAME.get(article.main_category_id)
    
    if category_name:
        # Apply category-specific adjustment factor from constants
        content_adjustment = CONTENT_TYPE_ADJUSTMENTS.get(category_name, 1.0)
    
    # Calculate final adjusted threshold
    adjusted_threshold = base_threshold * size_adjustment * age_adjustment * content_adjustment
    
    # Log the adjustments for debugging
    print(f"Adaptive threshold calculation for '{article.title[:50]}...':")
    print(f"  Base: {base_threshold:.3f}")
    print(f"  Size adjustment: {size_adjustment:.3f} (group size: {group_size if 'group_size' in locals() else 'N/A'})")
    print(f"  Age adjustment: {age_adjustment:.3f} (age: {age_hours if 'age_hours' in locals() else 'N/A'} hours)")
    print(f"  Content adjustment: {content_adjustment:.3f} (category: {category_name or 'Unknown'})")
    print(f"  Final threshold: {adjusted_threshold:.3f}")
    
    return adjusted_threshold

def process_buffer_articles(session, ai_scorer, together_client, similarity_matcher, ungrouped_articles, buffer):
    """Process all buffered articles and create optimal groupings with SpaCy filtering first"""
    try:
        # Initialize counters for batch summary
        total_processed = len(ungrouped_articles)
        groups_created = 0
        standalone_articles = 0
        added_to_existing = 0
        
        # Start a new batch in the logger
        batch_id = grouping_logger.start_batch(len(ungrouped_articles))
        
        print(f"Processing batch of {len(ungrouped_articles)} articles")

        # URL deduplication (keep this part unchanged)
        all_urls = []
        for article in ungrouped_articles:
            all_urls.append(article.link)
            if article.grouped_original_titles:
                for source_entries in article.grouped_original_titles.values():
                    for entry in source_entries:
                        if 'url' in entry:
                            all_urls.append(entry['url'])

        existing_url_map = check_urls_in_timeframe(all_urls, session)

        if existing_url_map:
            print(f"Found {len(existing_url_map)} existing URLs in time window")
            for url, existing in existing_url_map.items():
                print(f"URL {url} exists in article: {existing.title}")

        # Filter out articles with existing URLs (keep unchanged)
        unique_articles = []
        for article in ungrouped_articles:
            if article.link not in existing_url_map:
                has_existing_grouped_url = False
                if article.grouped_original_titles:
                    for source_entries in article.grouped_original_titles.values():
                        for entry in source_entries:
                            if entry.get('url') in existing_url_map:
                                has_existing_grouped_url = True
                                break
                        if has_existing_grouped_url:
                            break

                if not has_existing_grouped_url:
                    unique_articles.append(article)
            else:
                print(f"Skipping article with existing URL: {article.link}")

        print(f"Processing {len(unique_articles)} unique articles after URL deduplication")

        # 2. Match with existing grouped articles
        article_groups = []
        unprocessed = unique_articles.copy()
        time_threshold = datetime.now(pytz.UTC) - timedelta(hours=TIME_WINDOW_HOURS)

        # Get all existing grouped articles at once
        grouped_articles = session.query(Article).filter(
            Article.fetched_at >= time_threshold,
            Article.status != 'excluded',
            Article.sources_tags.like('%,%')
        ).all()

        print(f"\nFound {len(grouped_articles)} existing grouped articles to compare with")

        # Process each unprocessed article against existing groups
        for article in unprocessed[:]:
            if not grouped_articles:
                break

            article_text = f"{article.title} {article.summary or ''}"

            # First extract entities from current article using SpaCy
            article_entities = extract_main_entities(article_text)
            # Log extracted entities
            grouping_logger.article_entities(article, article_entities)

            if len(article_entities) < MIN_SHARED_ENTITIES:
                print(f"Article doesn't have enough entities ({len(article_entities)}), skipping SBERT: {article.title}")
                continue

            # Extract entities for each grouped article
            candidates = []
            candidate_entities = []
            candidate_texts = []

            for grouped_article in grouped_articles:
                group_text = f"{grouped_article.title} {grouped_article.summary or ''}"
                group_entities = extract_main_entities(group_text)

                # Check if there are any potential matching entities
                matching_entities, weighted_matches = get_matching_entities(article_entities, group_entities)
                # Log entity matching
                grouping_logger.entity_matching(article, grouped_article, matching_entities, weighted_matches)

                if len(matching_entities) >= MIN_SHARED_ENTITIES:
                    # Only consider for SBERT if we have enough matching entities
                    candidates.append(grouped_article)
                    candidate_entities.append(group_entities)
                    candidate_texts.append(group_text)

            if not candidates:
                print(f"Article has entities but no matching candidates: {article.title}")
                continue

            print(f"Found {len(candidates)} potential matching candidates for: {article.title}")

            # Now use SBERT only on filtered candidates
            similarities = similarity_matcher.compute_batch_similarities(
                article_text, candidate_texts
            )

            # Find best matching existing group
            matched = False
            for idx, similarity in enumerate(similarities):
                candidate = candidates[idx]
                
                # Get adaptive threshold for this specific article and candidate group
                adaptive_threshold = get_adaptive_threshold(article, existing_group=candidate)
                
                if similarity >= adaptive_threshold:
                    # Log similarity match with adaptive threshold
                    grouping_logger.similarity_check(
                        article, 
                        candidate, 
                        similarity, 
                        adaptive_threshold, 
                        "match"
                    )       
                    
                    matching_entities, _ = get_matching_entities(article_entities, candidate_entities[idx])

                    print(f"\nFound match with existing group: {candidate.title}")
                    print(f"Similarity: {similarity:.3f}")
                    print("Matching entities:")
                    for ent1, ent2, sim in matching_entities:
                        print(f"- '{ent1}' ≈ '{ent2}' (similarity: {sim:.2f})")

                    process_article_match(candidate, article, session, ai_scorer, together_client)
                    # Log adding to existing group
                    added_to_existing += 1
                    grouping_logger.grouping_decision(
                        "add_to_existing", 
                        article, 
                        group=candidate, 
                        reason=f"Similarity: {similarity:.3f}, Matching entities: {len(matching_entities)}"
                    )
                    
                    unprocessed.remove(article)
                    matched = True
                    break
                else:
                    # Log similarity non-match with adaptive threshold
                    grouping_logger.similarity_check(
                        article, 
                        candidate, 
                        similarity, 
                        adaptive_threshold, 
                        "no_match"
                    )       

            if matched:
                print(f"Successfully added to existing group: {article.title}")

        # 3. Create new groups for remaining articles
        print(f"\nProcessing remaining {len(unprocessed)} articles for new groups...")

        while unprocessed:
            current_article = unprocessed.pop(0)
            current_group = [current_article]

            # Skip if not enough remaining articles
            if not unprocessed:
                article_groups.append(current_group)
                continue

            # Prepare current article text and entities
            current_text = f"{current_article.title} {current_article.summary or ''}"
            current_entities = extract_main_entities(current_text)
            # Log entities for current article
            grouping_logger.article_entities(current_article, current_entities)

            if len(current_entities) < MIN_SHARED_ENTITIES:
                print(f"Article doesn't have enough entities for grouping: {current_article.title}")
                article_groups.append(current_group)
                continue

            # Find potential matches based on entities first
            candidates = []
            candidate_texts = []
            candidate_indices = []
            candidate_entities_list = []

            for idx, article in enumerate(unprocessed):
                article_text = f"{article.title} {article.summary or ''}"
                article_entities = extract_main_entities(article_text)

                # Check entities first
                matching_entities, weighted_matches = get_matching_entities(current_entities, article_entities)
                # Log entity matching
                grouping_logger.entity_matching(current_article, article, matching_entities, weighted_matches)

                if len(matching_entities) >= MIN_SHARED_ENTITIES:
                    candidates.append(article)
                    candidate_texts.append(article_text)
                    candidate_indices.append(idx)
                    candidate_entities_list.append(article_entities)

            if not candidates:
                # No matching candidates found
                article_groups.append(current_group)
                continue

            print(f"Found {len(candidates)} potential new group matches for: {current_article.title}")

            # Use SBERT only on candidates that passed entity matching
            similarities = similarity_matcher.compute_batch_similarities(
                current_text, candidate_texts
            )

            # Add matching articles to the current group
            matched_indices = []
            for i, similarity in enumerate(similarities):
                article = candidates[i]
                article_text = candidate_texts[i]
                article_entities = candidate_entities_list[i]
                
                # Get adaptive threshold for new group formation
                # Note: passing None for existing_group since this is a new group
                adaptive_threshold = get_adaptive_threshold(current_article, existing_group=None)
                
                if similarity >= adaptive_threshold:
                    # Log similarity match with adaptive threshold
                    grouping_logger.similarity_check(
                        current_article, 
                        article, 
                        similarity, 
                        adaptive_threshold, 
                        "match"
                    )
                    
                    # Double-check entities
                    matching_entities, _ = get_matching_entities(current_entities, article_entities)

                    print(f"\nFound matching articles:")
                    print(f"1: {current_article.title}")
                    print(f"2: {article.title}")
                    print(f"Similarity: {similarity:.3f}")
                    print("Matching entities:")
                    for ent1, ent2, sim in matching_entities:
                        print(f"- {ent1} ≈ {ent2} (similarity: {sim:.2f})")

                    current_group.append(article)
                    matched_indices.append(candidate_indices[i])
                else:
                    # Log similarity non-match with adaptive threshold
                    grouping_logger.similarity_check(
                        current_article, 
                        article, 
                        similarity, 
                        adaptive_threshold, 
                        "no_match"
                    )

            # Remove matched articles from unprocessed
            for idx in sorted(matched_indices, reverse=True):
                del unprocessed[idx]

            article_groups.append(current_group)

        # 4. Process groups
        print("\nProcessing final groups...")
        for group in article_groups:
            try:
                if len(group) == 1:
                    print(f"\nCreating single article: {group[0].title}")
                    create_new_article(group[0], session, ai_scorer, together_client)
                    standalone_articles += 1
                    # Log standalone article decision
                    grouping_logger.grouping_decision(
                        "standalone", 
                        group[0], 
                        reason="No matching articles found"
                    )
                else:
                    print(f"\nCreating group with {len(group)} articles:")
                    for art in group:
                        print(f"- {art.title} ({art.source})")

                    primary = group[0]
                    secondary = group[1]
                    group_article = create_new_group(primary, secondary, session, ai_scorer, together_client)
                    groups_created += 1
                    
                    # Log new group creation
                    grouping_logger.grouping_decision(
                        "new_group", 
                        primary, 
                        group=group_article, 
                        reason=f"Formed new group with {len(group)} articles"
                    )

                    if len(group) > 2:
                        for additional_article in group[2:]:
                            print(f"Adding additional article to group: {additional_article.title}")
                            current_titles = group_article.grouped_original_titles
                            new_source = additional_article.source_label

                            if new_source not in current_titles:
                                current_titles[new_source] = []

                            current_titles[new_source].append({
                                "title": additional_article.title,
                                "url": additional_article.link,
                                "summary": additional_article.summary,
                                "added_at": datetime.now(pytz.UTC).isoformat()
                            })

                            sources_tags = group_article.sources_tags.split(',')
                            new_source_tag = f"{new_source}: {additional_article.link}"
                            if new_source_tag not in sources_tags:
                                sources_tags.append(new_source_tag)
                            group_article.sources_tags = ','.join(sources_tags)

                            try:
                                source_criticisms = json.loads(group_article.source_criticism) if group_article.source_criticism else {}
                                new_criticism = get_source_criticism(new_source)
                                if new_criticism and new_criticism != "No criticism available.":
                                    source_criticisms[new_source] = new_criticism
                                group_article.source_criticism = json.dumps(source_criticisms)
                            except Exception as e:
                                print(f"Error updating source criticism: {e}")

                            print(f"Updated group metadata:")
                            print(f"- Sources tags: {group_article.sources_tags}")
                            print(f"- Grouped titles: {json.dumps(current_titles, indent=2)}")

                    group_article.grouped_original_titles = current_titles
                    session.flush()

            except Exception as e:
                print(f"Error processing group: {e}")
                continue

        # Log batch summary before commit
        grouping_logger.batch_summary(
            total_processed=total_processed,
            groups_created=groups_created,
            standalone_articles=standalone_articles,
            added_to_existing=added_to_existing
        )
        
        session.commit()
        print("\nSuccessfully processed all groups")

    except Exception as e:
        print(f"Error processing buffer articles: {e}")
        session.rollback()
    finally:
        buffer.clear()

def create_new_group(primary_article, secondary_article, session, ai_scorer, together_client):
    """
    Create new group from two articles, preserving original RSS titles and ensuring URL uniqueness

    Args:
        primary_article: The primary Article object
        secondary_article: The secondary Article object to be grouped
        session: SQLAlchemy session
        ai_scorer: Instance of AINewsScorer
        together_client: OpenAI client for generating summaries

    Returns:
        Article: The newly created group article
    """
    try:
        print(f"\nCreating new group:")
        print(f"Primary article: {primary_article.title}")
        print(f"Secondary article: {secondary_article.title}")

        # 1. Collect URLs from both articles
        urls_to_check = set()

        # Add primary article URLs
        urls_to_check.add(primary_article.link)
        if primary_article.grouped_original_titles:
            try:
                if isinstance(primary_article.grouped_original_titles, str):
                    primary_titles = json.loads(primary_article.grouped_original_titles)
                else:
                    primary_titles = primary_article.grouped_original_titles

                for entries in primary_titles.values():
                    if isinstance(entries, list):
                        for entry in entries:
                            if isinstance(entry, dict) and 'url' in entry:
                                urls_to_check.add(entry['url'])
                            elif isinstance(entry, str):
                                urls_to_check.add(entry)
            except json.JSONDecodeError:
                print("Warning: Could not parse primary article grouped_original_titles JSON")

        # Add secondary article URLs
        urls_to_check.add(secondary_article.link)
        if secondary_article.grouped_original_titles:
            try:
                if isinstance(secondary_article.grouped_original_titles, str):
                    secondary_titles = json.loads(secondary_article.grouped_original_titles)
                else:
                    secondary_titles = secondary_article.grouped_original_titles

                for entries in secondary_titles.values():
                    if isinstance(entries, list):
                        for entry in entries:
                            if isinstance(entry, dict) and 'url' in entry:
                                urls_to_check.add(entry['url'])
                            elif isinstance(entry, str):
                                urls_to_check.add(entry)
            except json.JSONDecodeError:
                print("Warning: Could not parse secondary article grouped_original_titles JSON")

        # 2. Check for existing URLs
        url_map = check_urls_in_timeframe(list(urls_to_check), session)
        if url_map:
            print("Found URLs that already exist in other articles:")
            for url, article in url_map.items():
                print(f"URL: {url}")
                print(f"Exists in article: {article.title}")
                print(f"Article sources: {article.sources_tags}")
            raise ValueError("Cannot create new group: URLs already exist in database")

        # 3. Initialize group data
        grouped_titles = {}
        used_urls = set()
        sources_tags = []

        # 4. Process primary article
        try:
            if primary_article.grouped_original_titles:
                if isinstance(primary_article.grouped_original_titles, str):
                    primary_titles = json.loads(primary_article.grouped_original_titles)
                else:
                    primary_titles = primary_article.grouped_original_titles

                for source, entries in primary_titles.items():
                    if source not in grouped_titles:
                        grouped_titles[source] = []

                    if isinstance(entries, list):
                        for entry in entries:
                            entry_url = entry.get('url') if isinstance(entry, dict) else entry
                            if entry_url and entry_url not in used_urls:
                                used_urls.add(entry_url)
                                if isinstance(entry, dict):
                                    grouped_titles[source].append(entry)
                                else:
                                    grouped_titles[source].append({
                                        "title": primary_article.title,
                                        "url": entry,
                                        "summary": primary_article.summary,
                                        "added_at": datetime.now(pytz.UTC).isoformat()
                                    })
                                sources_tags.append(f"{source}: {entry_url}")
            else:
                # Add primary article as first entry
                grouped_titles[primary_article.source_label] = [{
                    "title": primary_article.title,
                    "url": primary_article.link,
                    "summary": primary_article.summary,
                    "added_at": datetime.now(pytz.UTC).isoformat()
                }]
                used_urls.add(primary_article.link)
                sources_tags.append(f"{primary_article.source_label}: {primary_article.link}")
        except Exception as e:
            print(f"Error processing primary article: {e}")
            raise

        # 5. Process secondary article
        try:
            if secondary_article.grouped_original_titles:
                if isinstance(secondary_article.grouped_original_titles, str):
                    secondary_titles = json.loads(secondary_article.grouped_original_titles)
                else:
                    secondary_titles = secondary_article.grouped_original_titles

                for source, entries in secondary_titles.items():
                    if source not in grouped_titles:
                        grouped_titles[source] = []

                    if isinstance(entries, list):
                        for entry in entries:
                            entry_url = entry.get('url') if isinstance(entry, dict) else entry
                            if entry_url and entry_url not in used_urls:
                                used_urls.add(entry_url)
                                if isinstance(entry, dict):
                                    grouped_titles[source].append(entry)
                                else:
                                    grouped_titles[source].append({
                                        "title": secondary_article.title,
                                        "url": entry,
                                        "summary": secondary_article.summary,
                                        "added_at": datetime.now(pytz.UTC).isoformat()
                                    })
                                sources_tags.append(f"{source}: {entry_url}")
            else:
                # Add secondary article as new entry
                if secondary_article.source_label not in grouped_titles:
                    grouped_titles[secondary_article.source_label] = []

                grouped_titles[secondary_article.source_label].append({
                    "title": secondary_article.title,
                    "url": secondary_article.link,
                    "summary": secondary_article.summary,
                    "added_at": datetime.now(pytz.UTC).isoformat()
                })
                used_urls.add(secondary_article.link)
                sources_tags.append(f"{secondary_article.source_label}: {secondary_article.link}")
        except Exception as e:
            print(f"Error processing secondary article: {e}")
            raise

        # 6. Generate unified summary
        group_content = generate_group_summary([primary_article, secondary_article], together_client)

        # 7. Create new group article
        try:
            from seo_helpers import generate_article_slug
            new_group_id = str(uuid.uuid4())
            group_article = Article(
                title=group_content['title'],
                summary=group_content['summary'],
                display_tags=group_content['display_tags'],
                grouping_tags=group_content['grouping_tags'],
                group_id=new_group_id,
                slug=generate_article_slug(group_content['title'], new_group_id),
                version=1,
                status='pending',
                fetched_at=datetime.now(pytz.UTC),
                last_updated=datetime.now(pytz.UTC),
                main_category_id=primary_article.main_category_id,
                link=primary_article.link,
                source_id=primary_article.source_id,  # inherit Source FK
                grouped_original_titles=grouped_titles,
                sources_tags=','.join(sorted(sources_tags)),
                image_url=primary_article.image_url
            )
            
            context_data = {
                'historical_count': 0,
                'processed_at': datetime.now(pytz.UTC).isoformat(),
                'sources_count': len(grouped_titles)
            }
            if group_content.get('historical_analysis'):
                context_data['historical_analysis'] = group_content['historical_analysis']
            if group_content.get('perspective_comparison'):
                context_data['perspective_comparison'] = group_content['perspective_comparison']
            group_article.context_data = context_data

            # 8. Update source criticism
            source_criticisms = {}
            for source in grouped_titles.keys():
                criticism = get_source_criticism(source)
                if criticism and criticism != "No criticism available.":
                    source_criticisms[source] = criticism
            group_article.source_criticism = json.dumps(source_criticisms)

            # 9. Calculate AI score
            group_article.ai_score = ai_scorer.score_group(
                [primary_article, secondary_article],
                gpt_scores=group_content.get('quality_scores', {}),
                gpt_relevance=group_content.get('relevance_scores', {}),
                together_client=together_client
            )
            group_article.ai_status = 'important' if group_article.ai_score >= 0.7 else 'standard'

            # 10. Log final state
            print(f"\nCreated new group article:")
            print(f"Title: {group_article.title}")
            print(f"Sources included: {list(grouped_titles.keys())}")
            print(f"Total URLs: {len(used_urls)}")
            print(f"Sources tags: {group_article.sources_tags}")

            session.add(group_article)
            session.flush()
            return group_article

        except Exception as e:
            print(f"Error creating group article: {e}")
            session.rollback()
            raise

    except Exception as e:
        print(f"Error in create_new_group: {e}")
        session.rollback()
        raise

class SimilarityMatcher:
    def __init__(self, api_url=None, model_id="sentence-transformers/all-mpnet-base-v2", batch_size=None):
        """
        Initialize similarity matcher to use local SBERT API service.

        Args:
            api_url: URL to the local SBERT API service (default: env SBERT_BASE_URL or http://localhost:8010)
            model_id: The model ID (only used for logging, actual model is set in the API service)
            batch_size: Optional override for batch size
        """
        import requests
        import time

        if api_url is None:
            api_url = os.getenv("SBERT_BASE_URL", "http://localhost:8010")

        # Try to import from constants, but default to a reasonable value if not available
        try:
            from constants import SBERT_BATCH_SIZE
            self.batch_size = batch_size if batch_size is not None else SBERT_BATCH_SIZE
        except (ImportError, AttributeError):
            self.batch_size = batch_size if batch_size is not None else 32  # Default batch size if constant not available

        self.api_url = f"{api_url}/embed"  # URL to the embedding endpoint
        self.api_base = api_url  # Base API URL for health checks
        self.headers = {
            "Content-Type": "application/json"
        }
        self.model_id = model_id
        self.cache = {}  # Cache for embeddings
        self.request_timeout = 60  # Timeout in seconds
        self.max_retries = 3  # Max number of retries
        self.retry_delay = 2  # Seconds to wait between retries

        print(f"SimilarityMatcher initialized with batch size {self.batch_size}")

        # Test connection to API
        try:
            health_response = requests.get(f"{api_url}/health", timeout=5)
            if health_response.status_code == 200:
                print(f"Connected to SBERT API service: {api_url}")
                device = health_response.json().get('device', 'unknown')
                print(f"Service status: {health_response.json().get('status', 'unknown')}")
                print(f"Service device: {device}")

                # If using GPU, show stats
                if device == 'cuda':
                    gpu_stats = health_response.json().get('gpu_stats', {})
                    print(f"GPU Memory: {gpu_stats.get('gpu_memory_allocated', 0):.2f}MB / {gpu_stats.get('gpu_max_memory', 0):.2f}MB")
            else:
                print(f"Warning: SBERT API service health check failed with status {health_response.status_code}")
        except requests.exceptions.RequestException as e:
            print(f"Warning: Could not connect to SBERT API service: {e}")

    def _sanitize_text(self, text):
        """Sanitize text to prevent encoding/decoding issues"""
        if not isinstance(text, str):
            return ""

        # Truncate very long texts to prevent issues
        max_length = 5000  # Reasonable maximum length
        if len(text) > max_length:
            print(f"Warning: Truncating text from {len(text)} to {max_length} characters")
            text = text[:max_length]

        # Remove problematic characters that might cause encoding issues
        text = text.replace('\0', '')  # Remove null bytes

        return text

    def _check_api_health(self):
        """Check if API is healthy before sending requests"""
        import requests

        try:
            health_response = requests.get(f"{self.api_base}/health", timeout=5)
            if health_response.status_code == 200:
                return True
            print(f"API health check failed with status {health_response.status_code}")
            return False
        except requests.exceptions.RequestException as e:
            print(f"API health check failed: {e}")
            return False

    def get_batch_embeddings(self, texts):
        """Get embeddings for texts in batches using local SBERT API with retries and error handling"""
        import requests
        import numpy as np
        import time
        import json

        if not texts:
            return None

        # Sanitize all texts
        texts = [self._sanitize_text(text) for text in texts]

        all_embeddings = []

        # Process in batches to avoid overwhelming the API
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i:i + self.batch_size]
            batch_idx = i//self.batch_size + 1
            total_batches = (len(texts) + self.batch_size - 1)//self.batch_size
            print(f"Processing batch {batch_idx}/{total_batches} with {len(batch)} texts")

            # Try with retries
            success = False
            attempt = 0

            while not success and attempt < self.max_retries:
                try:
                    # Check API health before attempting request
                    if attempt > 0 and not self._check_api_health():
                        print(f"API appears unhealthy on retry {attempt+1}, waiting before retry...")
                        time.sleep(self.retry_delay * 2)  # Wait longer if API is unhealthy

                    # Prepare request data with validation
                    request_data = {"texts": batch}

                    # Use a longer timeout for larger batches
                    adjusted_timeout = self.request_timeout * (1 + len(batch) / 100)

                    response = requests.post(
                        self.api_url,
                        headers=self.headers,
                        data=json.dumps(request_data),  # Manually serialize to control the process
                        timeout=adjusted_timeout
                    )

                    if response.status_code != 200:
                        print(f"Error response from API (status {response.status_code}): {response.text[:100]}...")
                        raise requests.exceptions.RequestException(f"API returned status {response.status_code}")

                    response_data = response.json()
                    batch_embeddings = response_data.get("embeddings", [])

                    if not batch_embeddings or len(batch_embeddings) != len(batch):
                        print(f"Warning: Expected {len(batch)} embeddings but got {len(batch_embeddings)}")
                        if len(batch_embeddings) < len(batch):
                            # Pad with zeros if we got fewer embeddings than expected
                            if batch_embeddings:
                                emb_dim = len(batch_embeddings[0])
                                batch_embeddings.extend([[0.0] * emb_dim] * (len(batch) - len(batch_embeddings)))
                            else:
                                # If we got no embeddings, we can't determine the dimension
                                raise ValueError("Received no embeddings from API")

                    all_embeddings.extend(batch_embeddings)
                    success = True

                except (requests.exceptions.RequestException, json.JSONDecodeError, ValueError) as e:
                    attempt += 1
                    print(f"Error on attempt {attempt}: {e}")

                    if attempt < self.max_retries:
                        # Exponential backoff
                        wait_time = self.retry_delay * (2 ** (attempt - 1))
                        print(f"Retrying in {wait_time} seconds...")
                        time.sleep(wait_time)
                    else:
                        print(f"Failed after {self.max_retries} attempts")
                        # For the last failed batch, fill with zeros to maintain array structure
                        if all_embeddings:
                            # Use the dimension from previous successful embeddings
                            emb_dim = len(all_embeddings[0])
                            all_embeddings.extend([[0.0] * emb_dim] * len(batch))
                        else:
                            # If all batches failed, return None
                            return None

            # Add small delay between batches to prevent overloading the API
            if i + self.batch_size < len(texts):
                time.sleep(0.5)

        if not all_embeddings:
            return None

        return np.array(all_embeddings)

    def compute_batch_similarities(self, base_text, compare_texts):
        """Compute similarities between one text and many others"""
        import numpy as np

        if not compare_texts:
            return []

        # Add base_text to the start of the batch
        all_texts = [base_text] + compare_texts

        # Get embeddings for all texts
        embeddings = self.get_batch_embeddings(all_texts)
        if embeddings is None:
            return [0.0] * len(compare_texts)

        # Separate base embedding and comparison embeddings
        base_embedding = embeddings[0]
        compare_embeddings = embeddings[1:]

        # Handle zero vectors (failed embeddings)
        base_norm = np.linalg.norm(base_embedding)
        if base_norm == 0:
            return [0.0] * len(compare_texts)

        # Compute cosine similarities with handling for zero vectors
        similarities = []
        for emb in compare_embeddings:
            emb_norm = np.linalg.norm(emb)
            if emb_norm == 0 or base_norm == 0:
                similarities.append(0.0)
            else:
                similarity = np.dot(emb, base_embedding) / (emb_norm * base_norm)
                similarities.append(float(similarity))
                
        # Log these similarities for debugging
        print(f"SBERT Similarities: {similarities}")

        return similarities

    def compute_text_similarity(self, text1, text2):
        """Compute similarity between two texts"""
        import numpy as np

        embeddings = self.get_batch_embeddings([text1, text2])
        if embeddings is None:
            return 0.0

        emb1, emb2 = embeddings

        # Handle zero vectors
        norm1 = np.linalg.norm(emb1)
        norm2 = np.linalg.norm(emb2)

        if norm1 == 0 or norm2 == 0:
            return 0.0

        similarity = np.dot(emb1, emb2) / (norm1 * norm2)

        return float(similarity)
    
def find_similar_article(new_article, session, similarity_matcher):
    """Enhanced similar article finding using vector search"""
    try:
        time_threshold = datetime.now(pytz.UTC) - timedelta(hours=TIME_WINDOW_HOURS)
        
        # Get RAG engine for vector search (workers skip RAG to avoid SQLite deadlock)
        rag_available = False
        rag_engine = None
        if os.getenv("WORKER_ENABLE_RAG", "0") == "1" or _is_flask_context():
            try:
                rag_engine = RAGEngine()
                rag_available = True
            except Exception as e:
                print(f"Error initializing RAG engine: {e}")
                rag_available = False

        # Try vector search if RAG is available
        if rag_available:
            try:
                # Get embedding for article
                embedding = rag_engine.get_embedding(new_article)
                if embedding:
                    # Find similar recent articles through vector store
                    similar_recent = rag_engine.find_similar_recent(new_article)
                    
                    if similar_recent:
                        # Find best match above threshold
                        best_match = None
                        highest_similarity = SIMILARITY_THRESHOLDS['SBERT']  # Minimum threshold
                        
                        for candidate in similar_recent:
                            # Skip if similarity is too low
                            if candidate.get('similarity', 0) < highest_similarity:
                                continue
                                
                            # Get full article from database
                            article_obj = session.query(Article).filter(Article.id == candidate['id']).first()
                            if not article_obj:
                                continue
                            
                            # Verify with entity matching as additional check
                            new_text = f"{new_article.title} {new_article.summary or ''}"
                            candidate_text = f"{article_obj.title} {article_obj.summary or ''}"
                            
                            new_entities = extract_main_entities(new_text)
                            candidate_entities = extract_main_entities(candidate_text)
                            
                            matching_entities, weighted_matches = get_matching_entities(new_entities, candidate_entities)
                            
                            if len(matching_entities) >= MIN_SHARED_ENTITIES:
                                similarity = candidate.get('similarity', 0)
                                
                                # Apply entity matching bonus
                                entity_bonus = min(0.1, weighted_matches * 0.02)  # Cap at 0.1 bonus
                                adjusted_similarity = similarity + entity_bonus
                                
                                if adjusted_similarity > highest_similarity:
                                    highest_similarity = adjusted_similarity
                                    best_match = article_obj
                                    print(f"Found better match: {article_obj.title} with similarity {adjusted_similarity:.3f}")
                        
                        if best_match:
                            return best_match, "vector_similarity"
            except Exception as e:
                print(f"Error in vector-based similarity search: {e}")
        
        # Fall back to traditional SBERT method if vector search didn't find anything
        print(f"Searching for similar articles using traditional method")
        
        # Get articles to compare
        comparison_articles = session.query(Article).filter(
            Article.fetched_at >= time_threshold,
            Article.status != 'excluded'
        ).all()

        if not comparison_articles:
            return None, None

        # Get new article text and entities
        new_article_text = f"{new_article.title} {new_article.summary or ''}"
        new_entities = extract_main_entities(new_article_text)

        # Early check - if not enough entities, skip SBERT entirely
        if len(new_entities) < MIN_SHARED_ENTITIES:
            print(f"Article doesn't have enough entities ({len(new_entities)}), skipping SBERT: {new_article.title}")
            return None, None

        # Filter candidates based on entity matching first
        candidates = []
        candidate_entities = []
        candidate_texts = []

        for existing in comparison_articles:
            existing_text = f"{existing.title} {existing.summary or ''}"
            existing_entities = extract_main_entities(existing_text)

            # Check if potential match based on entities
            matching_entities, weighted_matches = get_matching_entities(new_entities, existing_entities)

            # If not enough entity matches, skip this candidate
            if len(matching_entities) < MIN_SHARED_ENTITIES:
                continue

            # Add as potential candidate
            candidates.append(existing)
            candidate_entities.append(existing_entities)
            candidate_texts.append(existing_text)

        if not candidates:
            print(f"No candidates with matching entities found for: {new_article.title}")
            return None, None

        print(f"Found {len(candidates)} potential matching candidates for article")

        # === Hybrid I1 scoring: 0.7 × SBERT + 0.3 × TF-IDF, threshold 0.55 ===
        # Benchmark v3 showed F1 0.64 vs previous 0.25 (greedy SBERT 0.3 + entity).
        # Person bonus (1.2×) removed — caused false-positive groupings.
        # Threshold raised from 0.3 → 0.55 to exclude noise.
        semantic_similarities = similarity_matcher.compute_batch_similarities(
            new_article_text, candidate_texts
        )

        # TF-IDF cosine on the same candidate set (local fit per call, ~5ms for 50 candidates)
        try:
            from sklearn.feature_extraction.text import TfidfVectorizer
            from sklearn.preprocessing import normalize as _normalize
            corpus = [new_article_text] + candidate_texts
            tfidf_mat = TfidfVectorizer(
                max_features=5000, ngram_range=(1, 2), min_df=1, max_df=0.95
            ).fit_transform(corpus)
            tfidf_mat = _normalize(tfidf_mat, norm="l2", axis=1)
            new_vec = tfidf_mat[0]
            tfidf_sims = (tfidf_mat[1:] @ new_vec.T).toarray().flatten()
        except Exception as e:
            print(f"TF-IDF computation failed, falling back to entity-overlap: {e}")
            tfidf_sims = None

        best_match = None
        highest_score = 0
        match_details = None
        # Tuned 2026-05-04 via empirical benchmark (data/threshold_benchmark.json):
        # 59 LLM-labeled pairs showed F1-optimal at 0.50 (recall=1.0, precision=0.18).
        # We use 0.55 + SBERT_FLOOR 0.65 + entity-overlap ≥ MIN_SHARED_ENTITIES
        # (already filtered upstream) to balance precision vs recall.
        # 0.72 was too strict — missed legitimate pairs like
        # "WPMU DEV Launches Unlimited" + "WPMU DEV Unlimited: Hosting 60 sites".
        HYBRID_THRESHOLD = 0.55

        for idx, semantic_sim in enumerate(semantic_similarities):
            # Early skip if semantic similarity is very low (saves the TF-IDF check)
            if semantic_sim < 0.30:
                continue

            existing = candidates[idx]
            existing_entities = candidate_entities[idx]
            matching_entities, weighted_matches = get_matching_entities(new_entities, existing_entities)

            # Hybrid score: 0.7 SBERT + 0.3 TF-IDF (or entity-overlap as fallback)
            if tfidf_sims is not None:
                tfidf_sim = float(tfidf_sims[idx])
                hybrid_score = 0.7 * float(semantic_sim) + 0.3 * tfidf_sim
                second_signal_label = "tfidf"
                second_signal_value = tfidf_sim
            else:
                entity_overlap = weighted_matches / max(len(new_entities), 1)
                hybrid_score = 0.7 * float(semantic_sim) + 0.3 * float(entity_overlap)
                second_signal_label = "entity_overlap"
                second_signal_value = entity_overlap

            # SBERT floor: prevents TF-IDF dominating when titles share
            # template phrasing (e.g. "300+ Funded {X} Startups {YEAR}").
            # Lowered from 0.70 → 0.65 after benchmark — 0.70 missed real
            # pairs like "Building wildlife feed with Claude Code"
            # ↔ "Building iNaturalist Sightings tool with Claude Code"
            # (sbert=0.505). Entity-overlap requirement upstream protects
            # against most false positives.
            SBERT_FLOOR = 0.65

            # Threshold: combined score >= HYBRID_THRESHOLD AND SBERT >= floor
            if (hybrid_score >= HYBRID_THRESHOLD
                    and float(semantic_sim) >= SBERT_FLOOR
                    and hybrid_score > highest_score):
                highest_score = hybrid_score
                best_match = existing
                match_details = {
                    'semantic_sim': float(semantic_sim),
                    second_signal_label: second_signal_value,
                    'weighted_matches': weighted_matches,
                    'hybrid_score': hybrid_score,
                }

        if best_match:
            print(f"\nBest match found: {best_match.title}")
            print(f"Score: {highest_score:.3f}")

        return (best_match, "traditional") if best_match else (None, None)

    except Exception as e:
        print(f"Error in find_similar_article: {e}")
        return None, None


def generate_group_summary(articles, together_client, historical_context=None):
    """Consolidate several articles about the same story into one summary.

    Uses ===SECTION=== delimiters so the parser survives the LLM adding
    markdown, writing content on the label line, or breaking the summary into
    paragraphs. Returns title, summary, display_tags, grouping_tags, the score
    defaults, and historical_analysis (when RAG context is supplied).
    """
    model = os.getenv("LLM_MODEL", "openai/gpt-oss-120b")
    has_history = bool(historical_context)

    import perspective
    show_perspective = perspective.ENABLED and len(articles) >= 2
    stances = {a: perspective.resolve_stance(a) for a in articles} if show_perspective else {}

    parts = [
        "You are a news editor. Consolidate the following articles, which cover",
        "the same story, into one item. Use exactly the format below with",
        "===SECTION=== as the delimiter. No markdown stars, no quotes around",
        "labels, no emojis.",
        "",
        "Write everything in English. If a source is in another language,",
        "translate the substance — don't leave source-language fragments.",
        "",
        "===TITLE===",
        "[short fact-based headline, max 70 characters]",
        "",
        "===SUMMARY===",
        "[200-350 words. Combine all sources: who, what, where, when, how, why.",
        " Include numbers, versions and concrete details. Split into 3-5 paragraphs",
        " separated by a blank line. Write it as a report, not 'according to article 1'.]",
        "",
        "===TAGS===",
        "[exactly 5 comma-separated tags: main actor/org, area, technology, event type, theme]",
        "",
    ]

    if has_history:
        parts += [
            "===CONTEXT===",
            "[80-120 words on how this topic has evolved, based on the prior articles",
            " listed below. If there's too little to say: 'Insufficient prior context.']",
            "",
        ]

    if show_perspective:
        parts += perspective.prompt_section() + [""]

    parts.append("===DATA===")
    for i, article in enumerate(articles, 1):
        stance_tag = f", {stances[article]}" if show_perspective else ""
        parts.append(f"\nARTICLE {i} (source: {article.source}{stance_tag}):")
        parts.append(f"Title: {article.title}")
        parts.append(f"Content: {article.summary or '(missing content)'}")

    if has_history:
        parts.append("\n--- Prior articles for context ---")
        for i, ctx in enumerate(historical_context[:5], 1):
            date_str = ""
            if 'fetched_at' in ctx:
                try:
                    d = datetime.fromisoformat(ctx['fetched_at'].replace('Z', '+00:00'))
                    date_str = d.strftime("%Y-%m-%d")
                except Exception:
                    date_str = ctx.get('fetched_at', '')
            parts.append(f"\nPRIOR {i} ({date_str}, {ctx.get('source', 'unknown')}):")
            parts.append(f"Title: {ctx.get('title', '')}")
            parts.append(f"Content: {(ctx.get('summary') or '')[:200]}")

    parts.append("\nRespond using exactly the format above. Start with ===TITLE===, no preamble.")
    consolidated_prompt = "\n".join(parts)

    # Fallback scores if the LLM scorer isn't run / parsing fails. Kept moderate
    # so an article only scores high when the scorer actively rates it high.
    scores = {
        'technical_relevance': 5, 'actionability': 4, 'technical_depth': 5,
        'breaking_change': 3, 'production_impact': 4, 'freshness': 6, 'cve_severity': 0,
    }

    try:
        # 4000 tokens — 2000 truncated long summaries mid-paragraph.
        consolidated_response = chat_gpt(
            consolidated_prompt, client=together_client, model=model,
            max_tokens=4000, temperature=0.3,
        )
        result = parse_consolidated_response(consolidated_response)
        return {
            'title': result.get('title', "Aggregated story")[:MAX_TITLE_LENGTH],
            'summary': result.get('summary', "No summary available")[:MAX_SUMMARY_LENGTH],
            'display_tags': result.get('tags', "Topic, Tag")[:MAX_TITLE_LENGTH],
            'grouping_tags': ','.join(t.lower().replace(' ', '') for t in result.get('tags', "Topic, Tag").split(','))[:MAX_TITLE_LENGTH],
            'quality_scores': {k: scores[k] for k in ['technical_relevance', 'actionability', 'technical_depth', 'breaking_change']},
            'relevance_scores': {k: scores[k] for k in ['production_impact', 'freshness', 'cve_severity']},
            'historical_analysis': result.get('historical_context'),
            'perspective_comparison': result.get('perspective') if show_perspective else None,
        }
    except Exception as e:
        print(f"Error generating consolidated summary: {e}")
        return {
            'title': "Aggregated story",
            'summary': "No summary available",
            'display_tags': "Topic, Tag",
            'grouping_tags': "topic,tag",
            'quality_scores': {k: scores[k] for k in ['technical_relevance', 'actionability', 'technical_depth', 'breaking_change']},
            'relevance_scores': {k: scores[k] for k in ['production_impact', 'freshness', 'cve_severity']},
            'historical_analysis': None,
            'perspective_comparison': None,
        }

def _strip_md(text):
    """Strip markdown spillover (bold/italic/code/blockquote/heading markers).

    LLMs often emit `**TITLE:**` even when the prompt asks for plain text, and
    sometimes lead with a stray `**`/`*`. We use ===SECTION=== delimiters, so
    markdown headings get stripped too.
    """
    if not text:
        return text
    text = re.sub(r'\*{1,3}', '', text)            # bold/italic
    text = re.sub(r'`+', '', text)                 # inline code
    text = re.sub(r'^\s*>\s*', '', text, flags=re.MULTILINE)   # blockquote prefix
    text = re.sub(r'^\s*#{1,6}\s+', '', text, flags=re.MULTILINE)  # headings
    return text.strip()


def parse_consolidated_response(response):
    """Pull title / summary / tags / context out of a generate_group_summary reply.

    Tolerant of markdown spillover (`**===TITLE===**`), extra whitespace around
    labels, skipped optional sections, and truncated replies (last section empty).
    """
    result = {}
    if not response:
        return result

    try:
        clean = _strip_md(response)

        def extract_section(name, text):
            pattern = rf'={{2,}}\s*{name}\s*={{2,}}\s*\n?(.*?)(?=\n={{2,}}|\Z)'
            m = re.search(pattern, text, re.DOTALL | re.IGNORECASE)
            return m.group(1).strip() if m else None

        title = extract_section('TITLE', clean)
        summary = extract_section('SUMMARY', clean)
        tags = extract_section('TAGS', clean)
        context = extract_section('CONTEXT', clean)

        if title:
            # Strip stray quotes; keep only the first line.
            title = title.strip().strip('"\'').strip().split('\n')[0].strip()
            if len(title) >= 3:
                result['title'] = title

        if summary:
            summary = re.sub(r'\n{3,}', '\n\n', summary).strip()
            if len(summary) >= 30:
                result['summary'] = summary

        if tags:
            tags = tags.split('\n')[0].strip().strip('[]').strip()
            if ',' in tags:
                result['tags'] = tags

        if context and len(context) > 20 and 'insufficient' not in context.lower()[:30]:
            result['historical_context'] = context

        perspective_block = extract_section('PERSPECTIVE', clean)
        if perspective_block:
            import perspective as _persp
            stance_keys = list(_persp.get_preset()["stances"].keys())
            labels_alt = "|".join(re.escape(s) for s in stance_keys)
            comp = {}
            for stance in stance_keys:
                m = re.search(
                    rf'(?:^|\n)\s*{re.escape(stance)}\s*:?\s*(.+?)(?=\n\s*(?:{labels_alt})\s*:|\Z)',
                    perspective_block, re.DOTALL | re.IGNORECASE,
                )
                if m:
                    txt = m.group(1).strip().strip('[]').strip()
                    # Skip the "no X coverage" placeholders.
                    if txt and not txt.lower().startswith(('no ', 'none', 'n/a')):
                        comp[stance] = txt
            if comp:
                result['perspective'] = comp

        if 'title' not in result:
            print(f"Warning: no title in consolidated response. Snippet: {clean[:200]!r}")
        if 'summary' not in result:
            print(f"Warning: no summary in consolidated response. Snippet: {clean[:200]!r}")

    except Exception as e:
        print(f"Error parsing consolidated response: {e}")

    return result

def check_urls_in_timeframe(urls, session, time_window_hours=TIME_WINDOW_HOURS):
    """
    Check if any URLs exist in the database within the specified time window.

    Args:
        urls: List of URLs to check
        session: Database session
        time_window_hours: Hours to look back (default from constants)

    Returns:
        dict: Mapping of URLs to their existing Article objects (if found)
    """
    if not urls:
        return {}

    # Calculate cutoff time
    cutoff_time = datetime.now(pytz.UTC) - timedelta(hours=time_window_hours)

    # Create OR conditions for URL checks in sources_tags
    from sqlalchemy import or_
    url_conditions = [Article.link.in_(urls)]
    for url in urls:
        url_conditions.append(Article.sources_tags.like(f'%{url}%'))

    # Query for articles matching any URL condition
    existing_articles = session.query(Article).filter(
        Article.fetched_at >= cutoff_time,
        Article.status != 'excluded',
        or_(*url_conditions)
    ).all()

    # Create mapping of URLs to existing articles
    url_map = {}

    for article in existing_articles:
        # Check direct link
        if article.link in urls:
            url_map[article.link] = article

        # Check sources_tags
        if article.sources_tags:
            for source_tag in article.sources_tags.split(','):
                for url in urls:
                    if url in source_tag:
                        url_map[url] = article

    return url_map


def process_article_match(existing_article, new_article, session, ai_scorer, together_client=None):
    """Process article match with RAG integration and fixed source grouping"""
    try:
        print(f"\nProcessing article match:")
        print(f"Existing article: {existing_article.title}")
        print(f"New article: {new_article.title}")

        # Initialize RAG engine if available (workers skip to avoid SQLite deadlock)
        from models import Article
        rag_available = False
        rag_engine = None
        if os.getenv("WORKER_ENABLE_RAG", "0") == "1" or _is_flask_context():
            try:
                from core.rag_engine import RAGEngine
                rag_engine = RAGEngine()
                rag_available = True
            except Exception as e:
                print(f"RAG engine not available: {e}")
                rag_available = False

        # 1. Collect all URLs to check
        urls_to_check = set()
        urls_to_check.add(new_article.link)

        # Add URLs from new article's grouped_original_titles
        if new_article.grouped_original_titles:
            if isinstance(new_article.grouped_original_titles, str):
                try:
                    new_titles = json.loads(new_article.grouped_original_titles)
                except json.JSONDecodeError:
                    print("Warning: Could not parse new article grouped_original_titles JSON")
                    new_titles = {}
            else:
                new_titles = new_article.grouped_original_titles

            for source_entries in new_titles.values():
                if isinstance(source_entries, list):
                    for entry in source_entries:
                        if isinstance(entry, dict) and 'url' in entry:
                            urls_to_check.add(entry['url'])
                        elif isinstance(entry, str):
                            urls_to_check.add(entry)

        # 2. Initialize current titles from existing article
        try:
            if existing_article.grouped_original_titles is None:
                current_titles = {}
            elif isinstance(existing_article.grouped_original_titles, str):
                current_titles = json.loads(existing_article.grouped_original_titles)
            else:
                current_titles = existing_article.grouped_original_titles.copy()
        except json.JSONDecodeError:
            print("Warning: Could not parse existing article grouped_original_titles JSON")
            current_titles = {}

        # 3. Track used URLs from existing article
        used_urls = set()
        for source_entries in current_titles.values():
            if isinstance(source_entries, list):
                for entry in source_entries:
                    if isinstance(entry, dict) and 'url' in entry:
                        used_urls.add(entry['url'])
                    elif isinstance(entry, str):
                        used_urls.add(entry)

        # 4. Process new article's entries
        new_source = new_article.source_label  # never None — resolves via FK
        if new_source not in current_titles:
            current_titles[new_source] = []

        # Check if this specific URL already exists
        url_exists = False
        for entry in current_titles[new_source]:
            if isinstance(entry, dict) and entry.get('url') == new_article.link:
                url_exists = True
                break

        # Only add if URL doesn't already exist
        if not url_exists and new_article.link not in used_urls:
            new_entry = {
                "title": new_article.title,
                "url": new_article.link,
                "summary": new_article.summary,
                "added_at": datetime.now(pytz.UTC).isoformat()
            }
            current_titles[new_source].append(new_entry)
            used_urls.add(new_article.link)

        # 5. Update sources_tags
        sources_tags = set()
        for source, entries in current_titles.items():
            if isinstance(entries, list) and source != 'youtube_videos':
                for entry in entries:
                    if isinstance(entry, dict) and 'url' in entry:
                        sources_tags.add(f"{source}: {entry['url']}")
                    elif isinstance(entry, str):
                        sources_tags.add(f"{source}: {entry}")

        # 6. Update article with grouped data
        existing_article.grouped_original_titles = current_titles
        existing_article.sources_tags = ','.join(sorted(sources_tags))

        # Get count of unique sources
        grouped_sources_count = len([src for src in current_titles.keys() if src != 'youtube_videos'])
        print(f"\nTotal unique sources in group: {grouped_sources_count}")

        # Check article count after adding new article
        total_articles = sum(len(entries) for source, entries in current_titles.items()
                             if source != 'youtube_videos')

        # Only search for videos if we have 3 or more articles and no video yet
        if total_articles >= 3:
            if 'youtube_videos' not in current_titles:
                current_titles['youtube_videos'] = []

            if youtube_handler and not current_titles['youtube_videos']:
                # Extract entities from the group article
                article_text = f"{existing_article.title} {existing_article.summary or ''}"
                article_entities = extract_main_entities(article_text)

                # Pass the entities to find_matching_video
                video_info = youtube_handler.find_matching_video(
                    existing_article.title,
                    entities=article_entities
                )

                if video_info:
                    logger.info(f"Found matching video for article group: {video_info['title']}")
                    current_titles['youtube_videos'].append({
                        "video_id": video_info['id'],
                        "title": video_info['title'],
                        "channel": video_info['channel'],
                        "published_at": video_info['published_at'],
                        "added_at": datetime.now(pytz.UTC).isoformat()
                    })

        existing_article.grouped_original_titles = current_titles

        # 7. If RAG is available, find historical context
        historical_context = []
        if rag_available:
            try:
                historical_context = rag_engine.find_historical_context(existing_article)
                if historical_context:
                    existing_article.related_articles_ids = [a.get('id') for a in historical_context if a.get('id')]
                    print(f"Found {len(historical_context)} historical context articles")
                    
                    # Store context data without overwriting existing data
                    if existing_article.context_data is None:
                        existing_article.context_data = {}
                    elif isinstance(existing_article.context_data, str):
                        try:
                            existing_article.context_data = json.loads(existing_article.context_data)
                        except:
                            existing_article.context_data = {}
                    
                    # Preserve any existing context_data while we update.
                    existing_article.context_data.update({
                        'historical_count': len(historical_context),
                        'processed_at': datetime.now(pytz.UTC).isoformat(),
                        'sources_count': grouped_sources_count
                    })
                    # SQLAlchemy ser inte dict-mutation utan flag_modified
                    from sqlalchemy.orm.attributes import flag_modified
                    flag_modified(existing_article, 'context_data')
            except Exception as e:
                print(f"Error finding historical context: {e}")

        # 8. Special handling for 2 or more sources
        if grouped_sources_count >= 2 and together_client:
            print(f"\nGenerating unified summary for {grouped_sources_count} sources")

            # Create temporary articles for summary generation
            summary_articles = []
            for source, entries in current_titles.items():
                if isinstance(entries, list) and source != 'youtube_videos':
                    for entry in entries:
                        if isinstance(entry, dict):
                            from sources_seed import get_source_id_by_name
                            article = Article(
                                title=entry.get('title', ''),
                                summary=entry.get('summary', ''),
                                source_id=get_source_id_by_name(session, source),
                                link=entry.get('url', '')
                            )
                            summary_articles.append(article)

            if summary_articles:
                # Generate unified summary with historical context
                try:
                    updated_content = generate_group_summary(summary_articles, together_client, historical_context)

                    # Handle updates based on approval status
                    if getattr(existing_article, 'approved', False):
                        print("\nArticle is approved - preparing update data")
                        try:
                            update_data = json.loads(existing_article.update_data) if existing_article.update_data else {}
                        except json.JSONDecodeError:
                            update_data = {}

                        update_data.update({
                            'title': updated_content['title'],
                            'summary': updated_content['summary'],
                            'display_tags': updated_content['display_tags'],
                            'grouping_tags': updated_content['grouping_tags'],
                            'sources_tags': existing_article.sources_tags,
                            'grouped_original_titles': current_titles,
                        })
                        
                        context_data = {}
                        if existing_article.context_data:
                            if isinstance(existing_article.context_data, str):
                                try:
                                    context_data = json.loads(existing_article.context_data)
                                except:
                                    context_data = {}
                            else:
                                context_data = existing_article.context_data.copy()
                                
                        # Update with new values
                        context_data.update({
                            'historical_count': len(historical_context) if historical_context else 0,
                            'processed_at': datetime.now(pytz.UTC).isoformat(),
                            'sources_count': grouped_sources_count,
                        })
                        
                        # Add historical analysis if available
                        if 'historical_analysis' in updated_content and updated_content['historical_analysis']:
                            context_data['historical_analysis'] = updated_content['historical_analysis']
                        if updated_content.get('perspective_comparison'):
                            context_data['perspective_comparison'] = updated_content['perspective_comparison']

                        # Include context_data in the update_data
                        update_data['context_data'] = context_data
                        
                        existing_article.update_data = json.dumps(update_data)
                        existing_article.has_unreviewed_updates = True
                        existing_article.status = 'update_pending'
                    else:
                        print("\nArticle not approved - applying updates directly")
                        existing_article.title = updated_content['title']
                        existing_article.summary = updated_content['summary']
                        existing_article.display_tags = updated_content['display_tags']
                        existing_article.grouping_tags = updated_content['grouping_tags']
                        existing_article.status = 'pending'

                        # Store historical analysis in context_data
                        context_data = {}
                        if existing_article.context_data:
                            if isinstance(existing_article.context_data, str):
                                try:
                                    context_data = json.loads(existing_article.context_data)
                                except:
                                    context_data = {}
                            else:
                                context_data = existing_article.context_data
                                    
                        context_data.update({
                            'historical_count': len(historical_context) if historical_context else 0,
                            'processed_at': datetime.now(pytz.UTC).isoformat(),
                            'sources_count': grouped_sources_count,
                        })
                        
                        # Add historical analysis if available
                        if 'historical_analysis' in updated_content and updated_content['historical_analysis']:
                            context_data['historical_analysis'] = updated_content['historical_analysis']
                        if updated_content.get('perspective_comparison'):
                            context_data['perspective_comparison'] = updated_content['perspective_comparison']
                            
                        existing_article.context_data = context_data
                        # SQLAlchemy doesn't track in-place mutation of a JSON
                        # column without flag_modified.
                        from sqlalchemy.orm.attributes import flag_modified
                        flag_modified(existing_article, 'context_data')

                        try:
                            db.session.commit()
                        except Exception as e:
                            print(f"Error committing context_data: {e}")
                            db.session.rollback()

                        # Calculate AI score
                        try:
                            ai_score = ai_scorer.score_group(
                                summary_articles,
                                gpt_scores=updated_content.get('quality_scores', {}),
                                gpt_relevance=updated_content.get('relevance_scores', {}),
                                together_client=together_client
                            )
                            existing_article.ai_score = ai_score
                            existing_article.ai_status = 'important' if ai_score >= 0.7 else 'standard'
                        except Exception as e:
                            print(f"Error calculating AI score: {e}")
                except Exception as e:
                    print(f"Error generating group summary: {e}")

        # 9. Update source criticism
        try:
            source_criticisms = {}
            if existing_article.source_criticism:
                try:
                    source_criticisms = json.loads(existing_article.source_criticism)
                except json.JSONDecodeError:
                    pass

            for source in current_titles.keys():
                if source not in source_criticisms and source != 'youtube_videos':
                    criticism = get_source_criticism(source)
                    if criticism and criticism != "No criticism available.":
                        source_criticisms[source] = criticism
                        print(f"Added criticism for {source}")

            existing_article.source_criticism = json.dumps(source_criticisms)
        except Exception as e:
            print(f"Error updating source criticism: {e}")

        # 10. Generate embedding if available
        if rag_available:
            try:
                embedding = rag_engine.get_embedding(existing_article)
                if embedding:
                    existing_article.embedding_vector = embedding
                    print(f"Generated embedding for article")
            except Exception as e:
                print(f"Error generating embedding: {e}")

        # 11. Update last_updated timestamp
        existing_article.last_updated = datetime.now(pytz.UTC)

        # 12. Final state logging
        print(f"\nFinal article state:")
        print(f"Title: {existing_article.title}")
        print(f"Total sources: {len(current_titles) - ('youtube_videos' in current_titles)}")
        print(f"Total URLs: {len(used_urls)}")
        print(f"Sources tags: {existing_article.sources_tags}")
        print(f"Historical context articles: {len(historical_context)}")

        # 13. Flush and index in vector database
        try:
            session.flush()
            print("\nSuccessfully flushed changes to database")
            
            # Index in vector database if RAG is available
            if rag_available:
                try:
                    rag_engine.index_article(existing_article)
                    print(f"Article indexed in vector database")
                except Exception as e:
                    print(f"Error indexing article in vector database: {e}")
            
            # Log grouping decision for this match
            grouping_logger.grouping_decision(
                "updated_existing_group",
                new_article,
                group=existing_article,
                reason=f"Updated group with {grouped_sources_count} sources"
            )
            
            return existing_article
        except Exception as e:
            print(f"Error flushing session: {e}")
            session.rollback()
            raise

    except Exception as e:
        print(f"Error in process_article_match: {e}")
        session.rollback()
        raise

    except Exception as e:
        print(f"Error in process_article_match: {e}")
        session.rollback()
        raise


def create_new_article(article, session, ai_scorer, together_client, max_retries=3):
    """Create new article entry with RAG integration"""
    attempt = 0
    while attempt < max_retries:
        try:
            # Initialize RAG engine if available (workers skip to avoid SQLite deadlock)
            rag_available = False
            rag_engine = None
            if os.getenv("WORKER_ENABLE_RAG", "0") == "1" or _is_flask_context():
                try:
                    rag_engine = RAGEngine()
                    rag_available = True
                except Exception as e:
                    print(f"RAG engine not available: {e}")
                    rag_available = False

            # Calculate initial AI score
            initial_score = ai_scorer.score_group([article], together_client=together_client)
            article.ai_score = initial_score
            article.ai_status = 'important' if initial_score >= 0.7 else 'standard'
            print(f"Initial AI score for {article.title}: {initial_score} ({article.ai_status})")

            article.group_id = str(uuid.uuid4())
            article.version = 1
            article.status = 'pending'

            # Handle grouped_original_titles - preserve original RSS title
            current_titles = {}

            # If we have existing grouped_original_titles, use those
            if article.grouped_original_titles:
                if isinstance(article.grouped_original_titles, str):
                    current_titles = json.loads(article.grouped_original_titles)
                else:
                    current_titles = article.grouped_original_titles.copy()

                # Ensure the source exists
                src_key = article.source_label  # never None
                if src_key not in current_titles:
                    current_titles[src_key] = []

                # Only add if not already present
                if not any(entry.get("url") == article.link for entry in current_titles.get(src_key, [])):
                    current_titles[src_key].append({
                        "title": article.title,  # This should be the original RSS title
                        "url": article.link,
                        "added_at": datetime.now(pytz.UTC).isoformat()
                    })
            else:
                # Initialize with just this article's original RSS data
                current_titles = {
                    article.source_label: [{
                        "title": article.title,  # Original RSS title
                        "url": article.link,
                        "added_at": datetime.now(pytz.UTC).isoformat()
                    }]
                }

            article.grouped_original_titles = current_titles

            # Set sources_tags to match grouped_original_titles exactly
            sources_tags = []
            for source, entries in current_titles.items():
                for entry in entries:
                    sources_tags.append(f"{source}: {entry['url']}")
            article.sources_tags = ','.join(sources_tags)

            # Set timestamps
            current_time = datetime.now(pytz.UTC)
            article.fetched_at = current_time
            article.last_updated = current_time

            # Initialize update tracking
            article.has_unreviewed_updates = False
            article.update_data = None

            # Add source criticism only for this article's source
            source_criticism = {
                article.source: get_source_criticism(article.source)
            }
            article.source_criticism = json.dumps(source_criticism)

            # SEO: generate slug. Always regenerate at this point — earlier
            # callers may have set a placeholder slug before group_id was
            # assigned (the legacy "-00000000" suffix bug).
            try:
                from seo_helpers import generate_article_slug
                article.slug = generate_article_slug(article.title, article.group_id)
            except Exception as e:
                print(f"Slug generation failed (non-critical): {e}")

            print(f"\nCreating new article:")
            print(f"Title: {article.title}")
            print(f"Slug: {getattr(article, 'slug', 'none')}")
            print(f"Category ID: {article.main_category_id}")
            print(f"Grouped titles: {article.grouped_original_titles}")

            # STEP 1: Add to database and get ID first
            session.add(article)
            
            try:
                # This assigns an ID to the article
                session.flush()
                print(f"Created article in database with ID: {article.id}")
                
                # STEP 2: If RAG is available, get embedding and find historical context
                if rag_available:
                    try:
                        print(f"Starting RAG processing for article {article.id}")
                        
                        # Get embedding
                        embedding = rag_engine.get_embedding(article)
                        
                        if embedding:
                            # Store embedding
                            article.embedding_vector = embedding
                            
                            # Find historical context
                            try:
                                historical_context = rag_engine.find_historical_context(article)
                                
                                # Store related article IDs
                                article.related_articles_ids = [a.get('id') for a in historical_context if a.get('id')]
                                
                                # Initialize or update context_data
                                if article.context_data is None:
                                    article.context_data = {}
                                elif isinstance(article.context_data, str):
                                    try:
                                        article.context_data = json.loads(article.context_data)
                                    except:
                                        article.context_data = {}
                                
                                # Create a working copy
                                context_data = article.context_data.copy() if isinstance(article.context_data, dict) else {}
                                
                                # Update with new values
                                context_data.update({
                                    'historical_count': len(historical_context),
                                    'processed_at': datetime.now(pytz.UTC).isoformat()
                                })
                                
                                print(f"Found {len(historical_context)} related articles for {article.id}")
                                
                                # If we have historical context and OpenAI client, enhance the summary
                                if historical_context and together_client and article.summary:
                                    try:
                                        # Build prompt with historical context
                                        prompt = rag_engine.build_context_prompt(article, historical_context)
                                        
                                        # Call GPT to enhance summary
                                        enhanced_response = chat_gpt(prompt, client=together_client)
                                        
                                        # Parse the HEADLINE/SUMMARY/TAGS format that
                                        # build_context_prompt asks for.
                                        title_match = re.search(r'HEADLINE:\s*(.+?)(?=\n\s*SUMMARY:|SUMMARY|\n\n|$)', enhanced_response, re.DOTALL)
                                        summary_match = re.search(r'SUMMARY:\s*(.+?)(?=TAGS:|$)', enhanced_response, re.DOTALL)
                                        tags_match = re.search(r'TAGS:\s*(.+?)$', enhanced_response, re.DOTALL)

                                        # Only update if we have good matches
                                        if title_match and summary_match:
                                            article.title = title_match.group(1).strip()
                                            article.summary = summary_match.group(1).strip()

                                            if tags_match:
                                                article.display_tags = tags_match.group(1).strip()
                                                article.grouping_tags = ','.join(t.lower().replace(' ', '') for t in tags_match.group(1).split(','))

                                            # Update article's context_data with our working copy
                                            article.context_data = context_data
                                            print("Enhanced article with historical context")
                                    except Exception as e:
                                        print(f"Error enhancing summary with historical context: {e}")
                                        # Still store working copy with basic context data
                                        article.context_data = context_data
                                else:
                                    # No historical enhancement, but still store working copy with basic context
                                    article.context_data = context_data
                            
                            except Exception as e:
                                print(f"Error finding related articles: {e}")
                            
                            # Commit changes
                            session.commit()
                            print(f"Stored RAG data for article {article.id}")
                            
                            # Index in vector database
                            try:
                                rag_engine.index_article(article)
                                print(f"Indexed article {article.id} in vector database")
                            except Exception as e:
                                print(f"Error indexing in vector database: {e}")
                        else:
                            print(f"No embedding generated for article {article.id}")
                            
                    except Exception as e:
                        print(f"RAG processing error: {e}")
                
                # Return the created article
                return article
                
            except Exception as e:
                print(f"Error flushing session: {e}")
                session.rollback()
                raise

        except Exception as e:
            print(f"Error creating new article on attempt {attempt + 1}: {e}")
            if attempt < max_retries - 1:
                attempt += 1
                time.sleep(2 ** attempt)  # Exponential backoff
                continue
            raise

    raise Exception(f"Failed to create article after {max_retries} attempts")

def process_new_article(article, session, ai_scorer, together_client, similarity_matcher, buffer):
    """Initial processing of new article - adds to buffer after URL checks"""
    try:
        # Check if URL already exists in database
        urls_to_check = [article.link]
        if article.grouped_original_titles:
            try:
                if isinstance(article.grouped_original_titles, str):
                    titles = json.loads(article.grouped_original_titles)
                else:
                    titles = article.grouped_original_titles

                for entries in titles.values():
                    for entry in entries:
                        if isinstance(entry, dict) and 'url' in entry:
                            urls_to_check.append(entry['url'])
                        elif isinstance(entry, str):
                            urls_to_check.append(entry)
            except json.JSONDecodeError:
                print("Warning: Could not parse grouped_original_titles JSON")

        # Check for existing URLs
        url_map = check_urls_in_timeframe(urls_to_check, session)
        if url_map:
            print("Article URLs already exist in database:")
            for url, existing in url_map.items():
                print(f"URL {url} exists in article: {existing.title}")
            return None

        # Add to buffer if no duplicates found
        buffer.add_article(article)
        return article
    except Exception as e:
        print(f"Error processing new article: {e}")
        raise