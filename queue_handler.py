# queue_handler.py
from rq import get_current_job
import os
import time
from rq import Queue
import logging
from datetime import datetime
import json
from pathlib import Path
import pytz
from collections import defaultdict
import re
from typing import Dict, List, Optional
import uuid
import hashlib
import redis

from constants import (
    MAX_QUEUE_SIZE,
    QUEUE_HIGH_WATER_MARK,
    MAIN_CATEGORY_TAGS,
    CATEGORY_ID_TO_NAME,
    QUEUE_SIMILARITY_ORG_THRESHOLD,
    QUEUE_SIMILARITY_DEFAULT_THRESHOLD,
    QUEUE_COMBINED_SIMILARITY_THRESHOLD
)
from models import Article

# Initialize Redis connection
try:
    redis_conn = redis.Redis(
        host=os.getenv('REDIS_HOST', 'localhost'),
        port=int(os.getenv('REDIS_PORT', '6379')),
        decode_responses=True
    )
    print("Connected to Redis")
except Exception as e:
    print(f"Error connecting to Redis: {e}")
    redis_conn = None

# Article routing is by shortest-queue load-balancing (see queue_article),
# NOT by category. These sets are retained only as optional category→queue
# affinity hints and are empty by default.
QUEUE_1_CATEGORIES: set = set()
QUEUE_2_CATEGORIES: set = set()
QUEUE_3_CATEGORIES: set = set()
QUEUE_4_CATEGORIES: set = set()

class ArticleLookupCache:
    """Cache for tracking similar articles across queues"""

    def __init__(self, redis_conn):
        self.redis = redis_conn
        self.cache_duration = 60 * 60 * 6  # 6 hours

    def clean_title(self, title: str) -> str:
        """Clean and normalize title for matching"""
        # Remove special characters and spaces
        clean = re.sub(r'[^a-zA-ZåäöÅÄÖ0-9]', '', title.lower())
        # Normalize common accented characters
        replacements = {
            'å': 'a', 'ä': 'a', 'ö': 'o',
            'é': 'e', 'è': 'e', 'ë': 'e'
        }
        for char, replacement in replacements.items():
            clean = clean.replace(char, replacement)
        return clean

    def generate_key(self, article) -> str:
        """Generate cache key for article"""
        clean_title = self.clean_title(article.title)
        return f"article_lookup:{clean_title}"

    def add_article(self, article, worker_num: int) -> Optional[Dict]:
        """Add article to lookup cache and return existing if found"""
        key = self.generate_key(article)

        # Store article info
        article_data = {
            'id': str(article.id) if article.id else None,
            'title': article.title,
            'worker_num': worker_num,
            'category_id': str(article.main_category_id),
            'timestamp': datetime.now(pytz.UTC).isoformat()
        }

        # Check for existing entry
        existing = self.redis.get(key)
        if existing:
            try:
                return json.loads(existing)
            except json.JSONDecodeError:
                pass

        # Store new entry
        self.redis.setex(
            key,
            self.cache_duration,
            json.dumps(article_data)
        )
        return None

    def find_similar_articles(self, article) -> List[Dict]:
        """Find similar articles across all queues with improved title matching"""
        similar_articles = []
        
        try:
            from difflib import SequenceMatcher
            import re
            
            # Generate base title
            base_title = self.clean_title(article.title)
            title_variations = [base_title]
            
            # Create alternate title versions for improved matching across all categories
            
            # Version with person names removed 
            # (helps match "X appointed as Y" vs "Y appoints X")
            no_names_title = re.sub(r'\b[A-Z][a-z]+ [A-Z][a-z]+\b', '', article.title)
            title_variations.append(self.clean_title(no_names_title))
            
            # Version with common roles/positions normalized
            common_positions = ["ceo", "cto", "cfo", "director", "head", "president",
                                "chief", "lead", "manager", "founder", "spokesperson"]
            
            for position in common_positions:
                if position in article.title.lower():
                    generic_title = article.title.lower().replace(position, "POSITION")
                    title_variations.append(self.clean_title(generic_title))
            
            # First, try exact matches
            for title in title_variations:
                key = f"article_lookup:{title}"
                data = self.redis.get(key)
                if data:
                    try:
                        article_data = json.loads(data)
                        similar_articles.append(article_data)
                    except json.JSONDecodeError:
                        continue
            
            # If no exact matches, try fuzzy matching
            if not similar_articles:
                # Use SCAN instead of KEYS — KEYS is O(N) blocking and can
                # hang Redis at hundreds of keys. SCAN provides incremental
                # iteration (count=100 per batch).
                all_keys = []
                for key in self.redis.scan_iter(match="article_lookup:*", count=100):
                    all_keys.append(key)

                for key in all_keys:
                    if isinstance(key, bytes):
                        key_str = key.decode('utf-8')
                    else:
                        key_str = key
                        
                    stored_title = key_str.replace("article_lookup:", "")
                    
                    # Check each variation against stored title
                    for title in title_variations:
                        similarity = SequenceMatcher(None, title, stored_title).ratio()
                        
                        # Reasonable threshold for good matches across all categories
                        if similarity > 0.7:
                            data = self.redis.get(key)
                            if data:
                                try:
                                    article_data = json.loads(data)
                                    similar_articles.append(article_data)
                                    # Once we found a match, we can stop
                                    break
                                except json.JSONDecodeError:
                                    continue
        except Exception as e:
            print(f"Error in find_similar_articles: {e}")
            
        return similar_articles

class QueueMonitor:
    """Monitor and manage article queues"""

    def __init__(self):
        self.redis_conn = redis_conn  # Use the global redis connection
        self.setup_logging()

        # Initialize lookup cache
        self.lookup_cache = ArticleLookupCache(self.redis_conn)

        # Initialize category counters
        self.category_counters = {
            worker_num: defaultdict(int)
            for worker_num in range(1, 5)
        }

        # Setup queue mappings
        self.queues = {
            i: Queue(f'news_queue_{i}', connection=self.redis_conn)
            for i in range(1, 5)
        }
        self.fetch_queues = {
            i: Queue(f'fetch_queue_{i}', connection=self.redis_conn)
            for i in range(1, 5)
        }

        # Initialize job timing logger
        self.job_timing_logger = logging.getLogger('job_timing')
        self.job_timing_logger.setLevel(logging.INFO)
        timing_handler = logging.FileHandler("logs/job_timing.log")
        timing_handler.setFormatter(logging.Formatter('%(asctime)s - %(message)s'))
        self.job_timing_logger.addHandler(timing_handler)

    def log_job_timing(self, job_id, article_title, worker_num, time_in_queue):
        """Log how long jobs spend in queue"""
        self.job_timing_logger.info(json.dumps({
            'job_id': job_id,
            'article': article_title,
            'worker': worker_num,
            'queue_time_seconds': time_in_queue,
            'timestamp': datetime.now(pytz.UTC).isoformat()
        }))

    def setup_logging(self):
        """Setup logging with both file and console output"""
        log_dir = Path("logs")
        log_dir.mkdir(exist_ok=True)

        category_log = log_dir / "category_distribution.log"
        queue_log = log_dir / "queue_sizes.log"

        formatter = logging.Formatter('%(asctime)s - %(message)s')

        self.category_logger = logging.getLogger('category_monitor')
        self.category_logger.setLevel(logging.INFO)
        category_handler = logging.FileHandler(category_log)
        category_handler.setFormatter(formatter)
        self.category_logger.addHandler(category_handler)

        self.queue_logger = logging.getLogger('queue_monitor')
        self.queue_logger.setLevel(logging.INFO)
        queue_handler = logging.FileHandler(queue_log)
        queue_handler.setFormatter(formatter)
        self.queue_logger.addHandler(queue_handler)

    def update_category_counter(self, worker_num, category_id):
        """Update category counter for specific worker"""
        self.category_counters[worker_num][category_id] += 1

    def log_queue_sizes(self):
        """Log current queue sizes and category distribution"""
        current_time = datetime.now(pytz.UTC)

        queue_sizes = {
            worker_num: {
                'processing': self.queues[worker_num].count,
                'fetch': self.fetch_queues[worker_num].count,
                'categories': dict(self.category_counters[worker_num])
            }
            for worker_num in range(1, 5)
        }

        self.queue_logger.info(json.dumps({
            'timestamp': current_time.isoformat(),
            'queue_sizes': queue_sizes
        }))

        print("\nQueue Status Report:")
        print(f"Time: {current_time}")
        print("-" * 50)

        for worker_num in range(1, 5):
            sizes = queue_sizes[worker_num]
            print(f"\nWorker {worker_num}:")
            print(f"Processing Queue: {sizes['processing']}")
            print(f"Fetch Queue: {sizes['fetch']}")
            print("\nCategory Distribution:")

        # In log_queue_sizes method
        for category_id, count in sizes['categories'].items():
            category_name = CATEGORY_ID_TO_NAME.get(category_id, 'Unknown')
            print(f"{category_name}: {count}")

            if sizes['processing'] > QUEUE_HIGH_WATER_MARK:
                print(f"WARNING: Worker {worker_num} processing queue above high water mark!")
            if sizes['fetch'] > QUEUE_HIGH_WATER_MARK:
                print(f"WARNING: Worker {worker_num} fetch queue above high water mark!")

# Create global monitor instance
queue_monitor = QueueMonitor()

def queue_article(article, session, similarity_matcher=None, ai_scorer=None):
    """Queue article to any available worker with improved similarity detection"""
    # Prepare article data
    article_data = {
        'title': article.title,
        'link': article.link,
        'summary': article.summary,
        # source_id is the FK to Source-table; source_name is a fallback string
        # for the worker to look up source_id again if needed (hybrid_property
        # article.source returns None pre-commit since source_obj isn't loaded).
        'source_id': getattr(article, 'source_id', None),
        'source_name': article.source_obj.display_name if getattr(article, 'source_obj', None) else None,
        'display_tags': article.display_tags,
        'grouping_tags': article.grouping_tags,
        'image_url': article.image_url,
        'fetched_at': article.fetched_at.isoformat() if article.fetched_at else None,
        'main_category_id': str(article.main_category_id),
        'category_motivation': article.category_motivation,
        'grouped_original_titles': article.grouped_original_titles,
        # stack-relevance fields — so worker.py can persist them
        'action_signal': getattr(article, 'action_signal', None),
        'relevance_score': getattr(article, 'relevance_score', None),
        'customer_impact': getattr(article, 'customer_impact', None),
        'tldr_for_dev': getattr(article, 'tldr_for_dev', None),
        'tech_category': getattr(article, 'tech_category', None),
        'key_changes': getattr(article, 'key_changes', None),
        'what_to_do_now': getattr(article, 'what_to_do_now', None),
        'stack_tags': getattr(article, 'stack_tags', None),
        'action_deadline': article.action_deadline.isoformat() if getattr(article, 'action_deadline', None) else None,
        'author': getattr(article, 'author', None),
        'original_text': getattr(article, 'original_text', None),
    }

    # NEW: Check for very recent similar articles (last 30 minutes)
    target_worker = None
    try:
        from difflib import SequenceMatcher
        from datetime import timedelta
        thirty_mins_ago = datetime.now(pytz.UTC) - timedelta(minutes=30)
        
        # First try same category for efficiency, then try across categories
        recent_articles = session.query(Article).filter(
            Article.fetched_at >= thirty_mins_ago,
            Article.status != 'excluded'
        ).order_by(Article.fetched_at.desc()).limit(20).all()
        
        for recent in recent_articles:
            # Quick title similarity check
            title_sim = SequenceMatcher(None, article.title.lower(), recent.title.lower()).ratio()
            
            # Check summary similarity for stronger matching
            summary_sim = 0.0
            if article.summary and recent.summary:
                summary_sim = SequenceMatcher(None, article.summary[:100].lower(), 
                                             recent.summary[:100].lower()).ratio()
            
            # Combined similarity score
            combined_sim = (title_sim * 0.7) + (summary_sim * 0.3)
            
            # Check for organizations or key entities in title
            contains_org = any(org in article.title.lower() for org in 
                            ["reuters", "ap", "tt", "aftonbladet", "expressen", "svt", "dn", "svd"])
            
            # Adaptive matching threshold - adjust for titles containing organizations
            matching_threshold = QUEUE_SIMILARITY_ORG_THRESHOLD if contains_org else QUEUE_SIMILARITY_DEFAULT_THRESHOLD
            
            if title_sim > matching_threshold or combined_sim > QUEUE_COMBINED_SIMILARITY_THRESHOLD:
                print(f"Found recent similar article: {recent.title}")
                print(f"Title similarity: {title_sim:.2f}, Combined: {combined_sim:.2f}")
                
                # Try to find which worker processed this article. RQ's
                # fetch_job can fail when a queued job's payload contains
                # non-utf8 bytes; catch per-job to keep the pre-check robust.
                for worker_num in range(1, 5):
                    queue = Queue(f'news_queue_{worker_num}', connection=redis_conn)
                    jobs = queue.get_job_ids()

                    for job_id in jobs:
                        try:
                            job = queue.fetch_job(job_id)
                        except Exception:
                            continue
                        if job and job.args and len(job.args) > 0:
                            job_article_data = job.args[0]
                            if isinstance(job_article_data, dict) and \
                               job_article_data.get('group_id') == recent.group_id:
                                target_worker = worker_num
                                print(f"Routing to same worker ({target_worker}) for similar article")
                                break

                    if target_worker:
                        break
                
                if target_worker:
                    break
    except Exception as e:
        print(f"Error in similarity pre-check: {e}")
        # Continue with normal processing if pre-check fails

    # Default worker selection if no similar article found
    if not target_worker:
        # Find worker with shortest queue
        min_queue_size = float('inf')
        
        for worker_num in range(1, 5):
            queue = Queue(f'news_queue_{worker_num}', connection=redis_conn)
            size = queue.count
            
            if size < min_queue_size:
                min_queue_size = size
                target_worker = worker_num
        
        # Fallback if all queues are same size
        if min_queue_size == float('inf') or target_worker is None:
            target_worker = (datetime.now().second % 4) + 1
    
    # Update category counter (for monitoring only)
    category_id = str(article.main_category_id)
    queue_monitor.update_category_counter(target_worker, category_id)
    
    # Check queue size before adding
    queue = Queue(f'news_queue_{target_worker}', connection=redis_conn)
    if queue.count >= MAX_QUEUE_SIZE:
        print(f"WARNING: Queue {target_worker} is full ({queue.count}/{MAX_QUEUE_SIZE})")
        return None
    
    # Queue article with timestamp for metrics
    job = queue.enqueue(
        'worker.process_single_article',
        article_data,
        job_timeout='10m',
        meta={'enqueued_at': datetime.now(pytz.UTC).isoformat()}
    )
    
    # Log queue status
    queue_monitor.log_queue_sizes()
    
    return job