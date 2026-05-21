# worker.py - Fixed version
import os
# Limit thread spawning before PyTorch/numpy is imported downstream.
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from datetime import datetime
import pytz
import sys
from rq import Worker, Queue, get_current_job
from redis import Redis
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, scoped_session
from models import Article
from config import config
from article_grouping import (
    SimilarityMatcher,
    find_similar_article,
    process_article_match,
    create_new_article,
)
from ai_news_scorer import AINewsScorer
from llm_client import make_client as _make_llm
import gc
from constants import SIMILARITY_THRESHOLDS

from queue_handler import queue_monitor

# Global instances for expensive resources
_similarity_matcher = None

def get_similarity_matcher():
    """Get or create similarity matcher instance"""
    global _similarity_matcher
    if _similarity_matcher is None:
        try:
            _similarity_matcher = SimilarityMatcher()
            print("SimilarityMatcher initialized successfully")
        except Exception as e:
            print(f"Error initializing SimilarityMatcher: {e}")
            _similarity_matcher = None
    return _similarity_matcher


# Update imports in worker.py
from core.worker_lock import WorkerLockManager
from core.rag_engine import RAGEngine

# Add global instances
_lock_manager = None
_rag_engine = None

def get_lock_manager():
    """Get or create lock manager instance"""
    global _lock_manager
    if _lock_manager is None:
        try:
            _lock_manager = WorkerLockManager()
            print("WorkerLockManager initialized successfully")
        except Exception as e:
            print(f"Error initializing WorkerLockManager: {e}")
            raise
    return _lock_manager

def get_rag_engine():
    """Get or create RAG engine instance.

    NOTE: Workers run as multiple forks (rq forks per job). ChromaDB's
    PersistentClient uses SQLite which doesn't tolerate many concurrent
    writers and deadlocks under load. RAG is only needed by Flask routes
    (/api/article/historical, /api/article/question), so workers skip it
    by default and fall back to SimilarityMatcher (SBERT-direct) for
    article grouping. Set WORKER_ENABLE_RAG=1 to override.
    """
    import os as _os
    if _os.getenv("WORKER_ENABLE_RAG", "0") != "1":
        raise RuntimeError("RAG disabled in workers (set WORKER_ENABLE_RAG=1 to enable)")
    global _rag_engine
    if _rag_engine is None:
        try:
            _rag_engine = RAGEngine()
            print("RAGEngine initialized successfully")
        except Exception as e:
            print(f"Error initializing RAGEngine: {e}")
            raise
    return _rag_engine

def process_single_article(article_data, worker_num=None):
    """Process single article with RAG integration"""
    if worker_num is None:
        worker_num = 1  # Default worker
        
    engine = create_engine(config.SQLALCHEMY_DATABASE_URI, pool_pre_ping=True)
    Session = scoped_session(sessionmaker(bind=engine))
    session = Session()
    
    # Get lock manager
    try:
        lock_manager = get_lock_manager()
    except Exception as e:
        print(f"Error getting lock manager: {e}")
        # Continue without vector lock
        lock_manager = None
    
    # Initialize similarity matcher early
    try:
        similarity_matcher = get_similarity_matcher()
        if similarity_matcher:
            print("Using initialized SimilarityMatcher")
        else:
            print("Warning: No SimilarityMatcher available")
    except Exception as e:
        print(f"Error initializing SimilarityMatcher: {e}")
        similarity_matcher = None
    
    # Initialize RAG engine
    try:
        rag_engine = get_rag_engine()
        rag_available = True
        print("Using initialized RAGEngine")
    except Exception as e:
        print(f"Error initializing RAGEngine: {e}")
        rag_available = False
        rag_engine = None
    
    # Initialize Together client
    try:
        together_client = _make_llm(config.TOGETHER_API_KEYS[worker_num] if worker_num in config.TOGETHER_API_KEYS else config.TOGETHER_API_KEYS[1])
        print(f"Successfully initialized Together client for worker {worker_num}")
    except Exception as e:
        print(f"Error initializing Together client: {e}")
        # This is critical - can't proceed without Together client
        raise
    
    # Only try to acquire lock if lock_manager is available
    acquired = True
    owner_info = None
    if lock_manager:
        try:
            acquired, owner_info = lock_manager.try_lock_article(article_data, worker_num)
        except Exception as e:
            print(f"Error acquiring lock: {e}")
            # Continue without lock
            acquired = True
    
    if not acquired:
        print(f"Worker {worker_num}: Similar article being processed by worker {owner_info.get('worker_id')}")
        print(f"Title: {owner_info.get('title')}")
        print(f"Skipping to avoid duplicate processing")
        return None
    
    try:
        print(f"\nWorker {worker_num} processing article: {article_data['title']}")
        start_time = datetime.now(pytz.UTC)
        
        # Calculate time in queue if metadata exists
        job = get_current_job()
        if job and job.meta.get('enqueued_at'):
            enqueued_at = datetime.fromisoformat(job.meta['enqueued_at'])
            time_in_queue = (start_time - enqueued_at).total_seconds()
            print(f"Time in queue: {time_in_queue:.2f} seconds")
            
            # Log queue timing if monitor available
            if 'queue_monitor' in globals():
                queue_monitor.log_job_timing(job.id, article_data['title'], worker_num, time_in_queue)
        
        # AI scorer — DummyScorer by default. AINewsScorer's evaluate_with_llm
        # makes 1 LLM call per article (expensive + redundant now that stack_modifier
        # gives the same signal deterministically). Set USE_AI_SCORER=1 in env to
        # re-enable the old LLM-based scorer.
        import os as _os
        if _os.getenv("USE_AI_SCORER") == "1":
            try:
                ai_scorer = AINewsScorer()
                print(f"Successfully initialized AI scorer (LLM-based)")
            except Exception as e:
                print(f"Error initializing AI scorer: {e}")
                class DummyScorer:
                    def score_group(self, *args, **kwargs): return 0.5
                ai_scorer = DummyScorer()
        else:
            class DummyScorer:
                def score_group(self, *args, **kwargs): return 0.5
            ai_scorer = DummyScorer()
            print(f"AI scorer DISABLED — using DummyScorer (saves LLM cost)")
        
        # Create article object
        # Use source_name (display) for grouped_original_titles keys —
        # those are human-readable labels, not FKs.
        _src_label = article_data.get('source_name') or 'unknown'
        grouped_original_titles = article_data.get('grouped_original_titles') or {
            _src_label: [{
                "title": article_data['title'],
                "url": article_data['link'],
                "summary": article_data.get('summary', ''),
                "added_at": datetime.now(pytz.UTC).isoformat()
            }]
        }
        
        # source_id is set in tasks.py at article-construction; fall back to
        # name-based lookup if it's missing (e.g. legacy queued data).
        source_id = article_data.get('source_id')
        if not source_id:
            from sources_seed import get_source_id_by_name
            source_id = get_source_id_by_name(session, article_data.get('source_name'))
        if not source_id:
            print(f"WARN: Source '{article_data.get('source_name')}' not in DB — saving without source_id")

        # Eagerly load Source object so source_label works before session.add()
        # in create_new_article. Otherwise grouped_original_titles gets an
        # 'unknown' duplicate key (article.source_obj=None, object_session=None).
        source_obj = None
        if source_id:
            from models import Source
            source_obj = session.query(Source).filter_by(id=source_id).first()

        article = Article(
            title=article_data['title'],
            link=article_data['link'],
            summary=article_data['summary'],
            source_id=source_id,
            source_obj=source_obj,
            display_tags=article_data['display_tags'],
            grouping_tags=article_data['grouping_tags'],
            image_url=article_data['image_url'],
            fetched_at=datetime.fromisoformat(article_data['fetched_at']) if article_data['fetched_at'] else None,
            grouped_original_titles=grouped_original_titles,
            sources_tags=f"{_src_label}: {article_data['link']}",
            main_category_id=str(article_data['main_category_id']),
            category_motivation=article_data.get('category_motivation', ''),
            # stack-relevance fields
            action_signal=article_data.get('action_signal'),
            relevance_score=article_data.get('relevance_score'),
            customer_impact=article_data.get('customer_impact'),
            tldr_for_dev=article_data.get('tldr_for_dev'),
            tech_category=article_data.get('tech_category'),
            key_changes=article_data.get('key_changes'),
            what_to_do_now=article_data.get('what_to_do_now'),
            stack_tags=article_data.get('stack_tags'),
            action_deadline=datetime.fromisoformat(article_data['action_deadline']) if article_data.get('action_deadline') else None,
            author=article_data.get('author'),
            original_text=article_data.get('original_text'),
        )

        # SEO slug — DO NOT generate here; group_id is not assigned yet.
        # Slug is generated in article_grouping.create_new_article() after
        # group_id is set (or in process_article_match for the existing group).

        # Generate embedding for article if RAG is available
        if rag_available:
            try:
                embedding = rag_engine.get_embedding(article)
                if embedding:
                    article.embedding_vector = embedding
                    print(f"Generated embedding for article")
                else:
                    print(f"Could not generate embedding")
            except Exception as e:
                print(f"Error generating embedding: {e}")
        
        # Check for similar articles using RAG if available, then fallback to traditional method
        if rag_available:
            try:
                similar_recent = rag_engine.find_similar_recent(article)
                
                if similar_recent:
                    best_match = None
                    highest_similarity = SIMILARITY_THRESHOLDS['SBERT']  # Minimum threshold
                    
                    for candidate in similar_recent:
                        article_id = candidate['id']
                        similarity = candidate.get('similarity', 0)
                        
                        if similarity < highest_similarity:
                            continue
                            
                        # Get full article from database
                        similar_article = session.query(Article).filter(Article.id == article_id).first()
                        if similar_article:
                            print(f"Found similar article via RAG: {similar_article.title}")
                            print(f"Similarity: {similarity:.3f}")
                            best_match = similar_article
                            match_source = "vector_similarity"
                            break
                            
                    if best_match:
                        similar_article = best_match
                        match_source = "vector_similarity"
                        print(f"Using RAG-found similar article: {similar_article.title}")
                    else:
                        # Fall back to traditional method
                        similar_article, match_source = find_similar_article(article, session, similarity_matcher)
                else:
                    # Fall back to traditional method
                    similar_article, match_source = find_similar_article(article, session, similarity_matcher)
            except Exception as e:
                print(f"Error using RAG for similarity search: {e}")
                # Fall back to traditional method
                similar_article, match_source = find_similar_article(article, session, similarity_matcher)
        else:
            # Use traditional similarity matching
            similar_article, match_source = find_similar_article(article, session, similarity_matcher)
        
        if similar_article:
            print(f"\nWorker {worker_num} found similar article:")
            print(f"Title: {similar_article.title}")
            print(f"URL: {similar_article.link}")
            print(f"Match type: {match_source}")
            
            # More robust URL duplication check
            is_duplicate = False
            try:
                if hasattr(similar_article, 'grouped_original_titles') and similar_article.grouped_original_titles:
                    for source, entries in similar_article.grouped_original_titles.items():
                        for entry in entries:
                            if isinstance(entry, dict) and entry.get('url') == article.link:
                                is_duplicate = True
                                break
                            elif isinstance(entry, str) and entry == article.link:
                                is_duplicate = True
                                break
                        if is_duplicate:
                            break
            except Exception as e:
                print(f"Error checking URL duplication: {e}")
                # Fallback to simple check
                is_duplicate = article.link == similar_article.link
            
            if is_duplicate:
                print(f"URL already exists in similar article, skipping match")
                return similar_article
            
            try:
                print(f"Processing article match...")
                result = process_article_match(similar_article, article, session, ai_scorer, together_client)
                print(f"Successfully matched and processed article")
                session.commit()
                return result
            except Exception as e:
                print(f"Error processing article match: {e}")
                session.rollback()
                print(f"Falling back to creating new article")
                # Continue to creating a new article as fallback
        
        # Either no similar article was found or matching failed
        print(f"\nWorker {worker_num} creating new article: {article.title}")
        try:
            result = create_new_article(article, session, ai_scorer, together_client)
            session.commit()
            print(f"Successfully created new article")
            return result
        except Exception as e:
            print(f"Error creating new article: {e}")
            session.rollback()
            raise
    
    except Exception as e:
        print(f"Error in worker {worker_num}: {e}")
        session.rollback()
        raise
    finally:
        # Always release the lock
        if lock_manager:
            try:
                lock_manager.release_lock(article_data)
            except Exception as e:
                print(f"Error releasing lock: {e}")
        
        end_time = datetime.now(pytz.UTC)
        processing_time = (end_time - start_time).total_seconds()
        print(f"Worker {worker_num} completed processing in {processing_time:.2f} seconds")
        
        if session:
            session.close()
            Session.remove()
        gc.collect()

# Custom worker class with Together client support
class CustomWorker(Worker):
    def __init__(self, *args, **kwargs):
        self.together_client = kwargs.pop('together_client', None)
        self.worker_number = kwargs.pop('worker_number', None)
        super().__init__(*args, **kwargs)

    def execute_job(self, job, queue):
        """Override to inject worker number into job execution"""
        if job.func_name == 'worker.process_single_article':
            job._func_name = 'worker.process_single_article'
            job._args = (*job._args, self.worker_number)
        return super().execute_job(job, queue)

def create_worker(worker_num):
    """Create a worker that processes from its designated queue"""
    try:
        redis_conn = Redis(host=os.getenv('REDIS_HOST', 'localhost'), port=int(os.getenv('REDIS_PORT', '6379')))
        print(f"Worker {worker_num} connected to Redis successfully")

        # Create Together client with worker-specific API key
        together_client = _make_llm(config.TOGETHER_API_KEYS[worker_num])
        print(f"Created Together client for worker {worker_num}")

        # Each worker now only processes from its own queue
        queue = Queue(f'news_queue_{worker_num}', connection=redis_conn)

        worker = CustomWorker(
            queues=[queue],
            connection=redis_conn,
            together_client=together_client,
            worker_number=worker_num  # Fixed: Use worker_num instead of queue_num
        )

        def handle_worker_exception(job, exc_type, exc_value, traceback):
            print(f"Worker {worker_num} exception in job {job.id}: {exc_value}")

        worker.push_exc_handler(handle_worker_exception)
        print(f"Worker {worker_num} ready to process articles")

        return worker

    except Exception as e:
        print(f"Error creating worker {worker_num}: {e}")
        raise

if __name__ == '__main__':
    print("Starting worker process...")
    try:
        if len(sys.argv) != 2:
            print("Please provide worker number (1-4)")
            sys.exit(1)

        worker_num = int(sys.argv[1])
        if worker_num not in [1, 2, 3, 4]:
            print("Worker number must be 1-4")
            sys.exit(1)

        worker = create_worker(worker_num)
        print(f"Worker {worker_num} initialized, starting work...")
        worker.work(with_scheduler=True)
    except Exception as e:
        print(f"Error in main worker process: {e}")