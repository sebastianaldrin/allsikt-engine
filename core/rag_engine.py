# core/rag_engine.py
from datetime import datetime, timedelta
import pytz
import json
import requests
from typing import List, Dict, Any, Optional, Tuple
import logging
import os

# Use try/except for imports to handle missing dependencies
try:
    from core.pinecone_store import PineconeVectorStore
    PINECONE_AVAILABLE = True
except ImportError:
    PINECONE_AVAILABLE = False
    
try:
    from core.vector_store import VectorStore
    CHROMADB_AVAILABLE = True
except ImportError:
    CHROMADB_AVAILABLE = False
    
from core.embedding import EmbeddingService
from config import config  # Import your config instance
from constants import (
    RAG_SIMILARITY_THRESHOLD,
    RAG_TIME_WINDOW_DAYS,
    RAG_MAX_CONTEXT_ARTICLES,
    RAG_SEARCH_LIMIT,
    RAG_RESULT_LIMIT,
    RAG_TIME_WINDOW_HOURS,
    RAG_HISTORICAL_ARTICLE_LIMIT,
    RAG_HISTORICAL_CONTEXT_THRESHOLD
)

# Configure logging
logger = logging.getLogger(__name__)

class RAGEngine:
    """Core RAG functionality for Allsikt"""
    
    def __init__(self, use_pinecone=None):
        """
        Initialize RAG Engine with vector store selection

        Args:
            use_pinecone: If True, use Pinecone, otherwise use local ChromaDB.
                          If None, read VECTOR_STORE_TYPE env var (default "chroma").
        """
        # Determine which vector store to use
        if use_pinecone is None:
            use_pinecone = os.environ.get("VECTOR_STORE_TYPE", "chroma").lower() == "pinecone"
        self.vector_store = None
        self.using_pinecone = False

        # Worker context detection: when we ran embedded ChromaDB SQLite, 4+ workers
        # would hang on lock contention. With Chroma HTTP server (CHROMA_HTTP_HOST set)
        # all writes are serialized in one process → no deadlock.
        # Bypass remains ONLY if embedded + worker context + WORKER_ENABLE_RAG not explicitly enabled.
        import sys as _sys
        _argv0 = os.path.basename(_sys.argv[0]) if _sys.argv else ""
        _in_worker = _argv0.startswith(("worker", "fetch_worker", "news_aggregator", "rq"))
        _has_chroma_http = bool(os.environ.get("CHROMA_HTTP_HOST"))
        _explicit_disable = os.environ.get("WORKER_ENABLE_RAG", "0") != "1"

        # Disable only if: we're in a worker, no HTTP server, AND not explicitly enabled
        _rag_disabled_in_worker = _in_worker and not _has_chroma_http and _explicit_disable

        if _rag_disabled_in_worker:
            logger.info("RAGEngine: skipping vector store init in worker context "
                        "(no CHROMA_HTTP_HOST, embedded would deadlock)")
            self.vector_store = DummyVectorStore()
            self.embedding_service = EmbeddingService()
            self.together_api_key = config.TOGETHER_API_KEYS.get(5, config.TOGETHER_API_KEYS.get(1))
            return

        if use_pinecone and PINECONE_AVAILABLE:
            pinecone_api_key = os.environ.get("PINECONE_API_KEY")
            pinecone_env = os.environ.get("PINECONE_ENVIRONMENT")
            pinecone_index = os.environ.get("PINECONE_INDEX", "allsikt")
            
            if not pinecone_api_key or not pinecone_env:
                logger.warning("Pinecone API key or environment not set.")
            else:
                try:
                    self.vector_store = PineconeVectorStore(
                        api_key=pinecone_api_key,
                        environment=pinecone_env,
                        index_name=pinecone_index
                    )
                    self.using_pinecone = True
                    logger.info(f"Using Pinecone vector store with index: {pinecone_index}")
                except Exception as e:
                    logger.error(f"Failed to initialize Pinecone: {e}")
                    self.vector_store = None
        
        if not self.vector_store and CHROMADB_AVAILABLE:
            try:
                logger.info("Trying to use ChromaDB as fallback")
                self.vector_store = VectorStore()
                self.using_pinecone = False
                logger.info("Using ChromaDB vector store")
            except Exception as e:
                logger.error(f"Failed to initialize ChromaDB: {e}")
                self.vector_store = None
                
        # If no vector store is available, implement a dummy interface
        if not self.vector_store:
            logger.warning("No vector store available. Using dummy implementation.")
            self.vector_store = DummyVectorStore()
            self.using_pinecone = False
        
        self.embedding_service = EmbeddingService()
        
        # Use standard TOGETHER_API_KEY (key #5 in your config)
        self.together_api_key = config.TOGETHER_API_KEYS.get(5, config.TOGETHER_API_KEYS.get(1))
        logger.info(f"RAG Engine initialized with API key: {'Available' if self.together_api_key else 'NOT AVAILABLE'}")
    
    def get_embedding(self, article):
        """Generate embedding for article"""
        if hasattr(article, 'embedding_vector') and article.embedding_vector:
            return article.embedding_vector
            
        article_text = f"{article.title} {article.summary or ''}"
        embedding = self.embedding_service.embed_text(article_text)
        logger.info(f"Generated embedding for article: {embedding is not None}")
        return embedding
    
    def index_article(self, article):
        """Add article to vector store"""
        try:
            embedding = self.get_embedding(article)
            if not embedding:
                logger.warning(f"No embedding available for article {article.id}")
                return False
                
            # Prepare metadata
            metadata = {
                'id': str(article.id),
                'title': article.title,
                'summary': article.summary or '',
                'source': article.source,
                'link': article.link,
                'display_tags': article.display_tags,
                'grouping_tags': article.grouping_tags,
                'fetched_at': article.fetched_at.isoformat() if article.fetched_at else datetime.now(pytz.UTC).isoformat(),
                'main_category_id': article.main_category_id,
                # Store timestamp as integer for reliable filtering
                'timestamp': int(article.fetched_at.timestamp() if article.fetched_at else datetime.now(pytz.UTC).timestamp())
            }
            
            # Add to vector store
            result = self.vector_store.add_article(
                article_id=str(article.id),
                embedding=embedding,
                metadata=metadata
            )
            
            if result:
                logger.info(f"Successfully indexed article {article.id}")
            else:
                logger.warning(f"Failed to index article {article.id}")
            
            return result
        except Exception as e:
            logger.error(f"Error indexing article {article.id}: {e}")
            return False
    
    def find_similar_recent(self, article, time_window_hours=RAG_TIME_WINDOW_HOURS, limit=RAG_RESULT_LIMIT):
        """Find similar recent articles for grouping"""
        embedding = self.get_embedding(article)
        if not embedding:
            logger.warning("No embedding available for finding similar recent articles")
            return []
            
        current_time = article.fetched_at or datetime.now(pytz.UTC)
        min_time = current_time - timedelta(hours=time_window_hours)
        
        # Store the time threshold for post-filtering
        min_timestamp = min_time.timestamp()
        
        try:
            # Execute search with NO filters
            results = self.vector_store.search(
                query_embedding=embedding,
                filter_dict=None,  # Remove filters entirely to avoid Pinecone issues
                limit=RAG_SEARCH_LIMIT  # Get more results to allow for post-filtering
            )
            
            # Process initial results
            all_results = self._process_search_results(results, min_score=0.0)
            
            # Filter results in Python code instead
            similar_articles = []
            for result in all_results:
                # Skip if this is the same article
                if str(result.get('id')) == str(article.id):
                    continue
                    
                # Apply time filter in Python code
                timestamp = None
                if 'fetched_at' in result:
                    try:
                        dt = datetime.fromisoformat(result['fetched_at'].replace('Z', '+00:00'))
                        timestamp = dt.timestamp()
                    except:
                        pass
                
                # Skip if article is too old
                if timestamp and timestamp < min_timestamp:
                    continue
                    
                # Apply similarity threshold
                if result.get('similarity', 0) >= RAG_SIMILARITY_THRESHOLD:
                    similar_articles.append(result)
            
            # Sort by similarity and limit results
            similar_articles.sort(key=lambda x: x.get('similarity', 0), reverse=True)
            similar_articles = similar_articles[:limit]
            
            logger.info(f"Found {len(similar_articles)} similar recent articles")
            return similar_articles
            
        except Exception as e:
            logger.error(f"Error searching vector store: {e}")
            return []
    
    def build_context_prompt(self, article, historical_context, mode='summary'):
        """
        Build a prompt with historical context for article summarization or Q&A
        
        Args:
            article: The main article to summarize
            historical_context: List of historical articles data
            mode: 'summary' or 'qa' - changes prompt format
            
        Returns:
            str: Prompt with context
        """
        if mode == 'qa':
            # For question-answering mode
            prompt = (
                "You are an experienced editor and researcher. Your task is to answer questions "
                "about news articles using both the article and historical context."
                "\n\n**MAIN ARTICLE:**\n"
            )
        else:
            # For summary mode
            prompt = (
                "You are an experienced editor. Your task is to create a "
                "summary of news articles and connect them to historical context "
                "in an objective and informative manner.\n\n"

                "**MAIN ARTICLES TO SUMMARIZE:**\n"
            )

        # Include main article
        prompt += f"\nTITLE: {article.title}\n"
        prompt += f"CONTENT: {article.summary or 'No summary available'}\n"
        prompt += f"SOURCE: {article.source}\n"

        # Include historical context if available
        if historical_context and len(historical_context) > 0:
            prompt += "\n**HISTORICAL CONTEXT:**\n"

            # Only include up to 3 historical articles to keep prompt size reasonable
            for i, context_article in enumerate(historical_context[:3], 1):
                # Format date if available
                date_str = ""
                if 'fetched_at' in context_article:
                    try:
                        from datetime import datetime, timezone
                        date = datetime.fromisoformat(context_article['fetched_at'].replace('Z', '+00:00'))
                        date_str = date.strftime("%Y-%m-%d")
                    except:
                        date_str = context_article.get('fetched_at', '')

                prompt += f"\nRELATED ARTICLE {i} ({date_str}):\n"
                prompt += f"TITLE: {context_article.get('title', 'No title')}\n"
                prompt += f"CONTENT: {context_article.get('summary', 'No summary')[:200]}...\n"
                prompt += f"SOURCE: {context_article.get('source', 'Unknown source')}\n"

        # Add instructions based on mode
        if mode == 'qa':
            prompt += (
                "\nUse the information above to answer the question carefully. "
                "If the information is insufficient to answer the question, say so honestly."
                "\n\nQUESTION: [user's question goes here]\n"
            )
        else:
            # Output format for summary mode
            prompt += (
                "\nBased on the articles above, produce:\n\n"

                "1. **HEADLINE:**\n"
                "   - A short, punchy news headline (max 50 chars)\n\n"

                "2. **SUMMARY:**\n"
                "   - Summarize the news objectively\n"
                "   - Combine information from all relevant sources\n"
                "   - MAX 120 words\n\n"

                "3. **TAGS:** (exactly 5 tags, comma-separated)\n"
                "   - Person/organization, location, area, event type, main theme\n\n"
            )
            
            # Note: Historical perspective is now generated exclusively in article_grouping.py
            # Format instructions (removed historical perspective section)
            prompt += (
                "Format the response exactly as follows:\n"
                "HEADLINE: [headline]\n"
                "SUMMARY:\n"
                "[summary]\n"
                "TAGS: [tags]\n"
            )
        
        return prompt

    def find_historical_context(self, article, limit=RAG_MAX_CONTEXT_ARTICLES):
        """Find historical articles using similarity search with proper thresholds"""
        embedding = self.get_embedding(article)
        if not embedding:
            logger.warning("No embedding available for finding historical context")
            return []
        
        try:
            # Execute search with NO filters - pure vector similarity
            results = self.vector_store.search(
                query_embedding=embedding,
                filter_dict=None,  # No filter - avoid Pinecone filter issues
                limit=RAG_HISTORICAL_ARTICLE_LIMIT  # Get more results for filtering
            )
            
            # Process initial results
            all_results = self._process_search_results(results, min_score=0.0)
            
            # Filter with high threshold and exclude self-matches
            threshold = RAG_HISTORICAL_CONTEXT_THRESHOLD
            logger.info(f"Filtering historical context with threshold {threshold}")
            
            historical_articles = []
            for result in all_results:
                # Skip if this is the same article
                if str(result.get('id')) == str(article.id):
                    continue
                    
                # Apply threshold
                similarity = result.get('similarity', 0)
                if similarity >= threshold:
                    historical_articles.append(result)
            
            # Sort by similarity and limit
            historical_articles.sort(key=lambda x: x.get('similarity', 0), reverse=True)
            historical_articles = historical_articles[:limit]
            
            logger.info(f"Found {len(historical_articles)} historical context articles with threshold {threshold}")
            return historical_articles
                
        except Exception as e:
            logger.error(f"Error searching for historical context: {e}", exc_info=True)
            return []
    
    def _process_search_results(self, results, min_score=0.0):
        """Process raw search results into usable article data"""
        processed_results = []
        
        if not results or 'ids' not in results or not results['ids']:
            return processed_results
            
        # Handle different result structures for ChromaDB vs Pinecone
        ids = results['ids'][0] if isinstance(results['ids'], list) and results['ids'] else []
        
        if not ids:
            return processed_results
            
        # Different keys for distances based on vector store
        distances_key = 'distances' if 'distances' in results else 'scores'
        distances = results.get(distances_key, [[]])[0] if results.get(distances_key) else []
        metadatas = results.get('metadatas', [[]])[0] if results.get('metadatas') else []
        
        for i, article_id in enumerate(ids):
            # Get distance (lower is better)
            distance = distances[i] if i < len(distances) else 1.0
            
            # Convert distance to similarity score (1 - distance for cosine distance)
            similarity = 1.0 - distance
            
            if similarity < min_score:
                continue
                
            # Get metadata
            metadata = metadatas[i] if i < len(metadatas) else {}
            
            processed_results.append({
                'id': article_id,
                'title': metadata.get('title', ''),
                'summary': metadata.get('summary', ''),
                'source': metadata.get('source', ''),
                'link': metadata.get('link', ''),
                'fetched_at': metadata.get('fetched_at', ''),
                'grouping_tags': metadata.get('grouping_tags', ''),
                'main_category_id': metadata.get('main_category_id', ''),
                'similarity': similarity
            })
            
        return processed_results

# Add this dummy class to handle missing vector store
class DummyVectorStore:
    """Dummy implementation when no real vector store is available"""
    
    def __init__(self):
        logger.warning("Using dummy vector store - search operations will return empty results")
    
    def add_article(self, article_id, embedding, metadata):
        logger.debug(f"Dummy add_article called for {article_id}")
        return True
    
    def search(self, query_embedding, filter_dict=None, limit=5):
        logger.debug("Dummy search called")
        return {'ids': [[]], 'distances': [[]], 'metadatas': [[]]}
    
    def count(self):
        return 0