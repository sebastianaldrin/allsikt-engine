# core/worker_lock.py
import hashlib
import json
import numpy as np
import time
from datetime import datetime
import pytz
from redis import Redis
import os
from typing import Tuple, Dict, Any, Optional

from config import config
from constants import WORKER_LOCK_TIMEOUT, VECTOR_LOCK_SIMILARITY

class WorkerLockManager:
    """
    Vector-based locking for concurrent article processing
    Prevents multiple workers from processing highly similar articles simultaneously
    """
    
    def __init__(self, redis_host=os.getenv('REDIS_HOST', 'localhost'), redis_port=int(os.getenv('REDIS_PORT', '6379'))):
        """Initialize the worker lock manager"""
        try:
            # Connect to Redis
            self.redis = Redis(host=redis_host, port=redis_port)
            self.redis.ping()  # Test connection
            
            # Set lock timeout
            self.lock_timeout = WORKER_LOCK_TIMEOUT  # seconds
            
            # Similarity threshold for locking
            self.similarity_threshold = VECTOR_LOCK_SIMILARITY
            
            print("WorkerLockManager initialized successfully with Redis")
        except Exception as e:
            print(f"Error connecting to Redis: {e}")
            # Create a fallback in-memory lock store
            self.redis = None
            self.in_memory_locks = {}
            print("Using in-memory lock store fallback")
    
    def _hash_embedding(self, embedding):
        """Create a reproducible hash from an embedding vector"""
        if not embedding or not isinstance(embedding, list):
            return None
            
        try:
            # Quantize embedding to reduce floating point inconsistencies
            quantized = np.around(np.array(embedding) * 100).astype(int)
            # Create hash of the quantized vector
            hash_obj = hashlib.md5(quantized.tobytes())
            return hash_obj.hexdigest()
        except Exception as e:
            print(f"Error hashing embedding: {e}")
            return None
    
    def try_lock_article(self, article_data, worker_id) -> Tuple[bool, Optional[Dict]]:
        """
        Try to obtain processing lock for article
        
        Args:
            article_data: Dictionary containing article data including title
            worker_id: ID of the worker trying to acquire the lock
            
        Returns:
            Tuple of (acquired, owner_info) where owner_info is None if acquired
        """
        # Extract embedding from article data if available
        from core.rag_engine import RAGEngine
        
        try:
            # Check if we have an embedding in the article data
            if 'embedding_vector' in article_data and article_data['embedding_vector']:
                embedding = article_data['embedding_vector']
            else:
                # Generate embedding for article
                rag_engine = RAGEngine()
                
                # Create temporary article object for embedding generation
                class TempArticle:
                    def __init__(self, title, summary):
                        self.title = title
                        self.summary = summary
                
                temp_article = TempArticle(
                    title=article_data.get('title', ''),
                    summary=article_data.get('summary', '')
                )
                
                embedding = rag_engine.get_embedding(temp_article)
                
            if not embedding:
                print("No embedding available for locking, allowing processing")
                return True, None
                
            # Generate hash from embedding
            embedding_hash = self._hash_embedding(embedding)
            
            if not embedding_hash:
                print("Could not generate hash from embedding, allowing processing")
                return True, None
                
            # Create lock key
            lock_key = f"article_lock:{embedding_hash}"
            
            # Create lock data
            lock_data = json.dumps({
                'worker_id': worker_id,
                'title': article_data.get('title', 'Unknown title'),
                'timestamp': datetime.now(pytz.UTC).isoformat()
            })
            
            # Try to acquire lock
            if self.redis:
                # Redis implementation
                acquired = self.redis.set(
                    lock_key, 
                    lock_data,
                    nx=True,  # Only set if key doesn't exist
                    ex=self.lock_timeout  # Expire after timeout
                )
                
                if acquired:
                    return True, None
                    
                # Lock exists, get owner info
                lock_info = self.redis.get(lock_key)
                if lock_info:
                    try:
                        return False, json.loads(lock_info.decode('utf-8'))
                    except:
                        return False, {'worker_id': 'unknown'}
                        
                # Lock was just released
                return self.try_lock_article(article_data, worker_id)
            else:
                # In-memory fallback
                current_time = time.time()
                
                # Clean expired locks
                expired_keys = []
                for key, data in self.in_memory_locks.items():
                    if current_time - data['set_time'] > self.lock_timeout:
                        expired_keys.append(key)
                
                for key in expired_keys:
                    del self.in_memory_locks[key]
                
                # Check if lock exists
                if lock_key in self.in_memory_locks:
                    lock_info = self.in_memory_locks[lock_key]['data']
                    try:
                        return False, json.loads(lock_info)
                    except:
                        return False, {'worker_id': 'unknown'}
                
                # Acquire lock
                self.in_memory_locks[lock_key] = {
                    'data': lock_data,
                    'set_time': current_time
                }
                return True, None
                
        except Exception as e:
            print(f"Error in lock acquisition: {e}")
            # Allow processing on error
            return True, None
    
    def release_lock(self, article_data):
        """Release processing lock for article"""
        # Extract embedding from article data
        embedding = article_data.get('embedding_vector')
        
        if not embedding:
            return True
            
        # Generate hash from embedding
        embedding_hash = self._hash_embedding(embedding)
        
        if not embedding_hash:
            return True
            
        # Create lock key
        lock_key = f"article_lock:{embedding_hash}"
        
        # Release lock
        if self.redis:
            # Redis implementation
            return self.redis.delete(lock_key) > 0
        else:
            # In-memory fallback
            if lock_key in self.in_memory_locks:
                del self.in_memory_locks[lock_key]
            return True