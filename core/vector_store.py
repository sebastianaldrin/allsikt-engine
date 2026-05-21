# core/vector_store.py
import os
import chromadb
from chromadb.config import Settings
import numpy as np
import json
import logging
from datetime import datetime
import pytz
import hashlib
from constants import WORKER_LOCK_TIMEOUT

logger = logging.getLogger(__name__)


class VectorStore:
    """Vector database for article embeddings.

    Two backend modes (env-driven):
      - HTTP (default when CHROMA_HTTP_HOST is set): runs against external chroma server.
        This is required when 4+ workers run in parallel — embedded SQLite deadlocks otherwise.
      - PersistentClient (fallback): embedded mode, OK for a single process.
    """

    def __init__(self, persist_directory="./vector_db"):
        self.persist_directory = persist_directory

        chroma_http_host = os.getenv("CHROMA_HTTP_HOST")
        chroma_http_port = int(os.getenv("CHROMA_HTTP_PORT", "8002"))

        if chroma_http_host:
            try:
                self.client = chromadb.HttpClient(
                    host=chroma_http_host,
                    port=chroma_http_port,
                )
                # Test connection directly so we fail fast if the server is down
                self.client.heartbeat()
                logger.info(f"VectorStore: using HTTP client → {chroma_http_host}:{chroma_http_port}")
            except Exception as e:
                logger.error(f"Failed to connect to chroma HTTP {chroma_http_host}:{chroma_http_port}: {e}")
                logger.error("Falling back to embedded PersistentClient — not safe under concurrency")
                os.makedirs(persist_directory, exist_ok=True)
                self.client = chromadb.PersistentClient(path=persist_directory)
        else:
            # Embedded fallback (Flask-only kontext)
            os.makedirs(persist_directory, exist_ok=True)
            self.client = chromadb.PersistentClient(path=persist_directory)
            logger.info(f"VectorStore: using PersistentClient at {persist_directory}")

        # Create or get collections
        self.articles_collection = self.client.get_or_create_collection(
            name="articles",
            metadata={"hnsw:space": "cosine"}
        )

        print(f"VectorStore initialized with {self.articles_collection.count()} articles")
    
    def add_article(self, article_id, embedding, metadata):
        """Add or update article in vector store"""
        if not embedding or not isinstance(embedding, list):
            print(f"Invalid embedding for article {article_id}")
            return False
            
        try:
            # Sanitize metadata for ChromaDB
            clean_metadata = {}
            for k, v in metadata.items():
                if v is None:
                    clean_metadata[k] = ""
                elif isinstance(v, (dict, list)):
                    clean_metadata[k] = json.dumps(v)
                else:
                    clean_metadata[k] = str(v)
            
            # Check if article exists
            try:
                exists = len(self.articles_collection.get(ids=[article_id])['ids']) > 0
                if exists:
                    # Update existing
                    self.articles_collection.update(
                        ids=[article_id],
                        embeddings=[embedding],
                        metadatas=[clean_metadata]
                    )
                else:
                    # Add new
                    self.articles_collection.add(
                        ids=[article_id],
                        embeddings=[embedding],
                        metadatas=[clean_metadata]
                    )
                return True
            except Exception as e:
                # If error in get/update, try add as fallback
                self.articles_collection.add(
                    ids=[article_id],
                    embeddings=[embedding],
                    metadatas=[clean_metadata]
                )
                return True
                
        except Exception as e:
            print(f"Error adding article {article_id} to vector store: {e}")
            return False
    
    def search(self, query_embedding, filter_dict=None, limit=5):
        """Search for similar articles"""
        try:
            results = self.articles_collection.query(
                query_embeddings=[query_embedding],
                n_results=limit,
                where=filter_dict
            )
            return results
        except Exception as e:
            print(f"Error searching vector store: {e}")
            return {}
    
    def backup(self):
        """Create backup of vector database"""
        try:
            # Ensure vector store is persisted
            self.client.persist()
            
            # Create timestamp for backup
            timestamp = datetime.now(pytz.UTC).strftime('%Y%m%d_%H%M%S')
            backup_path = f"./backups/vector_db_{timestamp}"
            
            # Create backup directory
            os.makedirs(backup_path, exist_ok=True)
            
            # Use system command for directory copy
            os.system(f"cp -r {self.persist_directory}/* {backup_path}/")
            
            print(f"Vector store backed up to {backup_path}")
            return True
        except Exception as e:
            print(f"Error backing up vector store: {e}")
            return False

class ArticleLockManager:
    """Vector-based locking for concurrent article processing"""
    
    def __init__(self, redis_conn):
        self.redis = redis_conn
        self.lock_timeout = WORKER_LOCK_TIMEOUT  # seconds
        self.vector_store = VectorStore()
    
    def _hash_embedding(self, embedding):
        """Create a reproducible hash from an embedding vector"""
        # Quantize embedding to reduce floating point inconsistencies
        quantized = np.around(np.array(embedding) * 100).astype(int)
        # Create hash of the quantized vector
        hash_obj = hashlib.md5(quantized.tobytes())
        return hash_obj.hexdigest()
    
    def try_lock_article(self, embedding, worker_id, metadata):
        """Try to obtain processing lock for article with this embedding"""
        # Generate hash for this embedding
        embedding_hash = self._hash_embedding(embedding)
        lock_key = f"article_lock:{embedding_hash}"
        
        # Try to set the lock with NX option (only if not exists)
        lock_data = json.dumps({
            'worker_id': worker_id,
            'timestamp': datetime.now(pytz.UTC).isoformat(),
            'metadata': metadata
        })
        
        # Try to acquire the lock
        acquired = self.redis.set(
            lock_key, 
            lock_data,
            nx=True,  # Only set if key doesn't exist
            ex=self.lock_timeout  # Expire after timeout
        )
        
        if acquired:
            return True, None
        
        # Lock exists, get information about lock owner
        lock_info = self.redis.get(lock_key)
        if lock_info:
            try:
                return False, json.loads(lock_info)
            except:
                return False, {'worker_id': 'unknown'}
        
        # Lock was just released
        return self.try_lock_article(embedding, worker_id, metadata)
    
    def release_lock(self, embedding):
        """Release a processing lock"""
        embedding_hash = self._hash_embedding(embedding)
        lock_key = f"article_lock:{embedding_hash}"
        return self.redis.delete(lock_key)