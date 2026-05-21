# core/embedding.py
import requests
import numpy as np
import time
import json
from functools import lru_cache

from constants import SBERT_API_URL, SBERT_BATCH_SIZE

class EmbeddingService:
    """Service for generating embeddings using SBERT API with improved error handling"""
    
    def __init__(self, api_url=SBERT_API_URL):
        # Ensure the URL doesn't end with /embed (it will be added in the methods)
        self.api_url = api_url.rstrip('/embed')
        self.headers = {"Content-Type": "application/json"}
        self.batch_size = SBERT_BATCH_SIZE
        
        # Check API health on initialization
        health_status, health_info = self.check_health()
        if health_status:
            print(f"SBERT API at {self.api_url} is available")
            if 'device' in health_info:
                print(f"Using device: {health_info['device']}")
        else:
            print(f"WARNING: SBERT API at {self.api_url} is not available: {health_info.get('error', 'Unknown error')}")
    
    def check_health(self):
        """Check if embedding service is available"""
        try:
            health_url = f"{self.api_url}/health"
            print(f"Checking health at: {health_url}")
            response = requests.get(health_url, timeout=5)
            if response.status_code == 200:
                return True, response.json()
            return False, {"error": f"Status code: {response.status_code}, Response: {response.text[:100]}"}
        except Exception as e:
            return False, {"error": str(e)}
    
    @lru_cache(maxsize=1000)
    def _cache_key(self, text):
        """Generate a cache key for text (helper for caching)"""
        if not text:
            return None
        # Use first 100 chars for key and hash the rest
        if len(text) > 100:
            import hashlib
            hash_obj = hashlib.md5(text[100:].encode('utf-8'))
            return text[:100] + hash_obj.hexdigest()
        return text
    
    def embed_text(self, text, retries=3):
        """Generate embedding for a single text with better error handling"""
        if not text:
            print("No text provided for embedding")
            return None
            
        # Truncate text if too long (SBERT usually has token limits)
        if len(text) > 8000:
            text = text[:8000]
            
        embed_url = f"{self.api_url}/embed"
        print(f"Using embedding URL: {embed_url}")
            
        for attempt in range(retries):
            try:
                response = requests.post(
                    embed_url,
                    headers=self.headers,
                    json={"texts": [text]},
                    timeout=30
                )
                
                if response.status_code == 200:
                    data = response.json()
                    if "embeddings" in data and data["embeddings"]:
                        print(f"Successfully generated embedding (attempt {attempt+1})")
                        return data["embeddings"][0]
                    else:
                        print(f"No embeddings in response (attempt {attempt+1}): {data}")
                        
                # Unexpected response
                print(f"Error from embedding API (attempt {attempt+1}): Status {response.status_code}, Response: {response.text[:100]}")
                
                if attempt < retries - 1:
                    wait_time = 2 ** attempt
                    print(f"Retrying in {wait_time}s...")
                    time.sleep(wait_time)
                    
            except Exception as e:
                print(f"Exception in embed_text (attempt {attempt+1}): {e}")
                if attempt < retries - 1:
                    wait_time = 2 ** attempt
                    print(f"Retrying in {wait_time}s...")
                    time.sleep(wait_time)
        
        # All retries failed
        print("Failed to generate embedding after all retry attempts")
        
        # Fallback to using TF-IDF if available
        try:
            from sklearn.feature_extraction.text import TfidfVectorizer
            print("Using TF-IDF fallback for embedding")
            vectorizer = TfidfVectorizer(max_features=512)
            vector = vectorizer.fit_transform([text]).toarray()[0]
            # Normalize to unit length
            norm = np.linalg.norm(vector)
            if norm > 0:
                normalized_vector = vector / norm
                return normalized_vector.tolist()
        except Exception as e:
            print(f"TF-IDF fallback failed: {e}")
        
        return None
    
    def embed_batch(self, texts, batch_size=None):
        """Generate embeddings for multiple texts with improved error handling"""
        if not texts:
            return []
            
        if batch_size is None:
            batch_size = self.batch_size
            
        all_embeddings = []
        
        # Process in batches
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            
            # Truncate any very long texts
            batch = [text[:8000] if text and len(text) > 8000 else text for text in batch]
            
            try:
                embed_url = f"{self.api_url}/embed"
                print(f"Sending batch {i//batch_size + 1} to {embed_url}")
                response = requests.post(
                    embed_url,
                    headers=self.headers,
                    json={"texts": batch},
                    timeout=60
                )
                
                if response.status_code == 200:
                    data = response.json()
                    if "embeddings" in data:
                        batch_embeddings = data["embeddings"]
                        print(f"Successfully embedded batch {i//batch_size + 1} ({len(batch_embeddings)}/{len(batch)} items)")
                        all_embeddings.extend(batch_embeddings)
                    else:
                        # Fill with None for this batch
                        print(f"No embeddings returned for batch {i//batch_size + 1}")
                        all_embeddings.extend([None] * len(batch))
                else:
                    # Fill with None for this batch
                    print(f"Error embedding batch {i//batch_size + 1}: Status {response.status_code}")
                    all_embeddings.extend([None] * len(batch))
                    
            except Exception as e:
                print(f"Error in embed_batch for batch {i//batch_size + 1}: {e}")
                # Fill with None for this batch
                all_embeddings.extend([None] * len(batch))
                
            # Add a small delay between batches
            if i + batch_size < len(texts):
                time.sleep(0.5)
                
        return all_embeddings