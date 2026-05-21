# core/pinecone_store.py
import os
import json
from pinecone import Pinecone, ServerlessSpec
from datetime import datetime
import pytz
from typing import List, Dict, Any, Optional, Union
import logging
import numpy as np

# Configure logging
logger = logging.getLogger(__name__)

class PineconeVectorStore:
    """Production-ready vector database using Pinecone"""
    
    def __init__(self, api_key=None, environment=None, index_name="allsikt"):
        """Initialize Pinecone vector store"""
        self.api_key = api_key or os.environ.get("PINECONE_API_KEY")
        self.environment = environment or os.environ.get("PINECONE_ENVIRONMENT")
        self.index_name = index_name or os.environ.get("PINECONE_INDEX", "allsikt")
        self.dimensions = 768  # Updated to match your SBERT model
        
        if not self.api_key:
            raise ValueError("PINECONE_API_KEY must be provided")
            
        # Initialize Pinecone client
        self.pc = Pinecone(api_key=self.api_key)
        
        # Connect to index (create if it doesn't exist)
        self._ensure_index_exists()
        
        # Get index for operations
        self.index = self.pc.Index(self.index_name)
        
        logger.info(f"Connected to Pinecone index: {self.index_name} with {self.dimensions} dimensions")
    
    def _ensure_index_exists(self):
        """Create index if it doesn't exist already"""
        try:
            # Check if index exists
            existing_indexes = self.pc.list_indexes()
            index_exists = self.index_name in [idx.name for idx in existing_indexes]
            
            if not index_exists:
                logger.info(f"Creating Pinecone index: {self.index_name}")
                # Create the index with SBERT embedding dimensions
                self.pc.create_index(
                    name=self.index_name,
                    dimension=self.dimensions,  # Using 768 to match sentence-transformers/all-mpnet-base-v2
                    metric="cosine",
                    spec=ServerlessSpec(
                        cloud="aws",
                        region="us-east-1"
                    )
                )
                logger.info(f"Index {self.index_name} created successfully")
            else:
                logger.info(f"Using existing Pinecone index: {self.index_name}")
        except Exception as e:
            logger.error(f"Error creating/accessing Pinecone index: {e}")
            raise
    
    def _convert_to_python_float_list(self, embedding):
        """Convert embedding to a list of Python floats with proper dimensions"""
        # Convert to list if it's a NumPy array
        if isinstance(embedding, np.ndarray):
            # Make a copy to avoid modifying the original
            embedding = embedding.copy()
            
            # Resize if necessary
            if len(embedding) != self.dimensions:
                if len(embedding) > self.dimensions:
                    logger.warning(f"Truncating embedding from {len(embedding)} to {self.dimensions} dimensions")
                    embedding = embedding[:self.dimensions]
                elif len(embedding) < self.dimensions:
                    logger.warning(f"Padding embedding from {len(embedding)} to {self.dimensions} dimensions")
                    padded = np.zeros(self.dimensions, dtype=np.float32)
                    padded[:len(embedding)] = embedding
                    embedding = padded

            # Convert to Python float list with explicit casting
            embedding = [float(x) for x in embedding.tolist()]
        elif isinstance(embedding, list):
            # If it's already a list, ensure proper dimensions
            if len(embedding) != self.dimensions:
                if len(embedding) > self.dimensions:
                    logger.warning(f"Truncating embedding from {len(embedding)} to {self.dimensions} dimensions")
                    embedding = embedding[:self.dimensions]
                elif len(embedding) < self.dimensions:
                    logger.warning(f"Padding embedding from {len(embedding)} to {self.dimensions} dimensions")
                    embedding = embedding + [0.0] * (self.dimensions - len(embedding))
                
            # Ensure all elements are Python floats
            embedding = [float(x) for x in embedding]
        
        # Normalize the vector
        if embedding:
            norm = sum(x*x for x in embedding) ** 0.5
            if norm > 0:
                embedding = [x/norm for x in embedding]
                
        return embedding
    
    def add_article(self, article_id: str, embedding: Union[List[float], np.ndarray], metadata: Dict[str, Any]) -> bool:
        """Add or update article in the vector store"""
        if embedding is None:
            logger.error(f"Invalid embedding for article {article_id}")
            return False
        
        # Check embedding dimension
        if hasattr(embedding, '__len__') and len(embedding) != self.dimensions:
            logger.warning(f"Expected embedding dimension of {self.dimensions}, got {len(embedding)}. Attempting to resize.")
        
        try:
            # Convert embedding to proper format for Pinecone
            embedding_list = self._convert_to_python_float_list(embedding)
                
            # Clean up metadata for Pinecone (all values must be strings)
            clean_metadata = {}
            
            # Convert all values to strings
            for k, v in metadata.items():
                if v is None:
                    clean_metadata[k] = ""
                elif isinstance(v, (dict, list)):
                    clean_metadata[k] = json.dumps(v)
                else:
                    clean_metadata[k] = str(v)
            
            # Add timestamp if not present
            if 'timestamp' not in clean_metadata:
                clean_metadata['timestamp'] = str(datetime.now(pytz.UTC).timestamp())
            
            # Upsert the vector
            self.index.upsert(
                vectors=[(article_id, embedding_list, clean_metadata)]
            )
            
            logger.info(f"Successfully added/updated article {article_id} in Pinecone")
            return True
                
        except Exception as e:
            logger.error(f"Error adding article {article_id} to Pinecone: {e}")
            return False
    
    def search(self, query_embedding: Union[List[float], np.ndarray], filter_dict: Optional[Dict] = None, limit: int = 5) -> Dict:
        """Search for similar articles"""
        try:
            # Convert embedding to proper format for Pinecone
            query_embedding_list = self._convert_to_python_float_list(query_embedding)
                
            # Convert filter_dict to Pinecone filter format
            pinecone_filter = None
            if filter_dict:
                pinecone_filter = self._convert_filter(filter_dict)
            
            # Perform the query
            results = self.index.query(
                vector=query_embedding_list,
                filter=pinecone_filter,
                top_k=limit,
                include_metadata=True
            )
            
            # Format response to match the expected format from ChromaDB
            formatted_results = {
                'ids': [[match['id'] for match in results['matches']]],
                'distances': [[1.0 - match['score'] for match in results['matches']]],  # Convert similarity to distance
                'metadatas': [[match['metadata'] for match in results['matches']]]
            }
            
            logger.info(f"Search returned {len(results['matches'])} results")
            return formatted_results
            
        except Exception as e:
            logger.error(f"Error searching Pinecone: {e}")
            return {'ids': [[]], 'distances': [[]], 'metadatas': [[]]}
    
    def _convert_filter(self, chroma_filter: Dict) -> Dict:
        """Convert ChromaDB filter to Pinecone filter format"""
        if not chroma_filter:
            return None
            
        # Handle $and operator
        if "$and" in chroma_filter:
            conditions = chroma_filter["$and"]
            pinecone_filter = {}
            
            for condition in conditions:
                for field, operator in condition.items():
                    for op, value in operator.items():
                        # Map ChromaDB operators to Pinecone
                        if op == "$gte":
                            pinecone_filter[field] = {"$gte": str(value)}
                        elif op == "$lt":
                            pinecone_filter[field] = {"$lt": str(value)}
                        elif op == "$eq":
                            pinecone_filter[field] = {"$eq": str(value)}
                        # Add more operators as needed
            
            return pinecone_filter
        
        # Simple field equality
        pinecone_filter = {}
        for field, value in chroma_filter.items():
            if isinstance(value, dict):
                # Nested operators
                pinecone_filter[field] = {}
                for op, val in value.items():
                    pinecone_filter[field][op] = str(val)
            else:
                # Direct equality
                pinecone_filter[field] = {"$eq": str(value)}
                
        return pinecone_filter
    
    def count(self) -> int:
        """Get the number of vectors in the index"""
        try:
            stats = self.index.describe_index_stats()
            return stats['total_vector_count']
        except Exception as e:
            logger.error(f"Error getting vector count: {e}")
            return 0
    
    def delete(self, ids: List[str]) -> bool:
        """Delete vectors by ID"""
        try:
            self.index.delete(ids=ids)
            logger.info(f"Deleted {len(ids)} vectors")
            return True
        except Exception as e:
            logger.error(f"Error deleting vectors: {e}")
            return False