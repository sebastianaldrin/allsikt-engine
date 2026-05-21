"""
Advanced named entity recognition for Swedish text.
Uses dslim/bert-base-NER for improved entity extraction.
"""
import os
import requests
import json
import time
from functools import lru_cache
import re
from typing import Dict, List, Tuple, Any, Optional

class EntityExtractor:
    """
    Service for named entity extraction and contextualization.
    Uses dslim/bert-base-NER model for enhanced entity recognition.
    """

    def __init__(self, api_url=None, model_id="dslim/bert-base-NER"):
        # SKIP_NER=1 in .env: allsikt-tech runs English tech content and
        # doesn't need Swedish NER. Mark the service as inactive so
        # extract_entities() returns {} without attempting to call.
        self.skip = os.getenv("SKIP_NER", "0") == "1"
        self.model_id = model_id
        if self.skip:
            self.api_url = ""
            self.api_endpoint = ""
            self.stop_words = set()
            return

        if api_url is None:
            api_url = os.getenv("NER_API_URL", "http://localhost:8011")
        self.api_url = api_url.rstrip('/')
        self.api_endpoint = f"{self.api_url}/ner"
        self.headers = {
            "Content-Type": "application/json"
        }
        self.request_timeout = 60  # Timeout in seconds
        self.max_retries = 3  # Max number of retries
        self.retry_delay = 2  # Seconds to wait between retries

        # Common stop words to filter out of entity candidates.
        self.stop_words = set([
            'the', 'a', 'an', 'and', 'or', 'but', 'of', 'to', 'in', 'on', 'at',
            'for', 'with', 'from', 'by', 'as', 'is', 'are', 'was', 'were', 'be',
            'this', 'that', 'these', 'those', 'it', 'its', 'has', 'have', 'had',
            'not', 'no', 'can', 'will', 'would', 'should', 'when', 'other',
        ])

        # Test connection
        health_status, health_info = self.check_health()
        if health_status:
            print(f"NER API at {self.api_url} is available")
            if 'model' in health_info:
                print(f"Using model: {health_info['model']}")
        else:
            print(f"WARNING: NER API at {self.api_url} is not available: {health_info.get('error', 'Unknown error')}")
    
    def check_health(self) -> Tuple[bool, Dict[str, Any]]:
        """Check if NER service is available"""
        try:
            health_url = f"{self.api_url}/health"
            print(f"Checking NER health at: {health_url}")
            response = requests.get(health_url, timeout=5)
            if response.status_code == 200:
                return True, response.json()
            return False, {"error": f"Status code: {response.status_code}, Response: {response.text[:100]}"}
        except Exception as e:
            return False, {"error": str(e)}
    
    @lru_cache(maxsize=1000)
    def _cache_key(self, text: str) -> Optional[str]:
        """Generate a cache key for text (helper for caching)"""
        if not text:
            return None
        # Use first 100 chars for key and hash the rest
        if len(text) > 100:
            import hashlib
            hash_obj = hashlib.md5(text[100:].encode('utf-8'))
            return text[:100] + hash_obj.hexdigest()
        return text
    
    def _sanitize_text(self, text: str) -> str:
        """Sanitize text to prevent encoding/decoding issues"""
        if not isinstance(text, str):
            return ""
        
        # For very long texts, we still limit maximum character length 
        # but the NER API will handle token chunking automatically
        max_length = 10000  # Increased from 5000 to handle longer texts
        if len(text) > max_length:
            print(f"Warning: Truncating text from {len(text)} to {max_length} characters")
            text = text[:max_length]
        
        # Remove problematic characters
        text = text.replace('\0', '')  # Remove null bytes
        
        return text
    
    def extract_entities(self, text: str) -> Dict[str, Dict[str, Any]]:
        """
        Extract entities from text with contextual information.

        Args:
            text: Text to extract entities from

        Returns:
            dict: Dictionary of entities with type, count, confidence, and context
        """
        if not text:
            return {}

        # Kortslut om SKIP_NER=1 — undviker connection-refused + 2s retries.
        if getattr(self, "skip", False):
            return {}

        # Sanitize text
        clean_text = self._sanitize_text(text)
        
        # Try with retries
        attempt = 0
        while attempt < self.max_retries:
            try:
                # Prepare request data
                request_data = {
                    "text": clean_text,
                    "model": self.model_id
                }
                
                # Use a longer timeout for larger texts
                adjusted_timeout = self.request_timeout * (1 + len(clean_text) / 5000)
                
                response = requests.post(
                    self.api_endpoint,
                    headers=self.headers,
                    data=json.dumps(request_data),
                    timeout=adjusted_timeout
                )
                
                if response.status_code != 200:
                    print(f"Error response from NER API (status {response.status_code}): {response.text[:100]}...")
                    raise requests.exceptions.RequestException(f"API returned status {response.status_code}")
                
                response_data = response.json()
                entities_data = response_data.get("entities", [])
                
                # Process extracted entities
                entities = {}
                
                for entity in entities_data:
                    # Skip very short entities
                    if len(entity["text"].strip()) <= 2:
                        continue
                    
                    # Skip common Swedish stop words
                    if entity["text"].lower() in self.stop_words:
                        continue
                    
                    # Skip date-like entities unless they're specific events
                    if entity["type"] == "TME" and len(entity["text"]) <= 5:
                        continue
                        
                    # Clean entity text
                    clean_entity = entity["text"].strip()
                    if ' ' in clean_entity:
                        entity_key = clean_entity
                    else:
                        entity_key = clean_entity.lower()
                    
                    # Get entity metadata
                    entity_type = entity["type"]
                    entity_confidence = entity.get("confidence", 1.0)
                    entity_start = entity.get("start", 0)
                    entity_end = entity.get("end", 0)
                    
                    # Extract context (characters before and after)
                    context_window = 50  # Characters before and after
                    context_start = max(0, entity_start - context_window)
                    context_end = min(len(clean_text), entity_end + context_window)
                    context = clean_text[context_start:context_end]
                    
                    # Calculate prominence based on position (entities at beginning are more important)
                    text_length = len(clean_text)
                    position_prominence = 1.0 - (entity_start / text_length if text_length > 0 else 0.5)
                    
                    # Store or update entity
                    if entity_key not in entities:
                        entities[entity_key] = {
                            'type': entity_type,
                            'count': 1,
                            'confidence': entity_confidence,
                            'contexts': [context],
                            'positions': [(entity_start, entity_end)],
                            'prominence': position_prominence
                        }
                    else:
                        entities[entity_key]['count'] += 1
                        entities[entity_key]['confidence'] = max(entities[entity_key]['confidence'], entity_confidence)
                        entities[entity_key]['contexts'].append(context)
                        entities[entity_key]['positions'].append((entity_start, entity_end))
                        # Update prominence to favor earlier mentions
                        entities[entity_key]['prominence'] = max(entities[entity_key]['prominence'], position_prominence)
                
                # Filter entities based on significance
                filtered_entities = self._filter_entities(entities, clean_text)
                
                return filtered_entities
                
            except (requests.exceptions.RequestException, json.JSONDecodeError, ValueError) as e:
                attempt += 1
                print(f"Error on NER attempt {attempt}: {e}")
                
                if attempt < self.max_retries:
                    # Exponential backoff
                    wait_time = self.retry_delay * (2 ** (attempt - 1))
                    print(f"Retrying in {wait_time} seconds...")
                    time.sleep(wait_time)
                else:
                    print(f"Failed after {self.max_retries} attempts")
                    
                    # Try to use spaCy as fallback if available
                    try:
                        import spacy
                        print("Using spaCy fallback for entity extraction")
                        # Try to load the Swedish model
                        try:
                            nlp = spacy.load('en_core_web_md')
                        except:
                            # Try small if medium not available
                            try:
                                nlp = spacy.load('en_core_web_sm')
                            except:
                                # Fallback to English if no Swedish model
                                nlp = spacy.load('en_core_web_sm')
                                
                        doc = nlp(clean_text)
                        entities = {}
                        
                        # Basic entity extraction with spaCy
                        for ent in doc.ents:
                            if len(ent.text.strip()) <= 2:
                                continue
                                
                            if ent.text.lower() in self.stop_words:
                                continue
                            
                            entity_key = ent.text.strip()
                            if not ' ' in entity_key:
                                entity_key = entity_key.lower()
                                
                            # Map spaCy entity types to our format (CoNLL-2003 style: PER/ORG/LOC/MISC)
                            type_mapping = {
                                'PERSON': 'PER',
                                'ORG': 'ORG',
                                'GPE': 'LOC',
                                'LOC': 'LOC',
                                'NORP': 'MISC',          # nationalities, religious or political groups
                                'FAC': 'LOC',            # facilities
                                'PRODUCT': 'MISC',
                                'EVENT': 'MISC',
                                'WORK_OF_ART': 'MISC',
                                'LAW': 'MISC',
                                'LANGUAGE': 'MISC',
                                'DATE': 'MISC',
                                'TIME': 'MISC',
                                'MONEY': 'MISC',
                                'QUANTITY': 'MISC',
                                'PERCENT': 'MISC',
                                'CARDINAL': 'MISC',
                                'ORDINAL': 'MISC',
                            }

                            entity_type = type_mapping.get(ent.label_, 'MISC')
                            
                            if entity_key not in entities:
                                entities[entity_key] = {
                                    'type': entity_type,
                                    'count': 1,
                                    'confidence': 0.7,  # Lower confidence for fallback
                                    'contexts': [ent.sent.text],
                                    'positions': [(ent.start_char, ent.end_char)],
                                    'prominence': 1.0 - (ent.start_char / len(clean_text) if len(clean_text) > 0 else 0.5)
                                }
                            else:
                                entities[entity_key]['count'] += 1
                                entities[entity_key]['contexts'].append(ent.sent.text)
                                entities[entity_key]['positions'].append((ent.start_char, ent.end_char))
                                
                        # Filter entities
                        filtered_entities = self._filter_entities(entities, clean_text)
                        return filtered_entities
                    
                    except Exception as spacy_error:
                        print(f"spaCy fallback also failed: {spacy_error}")
                        return {}  # Return empty dict on all failures
        
        return {}  # Fallback empty response
    
    def _filter_entities(self, entities: Dict[str, Dict[str, Any]], text: str) -> Dict[str, Dict[str, Any]]:
        """
        Filter entities based on significance and context.
        
        Args:
            entities: Raw extracted entities
            text: Original text
            
        Returns:
            dict: Filtered entities with importance scores
        """
        if not entities:
            return {}
            
        # Calculate title importance
        title_text = ""
        if "\n" in text:
            # First line might be title
            title_text = text.split("\n")[0].strip()
        
        filtered = {}
        
        for entity_key, info in entities.items():
            # Skip common stop words
            if entity_key.lower() in self.stop_words:
                continue

            # Get the entity type
            entity_type = info['type']

            # Importance scoring
            importance = self._calculate_importance(entity_key, info, text, title_text)
            info['importance'] = importance

            # Skip low importance entities (threshold depends on type)
            # CoNLL-2003 NER (dslim) produces PER/ORG/LOC/MISC.
            min_importance = {
                'PER': 0.3,   # Person
                'ORG': 0.3,   # Organization
                'LOC': 0.3,   # Location
                'MISC': 0.5,  # Miscellaneous
            }.get(entity_type, 0.5)
            
            if importance < min_importance:
                continue
                
            # Check contexts for significance - look for verbs and sentiment indicators
            significant_context = False
            for context in info['contexts']:
                # Check for verbs and important indicators in context
                if re.search(r'\b(said|says|reports|reported|announced|claims|stated|decided|happened|occurred|launched|released)\b', context.lower()):
                    significant_context = True
                    break
            
            # Always include entities mentioned multiple times or found in title
            if info['count'] > 1 or (title_text and entity_key in title_text):
                filtered[entity_key] = info
            # Include entities with significant context
            elif significant_context:
                filtered[entity_key] = info
            # Include high importance single-mention entities of important types
            elif importance >= 0.5 and entity_type in ['PER', 'ORG', 'LOC', 'EVN']:
                filtered[entity_key] = info
                
        return filtered
    
    def _calculate_importance(self, entity_key: str, info: Dict[str, Any], text: str, title_text: str) -> float:
        """
        Calculate entity importance score based on multiple factors.
        
        Args:
            entity_key: The entity text
            info: Entity information
            text: Original text
            title_text: Extracted title if available
            
        Returns:
            float: Importance score between 0 and 1
        """
        # Base factors
        count = info.get('count', 1)
        confidence = info.get('confidence', 0.5)
        entity_type = info.get('type', 'MISC')
        prominence = info.get('prominence', 0.5)
        
        # Type importance - prioritize persons, organizations, locations
        type_importance = {
            'PER': 1.0,   # Person
            'ORG': 0.9,   # Organization
            'LOC': 0.8,   # Location
            'MISC': 0.6,  # Miscellaneous
            'EVN': 0.85,  # Event
            'WRK': 0.7,   # Work/Product
            'TME': 0.6,   # Time
            'MSR': 0.5    # Measurement
        }.get(entity_type, 0.5)
        
        # Title importance - entities in title are more important
        title_factor = 1.0
        if title_text and entity_key in title_text:
            title_factor = 1.5
        
        # Context importance - check for significant indicators
        context_factor = 1.0
        for context in info['contexts']:
            if re.search(r'\b(said|says|reports|announced|stated|claims|decided|happened|according to)\b', context.lower()):
                context_factor = 1.2
                break
        
        # Calculate final importance score
        importance = (
            (0.35 * min(count, 5) / 5) +        # Count factor (max 5)
            (0.25 * type_importance) +           # Type factor
            (0.15 * confidence) +                # Confidence factor
            (0.15 * prominence) +                # Position factor
            (0.10 * title_factor * context_factor)  # Title and context factor
        )
        
        return importance
    
    def get_matching_entities(self, entities1: Dict[str, Dict[str, Any]], 
                             entities2: Dict[str, Dict[str, Any]],
                             similarity_threshold: float = 0.8) -> Tuple[List[Tuple[str, str, float]], float]:
        """
        Find matching entities between two sets of extracted entities.
        
        Args:
            entities1: First set of entities
            entities2: Second set of entities
            similarity_threshold: Minimum similarity to consider a match
            
        Returns:
            tuple: (List of matching entity tuples, weighted match score)
        """
        from difflib import SequenceMatcher
        
        matching_entities = []
        weighted_matches = 0.0
        
        # Priority entity types get higher weight
        type_weights = {
            'PER': 1.5,  # Person names are most important
            'ORG': 1.4,  # Organizations
            'EVN': 1.4,  # Events  
            'LOC': 1.2,  # Locations
            'WRK': 1.1,  # Works/Products
            'TME': 0.8,  # Time expressions
            'MSR': 0.7,  # Measurements
            'MISC': 0.6  # Miscellaneous entities
        }
        
        # For each entity in the first set
        for ent1, info1 in entities1.items():
            ent1_type = info1['type']
            ent1_importance = info1.get('importance', 0.5)
            
            # Compare with each entity in the second set
            for ent2, info2 in entities2.items():
                ent2_type = info2['type']
                ent2_importance = info2.get('importance', 0.5)
                
                # Skip if entity types are incompatible
                if ent1_type != ent2_type:
                    continue
                
                # Calculate base string similarity
                similarity = SequenceMatcher(None, ent1.lower(), ent2.lower()).ratio()
                
                # Special case for person names (handle initials, partial names)
                if ent1_type == 'PER' and ent2_type == 'PER':
                    # Check for first/last name matches
                    name1_parts = set(ent1.lower().split())
                    name2_parts = set(ent2.lower().split())
                    
                    # Check for partial name matches (e.g., "Joe Biden" vs "Biden")
                    if name1_parts and name2_parts:
                        # Check for subset relationship
                        if name1_parts.issubset(name2_parts) or name2_parts.issubset(name1_parts):
                            similarity = max(similarity, 0.85)
                        else:
                            # Check for individual parts overlap
                            name_overlap = len(name1_parts & name2_parts) / max(len(name1_parts), len(name2_parts))
                            similarity = max(similarity, name_overlap)
                
                # If similarity exceeds threshold
                if similarity >= similarity_threshold:
                    # Calculate match weight based on entity type and importance
                    type_weight = type_weights.get(ent1_type, 1.0)
                    
                    # Combined importance score gives higher weight to matches between important entities
                    importance_factor = (ent1_importance + ent2_importance) / 2
                    
                    # Add weight to total weighted matches
                    match_weight = type_weight * importance_factor
                    weighted_matches += match_weight
                    
                    # Add to matching entities
                    matching_entities.append((ent1, ent2, similarity))
                    
                    # Debug output
                    print(f"Entity match: '{ent1}' ≈ '{ent2}' (similarity: {similarity:.2f}, type: {ent1_type}, weight: {match_weight:.2f})")
        
        return matching_entities, weighted_matches