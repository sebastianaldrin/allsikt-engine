#!/usr/bin/env python3
"""
FastAPI service for Named Entity Recognition using dslim/bert-base-NER.
This can be run on the same server as the SBERT API.

Usage:
    python ner_api.py --port 8011 --device cuda
"""
import argparse
import torch
import time
import gc
import logging
import numpy as np
import psutil
import os
from typing import List, Dict, Any, Union, Optional
from datetime import datetime
from collections import deque
import threading
import queue
import uvicorn
from fastapi import FastAPI, HTTPException, BackgroundTasks, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from transformers import (
    AutoTokenizer, 
    AutoModelForTokenClassification,
    pipeline
)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="Swedish NER API",
    description="API for Named Entity Recognition using dslim/bert-base-NER",
    version="1.0.0"
)

# CORS — internal microservice, only accept requests from co-deployed
# Allsikt services. Override via NER_API_ALLOWED_ORIGINS env-var
# (comma-separated) when deploying behind a load balancer.
_default_origins = "http://localhost:5510,http://127.0.0.1:5510"
_allowed = [
    o.strip()
    for o in os.getenv("NER_API_ALLOWED_ORIGINS", _default_origins).split(",")
    if o.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_allowed,
    allow_credentials=True,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization"],
)

# Global variables
DEFAULT_MODEL_NAME = "dslim/bert-base-NER"
MAX_BATCH_SIZE = 16
MAX_QUEUE_SIZE = 10
INACTIVITY_THRESHOLD = 3600  # 1 hour in seconds

# Request queue and processing control
request_queue = queue.Queue(maxsize=MAX_QUEUE_SIZE)
processing_lock = threading.Lock()
processing_thread = None
processing_active = True

# Track last activity time
last_activity_time = time.time()

# Data models for API requests/responses
class NerRequest(BaseModel):
    text: str
    model: str = DEFAULT_MODEL_NAME

class NerBatchRequest(BaseModel):
    texts: List[str] = Field(..., min_items=1, max_items=500)
    model: str = DEFAULT_MODEL_NAME

class NerResponse(BaseModel):
    entities: List[Dict[str, Any]]

class NerBatchResponse(BaseModel):
    results: List[List[Dict[str, Any]]]
    processing_time: float

class NerAnalysisResponse(BaseModel):
    entities: List[Dict[str, Any]]
    summary: Dict[str, Any]

class ErrorResponse(BaseModel):
    error: str

class HealthResponse(BaseModel):
    status: str
    uptime: float
    total_requests: int
    errors: int
    model: str
    device: str
    memory_usage_mb: float
    queue_size: int
    queue_processor_active: bool
    last_activity: str
    idle_time_seconds: float
    avg_request_time: float
    gpu_stats: Optional[Dict[str, Any]] = None


class BertNERService:
    def __init__(self, model_name: str = DEFAULT_MODEL_NAME, device_type: str = "cuda"):
        self.model_name = model_name
        self.process = psutil.Process(os.getpid())
        self.request_times = deque(maxlen=100)
        self.total_requests = 0
        self.errors = 0
        self.start_time = time.time()
        
        logger.info(f"Initializing BERT NER service with model: {model_name}")
        
        self.device = self._setup_device(device_type)
        logger.info(f"Using device: {self.device}")
        
        try:
            # Load tokenizer and model
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.model = AutoModelForTokenClassification.from_pretrained(model_name)
            
            if self.device == 'cuda':
                # Use half precision for GPU
                self.model.half()
                torch.cuda.empty_cache()
                torch.cuda.set_per_process_memory_fraction(0.7)
            
            self.model.to(self.device)
            self.model.eval()
            
            # Create NER pipeline
            self.ner_pipeline = pipeline(
                "ner",
                model=self.model,
                tokenizer=self.tokenizer,
                device=0 if self.device == 'cuda' else -1,
                aggregation_strategy="simple"  # Group entities together
            )
            
            torch.cuda.empty_cache()
            logger.info(f"Model {model_name} loaded successfully!")
            
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            raise

    def _setup_device(self, requested_device: str) -> str:
        if requested_device == "cuda" and torch.cuda.is_available():
            try:
                cuda_device = torch.cuda.current_device()
                device_props = torch.cuda.get_device_properties(cuda_device)
                logger.info(f"GPU: {device_props.name}")
                logger.info(f"Total GPU memory: {device_props.total_memory/1024/1024:.2f} MB")
                return 'cuda'
            except Exception as e:
                logger.warning(f"CUDA initialization failed: {e}")
                return 'cpu'
        return 'cpu'

    def _process_single_text(self, text: str) -> List[Dict[str, Any]]:
        try:
            with torch.no_grad():
                # Split long texts into chunks to handle BERT's 512 token limit
                max_tokens = 450  # Safe limit below 512 to account for special tokens
                
                # Use tokenizer to check length
                tokens = self.tokenizer.encode(text, add_special_tokens=False)
                
                if len(tokens) <= max_tokens:
                    # Process text with NER pipeline directly if it's short enough
                    ner_results = self.ner_pipeline(text)
                    entities = self._format_ner_results(ner_results, 0)
                else:
                    # Process in overlapping chunks for long texts
                    logger.info(f"Text exceeds token limit ({len(tokens)} > {max_tokens}). Processing in chunks.")
                    
                    entities = []
                    chunk_size = max_tokens
                    overlap = 50  # Token overlap between chunks to catch entities at boundaries
                    
                    # Process text in chunks
                    for i in range(0, len(tokens), chunk_size - overlap):
                        chunk_tokens = tokens[i:i + chunk_size]
                        chunk_text = self.tokenizer.decode(chunk_tokens)
                        
                        # Process chunk
                        chunk_results = self.ner_pipeline(chunk_text)
                        
                        # Adjust start/end positions based on chunk offset
                        chunk_entities = self._format_ner_results(chunk_results, i)
                        entities.extend(chunk_entities)
                
                # Clear memory
                torch.cuda.empty_cache()
                gc.collect()
                
                return entities
        except Exception as e:
            logger.error(f"Error processing text: {e}")
            self.errors += 1
            return None
            
    def _format_ner_results(self, ner_results: List[Dict[str, Any]], offset: int) -> List[Dict[str, Any]]:
        """Format NER results into standardized entity format and adjust positions for chunks"""
        entities = []
        for item in ner_results:
            entity = {
                "text": item["word"],
                "type": item["entity_group"],
                "score": float(item["score"]),
                "start": item["start"] + offset,
                "end": item["end"] + offset
            }
            entities.append(entity)
        return entities

    def process_ner_batch(self, texts: List[str]) -> Union[List[List[Dict[str, Any]]], Dict[str, str]]:
        request_start = time.time()
        self.total_requests += 1
        
        try:
            if not texts:
                self.errors += 1
                return {"error": "Empty input"}
            if not all(isinstance(text, str) for text in texts):
                self.errors += 1
                return {"error": "All inputs must be strings"}

            # Limit batch size to prevent OOM errors
            max_batch_size = MAX_BATCH_SIZE
            if len(texts) > max_batch_size:
                logger.warning(f"Large batch of {len(texts)} texts received, processing in chunks")
            
            all_entities = []
            
            # Process in smaller chunks to prevent OOM errors
            for i in range(0, len(texts), max_batch_size):
                chunk = texts[i:min(i + max_batch_size, len(texts))]
                logger.info(f"Processing chunk of {len(chunk)} texts ({i}/{len(texts)})")
                
                chunk_entities = []
                for text in chunk:
                    # Process each text individually
                    with torch.no_grad():
                        entities = self._process_single_text(text)
                        chunk_entities.append(entities if entities is not None else [])
                
                all_entities.extend(chunk_entities)
                
                # Clear memory after each chunk
                torch.cuda.empty_cache()
                gc.collect()
                
                # Add small delay between chunks to prevent GPU overload
                if i + max_batch_size < len(texts):
                    time.sleep(0.5)
            
            total_time = time.time() - request_start
            self.request_times.append(total_time)
            logger.info(f"Completed processing {len(texts)} texts in {total_time:.2f}s")
            
            return all_entities

        except Exception as e:
            logger.error(f"Error computing NER: {e}")
            self.errors += 1
            return {"error": str(e)}

    def analyze_text(self, text: str) -> Dict[str, Any]:
        """Process text and provide detailed analysis of entities found"""
        self.total_requests += 1
        
        try:
            entities = self._process_single_text(text)
            
            if entities is None:
                self.errors += 1
                return {"error": "Failed to process text"}
            
            # Create a more detailed analysis with entity counts and statistics
            entity_types = {}
            for entity in entities:
                entity_type = entity["type"]
                if entity_type not in entity_types:
                    entity_types[entity_type] = {
                        'count': 0,
                        'examples': []
                    }
                
                entity_types[entity_type]['count'] += 1
                if len(entity_types[entity_type]['examples']) < 5:  # Limit examples
                    entity_types[entity_type]['examples'].append(entity["text"])
            
            analysis = {
                'entities': entities,
                'summary': {
                    'total_entities': len(entities),
                    'entity_types': entity_types
                }
            }
            
            return analysis
            
        except Exception as e:
            logger.error(f"Error analyzing text: {e}")
            self.errors += 1
            return {"error": str(e)}

    def get_health_stats(self) -> Dict[str, Any]:
        """Get health statistics for the service"""
        memory_info = self.process.memory_info()
        memory_usage = memory_info.rss / 1024 / 1024
        
        gpu_stats = None
        if self.device == 'cuda':
            gpu_stats = {
                "gpu_memory_allocated": torch.cuda.memory_allocated() / 1024 / 1024,
                "gpu_memory_cached": torch.cuda.memory_reserved() / 1024 / 1024,
                "gpu_max_memory": torch.cuda.max_memory_allocated() / 1024 / 1024,
                "gpu_name": torch.cuda.get_device_name(0)
            }
            # Clear cache after checking
            torch.cuda.empty_cache()
        
        uptime = time.time() - self.start_time
        
        # Check if model needs reloading
        global last_activity_time
        current_time = time.time()
        idle_time = current_time - last_activity_time
        
        return {
            "status": "healthy",
            "uptime": uptime,
            "total_requests": self.total_requests,
            "errors": self.errors,
            "model": self.model_name,
            "device": self.device,
            "memory_usage_mb": memory_usage,
            "queue_size": request_queue.qsize(),
            "queue_processor_active": processing_thread.is_alive() if processing_thread else False,
            "last_activity": datetime.fromtimestamp(last_activity_time).isoformat(),
            "idle_time_seconds": idle_time,
            "avg_request_time": np.mean(list(self.request_times)) if self.request_times else 0,
            "gpu_stats": gpu_stats
        }

# Global service instance
ner_service = None

# Function to reload the BERT model
def reload_bert_model(model_name: str = DEFAULT_MODEL_NAME, device_type: str = "cuda"):
    global ner_service
    logger.warning("Reloading BERT NER model after inactivity period")
    try:
        # Save device type before reload
        device_type = ner_service.device if ner_service else device_type
        
        # Release GPU resources
        if ner_service and hasattr(ner_service, 'model'):
            del ner_service.model
            del ner_service.tokenizer
            del ner_service.ner_pipeline
        
        # Clear memory
        torch.cuda.empty_cache()
        gc.collect()
        
        # Create a new service instance
        ner_service = BertNERService(model_name=model_name, device_type=device_type)
        
        # Log successful reload
        logger.info(f"BERT NER model successfully reloaded on {ner_service.device}")
        return True
    except Exception as e:
        logger.error(f"Failed to reload BERT NER model: {e}")
        return False

# Function to monitor activity and reload model if inactive
def activity_monitor():
    global last_activity_time
    
    while True:
        try:
            current_time = time.time()
            idle_time = current_time - last_activity_time
            
            if idle_time > INACTIVITY_THRESHOLD:
                logger.warning(f"Service has been inactive for {idle_time:.2f} seconds")
                reload_bert_model()
                
                # Reset the timer after reloading
                last_activity_time = time.time()
            
            # Check every 5 minutes
            time.sleep(300)
            
        except Exception as e:
            logger.error(f"Error in activity monitor: {e}")
            time.sleep(60)  # Shorter sleep on error

# Function to process queued requests
def process_queue_worker():
    global processing_active
    
    logger.info("Starting request queue processor thread")
    
    while processing_active:
        try:
            # Get the next request from the queue (blocking with timeout)
            try:
                job = request_queue.get(timeout=1.0)
            except queue.Empty:
                continue
                
            logger.info(f"Processing queued request (queue size: {request_queue.qsize()})")
            
            # Process the request with exclusive GPU access
            with processing_lock:
                start_time = time.time()
                
                try:
                    # Extract the job data
                    texts, response_queue = job
                    
                    # Process the NER
                    entities = ner_service.process_ner_batch(texts)
                    
                    # Put the result in the response queue
                    response_queue.put({
                        "results": entities,
                        "processing_time": time.time() - start_time
                    })
                    
                except Exception as e:
                    logger.error(f"Error processing queued request: {e}")
                    response_queue.put({"error": str(e)})
                
                processing_time = time.time() - start_time
                logger.info(f"Queued request processed in {processing_time:.2f}s")
            
            # Mark the job as done
            request_queue.task_done()
            
        except Exception as e:
            logger.error(f"Error in queue processor: {e}")
            time.sleep(1)  # Prevent tight loop on error

# Start the queue processor thread
def start_queue_processor():
    global processing_thread, processing_active
    
    if processing_thread is None or not processing_thread.is_alive():
        processing_active = True
        processing_thread = threading.Thread(target=process_queue_worker, daemon=True)
        processing_thread.start()
        logger.info("Started queue processor thread")

# Add middleware to update activity timestamp
@app.middleware("http")
async def update_activity_time(request: Request, call_next):
    global last_activity_time
    last_activity_time = time.time()
    response = await call_next(request)
    return response

# Startup event to initialize the service
@app.on_event("startup")
async def startup_event():
    global ner_service
    
    # Get command line arguments for device
    parser = argparse.ArgumentParser(description="Swedish NER API server")
    parser.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu"], help="Device to use")
    
    # Parse known args (this won't fail if there are additional args)
    args, _ = parser.parse_known_args()
    
    logger.info(f"Starting service with device: {args.device}")
    
    # Initialize service
    ner_service = BertNERService(device_type=args.device)
    
    # Start queue processor thread
    start_queue_processor()
    
    # Start activity monitor thread
    activity_monitor_thread = threading.Thread(target=activity_monitor, daemon=True)
    activity_monitor_thread.start()
    logger.info("Started activity monitor thread")

# Shutdown event
@app.on_event("shutdown")
async def shutdown_event():
    global processing_active
    processing_active = False
    logger.info("Shutting down service")

# Cleanup function to run after every request
def cleanup_after_request():
    if ner_service and ner_service.device == 'cuda':
        torch.cuda.empty_cache()
        gc.collect()

# API Endpoints
@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint"""
    global ner_service
    
    # Update activity timestamp
    global last_activity_time
    last_activity_time = time.time()
    
    # Check if queue processor is running and restart if needed
    if processing_thread is None or not processing_thread.is_alive():
        start_queue_processor()
        logger.warning("Queue processor was not running, restarted")
    
    if ner_service:
        return ner_service.get_health_stats()
    else:
        return {
            "status": "unhealthy",
            "uptime": 0,
            "total_requests": 0,
            "errors": 0,
            "model": DEFAULT_MODEL_NAME,
            "device": "unknown",
            "memory_usage_mb": 0,
            "queue_size": 0,
            "queue_processor_active": False,
            "last_activity": datetime.now().isoformat(),
            "idle_time_seconds": 0,
            "avg_request_time": 0,
            "gpu_stats": None
        }

@app.post("/ner", response_model=NerResponse, responses={500: {"model": ErrorResponse}})
async def ner_endpoint(request: NerRequest, background_tasks: BackgroundTasks):
    """Extract named entities from a single text"""
    global ner_service, last_activity_time
    last_activity_time = time.time()
    
    background_tasks.add_task(cleanup_after_request)
    
    if not ner_service:
        raise HTTPException(status_code=500, detail="Service not initialized")
    
    with processing_lock:
        entities = ner_service._process_single_text(request.text)
    
    if entities is None:
        raise HTTPException(status_code=500, detail="Failed to process text")
    
    return {"entities": entities}

@app.post("/ner/batch", response_model=NerBatchResponse, responses={500: {"model": ErrorResponse}})
async def ner_batch_endpoint(request: NerBatchRequest):
    """Extract named entities from multiple texts"""
    global ner_service, last_activity_time
    last_activity_time = time.time()
    
    if not ner_service:
        raise HTTPException(status_code=500, detail="Service not initialized")
    
    # Check if request is too large
    if len(request.texts) > 500:
        raise HTTPException(status_code=413, detail="Too many texts in request. Maximum allowed is 500")
    
    # Check if queue is full
    if request_queue.full():
        raise HTTPException(status_code=503, detail="Server is busy. Please try again later")
    
    # Create a response queue for this specific request
    response_queue = queue.Queue()
    
    # Add the request to the queue
    request_queue.put((request.texts, response_queue))
    logger.info(f"Request for {len(request.texts)} texts queued (queue size: {request_queue.qsize()})")
    
    # Wait for the response with timeout
    try:
        result = response_queue.get(timeout=300)  # 5-minute timeout
        
        if "error" in result:
            raise HTTPException(status_code=500, detail=result["error"])
        
        return result
    except queue.Empty:
        raise HTTPException(status_code=504, detail="Request timed out. The server might be overloaded")

@app.post("/ner/direct", response_model=NerBatchResponse, responses={500: {"model": ErrorResponse}})
async def ner_direct_endpoint(request: NerBatchRequest, background_tasks: BackgroundTasks):
    """Process a small batch of texts directly (bypass queue)"""
    global ner_service, last_activity_time
    last_activity_time = time.time()
    
    background_tasks.add_task(cleanup_after_request)
    
    if not ner_service:
        raise HTTPException(status_code=500, detail="Service not initialized")
    
    # Only allow small batches through direct endpoint
    if len(request.texts) > 8:
        raise HTTPException(status_code=413, detail="Direct endpoint limited to 8 texts. Use /ner/batch for larger batches")
    
    # Process directly
    with processing_lock:
        start_time = time.time()
        entities = ner_service.process_ner_batch(request.texts)
        processing_time = time.time() - start_time
        
        if isinstance(entities, dict) and "error" in entities:
            raise HTTPException(status_code=500, detail=entities["error"])
        
        return {"results": entities, "processing_time": processing_time}

@app.post("/ner/analyze", response_model=NerAnalysisResponse, responses={500: {"model": ErrorResponse}})
async def ner_analyze_endpoint(request: NerRequest, background_tasks: BackgroundTasks):
    """Analyze a text and provide detailed entity information"""
    global ner_service, last_activity_time
    last_activity_time = time.time()
    
    background_tasks.add_task(cleanup_after_request)
    
    if not ner_service:
        raise HTTPException(status_code=500, detail="Service not initialized")
    
    with processing_lock:
        analysis = ner_service.analyze_text(request.text)
    
    if "error" in analysis:
        raise HTTPException(status_code=500, detail=analysis["error"])
    
    return analysis

def main():
    """Main entry point"""
    # Parse arguments
    parser = argparse.ArgumentParser(description="Swedish NER API server")
    parser.add_argument("--port", type=int, default=8011, help="Port to run the API on")
    parser.add_argument("--host", type=str, default="0.0.0.0", help="Host to run the API on")
    parser.add_argument("--device", type=str, default="cpu", choices=["cuda", "cpu"], help="Device to use")
    args = parser.parse_args()
    
    # Start API server
    uvicorn.run(app, host=args.host, port=args.port)

if __name__ == "__main__":
    main()
