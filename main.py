import json
import logging
import asyncio

from common import initialize_llm_client, initialize_index_client

from pydantic_settings import BaseSettings
from pydantic import HttpUrl, BaseModel, Field
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

class ConfigModel(BaseModel):
    language: str = Field(..., description="Código de idioma soportado")
    domain: str = Field(..., description="Dominio soportado")

class ConfigResponse(BaseModel):
    modes: list[ConfigModel]

class Settings(BaseSettings) :
    log_level: str = 'INFO'
    llm_server: HttpUrl
    llm_api_key: str = 'minirag'
    llm_embedding_model: str = 'qwen3-embedding:0.6b'
    llm_generative_model: str = 'qwen3:1.7b'
    index_directory: str = '/index'
    allowed_origins: str = '*' # TODO Split ,
    prompt: str
    temperature: float = 0.5


def initialize_api (settings) :
    logger.debug('Initializing API...')
    app = FastAPI()
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.allowed_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    logger.info('API initialized successfully')
    return app


settings = Settings()

logger = logging.getLogger('uvicorn')
logger.setLevel(getattr(logging, settings.log_level, logging.INFO))
logging.getLogger("openai").setLevel(logging.CRITICAL)

logger.info('Environment variables')
logger.info(f'  LLM / server: {settings.llm_server}')
logger.info(f'  LLM / embedding model: {settings.llm_embedding_model}')
logger.info(f'  LLM / generative model: {settings.llm_generative_model}')
logger.info(f'  Index / directory: {settings.index_directory}')
logger.info(f'  Parameters / allowed origins: {settings.allowed_origins}')

llm_client = initialize_llm_client(settings, logger, max_retries=10, retries_wait=10)
index_client = initialize_index_client(settings, logger)

collection = index_client.get_collection(name="documents")

app = initialize_api(settings)
cancel_flags = {}

@app.get("/")
def root():
    return 'API is running'

@app.get("/get_config", response_model=ConfigResponse)
def get_config():
    return {
        "modes" : [
            {"language": "va", "domain": "news"},        #DOGV
            {"language": "va", "domain": "bulletins"},   # BOUA
            {"language": "va", "domain": "parliament"}   # Les corts
        ]
    }
@app.get("/predict")
def predict(query: str = '', uuid: str = ''):
    response = llm_client.embeddings.create(
        model=settings.llm_embedding_model,
        input=[ query ],
    )
    embeddings = response.data[0].embedding
    results = collection.query(
        query_embeddings=embeddings,
        n_results=20,
    )

    chunks = [
        {
            'id': chunk_id,
            'text': chunk_text,
            'index': chunk_metadata['index'],
            'start': chunk_metadata['start'],
            'end': chunk_metadata['end'],
            'document_id': chunk_metadata['document_id'],
            'distance': chunk_distance,
        } for chunk_id, chunk_text, chunk_metadata, chunk_distance in zip(results['ids'][0], results['documents'][0], results['metadatas'][0], results['distances'][0])
    ]
    chunks.sort(key=lambda chunk: chunk['id'])

    documents = []
    for chunk in chunks :
        if len(documents) > 0 and documents[-1]['document_id'] == chunk['document_id'] and documents[-1]['index'] + 1 == chunk['index'] :
            document = documents[-1]
            start = chunk['start'] - document['start']
            document['text'] = document['text'][:start] + chunk['text']
            document['end'] = chunk['end']
            document['index'] = chunk['index']
            document['distance'] = min(document['distance'], chunk['distance'])
            document['joined'] = True
        else :
            del chunk['id']
            documents.append(chunk)
    documents.sort(key=lambda chunk: chunk['distance'])
    documents.append({ 'text': f'{settings.prompt}\n{query}' })
    prompt = '\n\n-----------------\n\n'.join([ document['text'] for document in documents ])
    messages = [{ 'role': 'user', 'content': prompt }]

    cancel_event = asyncio.Event()
    cancel_flags[uuid] = cancel_event

    async def generator() :
        try :
            stream = llm_client.chat.completions.create(
                model=settings.llm_generative_model,
                messages=messages,
                temperature=settings.temperature,
                stream=True,
            )
            for chunk in stream :
                if cancel_event.is_set():
                    break
                content = chunk.choices[0].delta.content
                if content:
                    yield content
                await asyncio.sleep(0.02)
        except asyncio.CancelledError :
            logger.info(f'Stop generation, answer cancelled for {uuid}')
        finally:
            cancel_flags.pop(uuid, None)

    return StreamingResponse(generator(), media_type="text/event-stream")

@app.post('/cancel')
async def answer(uuid: str = '') :
    if uuid in cancel_flags:
        cancel_flags[uuid].set()
    logger.info(f'Received cancel request for {uuid}')
    return {"status": "cancelled"}