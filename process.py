import re
import json
import logging

from pathlib import Path
from pydantic_settings import BaseSettings
from pydantic import HttpUrl, conint
from pydantic import ValidationError

from common import initialize_llm_client, initialize_index_client


logger = logging.getLogger('process')
logging.getLogger("httpx").setLevel(logging.CRITICAL)
logging.getLogger("httpcore").setLevel(logging.CRITICAL)
logging.getLogger("openai").setLevel(logging.CRITICAL)


class Settings(BaseSettings) :
    directory: str = '/documents'
    log_level: str = 'INFO'
    llm_server: HttpUrl
    llm_api_key: str = 'minirag'
    llm_embedding_model: str = "qwen3-embedding:0.6b"
    index_directory: str = '/index'
    chunk_size: conint(ge=1) = 2048
    chunk_overlap: conint(ge=0) = 512


def process_document (settings, document, llm_client, collection) :
    '''Processes and indexes the input document'''

    separator = '\n\n'
    document_id = document['id']
    document_text = document['text'].strip()
    document_language = document['language']
    paragraphs = [ paragraph.strip() for paragraph in re.split('\n\n+', document_text) ]
    document_text = separator.join(paragraphs)

    logger.debug(f'Obtaining document chunks (id="{document_id}", paragraphs={len(paragraphs)})...')
    chunks = []
    chunk, chunk_start, chunk_end = '', 0, 0
    for index, paragraph in enumerate(paragraphs) :
        if len(chunk) == 0 :
            chunk = paragraph
        elif len(chunk) + len(paragraph) + len(separator) <= settings.chunk_size :
            chunk += separator + paragraph
        else :
            chunk_end = chunk_start + len(chunk)
            chunks.append((chunk, chunk_start, chunk_end))
            chunk_end = chunk_end + len(paragraph) + len(separator)
            chunk = paragraph
            for i in range(index - 1, -1, -1) :
                if len(chunk) + len(paragraphs[i]) + len(separator) <= settings.chunk_overlap :
                    chunk = paragraphs[i] + separator + chunk
                else :
                    break
            chunk_start = chunk_end - len(chunk)                    
    if len(chunk) > 0 :
        chunk_end = chunk_start + len(chunk)
        chunks.append((chunk, chunk_start, chunk_end))
    for index, chunk in enumerate(chunks) :
        assert(chunk[0] == document_text[chunk[1]:chunk[2]])
    logger.debug(f'Document {document_id} chunks extracted successfully (chunks={len(chunks)})')

    logger.debug(f'Obtaining document {document_id} embeddings...')
    response = llm_client.embeddings.create(
        model=settings.llm_embedding_model,
        input=[chunk[0] for chunk in chunks]
    )
    embeddings = [e.embedding for e in response.data]
    logger.debug(f'Document {document_id} embeddings obtained successfully')

    logger.debug(f'Indexing document {document_id} chunks...')
    ids=[ f'{document_id}/{chunk_index}' for chunk_index, _ in enumerate(chunks) ]
    documents=[ chunk[0] for chunk in chunks ]
    metadatas = [ { 'language': document_language, 'document_id': document_id, 'start': chunk[1], 'end': chunk[2], 'index': chunk_index } for chunk_index, chunk in enumerate(chunks) ]
    collection.upsert(
        ids=ids,
        documents=documents,
        embeddings=embeddings,
        metadatas=metadatas,
    )        
    logger.info(f'Document "{document_id}" indexed successfully (paragraphs={len(paragraphs)}, chunks={len(chunks)})')


def process_documents (settings, llm_client, collection) :
    '''Processes the documents in the specified directory'''

    count = 0
    directory_path = Path(settings.directory)
    for file_path in directory_path.rglob('*'):
        if file_path.is_file() and file_path.name.endswith('.jsonl') :
            with open(file_path) as f :
                for line in f :
                    count += 1
                    try :
                        document = json.loads(line)
                        document['id'] = count
                        process_document(settings, document, llm_client, collection)
                    except Exception as general_error:
                        logger.warning(f'Document {count} not processed')
                        logger.warning(general_error)


if __name__ == "__main__" :

    try :
        settings = Settings()
    except ValidationError as e :
        for error in e.errors():
            loc = error['loc'][0]
            msg = error['msg']
            print(error['loc'][0], error['msg'])
        exit(1)

    logging.basicConfig(
        level=getattr(logging, settings.log_level, logging.INFO),
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        force=True,
    )

    logger.info('Environment variables')
    logger.info(f'  Directory: {settings.directory}')
    logger.info(f'  LLM / server: {settings.llm_server}')
    logger.info(f'  LLM / embedding model: {settings.llm_embedding_model}')
    logger.info(f'  Index / directory: {settings.index_directory}')
    logger.info(f'  Parameters / chunk size: {settings.chunk_size}')
    logger.info(f'  Parameters / chunk overlap: {settings.chunk_overlap}')

    llm_client = initialize_llm_client(settings, logger, max_retries=10, retries_wait=10)
    index_client = initialize_index_client(settings, logger)

    index_client.reset()
    collection = index_client.create_collection(name="documents")

    process_documents (settings, llm_client, collection)