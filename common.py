import time
import chromadb

from openai import OpenAI
from chromadb.config import Settings


def initialize_llm_client (settings, logger, max_retries=10, retries_wait=10) :
    '''Initializes the LLM client retrying if it is not available.'''

    logger.debug('Initialising LLM client...')
    llm_client = OpenAI(base_url=str(settings.llm_server), api_key=settings.llm_api_key)
    for retry in range(1, max_retries + 1) :
        try :
            llm_client.models.list()
            break
        except :
            if retry < max_retries :
                logger.warning(f'LLM server connection failed ({retry}/{max_retries}), waiting {retries_wait} seconds...')
                time.sleep(retries_wait)
            else :
                logger.error(f'LLM server connection failed ({retry}/{max_retries}), finish process')
                raise ConnectionError('LLM server connection failed')
    logger.info(f'LLM client initialized successfully')
    return llm_client


def initialize_index_client (settings, logger) :
    '''Initializes the index client.'''

    logger.debug('Initialising index client...')
    index_client = chromadb.PersistentClient(path=settings.index_directory, settings=Settings(anonymized_telemetry=False, allow_reset=True))
    logger.info('Index client initialized successfully')
    return index_client