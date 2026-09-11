import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from app.common.logger import get_logger
from app.common.custom_exceptions import CustomException

load_dotenv(override=True)

logger= get_logger(__name__)

_cached_llm = None

def load_llm(model_name: str= "openai/gpt-oss-120b", groq_api_key: str=None):
    global _cached_llm
    if _cached_llm is not None:
        return _cached_llm
    try:
        load_dotenv(override=True)
        raw_key = groq_api_key or os.environ.get("GROQ_API_KEY", "")
        api_key = raw_key.strip().strip("'\"")
        if not api_key:
            raise CustomException("GROQ_API_KEY is not set. Please set GROQ_API_KEY in your .env file.")
        
        logger.info(f"Loading LLM with key length: {len(api_key)}, prefix: {api_key[:8]}, suffix: {api_key[-4:]}")
        llm= ChatGroq(
            api_key= api_key,
            model_name= model_name,
            temperature= 0.7,
            max_tokens= 250,
        )
        logger.info("loaded llm successfully from groq")
        _cached_llm = llm
        return llm
    except Exception as e:
        error_message= CustomException(f"failed to load llm model: {e}")
        logger.error(str(error_message))
        return None
