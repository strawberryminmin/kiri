from langchain_groq import ChatGroq
from app.config.config import GROQ_API_KEY
from app.common.logger import get_logger
from app.common.custom_exceptions import CustomException

logger= get_logger(__name__)
def load_llm(model_name: str= "llama-3.1-8b-instant", groq_api_key:  str=GROQ_API_KEY):
    try:
        logger.info("loading llm from groq")

        llm= ChatGroq(
            groq_api_key= groq_api_key,
            model_name= model_name,
            temperature= 0.7,
            max_tokens= 250,
        )
        logger.info("loaded llm successfully from groq")
        return llm
    except Exception as e:
        error_message= CustomException("failed to load llm model")
        logger.info(str(error_message))
        return None