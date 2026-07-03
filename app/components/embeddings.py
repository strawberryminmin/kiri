from langchain_huggingface import HuggingFaceEmbeddings
from app.common.logger import get_logger
from app.common.custom_exceptions import CustomException

logger= get_logger(__name__)
def get_embedding_model():
    try:
        logger.info("Loading embedding model...")

        model= HuggingFaceEmbeddings(
            model_name= "sentence-transformers/all-MiniLM-L6-v2",
        )
        logger.info("HuggingFace embedding model load successfully")
        return model
    except Exception as e:
        error_message= CustomException("failed to load embedding model", e)
        logger.error(str(error_message))
        raise error_message