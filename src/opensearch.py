import logging
from typing import Any, Dict, List

from opensearchpy import OpenSearch

from src.constants import OPENSEARCH_HOST, OPENSEARCH_INDEX, OPENSEARCH_PORT
from src.utils import setup_logging

# Initialize logger
setup_logging()
logger = logging.getLogger(__name__)


def get_opensearch_client() -> OpenSearch:
    """
    Initializes and returns an OpenSearch client.

    Returns:
        OpenSearch: Configured OpenSearch client instance.
    """
    client = OpenSearch(
        hosts=[{"host": OPENSEARCH_HOST, "port": OPENSEARCH_PORT}],
        http_compress=True,
        timeout=30,
        max_retries=3,
        retry_on_timeout=True,
    )
    logger.info("OpenSearch client initialized.")
    return client


def hybrid_search(
    query_text: str, top_k: int = 5, document_names: List[str] | None = None
) -> List[Dict[str, Any]]:
    """
    Performs keyword retrieval over indexed document chunks.

    Args:
        query_text (str): The text query for text-based search.
        top_k (int, optional): Number of top results to retrieve. Defaults to 5.
        document_names (List[str] | None): Optional document names to search.

    Returns:
        List[Dict[str, Any]]: List of search results from OpenSearch.
    """
    client = get_opensearch_client()

    query = {"match": {"text": {"query": query_text}}}
    if document_names:
        query = {
            "bool": {
                "must": [query],
                "filter": [{"terms": {"document_name": document_names}}],
            }
        }

    query_body = {
        "query": query,
        "size": top_k,
    }

    response = client.search(index=OPENSEARCH_INDEX, body=query_body)
    logger.info(f"Keyword search completed for query '{query_text}' with top_k={top_k}.")

    # Type casting for compatibility with expected return type
    hits: List[Dict[str, Any]] = response["hits"]["hits"]
    return hits
