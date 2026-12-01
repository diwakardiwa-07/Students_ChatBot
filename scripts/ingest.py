# Build or re build vector store files in the data folder 

import logging 
from src.config import get_settings 
from src.ingestion import run_ingestion         #ingestion - from data to prepare embeddings


def main() -> None:
   logging.basicConfig(level=get_settings().log_level.upper())
   result = run_ingestion()         # to load source data -> chunks -> embedded -> store embeddings in VectorDB
   print(f"Done: {result.documents} document(s) -> {result.chunks} chunk(s)")       # to check how many docs are creates in chunks

if __name__ == "__main__":
    main()
