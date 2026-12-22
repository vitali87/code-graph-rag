from . import constants as ec
from .retrieval_eval import run_retrieval_cli

if __name__ == "__main__":
    run_retrieval_cli(ec.RetrievalLanguage.GO, allow_preview=True)
