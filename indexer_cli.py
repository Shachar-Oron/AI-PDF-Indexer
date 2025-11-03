# indexer_cli.py

import os
import sys
import click
from dotenv import load_dotenv

# Import our custom indexing functions
from src.indexing.pdf_parser import parse_pdf_data 
from src.indexing.data_store import DataIndexer

# Load environment variables from .env file for local testing (optional)
load_dotenv() 

@click.group()
def cli():
    """CLI tool for indexing PDF files into the system."""
    pass

@cli.command()
@click.argument('pdf_path', type=click.Path(exists=True))
def index(pdf_path):
    """
    Indexes the specified PDF file: 
    1. Parses text and tables using Docling.
    2. Stores tables in SQL and text embeddings in Vector Store (via Langchain).
    """
    click.echo(f"Starting index process for: {pdf_path}")
    
    # 1. Get DB connection string from environment variables
    db_url = os.getenv("DATABASE_URL")
    if not db_url:
        click.echo("Error: DATABASE_URL environment variable is not set.", err=True)
        sys.exit(1)
        
    try:
        # --- PHASE 1: PARSING (using Docling) ---
        # Assuming parse_pdf_data returns: 
        # { 'text_chunks': [...], 'tables': [...] }
        parsed_data = parse_pdf_data(pdf_path)
        
        # --- PHASE 2: INDEXING (using Langchain) ---
        indexer = DataIndexer(db_url=db_url)
        
        # A. Indexing Tables (for Analytical Questions)
        indexer.index_tables(parsed_data['tables'])
        
        # B. Indexing Text (for Textual Questions)
        indexer.index_text_embeddings(parsed_data['text_chunks'])
        
        click.echo("Indexing completed successfully.")
        
    except Exception as e:
        click.echo(f"An error occurred during indexing: {e}", err=True)
        sys.exit(1)

if __name__ == '__main__':
    # We run this when the Docker command calls "python indexer_cli.py index /data/report.pdf"
    cli()