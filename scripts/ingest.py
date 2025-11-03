import asyncio
import time
import argparse
import aiohttp
from bs4 import BeautifulSoup
from urllib.parse import urljoin, urlparse
from typing import Set, List, Dict, Optional
import json
import os
import re

from langchain.text_splitter import HTMLHeaderTextSplitter 
from langchain.embeddings.base import Embeddings
from langchain_community.vectorstores import FAISS
from gravixlayer import GravixLayer, AsyncGravixLayer 

class GravixEmbeddings(Embeddings):
    
    def __init__(self, model: str = "nomic-ai/nomic-embed-text:v1.5"):
        try:
            self.client = GravixLayer()
            self.async_client = AsyncGravixLayer()
        except Exception as e:
            raise ValueError(
                "GravixLayer API key not found. "
                "Please set the GRAVIXLAYER_API_KEY environment variable. "
                f"Error: {e}"
            )
        self.model = model
        print(f"[*] Initialized GravixEmbeddings with model: {self.model}")

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        valid_texts = [text for text in texts if text.strip()]
        if not valid_texts:
            return []
        try:
            response = self.client.embeddings.create(
                model=self.model,
                input=valid_texts
            )
            return [item.embedding for item in response.data]
        except Exception as e:
            print(f"[!] Error embedding documents: {e}")
            return []

    def embed_query(self, text: str) -> List[float]:
        if not text.strip():
            return []
        try:
            response = self.client.embeddings.create(
                model=self.model,
                input=text
            )
            return response.data[0].embedding
        except Exception as e:
            print(f"[!] Error embedding query: {e}")
            return []

    async def aembed_documents(self, texts: List[str]) -> List[List[float]]:
        valid_texts = [text for text in texts if text.strip()]
        if not valid_texts:
            return []
        try:
            response = await self.async_client.embeddings.create(
                model=self.model,
                input=valid_texts
            )
            return [item.embedding for item in response.data]
        except Exception as e:
            print(f"[!] Error async-embedding documents: {e}")
            return []

    async def aembed_query(self, text: str) -> List[float]:
        if not text.strip():
            return []
        try:
            response = await self.async_client.embeddings.create(
                model=self.model,
                input=text
            )
            return response.data[0].embedding
        except Exception as e:
            print(f"[!] Error async-embedding query: {e}")
            return []


def count_tokens(text: str) -> int:
    words = len(text.split())
    return int(words * 1.3)

class PageData:
    def __init__(self, url: str, title: str, short_desc: str, long_desc: str, raw_html: str):
        self.url = url
        self.title = title
        self.short_description = short_desc
        self.long_description = long_desc
        self.raw_html = raw_html

    def to_dict(self):
        return {
            "url": self.url,
            "title": self.title,
            "short_description": self.short_description,
            "long_description": self.long_description
        }

class IngestionMetrics:
    def __init__(self):
        self.start_time = time.time()
        self.pages_scraped = 0
        self.pages_failed = 0
        self.total_chunks = 0
        self.total_tokens = 0
        self.embedding_time = 0.0
        self.indexing_time = 0.0
        self.scraping_times = []
        self.errors = []

    def stop(self):
        self.total_time = time.time() - self.start_time

    def print_report(self):
        avg_scrape_time = sum(self.scraping_times) / len(self.scraping_times) if self.scraping_times else 0
        
        print("\n" + "="*60)
        print("=== Ingestion Metrics ===")
        print("="*60)
        print(f"Total Time: {self.total_time:.1f}s")
        print(f"Pages Scraped: {self.pages_scraped}")
        print(f"Pages Failed: {self.pages_failed}")
        print(f"Total Chunks Created: {self.total_chunks}")
        print(f"Total Tokens Processed: {self.total_tokens:,}")
        print(f"Embedding Generation Time: {self.embedding_time:.1f}s")
        print(f"Indexing Time: {self.indexing_time:.1f}s")
        print(f"Average Scraping Time per Page: {avg_scrape_time:.2f}s")
        
        if self.errors:
            print(f"\nErrors: {self.errors}")
        
        print("="*60 + "\n")

async def fetch_page(session: aiohttp.ClientSession, url: str, semaphore: asyncio.Semaphore) -> Optional[str]:
    async with semaphore:
        try:
            async with session.get(url, timeout=aiohttp.ClientTimeout(total=15)) as response:
                if response.status == 200:
                    return await response.text()
                else:
                    print(f"   [!] HTTP {response.status} for {url}")
                    return None
        except asyncio.TimeoutError:
            print(f"   [!] Timeout for {url}")
            return None
        except Exception as e:
            print(f"   [!] Error fetching {url}: {str(e)[:50]}")
            return None

def is_product_or_solution_url(url: str, base_domain: str) -> bool:
    parsed = urlparse(url)
    if parsed.netloc and parsed.netloc not in base_domain:
        return False
    path = parsed.path.lower()
    if path.startswith('/products/') or path.startswith('/solutions/'):
        return True
    if path in ['/products', '/solutions']:
        return True
    return False

def find_all_relevant_links(soup: BeautifulSoup, current_url: str, base_url: str) -> Set[str]:
    links: Set[str] = set()
    base_domain = urlparse(base_url).netloc
    
    for a_tag in soup.find_all('a', href=True):
        href = a_tag['href']
        
        if href.startswith(('#', 'mailto:', 'tel:', 'javascript:')):
            continue
            
        full_url = urljoin(current_url, href)
        parsed = urlparse(full_url)
        clean_url = f"{parsed.scheme}://{parsed.netloc}{parsed.path}".rstrip('/')
        
        if is_product_or_solution_url(clean_url, base_domain):
            links.add(clean_url)
    
    learn_more_buttons = soup.find_all('a', string=re.compile(r'learn more', re.IGNORECASE))
    for button in learn_more_buttons:
        if button.get('href'):
            href = button['href']
            if href.startswith(('#', 'mailto:', 'tel:', 'javascript:')):
                continue
                
            full_url = urljoin(current_url, href)
            parsed = urlparse(full_url)
            clean_url = f"{parsed.scheme}://{parsed.netloc}{parsed.path}".rstrip('/')
            
            if is_product_or_solution_url(clean_url, base_domain):
                links.add(clean_url)
                print(f"   Found 'Learn More' link: {clean_url}")
    
    return links

def parse_page(url: str, html: str) -> PageData:
    soup = BeautifulSoup(html, 'html.parser')
    
    title_tag = soup.find('title')
    title = title_tag.get_text().strip() if title_tag else 'No Title'
    
    main_content = soup.find('main')
    if not main_content:
        main_content = soup.find('body')
        
    if main_content:
        for tag in main_content.find_all(['nav', 'footer', 'header', 'script', 'style', 'iframe', 'noscript']):
            tag.decompose()
        long_desc = main_content.get_text(separator=' ', strip=True)
    else:
        long_desc = 'No main content found'

    short_desc_tag = soup.find('meta', attrs={'name': 'description'})
    if not short_desc_tag:
        short_desc_tag = soup.find('meta', attrs={'property': 'og:description'})
    short_desc = short_desc_tag.get('content', 'No short description') if short_desc_tag else 'No short description'
    
    return PageData(
        url=url,
        title=title,
        short_desc=short_desc,
        long_desc=long_desc,
        raw_html=html
    )

async def scrape_site(base_url: str, metrics: IngestionMetrics, max_concurrent: int = 10) -> List[PageData]:
    visited: Set[str] = set()
    to_visit: Set[str] = set()
    scraped_data: List[PageData] = []
    
    semaphore = asyncio.Semaphore(max_concurrent)
    
    headers = {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
    }
    
    async with aiohttp.ClientSession(headers=headers) as session:
        print(f"[1] Fetching base URL: {base_url}")
        page_start = time.time()
        base_html = await fetch_page(session, base_url, semaphore)
        metrics.scraping_times.append(time.time() - page_start)
        
        if not base_html:
            print("[-] Failed to fetch base URL. Exiting.")
            metrics.pages_failed += 1
            metrics.errors.append(f"Failed to fetch base URL: {base_url}")
            return []
        
        soup = BeautifulSoup(base_html, 'html.parser')
        initial_links = find_all_relevant_links(soup, base_url, base_url)
        to_visit.update(initial_links)
        
        print(f"[2] Found {len(initial_links)} initial product/solution pages")
        
        round_num = 1
        max_rounds = 3
        
        while to_visit and round_num <= max_rounds:
            current_batch = list(to_visit)
            to_visit.clear()
            
            print(f"\n[Round {round_num}] Scraping {len(current_batch)} pages...")
            
            tasks = []
            batch_urls = []
            
            for url in current_batch:
                if url not in visited:
                    visited.add(url)
                    batch_urls.append(url)
                    tasks.append(fetch_page(session, url, semaphore))
            
            results = await asyncio.gather(*tasks)
            
            for url, html in zip(batch_urls, results):
                page_start = time.time()
                
                if html:
                    print(f"   [+] Scraped: {url}")
                    
                    page_data = parse_page(url, html)
                    scraped_data.append(page_data)
                    
                    save_content(url, html, page_data.to_dict())
                    
                    metrics.pages_scraped += 1
                    metrics.scraping_times.append(time.time() - page_start)
                    
                    soup = BeautifulSoup(html, 'html.parser')
                    new_links = find_all_relevant_links(soup, url, base_url)
                    
                    for link in new_links:
                        if link not in visited and link not in to_visit:
                            to_visit.add(link)
                            
                else:
                    print(f"   [-] Failed: {url}")
                    metrics.pages_failed += 1
                    metrics.errors.append(f"Failed to fetch: {url}")
            
            round_num += 1
            
        if round_num > max_rounds and to_visit:
            print(f"\n[!] Reached maximum discovery depth ({max_rounds} rounds)")
                
    return scraped_data

def save_content(url: str, raw_html: str, cleaned_data: dict):
    domain = urlparse(url).netloc
    path = urlparse(url).path.strip('/')
    
    if not path:
        path = 'index'
    
    html_dir = f"./data/{domain}/html/{os.path.dirname(path)}"
    text_dir = f"./data/{domain}/text/{os.path.dirname(path)}"
    
    os.makedirs(html_dir, exist_ok=True)
    os.makedirs(text_dir, exist_ok=True)
    
    filename = os.path.basename(path)
    if not filename:
        filename = 'index'
        
    html_path = os.path.join(html_dir, f"{filename}.html")
    text_path = os.path.join(text_dir, f"{filename}.json")
    
    try:
        with open(html_path, 'w', encoding='utf-8') as f:
            f.write(raw_html)
        with open(text_path, 'w', encoding='utf-8') as f:
            json.dump(cleaned_data, f, indent=2, ensure_ascii=False)
    except Exception as e:
        print(f"   [!] Error saving file for {url}: {e}")

async def build_vector_store(
    scraped_data: List[PageData], 
    embeddings: GravixEmbeddings, 
    metrics: IngestionMetrics
):
    if not scraped_data:
        print("[-] No data to index.")
        return

    print("\n[3] Starting data ingestion...")
    
    headers_to_split_on = [
        ("h1", "Header 1"),
        ("h2", "Header 2"),
        ("h3", "Header 3"),
    ]

    html_splitter = HTMLHeaderTextSplitter(
        headers_to_split_on=headers_to_split_on,
        return_each_element=False 
    )
    
    
    all_chunks = []
    all_metadata = []

    print("[+] Chunking content based on HTML headers...")
    for page in scraped_data:
        try:
            chunks = html_splitter.split_text(page.raw_html)
        except Exception as e:
            print(f"   [!] Error splitting HTML for {page.url}: {e}")
            metrics.errors.append(f"HTML split error: {page.url}")
            continue # Skip this page
            
        for chunk in chunks:
            chunk.metadata["source"] = page.url
            chunk.metadata["title"] = page.title
            chunk.metadata["snippet"] = chunk.page_content[:150] + "..."
            
            all_chunks.append(chunk.page_content)
            all_metadata.append(chunk.metadata)
            
            metrics.total_tokens += count_tokens(chunk.page_content)
    
    print(f"[+] Created {len(all_chunks)} chunks from {len(scraped_data)} pages")
    print(f"[+] Total tokens: {metrics.total_tokens:,}")
    metrics.total_chunks = len(all_chunks)
    
    if not all_chunks:
        print("[-] No chunks were created. Exiting ingestion.")
        return

    print("[4] Generating embeddings (async batched)...")
    embed_start = time.time()
    
    batch_size = 50
    all_embeddings = []
    
    for i in range(0, len(all_chunks), batch_size):
        batch = all_chunks[i:i+batch_size]
        batch_num = i//batch_size + 1
        total_batches = (len(all_chunks)-1)//batch_size + 1
        print(f"   [+] Processing batch {batch_num}/{total_batches}")
        
        batch_embeddings = await embeddings.aembed_documents(batch)
        all_embeddings.extend(batch_embeddings)
    
    metrics.embedding_time = time.time() - embed_start
    print(f"[+] Embedding generation complete in {metrics.embedding_time:.1f}s")

    print("[5] Building FAISS index...")
    index_start = time.time()
    
    text_embedding_pairs = list(zip(all_chunks, all_embeddings))
    
    vector_store = FAISS.from_embeddings(
        text_embeddings=text_embedding_pairs,
        embedding=embeddings,
        metadatas=all_metadata
    )
    
    metrics.indexing_time = time.time() - index_start
    print(f"[+] Indexing complete in {metrics.indexing_time:.1f}s")

    vector_store.save_local("faiss_index")
    print("[+] FAISS index saved to 'faiss_index' directory")


async def main():
    parser = argparse.ArgumentParser(
        description="Async RAG Ingestion Script with Recursive Link Discovery",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python ingest.py --url 'https://www.transfi.com'
  python ingest.py --url 'https://www.transfi.com' --max-concurrent 15
        """
    )
    parser.add_argument(
        '--url', 
        type=str, 
        required=True, 
        help="Base URL to scrape (e.g., https://www.transfi.com)"
    )
    parser.add_argument(
        '--max-concurrent', 
        type=int, 
        default=10, 
        help="Maximum concurrent requests (default: 10)"
    )
    args = parser.parse_args()

    from dotenv import load_dotenv
    load_dotenv()

    metrics = IngestionMetrics()
    embeddings = GravixEmbeddings(model="nomic-ai/nomic-embed-text:v1.5")

    try:
        scraped_data = await scrape_site(args.url, metrics, max_concurrent=args.max_concurrent)
        
        await build_vector_store(scraped_data, embeddings, metrics)
        
    except KeyboardInterrupt:
        print("\n[!] Interrupted by user")
    except Exception as e:
        print(f"\n[!] An unhandled error occurred: {e}")
        import traceback
        traceback.print_exc()
        metrics.errors.append(str(e))
    finally:
        metrics.stop()
        metrics.print_report()


if __name__ == "__main__":
    os.makedirs("./data", exist_ok=True)
    asyncio.run(main())
