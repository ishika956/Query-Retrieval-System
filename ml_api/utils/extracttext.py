import os
import hashlib
import requests
import tempfile
import fitz  # PyMuPDF (install: pip install PyMuPDF)
import docx  # python-docx (install: pip install python-docx)
from urllib.parse import urlparse
from concurrent.futures import ThreadPoolExecutor
import email  # For .eml files
from email import policy
from email.parser import BytesParser
import extract_msg  # For .msg files (install: pip install extract-msg)

# Ensure the cache folder exists
os.makedirs("cache", exist_ok=True)

def get_cache_path(file_path_or_url):
    key = hashlib.md5(file_path_or_url.encode()).hexdigest()
    return f"cache/{key}.txt"

# ---------------- PDF Extraction ----------------
def extract_text_parallel(pdf_path):
    doc = fitz.open(pdf_path)
    def get_page_text(i):
        return doc.load_page(i).get_text()
    with ThreadPoolExecutor(max_workers=8) as executor:
        pages_text = list(executor.map(get_page_text, range(doc.page_count)))
    return "\n".join(pages_text)

# ---------------- DOCX Extraction ----------------
def extract_text_from_docx(docx_path):
    doc = docx.Document(docx_path)
    return "\n".join([para.text for para in doc.paragraphs if para.text.strip()])

# ---------------- EML Extraction ----------------
def extract_text_from_eml(eml_path):
    with open(eml_path, "rb") as f:
        msg = BytesParser(policy=policy.default).parse(f)
    body_parts = []
    if msg.is_multipart():
        for part in msg.walk():
            if part.get_content_type() == "text/plain":
                body_parts.append(part.get_content())
    else:
        body_parts.append(msg.get_content())
    return "\n".join(body_parts).strip()

# ---------------- MSG Extraction ----------------
def extract_text_from_msg(msg_path):
    msg = extract_msg.Message(msg_path)
    return msg.body

# ---------------- Download Helper ----------------
def download_file(url):
    """Download file from URL and return local temp file path."""
    parsed_url = urlparse(url)
    ext = os.path.splitext(parsed_url.path)[1]  # Extract extension from path, ignore query params
    if not ext:
        ext = ".pdf"  # Default if no extension found

    with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
        with requests.get(url, stream=True) as r:
            r.raise_for_status()
            for chunk in r.iter_content(chunk_size=8192):
                tmp.write(chunk)
        return tmp.name

# ---------------- File Handling ----------------
def extract_text_from_file(file_path_or_url):
    print(f"Received file path or URL: {file_path_or_url}")
    cache_path = get_cache_path(file_path_or_url)

    # ✅ 1. Check cache first
    if os.path.exists(cache_path):
        print(f"✅ Using cached text from: {cache_path}")
        with open(cache_path, "r", encoding="utf-8") as f:
            return f.read()

    # ✅ 2. Download file if URL
    if file_path_or_url.startswith(("http://", "https://")):
        print("Detected URL. Downloading file...")
        try:
            tmp_path = download_file(file_path_or_url)
            print(f"Saved file to: {tmp_path}")
        except Exception as e:
            print(f"Download failed: {e}")
            raise
    else:
        tmp_path = file_path_or_url
        print("Using local file path.")

    # ✅ 3. Detect file type and extract text
    ext = os.path.splitext(tmp_path)[1].lower()
    try:
        if ext == ".pdf":
            print("🔍 Extracting text from PDF with PyMuPDF...")
            text = extract_text_parallel(tmp_path)
        elif ext == ".docx":
            print("🔍 Extracting text from DOCX with python-docx...")
            text = extract_text_from_docx(tmp_path)
        elif ext == ".eml":
            print("🔍 Extracting text from EML email file...")
            text = extract_text_from_eml(tmp_path)
        elif ext == ".msg":
            print("🔍 Extracting text from MSG email file...")
            text = extract_text_from_msg(tmp_path)
        else:
            raise ValueError(f"Unsupported file type: {ext}")

        print("✅ Text extraction successful.")

        # ✅ 4. Cache the result
        with open(cache_path, "w", encoding="utf-8") as f:
            f.write(text)
        print(f"📝 Text cached to: {cache_path}")

    except Exception as e:
        print(f"❌ Text extraction failed: {e}")
        raise

    # ✅ 5. Clean up temp file if needed
    if file_path_or_url.startswith(("http://", "https://")):
        try:
            os.remove(tmp_path)
            print(f"🧹 Deleted temporary file: {tmp_path}")
        except Exception as e:
            print(f"⚠ Could not delete temp file: {e}")

    return text
