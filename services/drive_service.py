"""Google Drive API v3 operations via streaming httpx (zero discovery overhead).

Handles file metadata lookup, fast streaming PDF download straight to a
temporary file on disk, comment fetching, PDF annotation page-hint extraction,
and posting review comments back to Google Docs/Slides.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
from typing import Any

import httpx
from google.auth.transport.requests import Request as GoogleAuthRequest
from google.oauth2.credentials import Credentials

_DRIVE_API = "https://www.googleapis.com/drive/v3"

# ── MIME type maps ─────────────────────────────────────────────────────────────

SUPPORTED_TYPES = {
    "application/vnd.google-apps.document": "google_doc",
    "application/vnd.google-apps.presentation": "google_slides",
    "application/pdf": "pdf",
}

UNSUPPORTED_TYPES = {
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document": (
        "Word (.docx) files are not supported directly. "
        "Please open the file in Google Drive, then go to File → Save as Google Docs, and share that link instead."
    ),
    "application/vnd.openxmlformats-officedocument.presentationml.presentation": (
        "PowerPoint (.pptx) files are not supported directly. "
        "Please open the file in Google Drive, then go to File → Save as Google Slides, and share that link instead."
    ),
}


# ── Auth & HTTP helpers ────────────────────────────────────────────────────────

def _build_credentials(token: dict) -> Credentials:
    return Credentials(
        token=token.get("access_token"),
        refresh_token=token.get("refresh_token"),
        token_uri="https://oauth2.googleapis.com/token",
        client_id=os.getenv("GOOGLE_CLIENT_ID"),
        client_secret=os.getenv("GOOGLE_CLIENT_SECRET"),
    )


def _get_access_token(token: dict, force_refresh: bool = False) -> str:
    access = token.get("access_token") or ""
    if force_refresh or not access:
        creds = _build_credentials(token)
        if not creds.refresh_token:
            raise ValueError("Google session expired. Please sign out and sign in again.")
        creds.refresh(GoogleAuthRequest())
        if not creds.token:
            raise ValueError("Could not refresh Google access token. Please sign in again.")
        token["access_token"] = creds.token
        access = creds.token
    return access


def _auth_headers(token: dict, force_refresh: bool = False) -> dict[str, str]:
    return {"Authorization": f"Bearer {_get_access_token(token, force_refresh=force_refresh)}"}


def _raise_drive_http_error(resp: httpx.Response, context: str) -> None:
    if resp.status_code == 401:
        raise ValueError("Google session expired. Please sign out and sign in again.")
    if resp.status_code == 403:
        raise ValueError(f"Permission denied accessing {context}. Make sure your Google account has access to this file.")
    if resp.status_code == 404:
        raise ValueError(f"File not found ({context}). Check that the Drive link is valid and shared with you.")
    detail = ""
    try:
        err = resp.json().get("error", {})
        detail = err.get("message") or ""
    except Exception:
        detail = resp.text[:200]
    raise RuntimeError(f"Google Drive error ({resp.status_code}) for {context}: {detail or resp.reason_phrase}")


def _drive_json_request(
    token: dict,
    method: str,
    url: str,
    *,
    params: dict[str, Any] | None = None,
    json_body: dict[str, Any] | None = None,
    context: str = "Drive file",
    timeout: float = 20.0,
) -> dict[str, Any]:
    with httpx.Client(timeout=timeout, follow_redirects=True) as client:
        resp = client.request(method, url, headers=_auth_headers(token), params=params, json=json_body)
        if resp.status_code == 401 and token.get("refresh_token"):
            resp = client.request(
                method,
                url,
                headers=_auth_headers(token, force_refresh=True),
                params=params,
                json=json_body,
            )
    if resp.status_code >= 400:
        _raise_drive_http_error(resp, context)
    return resp.json()


# ── URL / MIME helpers ─────────────────────────────────────────────────────────

def extract_file_id(url: str) -> str:
    """Extract Google Drive file ID from a share link."""
    patterns = [
        r"/d/([a-zA-Z0-9_-]+)",
        r"[?&]id=([a-zA-Z0-9_-]+)",
    ]
    for pattern in patterns:
        match = re.search(pattern, url)
        if match:
            return match.group(1)
    raise ValueError(
        "Could not extract a file ID from the URL you provided. "
        "Please paste the full Google Drive or Docs/Slides share link."
    )


def _resolve_file_type(mime_type: str) -> str:
    if mime_type in UNSUPPORTED_TYPES:
        raise ValueError(UNSUPPORTED_TYPES[mime_type])
    if mime_type not in SUPPORTED_TYPES:
        raise ValueError(
            f"This file type ({mime_type}) is not supported. "
            "Please provide a link to a Google Doc, Google Slides presentation, or PDF."
        )
    return SUPPORTED_TYPES[mime_type]


# ── Public API ─────────────────────────────────────────────────────────────────

def get_file_metadata(token: dict, drive_url: str) -> dict:
    """Look up a Drive file's title, type, and size WITHOUT downloading its content."""
    file_id = extract_file_id(drive_url)
    metadata = _drive_json_request(
        token,
        "GET",
        f"{_DRIVE_API}/files/{file_id}",
        params={"fields": "id,name,mimeType,size", "supportsAllDrives": "true"},
        context=f"file {file_id}",
    )
    mime_type = metadata.get("mimeType", "")
    title = metadata.get("name", "Untitled")
    file_type = _resolve_file_type(mime_type)

    size_str = metadata.get("size")
    size_bytes = int(size_str) if size_str and file_type == "pdf" else None

    return {
        "file_id": file_id,
        "title": title,
        "file_type": file_type,
        "size_bytes": size_bytes,
    }


def download_file_to_path(token: dict, drive_url: str) -> dict:
    """Stream a Drive PDF (or exported Google Doc/Slides PDF) directly to a
    temporary .pdf file on disk using httpx — fast and near-zero RAM overhead.

    Returns:
        {"file_id", "title", "file_type", "path"}
    Caller is responsible for deleting `path` once uploaded to the AI provider.
    """
    meta = get_file_metadata(token, drive_url)
    file_id = meta["file_id"]
    file_type = meta["file_type"]
    title = meta["title"]

    if file_type in ("google_doc", "google_slides"):
        url = f"{_DRIVE_API}/files/{file_id}/export"
        params = {"mimeType": "application/pdf"}
    else:
        url = f"{_DRIVE_API}/files/{file_id}"
        params = {"alt": "media", "supportsAllDrives": "true"}

    tmp_path: str | None = None
    timeout = httpx.Timeout(connect=15.0, read=180.0, write=30.0, pool=15.0)

    def _stream_once(force_refresh: bool) -> tuple[int, int, str]:
        nonlocal tmp_path
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        fd, tmp_path = tempfile.mkstemp(suffix=".pdf", prefix="cp_drive_")
        total_written = 0
        with os.fdopen(fd, "wb") as out_file:
            with httpx.Client(timeout=timeout, follow_redirects=True) as client:
                with client.stream(
                    "GET",
                    url,
                    headers=_auth_headers(token, force_refresh=force_refresh),
                    params=params,
                ) as resp:
                    if resp.status_code >= 400:
                        body = resp.read().decode("utf-8", errors="ignore")[:250]
                        return resp.status_code, 0, body
                    for chunk in resp.iter_bytes(chunk_size=65536):
                        if chunk:
                            out_file.write(chunk)
                            total_written += len(chunk)
                    return resp.status_code, total_written, ""

    try:
        status, total_written, err_body = _stream_once(force_refresh=False)
        if status == 401 and token.get("refresh_token"):
            status, total_written, err_body = _stream_once(force_refresh=True)

        if status >= 400:
            if status == 401:
                raise ValueError("Google session expired. Please sign out and sign in again.")
            if status == 403:
                raise ValueError(f"Permission denied downloading '{title}'.")
            if status == 404:
                raise ValueError(f"File '{title}' was not found on Google Drive.")
            raise RuntimeError(f"Google Drive download failed ({status}) for '{title}': {err_body}")

        if total_written == 0:
            raise ValueError(
                f"No content was retrieved from '{title}'. "
                "The file may be empty or you may not have access to it."
            )

        return {
            "file_id": file_id,
            "title": title,
            "file_type": file_type,
            "path": tmp_path,
        }
    except Exception:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        raise


def fetch_drive_comments_with_pages(token: dict, file_id: str) -> list[dict]:
    """Fetch all unresolved comments from a Drive PDF and map each to its page number."""
    results: list[dict] = []
    page_token: str | None = None
    while True:
        params: dict[str, Any] = {
            "fields": "comments(id,content,author(displayName),anchor,resolved),nextPageToken",
            "pageSize": "100",
        }
        if page_token:
            params["pageToken"] = page_token
        resp = _drive_json_request(
            token,
            "GET",
            f"{_DRIVE_API}/files/{file_id}/comments",
            params=params,
            context=f"comments for {file_id}",
        )
        for c in resp.get("comments", []):
            if c.get("resolved"):
                continue
            page_num = None
            try:
                anchor = json.loads(c.get("anchor") or "{}")
                regions = anchor.get("a", [])
                if regions and "page" in regions[0]:
                    page_num = regions[0]["page"]
            except Exception:
                pass
            results.append({
                "id": c["id"],
                "content": c.get("content", ""),
                "author": c.get("author", {}).get("displayName", ""),
                "page_num": page_num,
            })
        page_token = resp.get("nextPageToken")
        if not page_token:
            break
    return results


def extract_pdf_annotations_from_path(pdf_path: str) -> list[dict]:
    """Extract text annotations from a PDF file on disk using PyMuPDF (zero RAM copy)."""
    import fitz

    results: list[dict] = []
    doc = fitz.open(pdf_path)
    try:
        for page_idx in range(len(doc)):
            for annot in doc[page_idx].annots() or []:
                content = (annot.info.get("content") or "").strip()
                if content:
                    results.append({"content": content, "page_num": page_idx + 1})
    finally:
        doc.close()
    return results


def _format_comment(finding: dict, checkpoint_map: dict) -> str:
    cp = checkpoint_map.get(finding["checkpoint_id"], {})
    cp_name = cp.get("name") or cp.get("category") or finding["checkpoint_id"]
    lines = [
        f"[{finding['checkpoint_id']}] {cp_name}",
        "",
        f"Location: {finding['location']}",
        f'Quoted text: "{finding["quote"]}"',
        "",
        f"Issue: {finding['issue']}",
        f"Suggestion: {finding['suggestion']}",
    ]
    return "\n".join(lines)


def post_selected_comments(token: dict, file_data: dict, findings: list[dict], checkpoint_map: dict) -> int:
    """Post selected findings as Drive comments on a Google Doc or Slides file."""
    if file_data["file_type"] == "pdf":
        return 0

    file_id = file_data["file_id"]
    posted = 0
    for finding in findings:
        comment_text = _format_comment(finding, checkpoint_map)
        try:
            _drive_json_request(
                token,
                "POST",
                f"{_DRIVE_API}/files/{file_id}/comments",
                params={"fields": "id"},
                json_body={"content": comment_text},
                context=f"posting comment to {file_id}",
            )
            posted += 1
        except Exception as exc:
            print(f"[drive] Failed to post comment on {file_id}: {exc}")
    return posted
