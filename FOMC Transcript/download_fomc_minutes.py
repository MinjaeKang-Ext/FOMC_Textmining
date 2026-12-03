#!/usr/bin/env python3
"""Download Federal Reserve FOMC minutes PDFs by meeting-end month."""

import argparse
import re
import sys
import tempfile
import time
from datetime import date, datetime
from html.parser import HTMLParser
from http.client import HTTPException
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urljoin, urlsplit
from urllib.request import Request, urlopen


FED = "https://www.federalreserve.gov/monetarypolicy/"
CALENDAR = urljoin(FED, "fomccalendars.htm")
MINUTES_LINK = re.compile(r"/fomcminutes(\d{8})\.(pdf|htm)$", re.IGNORECASE)
PDF_MARKER = r"\[FOMC-PDF:(?P<pdf>\d{8})\]\s*PDF"
HTML_MARKER = r"\[FOMC-HTM:(?P<meeting>\d{8})\]\s*HTML"
RELEASE_DATE = r"\(\s*Released\s+(?P<published>[A-Za-z]+\s+\d{1,2},\s*\d{4})\s*\)"
MINUTES_ROWS = (
    re.compile(rf"\bMinutes\s*:\s*{PDF_MARKER}\s*\|\s*{HTML_MARKER}\s*{RELEASE_DATE}", re.I),
    re.compile(rf"\bMinutes\s*{RELEASE_DATE}\s*:\s*{HTML_MARKER}\s*\|\s*{PDF_MARKER}", re.I),
)
FED_HOSTS = {"www.federalreserve.gov", "federalreserve.gov"}
NETWORK_ERRORS = (OSError, HTTPException)


def fetch(url):
    request = Request(url, headers={"User-Agent": "FOMC-Minutes-Downloader/1.0"})
    for attempt in range(3):
        try:
            with urlopen(request, timeout=30) as response:
                return response.read()
        except HTTPError as error:
            if error.code not in {408, 429, 500, 502, 503, 504} or attempt == 2:
                raise
        except NETWORK_ERRORS:
            if attempt == 2:
                raise
        time.sleep(2 ** attempt)


class MinutesLinks(HTMLParser):
    def __init__(self, page_url):
        super().__init__()
        self.page_url = page_url
        self.pdf_links = {}
        self.text = []

    def handle_starttag(self, tag, attrs):
        if tag != "a":
            return
        href = dict(attrs).get("href")
        if not href:
            return
        url = urljoin(self.page_url, href)
        parsed = urlsplit(url)
        if parsed.scheme != "https" or parsed.hostname not in FED_HOSTS:
            return
        match = MINUTES_LINK.search(parsed.path)
        if match:
            stamp, extension = match.groups()
            self.text.append(f"[FOMC-{extension.upper()}:{stamp}]")
            if extension.lower() == "pdf":
                self.pdf_links[stamp] = parsed._replace(fragment="").geturl()

    def handle_data(self, data):
        self.text.append(data)


def read_index(url):
    parser = MinutesLinks(url)
    parser.feed(fetch(url).decode("utf-8", errors="replace"))
    parser.close()
    if not parser.pdf_links:
        raise ValueError(f"No FOMC minutes PDF links found at {url}")

    # The calendar places the release date after its links. The archive puts it before them.
    page_text = " ".join(" ".join(parser.text).split())
    links = {}
    matched_pdfs = set()
    for pattern in MINUTES_ROWS:
        for row in pattern.finditer(page_text):
            meeting = datetime.strptime(row["meeting"], "%Y%m%d").date()
            published = datetime.strptime(row["published"], "%B %d, %Y").date()
            pdf_stamp = row["pdf"]
            links[meeting] = (published, pdf_stamp, parser.pdf_links[pdf_stamp])
            matched_pdfs.add(pdf_stamp)

    missing = parser.pdf_links.keys() - matched_pdfs
    if missing:
        raise ValueError(f"Could not match publication dates at {url}: {', '.join(sorted(missing))}")
    return links


def discover(start, end):
    links = read_index(CALENDAR)
    calendar_years = {meeting.year for meeting in links}
    for year in range(start.year, end.year + 1):
        if year in calendar_years:
            continue
        archive = urljoin(FED, f"fomchistorical{year}.htm")
        time.sleep(0.4)
        archived_links = read_index(archive)
        if not any(meeting.year == year for meeting in archived_links):
            raise ValueError(f"No {year} minutes PDF links found at {archive}")
        links.update(archived_links)

    return sorted(
        ((meeting, published, pdf_stamp, url) for meeting, (published, pdf_stamp, url) in links.items()
         if start <= meeting.replace(day=1) <= end),
        reverse=True,
    )


def is_pdf(data):
    return data.startswith(b"%PDF-") and data.rstrip().endswith(b"%%EOF")


def save_pdf(url, destination, previous_path):
    if destination.is_file() and is_pdf(destination.read_bytes()):
        return "already exists"

    if previous_path.is_file() and is_pdf(previous_path.read_bytes()):
        previous_path.replace(destination)
        return "renamed existing PDF"

    time.sleep(0.4)
    data = fetch(url)
    if not is_pdf(data):
        raise ValueError("The response was not a complete PDF")

    temp = tempfile.NamedTemporaryFile(dir=destination.parent, delete=False)
    temp_path = Path(temp.name)
    try:
        with temp:
            temp.write(data)
        temp_path.replace(destination)
    finally:
        temp_path.unlink(missing_ok=True)
    return "downloaded"


def parse_month(value):
    try:
        if re.fullmatch(r"[0-9]{4}-[0-9]{2}", value):
            return date.fromisoformat(f"{value}-01")
    except ValueError:
        pass
    raise argparse.ArgumentTypeError("Use a valid month in YYYY-MM format")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=parse_month, default="2011-04")
    parser.add_argument("--end", type=parse_month, default="2026-09")
    parser.add_argument(
        "--out", type=Path, default=Path.home() / "fomc_minutes",
        help="Output folder (default: ~/fomc_minutes)",
    )
    parser.add_argument("--list", action="store_true", help="List links without downloading PDFs")
    args = parser.parse_args()
    if args.start > args.end:
        parser.error("--start must be earlier than or equal to --end")

    try:
        links = discover(args.start, args.end)
    except (OSError, HTTPException, ValueError) as error:
        print(f"Could not read the Federal Reserve indexes: {error}", file=sys.stderr)
        return 1

    if not links:
        print("No minutes PDFs found in the requested months.")
        return 0
    if args.list:
        print("meeting_end\tpublished\tpdf_url")
        for meeting, published, _, url in links:
            print(f"{meeting.isoformat()}\t{published.isoformat()}\t{url}")
        print(f"Found {len(links)} PDFs.", file=sys.stderr)
        return 0

    try:
        output_dir = args.out.expanduser()
        output_dir.mkdir(parents=True, exist_ok=True)
    except (OSError, RuntimeError) as error:
        print(f"Could not create {args.out}: {error}", file=sys.stderr)
        return 1

    failures = 0
    for number, (_, published, pdf_stamp, url) in enumerate(links, start=1):
        previous_path = output_dir / f"fomcminutes{pdf_stamp}.pdf"
        destination = output_dir / f"{previous_path.stem}_published_{published.isoformat()}.pdf"
        try:
            status = save_pdf(url, destination, previous_path)
            print(f"[{number}/{len(links)}] {destination.name} ({status})", flush=True)
        except (OSError, HTTPException, ValueError) as error:
            failures += 1
            print(f"[{number}/{len(links)}] Failed: {url} ({error})", file=sys.stderr)

    print(f"Ready: {len(links) - failures}/{len(links)} PDFs in {output_dir.resolve()}")
    return int(failures > 0)


if __name__ == "__main__":
    sys.exit(main())
