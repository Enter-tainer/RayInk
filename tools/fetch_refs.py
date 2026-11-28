"""Re-download the reference material listed in refs/SOURCES.md into refs/cache/ (not in git).

  patents      Google Patents pages -> refs/cache/patents/<number>.html and .txt
  white papers Blu-ray Disc Association white papers via the Wayback Machine (PDF)
  redumper     BD scrambler / EDC sources (validated against raw sectors of real discs)

usage: python tools/fetch_refs.py            (standard library only; needs network access)
"""
import os
import sys
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from html2txt import convert  # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "refs", "cache")
UA = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Safari/537.36"}

PATENTS = {
    # cited in refs/SOURCES.md
    "US6496541B1": "17PP conversion table (Table 2), termination rule",
    "US7065030B2": "frame sync bodies / IDs and 31-frame order (FIG. 5A/5B)",
    "US7836375B2": "data flow: EDC, scrambler, data block, LDC interleave, RUB sizes",
    "US7607074B2": "EDC polynomial",
    "US7321320B2": "DC control block = 45 bits + 1 DC bit, basic DSV control",
    "US7555698B2": "BIS block layout (FIG. 1)",
    "US20100214898A1": "AUN vs PSN vs ADIP address (FIG. 1)",
    "US7542393B2": "run-in / run-out structure, linking syncs",
    "US20070002714A1": "sync body 2T/9T/9T (cross-check)",
    "US7120105B2": "sync IDs in hex (cross-check)",
    # read during the survey, no additional facts used
    "US7640483B2": "EDC calculation circuit (same format description as US7836375)",
    "US8102996B2": "scrambler / descrambler",
    "US7706231B2": "read-only medium frame structure",
    "US7656760B2": "sync detection",
}
WHITE_PAPERS = {
    "wp_bdre_5th.pdf": "http://web.archive.org/web/20201003055527id_/http://www.blu-raydisc.com/Assets/Downloadablefile/White_Paper_BD-RE_5th_20180216.pdf",
    "wp_bdre_phys.pdf": "http://web.archive.org/web/20190531201908id_/http://www.blu-raydisc.com/Assets/Downloadablefile/BD-RE_physical_format_specifications-18325.pdf",
}
REDUMPER = ["dvd/bd.ixx", "dvd/bd_scrambler.ixx", "dvd/dvd_edc.ixx"]


def get(url, path):
    if os.path.exists(path) and os.path.getsize(path) > 0:
        return "cached"
    os.makedirs(os.path.dirname(path), exist_ok=True)
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=90) as r:
            data = r.read()
        open(path, "wb").write(data)
        return "%d bytes" % len(data)
    except Exception as e:  # keep going: one dead link must not stop the rest
        return "FAILED (%s)" % e


def main():
    for number, what in PATENTS.items():
        path = os.path.join(ROOT, "patents", number + ".html")
        status = get("https://patents.google.com/patent/%s/en" % number, path)
        if os.path.exists(path):
            convert(path)
        print("%-18s %-22s %s" % (number, status, what))
    for name, url in WHITE_PAPERS.items():
        print("%-18s %s" % (name, get(url, os.path.join(ROOT, name))))
    for f in REDUMPER:
        url = "https://raw.githubusercontent.com/superg/redumper/main/" + f
        print("%-18s %s" % (os.path.basename(f), get(url, os.path.join(ROOT, "redumper", os.path.basename(f)))))
    print("\nPDF text: pip install pymupdf, then  python -c \"import pymupdf,sys; print(''.join(p.get_text() for p in pymupdf.open(sys.argv[1])))\" refs/cache/wp_bdre_5th.pdf")
    print("Patent drawings are linked from the HTML pages (patentimages.storage.googleapis.com/.../*-D000NN.png).")


if __name__ == "__main__":
    main()
