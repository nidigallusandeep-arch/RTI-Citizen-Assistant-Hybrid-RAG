"""Download public government documents if they are not already present."""
from urllib.request import Request, urlopen
from pypdf import PdfReader
from settings import DATA_FOLDER

SOURCES = {
    "RTI_Act_2005.pdf": "https://upload.indiacode.nic.in/showfile?actid=AC_CEN_26_36_00004_200522_1517807322955&filename=a2005-22.pdf&type=actfile",
    "RTI_Rules_2012.pdf": "https://dopt.gov.in/sites/default/files/RTIRules_2012_English_0.pdf",
}


def main():
    DATA_FOLDER.mkdir(exist_ok=True)
    failures = []
    for name, url in SOURCES.items():
        target = DATA_FOLDER / name
        temp = target.with_suffix(".tmp")
        try:
            if target.exists():
                if len(PdfReader(str(target)).pages) == 0:
                    raise ValueError("Existing PDF has no pages")
                print(f"Already present: {name}")
                continue
            request = Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urlopen(request, timeout=60) as response:
                data = response.read(30_000_001)
            if not data.startswith(b"%PDF-") or len(data) > 30_000_000:
                raise ValueError("Response is not a valid-size PDF")
            temp.write_bytes(data)
            reader = PdfReader(str(temp))
            if not reader.pages:
                raise ValueError("PDF has no pages")
            temp.replace(target)
            print(f"Downloaded: {name}")
        except Exception as error:
            failures.append(name)
            print(f"Could not obtain {name}: {error}\nOpen this URL manually: {url}")
        finally:
            temp.unlink(missing_ok=True)
    if failures:
        raise SystemExit("Download missing PDFs manually into data/ and rerun.")


if __name__ == "__main__":
    main()
