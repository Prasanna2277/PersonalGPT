from pathlib import Path
from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler
import subprocess
import time
import sys

BASE_DIR = Path(__file__).resolve().parent.parent
PDF_DIR = BASE_DIR / "data" / "pdfs"


class PDFHandler(FileSystemEventHandler):
    def on_created(self, event):
        if event.src_path.endswith(".pdf"):
            print(f"\nNew PDF detected:\n{event.src_path}")

            subprocess.run(
                [sys.executable, str(BASE_DIR / "app" / "ingest.py")]
            )

            print("\nKnowledge base updated.\n")


observer = Observer()

observer.schedule(
    PDFHandler(),
    path=str(PDF_DIR),
    recursive=False
)

observer.start()

print(f"Watching {PDF_DIR}")

try:
    while True:
        time.sleep(1)
except KeyboardInterrupt:
    observer.stop()

observer.join()