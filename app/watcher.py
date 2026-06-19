from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler
import subprocess
import time


class PDFHandler(FileSystemEventHandler):

    def on_created(self, event):

        if event.src_path.endswith(".pdf"):

            print(f"\nNew PDF detected:\n{event.src_path}")

            import sys

            subprocess.run(
                [sys.executable, "app/ingest.py"]
            )

            print("\nKnowledge base updated.\n")


observer = Observer()

observer.schedule(
    PDFHandler(),
    path="data/pdfs",
    recursive=False
)

observer.start()

print("Watching data/pdfs ...")

try:
    while True:
        time.sleep(1)

except KeyboardInterrupt:
    observer.stop()

observer.join()