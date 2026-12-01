import os
import time
from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler
from graph import graph

WATCH_DIR = "incoming_images"
os.makedirs(WATCH_DIR, exist_ok=True)


class ImageHandler(FileSystemEventHandler):
    def on_created(self, event):
        if event.is_directory:
            return
        if event.src_path.lower().endswith((".jpg", ".jpeg", ".png", ".webp")):
            time.sleep(0.5)
            print(f"[+] New image detected: {event.src_path}")
            try:
                res = graph.invoke({"image_path": event.src_path})
                print(
                    f"[✓] Processed -> Incident: {res.get('incident_type')} | "
                    f"Confidence: {res.get('confidence')}"
                )
            except Exception as e:
                print(f"[!] Error processing image: {e}")


if __name__ == "__main__":
    observer = Observer()
    observer.schedule(ImageHandler(), WATCH_DIR, recursive=False)
    observer.start()
    print(f"👀 Watching '{WATCH_DIR}/' for new images... (Press Ctrl+C to stop)")
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        observer.stop()
    observer.join()