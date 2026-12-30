"""
Local web page to look at the graph pairs of a KGC run (standard library only):

    python3 kgc/kgc_visualization/server.py                               # newest run in result/kgc
    python3 kgc/kgc_visualization/server.py result/kgc/<model>/<run>      # one run
    python3 kgc/kgc_visualization/server.py pairs.json                    # a file in the form of graphs.json

then open http://localhost:8765 (--port to change). The graphs of a run are
built the first time (kgc/kgc_visualization/export_graphs.py, no LLM request) and again when
the run is newer than its graphs.json: after a new run, reload the page.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

HERE = Path(__file__).resolve().parent
LIGHT = ("doc", "version", "title", "section", "gold", "pred", "wikistar")     # what the list needs
NEEDED = ("title", "section", "gold", "pred", "old", "new")


class Store:
    def __init__(self, source: Path | None):
        self.source, self.lock = source, threading.Lock()
        self.path, self.stamp, self.data = None, None, None

    def _file(self) -> Path:
        """The graphs file to show, (re)built when needed."""
        if self.source and self.source.is_file():
            return self.source
        run = self.source
        if run is None:
            runs = sorted((HERE.parents[1] / "result" / "kgc").glob("*/kg*/metrics.json"), key=lambda p: p.stat().st_mtime)
            if not runs:
                raise RuntimeError("Chưa có kết quả chạy nào trong result/kgc")
            run = runs[-1].parent
        metrics, graphs = run / "metrics.json", run / "graphs.json"
        if not metrics.exists():
            raise RuntimeError(f"{run} chưa có metrics.json (chưa chạy xong?)")
        if not graphs.exists() or graphs.stat().st_mtime < metrics.stat().st_mtime:
            print(f"[viewer] dựng đồ thị cho {run} …", flush=True)
            r = subprocess.run([sys.executable, str(HERE / "export_graphs.py"), str(run)], stderr=subprocess.PIPE, text=True)
            if r.returncode:
                print(r.stderr, file=sys.stderr)
                raise RuntimeError("Không dựng được đồ thị: " + (r.stderr.strip().splitlines() or ["?"])[-1])
        return graphs

    def load(self) -> dict:
        with self.lock:
            path = self._file()
            stamp = (path, path.stat().st_mtime_ns)
            if stamp != self.stamp:
                data = json.loads(path.read_text(encoding="utf-8"))
                data = data if isinstance(data, dict) else {"items": data}
                for i, d in enumerate(data["items"]):
                    lost = [k for k in NEEDED if k not in d]
                    if lost:
                        raise RuntimeError(f"{path}: mục {i} thiếu {', '.join(lost)}")
                self.stamp, self.path, self.data = stamp, path, data
            return self.data

    def listing(self) -> dict:
        data = self.load()
        return {"file": str(self.path), "missing": data.get("missing_answers", 0),
                "differ": data.get("different_labels", 0), "stamp": str(self.stamp[1]),
                "items": [{k: d.get(k) for k in LIGHT} for d in data["items"]]}


def handler(store: Store):
    class Handler(BaseHTTPRequestHandler):
        def reply(self, code: int, body: bytes, kind: str = "application/json"):
            self.send_response(code)
            self.send_header("Content-Type", kind + "; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def json(self, obj, code: int = 200):
            self.reply(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"))

        def do_GET(self):
            url = urlparse(self.path)
            try:
                if url.path == "/":
                    self.reply(200, (HERE / "index.html").read_bytes(), "text/html")
                elif url.path == "/api/list":
                    self.json(store.listing())
                elif url.path == "/api/item":
                    q = parse_qs(url.query)
                    data, i = store.data or store.load(), int(q["i"][0])
                    if q.get("stamp") != [str(store.stamp[1])] or not 0 <= i < len(data["items"]):
                        self.json({"error": "Kết quả đã thay đổi, hãy tải lại trang"}, 409)
                    else:
                        self.json(data["items"][i])
                else:
                    self.json({"error": "not found"}, 404)
            except BrokenPipeError:
                pass
            except Exception as e:
                self.json({"error": str(e)}, 500)

        def log_message(self, *args):
            pass
    return Handler


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", type=Path, nargs="?", help="run folder or JSON file (default: newest KGC run)")
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()
    if args.source and not args.source.exists():
        sys.exit(f"{args.source}: không tồn tại")
    store = Store(args.source and args.source.resolve())
    server = ThreadingHTTPServer(("127.0.0.1", args.port), handler(store))
    print(f"Mở http://localhost:{args.port}  (Ctrl+C để dừng)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
