"""Loopback JSON API. HTTP threads operate only on thread-safe job state."""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit
import json
import os
import re
import shutil
import uuid


# A `render_shot` spec carries every person's joints for every frame (12 people × 720 rows × 54 numbers is about 5.5 MB of
# JSON), so the cap leaves room for that and nothing like an upload.
MAX_REQUEST_BYTES = 16 * 1024 * 1024
# An uploaded input (a character GLB) streams to `<workspace>/uploads/<folder>/<name>`; the container's work tmpfs is 1 GB.
MAX_UPLOAD_BYTES = 512 * 1024 * 1024
UPLOAD_PART = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")


def _guess_mime(name):
    lower = name.lower()
    if lower.endswith(".png"):
        return "image/png"
    if lower.endswith(".json"):
        return "application/json"
    if lower.endswith(".mp4"):
        return "video/mp4"
    if lower.endswith(".glb"):
        return "model/gltf-binary"
    if lower.endswith(".blend"):
        return "application/x-blender"
    return "application/octet-stream"


def _match_job_file(job_id, files, requested):
    prefix = f"jobs/{job_id}/"
    for item in files:
        raw = item.get("name") if isinstance(item, dict) else item if isinstance(item, str) else None
        if not isinstance(raw, str) or not raw:
            continue
        rel = raw if raw.startswith(prefix) else f"{prefix}{raw}"
        short = raw[len(prefix):] if raw.startswith(prefix) else raw
        if requested in (raw, rel, short):
            mime = item.get("mime") if isinstance(item, dict) and isinstance(item.get("mime"), str) else _guess_mime(rel)
            return rel, mime
    return None, None


class ApiServer(ThreadingHTTPServer):
    daemon_threads = True
    block_on_close = True

    def __init__(self, address, workspace, store, registry, metadata, allowed_hosts=None):
        self.workspace = Path(workspace).resolve()
        self.store = store
        self.registry = registry
        self.metadata = metadata
        # Container deployments sit behind the gateway: the Host is the gateway's, not loopback. A list keeps other
        # virtual hosts out; the default stays loopback-only for the standalone host service.
        self.allowed_hosts = set(allowed_hosts or ["127.0.0.1", "localhost"])
        super().__init__(address, ApiHandler)


class ApiHandler(BaseHTTPRequestHandler):
    server_version = "AIStudioBlender/1"
    protocol_version = "HTTP/1.1"

    def setup(self):
        super().setup()
        self.connection.settimeout(10)

    def log_message(self, format, *args):
        pass

    def _respond(self, status, body):
        data = json.dumps(body, allow_nan=False).encode("utf-8")
        self._respond_bytes(status, data, "application/json; charset=utf-8")

    def _respond_bytes(self, status, data, content_type):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(data)
        self.close_connection = True

    def _request_guard(self):
        host = self.headers.get("Host", "")
        if host.split(":")[0].lower() not in self.server.allowed_hosts:
            self._respond(403, {"error": "The Host is not accepted by this service"})
            return False
        if self.headers.get("Origin") is not None:
            self._respond(403, {"error": "Browser-origin requests are not enabled; use the local tool adapter"})
            return False
        return True

    def _read_json(self):
        if self.headers.get("Transfer-Encoding"):
            raise ValueError("Chunked requests are not supported")
        if self.headers.get_content_type() != "application/json":
            raise ValueError("Content-Type must be application/json")
        length = int(self.headers.get("Content-Length", "0"))
        if length < 0 or length > MAX_REQUEST_BYTES:
            raise ValueError("Request body exceeds the supported size")
        raw = self.rfile.read(length)
        if len(raw) != length:
            raise ValueError("Request body was incomplete")
        body = json.loads(raw, parse_constant=lambda value: (_ for _ in ()).throw(ValueError("Non-finite JSON is not accepted")))
        if not isinstance(body, dict):
            raise ValueError("The request body must be an object")
        return body

    def _workspace(self, requested):
        if requested is None:
            return self.server.workspace
        if not isinstance(requested, str):
            raise ValueError("workspace must be a path string")
        candidate = Path(requested).expanduser()
        workspace = (candidate if candidate.is_absolute() else self.server.workspace / candidate).resolve()
        if not workspace.is_relative_to(self.server.workspace) or not workspace.is_dir():
            raise ValueError("workspace must be an existing directory inside the configured server workspace")
        return workspace

    def do_GET(self):
        if not self._request_guard():
            return
        path = urlsplit(self.path).path
        if path == "/health":
            metadata = {key: value() if callable(value) else value for key, value in self.server.metadata.items()}
            self._respond(200, {"ok": True, **metadata, **self.server.store.health(), "workspace": str(self.server.workspace)})
        elif path == "/tools":
            self._respond(200, {"tools": self.server.registry.describe()})
        elif path.startswith("/jobs/") and len(path.split("/")) == 3:
            job = self.server.store.get(path.split("/")[2])
            self._respond(200 if job else 404, job or {"error": "Unknown job"})
        elif path.startswith("/jobs/") and "/files/" in path:
            self._file(path)
        else:
            self._respond(404, {"error": "Unknown endpoint"})

    def _file(self, path):
        parts = path.split("/files/", 1)
        if len(parts) != 2:
            self._respond(404, {"error": "Unknown endpoint"})
            return
        job_id = parts[0].rsplit("/", 1)[-1]
        name = unquote(parts[1])
        job = self.server.store.get(job_id)
        result = job.get("result") if job else None
        files = result.get("files") if isinstance(result, dict) else None
        if not isinstance(files, list):
            self._respond(404, {"error": "Unknown file"})
            return
        rel, mime = _match_job_file(job_id, files, name)
        if rel is None:
            self._respond(404, {"error": "Unknown file"})
            return
        target = (self.server.workspace / rel).resolve()
        if not target.is_relative_to(self.server.workspace) or not target.is_file():
            self._respond(404, {"error": "Unknown file"})
            return
        try:
            self._respond_bytes(200, target.read_bytes(), str(mime))
        except OSError:
            self._respond(404, {"error": "Unknown file"})

    def _upload_path(self, path):
        """`/files/<folder>` or `/files/<folder>/<name>` -> the upload folder and the file inside it (None for the folder)."""
        parts = [unquote(part) for part in path.split("/")[2:]]
        if not 1 <= len(parts) <= 2 or not all(UPLOAD_PART.match(part) for part in parts):
            raise ValueError("Uploads are /files/<folder>/<name>: letters, digits, '_', '.' or '-'")
        folder = (self.server.workspace / "uploads" / parts[0]).resolve()
        if not folder.is_relative_to(self.server.workspace / "uploads"):
            raise ValueError("Uploads must stay inside the upload folder")
        return folder, (folder / parts[1] if len(parts) == 2 else None)

    def do_PUT(self):
        if not self._request_guard():
            return
        try:
            path = urlsplit(self.path).path
            if not path.startswith("/files/"):
                self._respond(404, {"error": "Unknown endpoint"})
                return
            folder, target = self._upload_path(path)
            if target is None:
                raise ValueError("An upload names its file")
            if self.headers.get("Transfer-Encoding"):
                raise ValueError("Chunked uploads are not supported")
            length = int(self.headers.get("Content-Length", "-1"))
            if length <= 0 or length > MAX_UPLOAD_BYTES:
                raise ValueError("The upload is empty or exceeds the supported size")
            folder.mkdir(parents=True, exist_ok=True)
            temporary = folder / f".{target.name}.{uuid.uuid4().hex}"
            try:
                remaining = length
                with temporary.open("wb") as handle:
                    while remaining:
                        chunk = self.rfile.read(min(remaining, 1024 * 1024))
                        if not chunk:
                            raise ValueError("The upload was incomplete")
                        handle.write(chunk)
                        remaining -= len(chunk)
                os.replace(temporary, target)
            finally:
                temporary.unlink(missing_ok=True)
            self._respond(200, {"name": target.name, "size": length})
        except (ValueError, TypeError) as error:
            self._respond(400, {"error": str(error)})
        except OSError as error:
            self._respond(507, {"error": f"The upload could not be stored: {error.strerror or error}"})

    def do_DELETE(self):
        if not self._request_guard():
            return
        try:
            path = urlsplit(self.path).path
            if not path.startswith("/files/"):
                self._respond(404, {"error": "Unknown endpoint"})
                return
            folder, target = self._upload_path(path)
            if target is not None:
                raise ValueError("Uploads are deleted by folder")
            deleted = sum(1 for item in folder.iterdir() if item.is_file()) if folder.is_dir() else 0
            shutil.rmtree(folder, ignore_errors=True)
            self._respond(200, {"deleted": deleted})
        except (ValueError, TypeError) as error:
            self._respond(400, {"error": str(error)})

    def do_POST(self):
        if not self._request_guard():
            return
        try:
            body = self._read_json()
            path = urlsplit(self.path).path
            if path == "/jobs":
                if set(body) - {"tool", "arguments", "workspace"}:
                    raise ValueError("Unsupported job fields")
                tool = body.get("tool")
                if not isinstance(tool, str):
                    raise ValueError("tool must be a name string")
                arguments = body.get("arguments", {})
                self.server.registry.validate(tool, arguments)
                job = self.server.store.submit(tool, arguments, self._workspace(body.get("workspace")))
                self._respond(202, job)
            elif path.startswith("/jobs/") and path.endswith("/cancel") and len(path.split("/")) == 4:
                if body:
                    raise ValueError("Cancellation accepts an empty object")
                job = self.server.store.cancel(path.split("/")[2])
                self._respond(200 if job else 404, job or {"error": "Unknown job"})
            elif path == "/shutdown":
                if body:
                    raise ValueError("Shutdown accepts an empty object")
                self.server.store.shutdown()
                self._respond(202, {"status": "stopping"})
            else:
                self._respond(404, {"error": "Unknown endpoint"})
        except (ValueError, TypeError, json.JSONDecodeError) as error:
            self._respond(400, {"error": str(error)})
        except RuntimeError as error:
            self._respond(503, {"error": str(error)})

