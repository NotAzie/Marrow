"""SSRF-hardened Internet, HTTP/REST/GraphQL, OpenAPI schema synthesis, HMAC webhooks, and AWS SigV4 + S3/Queue Cloud Abstraction. Contract: contracts/embodiment/network.md"""

import hashlib
import hmac
import ipaddress
import json
import os
import re
import socket
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from marrow.storage import atomic_write_bytes, atomic_write_text, fsync_directory, mkdir_durable

_SAFE_KEY_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/\-]{0,255}$")


def _is_forbidden_ip(ip_obj):
    if isinstance(ip_obj, ipaddress.IPv6Address) and ip_obj.ipv4_mapped is not None:
        ip_obj = ip_obj.ipv4_mapped
    return (
        ip_obj.is_private
        or ip_obj.is_loopback
        or ip_obj.is_link_local
        or ip_obj.is_multicast
        or ip_obj.is_reserved
        or ip_obj.is_unspecified
    )


def validate_public_url(url, allow_private=False, allowed_schemes=("http", "https")):
    """Validate URL syntax, reject unsafe schemes and private/metadata IPs (`169.254.169.254`, `127.0.0.1`, etc.)."""
    if not isinstance(url, str) or not url.strip() or len(url) > 2048:
        raise ValueError("url must be a non-empty string <= 2048 chars")
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in allowed_schemes or not parsed.hostname:
        raise ValueError(f"disallowed or malformed url {url!r}")
    host = parsed.hostname
    if not allow_private:
        try:
            literal_ip = ipaddress.ip_address(host)
            if _is_forbidden_ip(literal_ip):
                raise PermissionError(f"SSRF blocked forbidden IP {host!r}")
            resolved = [str(literal_ip)]
        except ValueError:
            try:
                infos = socket.getaddrinfo(host, parsed.port or (443 if parsed.scheme == "https" else 80), proto=socket.IPPROTO_TCP)
            except socket.gaierror:
                infos = []
            resolved = []
            for info in infos:
                addr = info[4][0].split("%")[0]
                ip_obj = ipaddress.ip_address(addr)
                if _is_forbidden_ip(ip_obj):
                    raise PermissionError(f"SSRF blocked resolved non-public IP {addr} for host {host!r}")
                resolved.append(addr)
    else:
        resolved = [host]
    return {"url": url, "scheme": parsed.scheme, "host": host, "port": parsed.port, "resolved_ips": resolved}


def sign_webhook(secret, payload_bytes, timestamp=None):
    """Compute timestamped HMAC-SHA256 webhook signature (`v1=<hex>`)."""
    raw = payload_bytes.encode("utf-8") if isinstance(payload_bytes, str) else bytes(payload_bytes)
    ts = int(time.time()) if timestamp is None else int(timestamp)
    msg = f"{ts}.".encode("utf-8") + raw
    sig = hmac.new(secret.encode("utf-8"), msg, hashlib.sha256).hexdigest()
    return {"timestamp": ts, "signature": f"v1={sig}"}


def verify_webhook(secret, payload_bytes, signature, timestamp=None, tolerance_s=300):
    """Verify HMAC-SHA256 webhook signature with constant-time compare and replay window."""
    if not isinstance(signature, str) or not signature.startswith("v1="):
        return False
    raw = payload_bytes.encode("utf-8") if isinstance(payload_bytes, str) else bytes(payload_bytes)
    ts = int(time.time()) if timestamp is None else int(timestamp)
    if abs(int(time.time()) - ts) > int(tolerance_s):
        return False
    expected = hmac.new(secret.encode("utf-8"), f"{ts}.".encode("utf-8") + raw, hashlib.sha256).hexdigest()
    return hmac.compare_digest(signature[3:], expected)


def openapi_to_tool_specs(spec):
    """Synthesize typed tool parameter descriptors from an OpenAPI 3.x JSON dict."""
    if not isinstance(spec, dict) or not isinstance(spec.get("paths"), dict):
        raise ValueError("spec must be an OpenAPI dict containing 'paths'")
    specs = []
    for path, methods in sorted(spec["paths"].items()):
        if not isinstance(methods, dict):
            continue
        for method, meta in sorted(methods.items()):
            if method.lower() not in ("get", "post", "put", "patch", "delete") or not isinstance(meta, dict):
                continue
            op_id = meta.get("operationId") or f"{method.lower()}_{path.strip('/').replace('/', '_') or 'root'}"
            params = {}
            for p in meta.get("parameters", []):
                if isinstance(p, dict) and p.get("name"):
                    schema = p.get("schema", {})
                    params[p["name"]] = {
                        "in": p.get("in", "query"),
                        "type": schema.get("type", "string"),
                        "required": bool(p.get("required", False)),
                    }
            req_body = meta.get("requestBody", {})
            json_schema = req_body.get("content", {}).get("application/json", {}).get("schema", {})
            for prop_name, prop_meta in json_schema.get("properties", {}).items():
                params[prop_name] = {
                    "in": "body",
                    "type": prop_meta.get("type", "string"),
                    "required": prop_name in json_schema.get("required", ()),
                }
            specs.append({
                "name": op_id,
                "method": method.upper(),
                "path": path,
                "description": meta.get("summary") or meta.get("description") or op_id,
                "parameters": params,
            })
    return specs


def aws_sigv4_headers(
    method,
    host,
    path,
    query="",
    headers=None,
    payload=b"",
    region="us-east-1",
    service="s3",
    access_key="",
    secret_key="",
    amz_date="20261207T000000Z",
):
    """Compute canonical AWS Signature Version 4 (`AWS4-HMAC-SHA256`) request headers."""
    raw = payload.encode("utf-8") if isinstance(payload, str) else bytes(payload)
    payload_hash = hashlib.sha256(raw).hexdigest()
    date_stamp = amz_date[:8]
    hdrs = {k.lower(): str(v).strip() for k, v in (headers or {}).items()}
    hdrs["host"] = host
    hdrs["x-amz-date"] = amz_date
    hdrs["x-amz-content-sha256"] = payload_hash
    signed_keys = sorted(hdrs)
    canonical_headers = "".join(f"{k}:{hdrs[k]}\n" for k in signed_keys)
    signed_headers = ";".join(signed_keys)
    canonical_request = "\n".join([
        method.upper(),
        path or "/",
        query or "",
        canonical_headers,
        signed_headers,
        payload_hash,
    ])
    scope = f"{date_stamp}/{region}/{service}/aws4_request"
    string_to_sign = "\n".join([
        "AWS4-HMAC-SHA256",
        amz_date,
        scope,
        hashlib.sha256(canonical_request.encode("utf-8")).hexdigest(),
    ])

    def _sign(key, msg):
        return hmac.new(key, msg.encode("utf-8"), hashlib.sha256).digest()

    k_date = _sign(("AWS4" + secret_key).encode("utf-8"), date_stamp)
    k_region = _sign(k_date, region)
    k_service = _sign(k_region, service)
    k_signing = _sign(k_service, "aws4_request")
    signature = hmac.new(k_signing, string_to_sign.encode("utf-8"), hashlib.sha256).hexdigest()
    out = dict(hdrs)
    out["authorization"] = (
        f"AWS4-HMAC-SHA256 Credential={access_key}/{scope}, "
        f"SignedHeaders={signed_headers}, Signature={signature}"
    )
    return out


class _SafeRedirectHandler(urllib.request.HTTPRedirectHandler):
    def __init__(self, allow_private):
        super().__init__()
        self.allow_private = allow_private

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        validate_public_url(newurl, allow_private=self.allow_private)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


class HttpClient:
    """SSRF-guarded, retry/backoff/circuit-breaking HTTP, REST & GraphQL client."""

    def __init__(self, timeout=10.0, max_bytes=2_000_000, max_retries=2, allow_private=False, failure_limit=5):
        self.timeout = float(timeout)
        self.max_bytes = int(max_bytes)
        self.max_retries = int(max_retries)
        self.allow_private = bool(allow_private)
        self.failure_limit = int(failure_limit)
        self._failures = {}
        self._opener = urllib.request.build_opener(_SafeRedirectHandler(self.allow_private))

    def circuit_status(self):
        return {host: count for host, count in sorted(self._failures.items())}

    def request(self, method, url, headers=None, json_body=None, data=None):
        """Send an SSRF-validated HTTP request with retry/backoff and host circuit breaking."""
        checked = validate_public_url(url, allow_private=self.allow_private)
        host = checked["host"]
        if self._failures.get(host, 0) >= self.failure_limit:
            raise RuntimeError(f"HTTP circuit open for host {host!r}")

        req_headers = {"User-Agent": "marrow-embodiment/2.0"}
        if headers:
            req_headers.update(headers)
        body_bytes = None
        if json_body is not None:
            body_bytes = json.dumps(json_body, sort_keys=True, allow_nan=False).encode("utf-8")
            req_headers.setdefault("Content-Type", "application/json")
        elif data is not None:
            body_bytes = data.encode("utf-8") if isinstance(data, str) else bytes(data)

        last_exc = None
        for attempt in range(self.max_retries + 1):
            req = urllib.request.Request(url, data=body_bytes, headers=req_headers, method=method.upper())
            t0 = time.monotonic()
            try:
                with self._opener.open(req, timeout=self.timeout) as resp:
                    raw = resp.read(self.max_bytes + 1)
                    if len(raw) > self.max_bytes:
                        raise ValueError(f"response body exceeds {self.max_bytes} bytes")
                    self._failures[host] = 0
                    text = raw.decode("utf-8", errors="replace")
                    parsed_json = None
                    if "application/json" in resp.headers.get("Content-Type", "").lower():
                        try:
                            parsed_json = json.loads(text)
                        except json.JSONDecodeError:
                            parsed_json = None
                    return {
                        "ok": 200 <= resp.status < 300,
                        "status": int(resp.status),
                        "url": resp.geturl(),
                        "headers": dict(resp.headers.items()),
                        "text": text,
                        "json": parsed_json,
                        "elapsed_s": round(time.monotonic() - t0, 6),
                    }
            except urllib.error.HTTPError as exc:
                try:
                    raw = exc.read(min(self.max_bytes, 65536))
                    code = int(exc.code)
                    hdrs = dict(exc.headers.items()) if exc.headers else {}
                finally:
                    exc.close()
                if code in (429, 500, 502, 503, 504) and attempt < self.max_retries:
                    retry_after = hdrs.get("Retry-After")
                    delay = float(retry_after) if retry_after and retry_after.isdigit() else 0.05 * (2 ** attempt)
                    time.sleep(min(delay, 1.0))
                    last_exc = f"HTTP {code}"
                    continue
                if code >= 500:
                    self._failures[host] = self._failures.get(host, 0) + 1
                return {
                    "ok": False,
                    "status": code,
                    "url": url,
                    "headers": hdrs,
                    "text": raw.decode("utf-8", errors="replace"),
                    "json": None,
                    "elapsed_s": round(time.monotonic() - t0, 6),
                }
            except Exception as exc:
                last_exc = exc
                if attempt < self.max_retries:
                    time.sleep(0.05 * (2 ** attempt))
                    continue
                self._failures[host] = self._failures.get(host, 0) + 1
                raise RuntimeError(f"HTTP request failed for {url!r}: {exc}") from exc
        raise RuntimeError(f"HTTP request exhausted retries for {url!r}: {last_exc}")

    def get(self, url, headers=None):
        return self.request("GET", url, headers=headers)

    def post(self, url, json_body=None, data=None, headers=None):
        return self.request("POST", url, headers=headers, json_body=json_body, data=data)

    def graphql(self, url, query, variables=None, headers=None):
        return self.post(url, json_body={"query": query, "variables": dict(variables or {})}, headers=headers)


class CloudStorageClient:
    """Durable S3-compatible object store + SigV4 signer + persistent FIFO cloud message queue."""

    def __init__(self, root_dir, endpoint="https://s3.local", access_key="demo", secret_key="demo-secret", region="us-east-1"):
        self.root = Path(root_dir).resolve()
        mkdir_durable(self.root / "buckets")
        mkdir_durable(self.root / "queues")
        self.endpoint = str(endpoint)
        self.access_key = str(access_key)
        self.secret_key = str(secret_key)
        self.region = str(region)

    def _safe_bucket_key(self, bucket, key):
        if not isinstance(bucket, str) or not _SAFE_KEY_RE.fullmatch(bucket) or "/" in bucket or ".." in bucket:
            raise ValueError(f"invalid bucket name {bucket!r}")
        if not isinstance(key, str) or not _SAFE_KEY_RE.fullmatch(key) or ".." in key.split("/"):
            raise ValueError(f"invalid object key {key!r}")
        bdir = (self.root / "buckets" / bucket).resolve()
        target = (bdir / key).resolve()
        if target != bdir and bdir not in target.parents:
            raise PermissionError("object key escapes bucket root")
        return bdir, target

    def put_object(self, bucket, key, data):
        bdir, target = self._safe_bucket_key(bucket, key)
        raw = data.encode("utf-8") if isinstance(data, str) else bytes(data)
        mkdir_durable(bdir)
        atomic_write_bytes(target, raw)
        etag = hashlib.sha256(raw).hexdigest()
        atomic_write_text(target.with_suffix(target.suffix + ".meta.json"), json.dumps({"etag": etag, "size": len(raw)}))
        return {"bucket": bucket, "key": key, "etag": etag, "size": len(raw)}

    def get_object(self, bucket, key):
        _, target = self._safe_bucket_key(bucket, key)
        if not target.is_file():
            raise KeyError(f"{bucket}/{key}")
        raw = target.read_bytes()
        return {"bucket": bucket, "key": key, "data": raw, "etag": hashlib.sha256(raw).hexdigest(), "size": len(raw)}

    def list_objects(self, bucket, prefix=""):
        bdir, _ = self._safe_bucket_key(bucket, "placeholder")
        if not bdir.is_dir():
            return []
        keys = []
        for p in sorted(bdir.rglob("*")):
            if p.is_file() and not p.name.endswith(".meta.json"):
                rel = p.relative_to(bdir).as_posix()
                if rel.startswith(prefix):
                    keys.append({"key": rel, "size": p.stat().st_size})
        return keys

    def delete_object(self, bucket, key):
        _, target = self._safe_bucket_key(bucket, key)
        if not target.is_file():
            return False
        target.unlink()
        target.with_suffix(target.suffix + ".meta.json").unlink(missing_ok=True)
        fsync_directory(target.parent)
        return True

    def presign_url(self, bucket, key, method="GET", expires_s=300, amz_date="20261207T000000Z"):
        """Generate SigV4-authenticated presigned request URL & signed headers."""
        self._safe_bucket_key(bucket, key)
        parsed = urllib.parse.urlparse(self.endpoint)
        host = parsed.netloc or "s3.local"
        path = f"/{bucket}/{key}"
        hdrs = aws_sigv4_headers(
            method=method,
            host=host,
            path=path,
            region=self.region,
            service="s3",
            access_key=self.access_key,
            secret_key=self.secret_key,
            amz_date=amz_date,
        )
        sig = hdrs["authorization"].split("Signature=")[-1]
        qs = urllib.parse.urlencode({
            "X-Amz-Algorithm": "AWS4-HMAC-SHA256",
            "X-Amz-Date": amz_date,
            "X-Amz-Expires": int(expires_s),
            "X-Amz-Signature": sig,
        })
        return f"{self.endpoint.rstrip('/')}{path}?{qs}"

    def enqueue(self, queue_name, payload):
        if not _SAFE_KEY_RE.fullmatch(queue_name) or "/" in queue_name:
            raise ValueError(f"invalid queue_name {queue_name!r}")
        qpath = self.root / "queues" / f"{queue_name}.json"
        items = json.loads(qpath.read_text(encoding="utf-8")) if qpath.is_file() else []
        msg_id = f"msg-{len(items) + 1}-{hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:8]}"
        items.append({"id": msg_id, "payload": payload, "acked": False})
        atomic_write_text(qpath, json.dumps(items, sort_keys=True, allow_nan=False))
        return msg_id

    def dequeue(self, queue_name, max_items=1):
        if not _SAFE_KEY_RE.fullmatch(queue_name) or "/" in queue_name:
            raise ValueError(f"invalid queue_name {queue_name!r}")
        qpath = self.root / "queues" / f"{queue_name}.json"
        if not qpath.is_file():
            return []
        items = json.loads(qpath.read_text(encoding="utf-8"))
        return [dict(item) for item in items if not item["acked"]][: int(max_items)]

    def ack(self, queue_name, msg_id):
        qpath = self.root / "queues" / f"{queue_name}.json"
        if not qpath.is_file():
            return False
        items = json.loads(qpath.read_text(encoding="utf-8"))
        changed = False
        for item in items:
            if item["id"] == msg_id and not item["acked"]:
                item["acked"] = True
                changed = True
                break
        if changed:
            atomic_write_text(qpath, json.dumps(items, sort_keys=True, allow_nan=False))
        return changed
