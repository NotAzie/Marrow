# embodiment/network.py

**Purpose:** Provide SSRF-hardened Internet/HTTP/REST/GraphQL clients, OpenAPI tool synthesis, HMAC webhooks, AWS SigV4 signing, and S3/Queue cloud abstraction.

**Signature:**
- `validate_public_url(url, allow_private=False, allowed_schemes=("http", "https"))`
- `sign_webhook(secret, payload_bytes, timestamp=None)`
- `verify_webhook(secret, payload_bytes, signature, timestamp=None, tolerance_s=300)`
- `openapi_to_tool_specs(spec)`
- `aws_sigv4_headers(method, host, path, query="", headers=None, payload=b"", region="us-east-1", service="s3", access_key="", secret_key="", amz_date="20261207T000000Z")`
- `HttpClient(timeout=10.0, max_bytes=2_000_000, max_retries=2, allow_private=False, failure_limit=5)`
- `CloudStorageClient(root_dir, endpoint="https://s3.local", access_key="demo", secret_key="demo-secret", region="us-east-1")`

**Inputs:** Target URLs, HTTP payloads/headers, OpenAPI 3.x dicts, webhook secrets, AWS SigV4 parameters, and S3 bucket/object keys or queue payloads.

**Outputs:** Validated URL metadata, HTTP/GraphQL responses, normalized OpenAPI tool definitions, SigV4 headers, and durable cloud object/queue results.

**Failure modes:** Private/loopback/link-local/metadata IPs raise `PermissionError` unless `allow_private=True`; open host circuits and exhausted retries raise `RuntimeError`.

**Invariant:** Redirect targets and initial URLs undergo identical IP/DNS SSRF checks before connecting; bucket and queue keys never escape `root_dir`.
