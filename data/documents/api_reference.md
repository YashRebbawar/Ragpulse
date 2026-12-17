# Helios Public API Reference (v3)

## Authentication

The Helios API uses API keys passed in the X-Helios-Key header. Keys are created in the Settings > API page by workspace administrators. Each key can be scoped to read-only or read-write access.

OAuth 2.0 client credentials are supported for server-to-server integrations on the Enterprise plan.

## Rate limits

Requests are rate limited per API key. Starter keys may send 60 requests per minute. Growth keys may send 600 requests per minute. Enterprise keys may send 6000 requests per minute.

When the limit is exceeded the API returns HTTP status 429 with a Retry-After header indicating how many seconds to wait.

## Pagination

List endpoints use cursor-based pagination. Responses contain a next_cursor field; pass it as the cursor query parameter to fetch the next page. The maximum page size is 200 items and the default is 50.

## Endpoints

GET /v3/datasets returns the datasets in a workspace.
POST /v3/datasets creates a dataset; the request body must include a name and a schema.
POST /v3/queries runs an analytics query and returns a query ID.
GET /v3/queries/{query_id} returns the status and results of a query. Query results are cached for 24 hours.

## Webhooks

Webhooks deliver events such as query.completed and dataset.updated. Every webhook request is signed with an HMAC-SHA256 signature in the X-Helios-Signature header. Failed webhook deliveries are retried up to 8 times with exponential backoff over 24 hours.

## Versioning

API version 2 was deprecated on 1 June 2025 and will be shut down on 1 June 2026. New integrations must use version 3.
