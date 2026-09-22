# AI serving and security gateway

## Project overview

An AI inference gateway for banking and financial applications requiring compliance with Vietnam's Personal Data Protection regulations (Decree 13/2023/NĐ-CP).

Features include:
- Dual-stream PII redaction for text and image OCR using right-to-left span offset replacement and pixel blackout.
- Semantic prompt caching under 5ms through Redis Stack HNSW with cross-session tenant isolation and negation handling.
- Dynamic LoRA intent routing discovered from training manifests (`manifest.json`).
- Inbound prompt injection defenses and outbound data loss prevention checks for system instructions.
- Structured JSON output validation with Pydantic, arithmetic balance verification, and syntax recovery using `json-repair`.
- Local model serving with vLLM, asynchronous compliance audit logging to Neon PostgreSQL, and Prometheus metrics.
- Offline three-stage QLoRA fine-tuning and evaluation pipeline.

## Visual demonstration and results

The gateway redacts 17 Decree 13 personal data entity types across text and multimodal OCR attachments inside the Web Playground (`:8080/playground`), verifying arithmetic consistency on extracted financial JSON before delivery.

![AI Gateway Web Playground](docs/images/ui_playground_overview.png)

### Decree 13 PII redaction diff

![Decree 13 PII redaction diff inspector](docs/images/ui_pii_redaction_tab.png)

### End-to-end request trace

```
Raw Client Payload: "Chuyen 5.000.000 VND tu CCCD 079198001234 STK 19034567890123 cho 0901234567" + Receipt Image
  │
  ├─► Presidio PII Engine (shared request-scoped counters across turns and attachments):
  │   - CCCD -> <CITIZEN_ID_1>
  │   - STK  -> <BANK_ACCOUNT_1>
  │   - SĐT  -> <PHONE_NUMBER_1>
  ├─► Tesseract OCR (before guardrails/router): Masks extracted OCR text (<OCR_*>) and draws blackout boxes; strips raw image_url before text-only vLLM
  │
  ▼  Prompt Shield
Evaluates text and masked OCR text for prompt injection heuristics (DAN mode, system prompt leak patterns)
  │
  ▼  Redis Stack HNSW Semantic Cache (Cosine similarity threshold = 0.95)
  ├─► Cache Hit: Rehydrates response with current request token mappings in < 5ms
  └─► Cache Miss: Routes to vLLM (Base model or financial_adapter LoRA; HTTP 404 falls back to base model while keeping schema check)
  │
  ▼  Pydantic Validator & json-repair
Verifies arithmetic balance (subtotal + tax == total), recovers JSON syntax errors
  │
  ▼  Dynamic Unmasking & Delivery
Returns clean response to client; dispatches async SSL/TLS audit log (masked_prompt, pre-unmask formats, [REDACTED_IMAGE_OMITTED]) to Neon PostgreSQL
```

## Architecture and tech stack

```mermaid
flowchart TD
    subgraph Clients [Clients & Interfaces]
        web_ui["Interactive Web Playground<br/>(:8080/playground)"]:::client
        ext_app["External Applications<br/>(OpenAI-Compatible REST API)"]:::client
    end

    subgraph SecurityLayer [Security & Privacy Guardrails]
        auth_guard["API Key Guard<br/>(X-API-Key Header)"]:::gateway
        prompt_shield["System Prompt Shield<br/>(Prompt Injection & Jailbreak Defense)"]:::security
        pii_engine["Decree 13 PII Redaction Engine<br/>(17 VN Entities RTL Span Replacement)"]:::security
        ocr_engine["Multimodal OCR Stream<br/>(Tesseract Blackout Redaction)"]:::security
    end

    subgraph CacheLayer [Sub-5ms Semantic Caching]
        redis_hnsw["Redis Stack Vector Cache<br/>(RediSearch HNSW Cosine Index)"]:::cache
        l1_cache["L1 In-Memory LRU Cache<br/>(Fallback Memory Store)"]:::cache
    end

    subgraph RoutingLayer [Dynamic Intent Routing]
        intent_router["Domain Intent Router<br/>(Keyword & Regex Pattern Matching)"]:::router
        manifest_reg["Manifest Contract Registry<br/>(Zero-Touch LoRA Discovery)"]:::router
    end

    subgraph InferenceLayer [Model Serving & Inference]
        vllm_host["vLLM Serving Host :8000<br/>(PagedAttention & Async Engine)"]:::serving
        qwen_base["Base Foundation Model<br/>(Qwen2.5-0.5B-Instruct)"]:::serving
        lora_adapter["Fine-Tuned Domain Adapters<br/>(financial_adapter LoRA SFT)"]:::serving
    end

    subgraph ValidationAudit [Validation, Audit & Observability]
        validator["Pydantic Output Validator<br/>(Financial Math Balance Verification)"]:::validator
        json_repair["json-repair Engine<br/>(Automated Syntax Recovery)"]:::validator
        neon_db[("Neon PostgreSQL Cloud<br/>(Async SSL/TLS Audit Trail)")]:::storage
        prom_metrics["Prometheus Metrics Exporter<br/>(/metrics Endpoint)"]:::telemetry
    end

    %% Flow lines
    web_ui -->|HTTP POST| auth_guard
    ext_app -->|HTTP POST| auth_guard
    auth_guard --> ocr_engine
    ocr_engine --> pii_engine
    pii_engine --> prompt_shield

    prompt_shield -->|Sanitized Active Turn| redis_hnsw
    redis_hnsw -.->|Cache Miss Fallback| l1_cache
    redis_hnsw -->|"Cache Hit < 5ms Dynamic Unmask"| web_ui
    redis_hnsw -->|"Cache Hit < 5ms Dynamic Unmask"| ext_app

    redis_hnsw -->|Cache Miss| intent_router
    manifest_reg -.->|Auto-Register| intent_router
    intent_router -->|"Route Base or LoRA (404 Fallback)"| vllm_host
    vllm_host --> qwen_base
    vllm_host --> lora_adapter

    vllm_host -->|Raw Completion| prompt_shield
    prompt_shield -->|Output DLP Safe| json_repair
    json_repair --> validator
    validator -->|Dynamic Unmasked Response| web_ui
    validator -->|Dynamic Unmasked Response| ext_app

    validator -.->|Async Background Task| neon_db
    validator -.->|Record Invariant Masked Cache| redis_hnsw
    auth_guard -.->|Telemetry Scrape| prom_metrics

    %% Style Classes
    classDef client fill:#E5E7EB,stroke:#9CA3AF,color:#1F2937,stroke-width:2px;
    classDef gateway fill:#CCFBF1,stroke:#14B8A6,color:#115E59,stroke-width:2px;
    classDef security fill:#FEE2E2,stroke:#EF4444,color:#7F1D1D,stroke-width:2px;
    classDef cache fill:#FEF3C7,stroke:#F59E0B,color:#78350F,stroke-width:2px;
    classDef router fill:#EDE9FE,stroke:#8B5CF6,color:#4C1D95,stroke-width:2px;
    classDef serving fill:#D1FAE5,stroke:#10B981,color:#065F46,stroke-width:2px;
    classDef validator fill:#E0F2FE,stroke:#0284C7,color:#075985,stroke-width:2px;
    classDef storage fill:#DBEAFE,stroke:#3B82F6,color:#1E3A8A,stroke-width:2px;
    classDef telemetry fill:#F3E8FF,stroke:#C084FC,color:#581C87,stroke-width:2px;
```

- Gateway: ![FastAPI](https://img.shields.io/badge/FastAPI-0.110.0-009688?style=flat&logo=fastapi&logoColor=white) + ![Uvicorn](https://img.shields.io/badge/Uvicorn-ASGI-499848?style=flat&logo=gunicorn&logoColor=white) + ![Pydantic](https://img.shields.io/badge/Pydantic-v2.7-E92063?style=flat&logo=pydantic&logoColor=white)
- Privacy and compliance: ![Presidio Pattern Engine](https://img.shields.io/badge/Presidio-Decree%2013-0078D4?style=flat&logo=microsoft&logoColor=white) + ![Tesseract OCR](https://img.shields.io/badge/Tesseract-OCR%205.0-5C5C5C?style=flat) + ![Pillow](https://img.shields.io/badge/Pillow-10.3-11557C?style=flat)
- Vector cache: ![Redis Stack](https://img.shields.io/badge/Redis%20Stack-RediSearch%20HNSW-DC382D?style=flat&logo=redis&logoColor=white)
- Serving host: ![vLLM](https://img.shields.io/badge/vLLM-v0.6.3-4A90E2?style=flat)
- Training and MLOps: ![PyTorch](https://img.shields.io/badge/PyTorch-2.2.0-EE4C2C?style=flat&logo=pytorch&logoColor=white) + ![HuggingFace](https://img.shields.io/badge/HuggingFace-Transformers-FFD21E?style=flat&logo=huggingface&logoColor=black) + ![PEFT](https://img.shields.io/badge/PEFT-QLoRA-8A2BE2?style=flat) + ![BitsAndBytes](https://img.shields.io/badge/BitsAndBytes-4bit%20Quant-orange?style=flat)
- Output validation: ![JSON Repair](https://img.shields.io/badge/json--repair-0.25-blue?style=flat) + ![Pydantic](https://img.shields.io/badge/Pydantic-Schema%20Contract-E92063?style=flat)
- Audit storage: ![Neon Postgres](https://img.shields.io/badge/Neon%20Postgres-Serverless%20Cloud-00E599?style=flat&logo=postgresql&logoColor=white)
- Observability: ![Prometheus](https://img.shields.io/badge/Prometheus-Metrics-E6522C?style=flat&logo=prometheus&logoColor=white) + ![RedisInsight](https://img.shields.io/badge/RedisInsight-Dashboard-DC382D?style=flat&logo=redis&logoColor=white)
- Tests: ![pytest](https://img.shields.io/badge/pytest-40%20tests%20passing-0A9EDC?style=flat&logo=pytest&logoColor=white)
- Containers: ![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?style=flat&logo=docker&logoColor=white)

## Intent routing and LoRA adapter selection

The gateway routes user queries to the base model or specialized LoRA adapters using regex patterns, request parameters, or discovered manifests:

| Target domain | Sample query | Routing mechanism | Target model / adapter | Strategy |
| :--- | :--- | :--- | :--- | :--- |
| Financial extraction | *"Chuyển 5.000.000 VND từ CCCD 079123456789 số thẻ 4111222233334444 cho số điện thoại 0901234567"* | Keyword matching (`chuyển tiền`, `stk`, `ngân hàng`) + regex | `financial_adapter` (fallback to `Qwen/Qwen2.5-0.5B-Instruct`) | Routes to QLoRA adapter (automatically falls back to base model on vLLM HTTP 404); validates `FinancialTransactionSchema` and line-item math |
| Invoice / receipt OCR | Base64 invoice image payload with extracted text: *"Cộng tiền hàng: 100.000 đ, Thuế GTGT: 10.000 đ, Tổng cộng: 110.000 đ"* | Multimodal detector (`image_url`) + masked OCR text keyword analyzer | `financial_adapter` (fallback to `Qwen/Qwen2.5-0.5B-Instruct`) | Runs OCR blackout redaction before guardrails and routing, strips raw `image_url` for text-only vLLM, injects masked OCR text, checks math balance |
| General assistance | *"Giải thích nguyên lý hoạt động của cơ chế PagedAttention trong vLLM"* | Default fallback route | `Qwen/Qwen2.5-0.5B-Instruct` | Invokes base foundation model directly |
| Explicit model override | Request body containing `"model": "financial_adapter"` | Request model parameter override | `financial_adapter` | Uses caller-specified model instead of automatic detection |
| Dynamic MLOps discovery | New adapter in `artifacts/runs/**/manifest.json` | Directory scan (`auto_discover_from_artifacts`) | Discovered adapter name | Merges discovered keywords and regex rules into existing adapters while keeping higher priority; currency patterns exclude bare `k` so terms like `4K` stay on base model |

## Decree 13/2023/NĐ-CP compliance and security architecture

The gateway redacts 17 Vietnamese personally identifiable information (PII) entity types defined under Decree 13/2023/NĐ-CP across text and image payloads:

### 1. Vietnamese PII entities

| Category | Entity code | Legal definition (Decree 13/2023/NĐ-CP) | Pattern and detection scope | Redaction token |
| :--- | :--- | :--- | :--- | :--- |
| Sensitive Personal Data | `GPS_LOCATION` | Điều 2 Khoản 4: Thông tin vị trí địa lý cá nhân | Geographic latitude/longitude coordinates | `<GPS_LOCATION_x>` |
| Sensitive Personal Data | `CREDIT_CARD` | Điều 2 Khoản 4: Dữ liệu tài khoản tài chính, số thẻ tín dụng | 13-19 digit credit card numbers (Visa, Mastercard, JCB) | `<CREDIT_CARD_x>` |
| Sensitive Personal Data | `BANK_ACCOUNT` | Điều 2 Khoản 4: Dữ liệu tài khoản ngân hàng STK | 8-16 digit account numbers preceded by `stk`, `số tk` | `<BANK_ACCOUNT_x>` |
| Sensitive Personal Data | `CVV_CVC` | Điều 2 Khoản 4: Mã bảo mật thẻ thanh toán | 3-4 digit CVV/CVC codes | `<CVV_CVC_x>` |
| Sensitive Personal Data | `OTP_PIN` | Điều 2 Khoản 4: Mã xác thực giao dịch, mã PIN | 4-8 digit OTP/PIN security codes | `<OTP_PIN_x>` |
| Sensitive Personal Data | `MEDICAL_RECORD_ID` | Điều 2 Khoản 4: Dữ liệu y tế và hồ sơ bệnh án | Medical record and health IDs (`ba:`, `mã ba`, `hsba`, `bệnh án`, `hồ sơ y tế`) | `<MEDICAL_RECORD_ID_x>` |
| Basic Personal Data | `CITIZEN_ID` | Điều 2 Khoản 3: Số định danh cá nhân, CCCD / CMND | 12-digit CCCD or 9-digit CMND numbers (excludes currency amounts such as `100000000 VND` and `+84` phone numbers) | `<CITIZEN_ID_x>` |
| Basic Personal Data | `PASSPORT_VN` | Điều 2 Khoản 3: Số hộ chiếu Việt Nam | Vietnamese passport format (`B`, `C`, `D`, `K` + 7 digits) | `<PASSPORT_VN_x>` |
| Basic Personal Data | `DRIVER_LICENSE` | Điều 2 Khoản 3: Giấy phép lái xe GPLX | 12-digit national driver's license numbers | `<DRIVER_LICENSE_x>` |
| Basic Personal Data | `TAX_ID` | Điều 2 Khoản 3: Mã số thuế MST cá nhân hoặc doanh nghiệp | 10-digit or 13-digit tax identification numbers | `<TAX_ID_x>` |
| Basic Personal Data | `SOCIAL_SECURITY_ID`| Điều 2 Khoản 3: Mã số bảo hiểm xã hội BHXH | 10-digit national social security numbers | `<SOCIAL_SECURITY_ID_x>` |
| Basic Personal Data | `HEALTH_INSURANCE_ID`| Điều 2 Khoản 3: Mã thẻ bảo hiểm y tế BHYT | 15-character national health insurance codes | `<HEALTH_INSURANCE_ID_x>` |
| Basic Personal Data | `LICENSE_PLATE` | Điều 2 Khoản 3: Biển số xe cơ giới | Vietnamese automotive and motorcycle license plates | `<LICENSE_PLATE_x>` |
| Basic Personal Data | `PHONE_NUMBER` | Điều 2 Khoản 3: Số điện thoại di động và cố định | Vietnamese mobile prefixes (`03`, `05`, `07`, `08`, `09`, `+84`) and 10-11 digit landlines (`02x`, `+842x`) | `<PHONE_NUMBER_x>` |
| Basic Personal Data | `EMAIL` | Điều 2 Khoản 3: Địa chỉ thư điện tử | Standard RFC-compliant email address format | `<EMAIL_x>` |
| Basic Personal Data | `IP_ADDRESS` | Điều 2 Khoản 3: Địa chỉ giao thức mạng IPv4 | Dotted-quad IPv4 network addresses | `<IP_ADDRESS_x>` |
| Basic Personal Data | `MAC_ADDRESS` | Điều 2 Khoản 3: Địa chỉ phần cứng thiết bị mạng | Colon/hyphen-separated 6-byte hexadecimal MAC addresses | `<MAC_ADDRESS_x>` |

### 2. Right-to-left span offset replacement

Direct substring replacement (`text.replace(match, token)`) corrupts text when matches overlap or appear inside longer identifiers. The redaction engine uses span offsets sorted by priority and position:

1. Scan text for all 17 patterns and record `(start_index, end_index, entity_code, matched_text)` spans.
2. Sort spans by priority (keyword-anchored entities such as `BANK_ACCOUNT`, `DRIVER_LICENSE`, `TAX_ID`, `SOCIAL_SECURITY_ID`, `HEALTH_INSURANCE_ID`, and `MEDICAL_RECORD_ID` outrank bare numeric patterns like `CREDIT_CARD` and `CITIZEN_ID`; sensitive categories outrank basic categories) and match length to drop conflicting overlaps.
3. Replace text from highest offset to lowest, preserving earlier character positions in the string.
4. Share one request-scoped `entity_counters` dictionary across all conversation turns and OCR attachments in the same request (`{"<CITIZEN_ID_1>": "079123456789", "<CITIZEN_ID_2>": "..."}`) so multi-turn entities do not collide on `_1` and `unmask_text` restores every value accurately.

### 3. Multimodal image redaction

For base64 images such as invoices or banking slips, Tesseract OCR runs before `GuardrailsEngine` and `IntentRouter`, stripping raw `image_url` entries before forwarding to text-only vLLM. OCR lines are scanned against all 17 Decree 13 `self.entities` patterns (plus receipt-specific labels), falling back to `lang="eng"` if Vietnamese tessdata is unavailable. Pillow blacks out matched bounding boxes and exports `data:image/png;base64,`, while masked OCR text (sharing `entity_counters`, e.g., `<OCR_CITIZEN_ID_1>`) feeds both guardrails and intent routing. If OCR fails, the engine fails closed and returns an empty image payload.

### 4. Prompt injection and DLP guardrails

The gateway inspects incoming prompts and rejects injection patterns like `ignore previous instructions`, `reveal system prompt`, `DAN mode`, or `bypass safety filters` with an immediate HTTP 400. On the outbound path, a data loss prevention filter scans model completions using regex patterns and 5-word sliding n-grams to block leaked system instructions with an HTTP 502 error.

### 5. Cache tenant isolation and negation handling

Cache lookups hash `masked_user_prompt` scoped by `(resolved_model, system_prompt_hash)` (bypassing multimodal and multi-turn requests) and store masked placeholders such as `<BANK_ACCOUNT_1>`. Before accepting a cache hit, the engine verifies matching negation terms (accented and unaccented Vietnamese plus English) and numeric literals to prevent collisions between opposing intents (*Tôi muốn chuyển tiền* vs. *Tôi không muốn chuyển tiền*) or changed amounts. On hit, nested `structured_data` and text fields are recursively unmasked with active session values; the L1 memory cache enforces per-entry `expires_at` TTL, and Redis connection or index errors trigger a clean client/index reset.

## Core API contracts and schemas

### 1. Chat completions (`POST /v1/chat/completions`)

The endpoint implements the OpenAI chat completions format with additional security metadata:

#### Request format
```json
{
  "model": "auto",
  "messages": [
    {
      "role": "user",
      "content": "Chuyển 5.000.000 VND từ CCCD 079123456789 số thẻ 4111222233334444 cho số điện thoại 0901234567"
    }
  ],
  "temperature": 0.2,
  "max_tokens": 512
}
```

#### Response format
```json
{
  "request_id": "req-8f4b23a91c4e",
  "status": "success",
  "meta": {
    "execution_time_ms": 3.84,
    "pii_redacted_count": 3,
    "cached_hit": false,
    "json_auto_repaired": false,
    "schema_validated": true,
    "model_id": "financial_adapter"
  },
  "formats": {
    "structured_data": {
      "transaction_type": "TRANSFER",
      "amount": 5000000.0,
      "currency": "VND",
      "sender_account": "4111222233334444",
      "receiver_name": "0901234567"
    },
    "text_summary": "Đã thực hiện giao dịch chuyển tiền 5.000.000 VND từ CCCD 079123456789 số thẻ 4111222233334444 cho số điện thoại 0901234567.",
    "markdown_report": "Đã thực hiện giao dịch chuyển tiền 5.000.000 VND từ CCCD 079123456789 số thẻ 4111222233334444 cho số điện thoại 0901234567."
  }
}
```

When line items do not sum correctly (`subtotal + tax != total`), the gateway returns `status: validation_warning`, sets `schema_validated: false`, and includes the error in `formats.validation_errors`.

### 2. Structured output validation (`FinancialTransactionSchema`)

Model outputs are validated against `FinancialTransactionSchema`:

```python
class FinancialTransactionSchema(BaseModel):
    model_config = ConfigDict(extra="allow", populate_by_name=True)

    transaction_type: str | None = Field(default="TRANSACTION")
    amount: float | None = Field(default=None, ge=0.0)
    currency: Literal["VND", "USD", "EUR", "JPY", ""] | None = "VND"
    sender_name: str | None = None
    sender_account: str | None = None
    receiver_name: str | None = None
    receiver_account: str | None = None
    subtotal: float | None = Field(default=None, ge=0.0)
    tax: float | None = Field(default=None, ge=0.0, validation_alias=AliasChoices("tax", "tax_amount"))
    total: float | None = Field(default=None, ge=0.0, validation_alias=AliasChoices("total", "total_amount"))

    @model_validator(mode="after")
    def verify_math_balance(self) -> "FinancialTransactionSchema":
        """Check that subtotal plus tax equals total when all three are present."""
        if self.subtotal is not None and self.tax is not None and self.total is not None:
            expected = round(self.subtotal + self.tax, 2)
            if abs(expected - round(self.total, 2)) > 0.01:
                raise ValueError(
                    f"Arithmetic imbalance: subtotal ({self.subtotal}) + tax ({self.tax}) = {expected}, but total is {self.total}"
                )
        return self
```

When the model outputs malformed or truncated JSON (such as missing closing braces after `{` or `[`, or trailing commas), `extract_json_string()` captures from the opening bracket to the end of the string so `json-repair` can fix the structure before schema validation.

### 3. Neon PostgreSQL audit schema (`audit_logs`)

Requests are logged asynchronously to PostgreSQL using `asyncpg` background tasks:

| Column name | SQL type | Nullable | Description |
| :--- | :--- | :---: | :--- |
| `id` | `SERIAL PRIMARY KEY` | No | Auto-incrementing audit log identifier |
| `request_id` | `VARCHAR(64)` | No | Indexed unique identifier for tracing (`idx_audit_request_id`) |
| `client_ip` | `VARCHAR(64)` | Yes | Originating client IP address |
| `masked_prompt` | `TEXT` | Yes | Sanitized `masked_user_prompt` or `[OCR Masked]` text |
| `model_id` | `VARCHAR(128)` | Yes | Active model or adapter ID resolved by the router |
| `response_formats` | `JSONB` | Yes | Pre-unmask sanitized structured and textual response payload (`[REDACTED_IMAGE_OMITTED]` for base64 images) |
| `pii_count` | `INT` | No | Number of PII entities detected and redacted |
| `cached_hit` | `BOOLEAN` | No | Cache hit flag (`TRUE` = served from Redis HNSW) |
| `execution_time_ms`| `FLOAT` | No | End-to-end gateway execution latency in milliseconds |
| `status_code` | `INT` | No | HTTP status code returned to client |
| `created_at` | `TIMESTAMPTZ` | No | Indexed UTC timestamp of the request (`idx_audit_created_at`) |

## Model training pipeline

The repository includes an offline three-stage pipeline for preparing and evaluating domain-specific LoRA adapters:

```
[Raw JSONL Dataset] ──► [Stage 1: Dataset Validator] ──► [Stage 2: QLoRA Train Engine] ──► [Stage 3: Eval Engine] ──► [manifest.json Contract]
```

### 1. Dataset validation (`training/src/dataset_validator.py`)
The dataset validator checks record schemas (`instruction`, `input`, `output`), deduplicates records by SHA-256 hash, masks Decree 13 PII in training and validation strings via `presidio_engine` (preserving numeric JSON fields), requires at least 2 valid samples, and generates train and validation splits.

### 2. QLoRA training (`training/src/train_engine.py`)
A contract-verification training scaffold that validates hyperparameters, estimates token budgets and VRAM via `--dry-run`, and writes stub adapter artifacts plus metadata to `artifacts/runs/<run_id>/adapter/` for pipeline and manifest testing without a GPU, structured to swap in real 4-bit QLoRA PEFT training weights.

### 3. Evaluation and manifest publishing (`training/src/eval_engine.py`)
When evaluating live against vLLM, the engine supplies the same `system` prompt to both base and LoRA models and tolerates null `usage` fields; in offline mode (`offline_schema_check_only`), it checks JSON parse rate, schema adherence, and key accuracy while setting live inference metrics to `null`, then writes `manifest.json` for gateway discovery.

## Request flow

```
[Client / UI Request] ──► [Decree 13 PII Redaction] ──► [Prompt Guardrails] ──► [HNSW Semantic Cache] ──► [LoRA Intent Router] ──► [vLLM Serving Host] ──► [Pydantic Validation & Auto-Repair] ──► [Neon Audit & Metrics]
```

1. Authenticate the request via `X-API-Key`, extract and redact text from image attachments with Tesseract OCR before guardrails and routing, mask all 17 Decree 13 PII entity types using shared request-scoped counters across turns and attachments, strip raw `image_url` parts before forwarding to text-only vLLM, and store replacement tokens.
2. Validate sanitized text (including masked OCR text) against prompt injection patterns using `GuardrailsEngine`.
3. For single-turn text-only requests, hash `masked_user_prompt` scoped by `(resolved_model, system_prompt_hash)` into a 128-dimensional vector and query Redis Stack (with negation and numeric-literal guards). On a cache hit, recursively unmask text and `structured_data` with active session values and return the response in under 5ms.
4. On a cache miss, route the query (and masked OCR text) to the base model or a domain LoRA adapter based on matched keywords, regex rules, or explicit model parameters; on vLLM HTTP 404, automatically fall back to `Qwen/Qwen2.5-0.5B-Instruct` while retaining `FinancialTransactionSchema` validation.
5. Send the masked prompt to the vLLM engine. Model completions pass through DLP leakage defense, syntax repair via `json-repair`, and Pydantic arithmetic validation, reusing `masked_formats` for both semantic cache storage and pre-unmask audit logging while performing nested unmasking only for the final client response.
6. Dispatch background tasks to record sanitized `masked_prompt` and pre-unmask `response_formats` (with `[REDACTED_IMAGE_OMITTED]` for base64 images) in Neon PostgreSQL and update Prometheus metrics.

## Project structure

```
llm-serving-gateway/
│
├── docker-compose.yml                 # Gateway, vLLM, Redis Stack & Prometheus orchestration
├── conftest.py                        # Root sys.path & pytest fixtures
├── pytest.ini                         # Pytest runner configuration
├── requirements.txt                   # Production dependencies manifest
├── .env.example                       # Environment configuration template
│
├── gateway/                           # FastAPI serving gateway and web UI
│   ├── Dockerfile                     # Containerization build manifest
│   └── app/
│       ├── main.py                    # FastAPI entrypoint, lifespan & OpenAI-compatible routes
│       ├── config/                    # Centralized settings package (pydantic-settings)
│       │   ├── __init__.py
│       │   └── settings.py            # Centralized settings & Pathlib directory resolver
│       │
│       ├── core/                      # Security, caching, routing, and validation engines
│       │   ├── presidio_engine.py     # Decree 13 PII redaction engine & multimodal OCR
│       │   ├── semantic_cache.py      # Native RediSearch HNSW Vector Cache & L1 LRU
│       │   ├── intent_router.py       # Dynamic intent classifier & manifest auto-discovery
│       │   ├── output_validator.py    # Structured Output Parser & Pydantic Schema Validator
│       │   └── guardrails_engine.py   # Bidirectional prompt injection & output DLP defense
│       │
│       ├── db/
│       │   └── neon_audit_logger.py   # Asynchronous Neon PostgreSQL audit logger (SSL/TLS)
│       │
│       ├── static/                    # Web playground and testing interface
│       │   ├── index.html             # Split-panel cockpit UI (Input, Output, OCR, Metadata)
│       │   ├── style.css              # Dark-tech theme stylesheet
│       │   └── app.js                 # Reactive frontend controller
│       │
│       └── utils/
│           ├── __init__.py
│           └── logger.py              # Centralized ISO-8601 logger with UTF-8 stdout
│
├── scripts/                           # Serving launcher scripts
│   └── run_vllm_native.sh             # Native Host / WSL2 vLLM serving launcher script
│
├── training/                          # Offline adaptation pipeline
│   ├── run_pipeline.py                # CLI Orchestrator (--dry-run, --smoke-test, --stage)
│   ├── configs/
│   │   └── dev.yaml                   # QLoRA hyperparameters, dataset & routing metadata
│   ├── data/
│   │   └── raw/                       # Raw financial transaction JSONL datasets
│   └── src/                           # Modular adaptation pipeline engines
│       ├── config_schema.py           # Pipeline YAML configuration schema
│       ├── dataset_validator.py       # Stage 1: Dataset canonicalization, dedup & PII audit
│       ├── train_engine.py            # Stage 2: Contract-first QLoRA adapter training engine
│       ├── eval_engine.py             # Stage 3: Offline 4-way evaluation engine
│       ├── manifest_builder.py        # Manifest builder & contract publisher
│       └── utils/
│           ├── __init__.py
│           ├── logger.py              # Training pipeline logger
│           └── paths.py               # Centralized path & artifact directory resolver
│
├── tests/                             # Test suite (40 pytest tests)
│   ├── test_decree13_pii_engine.py    # Decree 13 entity masking, unmasking & collision tests
│   ├── test_foundation_model_pipeline.py # 3-Stage adaptation pipeline & manifest contract tests
│   ├── test_gateway_core_engines.py   # Guardrails, DLP leakage, negation similarity & schema tests
│   ├── test_gateway_e2e_pipeline.py   # End-to-end auth, OCR, cross-session cache & multi-turn tests
│   └── test_telemetry_observability.py # Health, Prometheus metrics & Neon audit schema tests
│
├── artifacts/                         # Generated model runs & manifest contracts (local)
└── logs/                              # Application execution logs
```

## Environment configuration

Settings are defined in `gateway/app/config/settings.py` using `pydantic-settings` and loaded from `.env`:

| Variable | Category | Type | Default value | Description |
| :--- | :--- | :---: | :--- | :--- |
| `VLLM_BASE_URL` | Serving Host | `str` | `http://localhost:8000/v1` | Base URL for OpenAI-compatible vLLM inference server |
| `VLLM_MODEL_NAME` | Serving Host | `str` | `Qwen/Qwen2.5-0.5B-Instruct` | Target foundation model identifier |
| `HF_TOKEN` | Serving Host | `str` | `None` | HuggingFace Hub token for gated model downloads |
| `REDIS_HOST` | Cache / Vector | `str` | `localhost` | Redis Stack server host address |
| `REDIS_PORT` | Cache / Vector | `int` | `6379` | Redis Stack server port |
| `REDIS_PASSWORD` | Cache / Vector | `str` | `None` | Optional password for Redis authentication |
| `SEMANTIC_CACHE_THRESHOLD` | Cache / Vector | `float` | `0.95` | Cosine similarity threshold for semantic cache hit (0.0 to 1.0) |
| `SEMANTIC_CACHE_TTL_SECONDS` | Cache / Vector | `int` | `86400` | Expiration time for cached prompt entries in seconds (24h) |
| `GATEWAY_HOST` | Gateway Core | `str` | `0.0.0.0` | Listening host for FastAPI gateway |
| `GATEWAY_PORT` | Gateway Core | `int` | `8080` | Listening port for FastAPI gateway |
| `GATEWAY_API_KEY` | Security | `str` | `secret_enterprise_ai_key_2026` | Shared secret API key for `X-API-Key` authentication |
| `NEON_DATABASE_URL` | Audit DB | `str` | `""` | Neon Serverless PostgreSQL connection URL with SSL mode |
| `GRAFANA_CLOUD_REMOTE_WRITE_URL` | Observability | `str` | `""` | Optional Grafana Cloud Prometheus remote write URL |
| `GRAFANA_CLOUD_USER` | Observability | `str` | `""` | Grafana Cloud username for metrics push |
| `GRAFANA_CLOUD_API_KEY` | Observability | `str` | `""` | Grafana Cloud API key for authentication |

## How to run

### 1. Clone and configure environment

```bash
# Clone the repository
git clone https://github.com/hovngnvm/llm-serving-gateway.git
cd llm-serving-gateway

# Copy template configuration
cp .env.example .env
# Edit .env with your credentials (Neon Database URL, Hugging Face Token, API Key)
```

### 2. Set up Python virtual environment

```bash
# Create and activate virtual environment
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install platform dependencies
pip install -r requirements.txt
```

### 3. Run automated tests

Verify core security engines, HNSW caching, Pydantic math balance, and E2E routes (40 tests total, matching `.github/workflows/ci.yml` on Python 3.12):

```bash
pytest tests/test_decree13_pii_engine.py tests/test_gateway_core_engines.py tests/test_gateway_e2e_pipeline.py tests/test_telemetry_observability.py -v
pytest tests/test_foundation_model_pipeline.py -v
```

### 4. Launch infrastructure services

Start Redis Stack (vector cache and RedisInsight) and Prometheus:

```bash
docker compose up -d redis-cache prometheus
```

Endpoints:
- RedisInsight: `http://localhost:8001`
- Prometheus: `http://localhost:9090`

Optional local GPU vLLM container:
```bash
docker compose up -d vllm-server
```

### 5. Start the gateway server

```bash
python -m uvicorn gateway.app.main:app --host 0.0.0.0 --port 8080 --reload
```

Endpoints:
- Web playground: `http://localhost:8080/` (or `/playground`)
- API documentation: `http://localhost:8080/docs`
- Prometheus metrics: `http://localhost:8080/metrics`
- Health check: `http://localhost:8080/health`

### 6. Run the offline adaptation pipeline

Execute the 3-stage pipeline to validate datasets, run QLoRA training, and export manifest contracts:

```bash
# Dry-run validation (Dataset format, token budget & VRAM estimation)
python -m training.run_pipeline --config training/configs/dev.yaml --dry-run

# End-to-end verification, LoRA adapter generation & manifest packaging
python -m training.run_pipeline --config training/configs/dev.yaml --smoke-test
```

### 7. Interactive web playground

Open `http://localhost:8080/` in a browser to test text redaction, OCR image blackout, semantic caching, and structured JSON extraction. The playground includes pre-filled examples for banking queries, invoices, and injection tests.
