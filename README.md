# EmbeddingGemma 2 Rust 多模態語意檢索應用程式

## System Overview
基於 Rust 與 ONNX Runtime (`ort`) 打造的高效能 **EmbeddingGemma 2** 多模態（文字、圖片、音訊）向量嵌入與語意檢索（RAG）工具庫與命令列工具。

---

## 🌟 特色亮點

* **原生多模態支援 (Multimodal Architecture)**：
  * **文字 (Text)**：長達 **8,192 tokens** 的上下文長度，完美支援長文件與對話語境。
  * **視覺 (Vision)**：純 Rust 實作影像前處理（Catmull-Rom 雙三次插值、長寬比自適應縮放至 48 倍數、16×16 Patch 切割與位置編碼生成），串接 Q4 視覺編碼器輸出軟標記（Soft Tokens）。
  * **音訊 (Audio)**：純 Rust 實作聲學訊號處理（16kHz 單聲道取樣、320 點 Hann 窗、512 點 STFT、128 通道 HTK 三角梅爾濾波器組，與 Hugging Face `transformers.audio_utils` 誤差小於 $10^{-7}$），串接 Q4 音訊編碼器。支援 `wav`、`mp3`、`m4a`/`aac`、`flac`、`ogg`（非 WAV 由 symphonia 解碼）；超過約 11 秒的錄音會自動切成約 10 秒、重疊 1 秒的片段。
* **跨模態語意檢索 (Cross-Modal Retrieval)**：
  * 支援 **文字搜圖片 (Text-to-Image)**、**文字搜音訊 (Text-to-Audio)**、**以圖搜圖/文 (Image-to-Multimodal)**、**以聲搜聲/文 (Audio-to-Multimodal)**。
  * 共享同一個 768 維幾何對齊的語意特徵空間。
* **極致輕量與速度**：
  * 採用 Google DeepMind EmbeddingGemma 2 的 4-bit 量化模型（語言主幹約 166MB、視覺約 104MB、音訊約 180MB）。
  * 在 Apple Silicon CPU 上文字推論約 **~19ms**（**52+ QPS**）、音訊推論約 **~78ms**；Intel NUC 11 的數據見下方效能表。
* **Matryoshka 彈性維度 (MRL)**：
  * 原生支援 768 維向量向下截斷至 512、256 或 128 維，並自動執行 L2 重新正規化，大幅節省向量儲存空間與計算開銷。
* **完整的任務前綴引導 (Task Steering)**：
  * 內建 Google 官方針對 EmbeddingGemma 2 定義的指令前綴：
    * `search-query`：`task: search result | query: `
    * `document`：`title: {title} | text: `
    * `sentence-similarity`：`task: sentence similarity | query: `
    * `code-retrieval`：`task: code retrieval | query: `
    * `question-answering`：`task: question answering | query: `
    * `classification`：`task: classification | query: `
    * `clustering`：`task: clustering | query: `
    * `raw`：原始文字不加前綴
* **開箱即用的向量資料庫 (VectorStore)**：
  * 支援多模態中繼資料（標記純文字、圖片、音訊來源）、安全切塊（Chunking）、目錄遍歷索引、Top-K 餘弦相似度檢索以及 JSON 序列化儲存。
* **豐富的命令列介面 (CLI) 與 REPL**：
  * 提供 `embed`、`similarity`、`index`、`search`、`interactive`、`benchmark` 等齊全命令。

---

## 📁 專案結構

```
embedding-gemma-2/
├── scripts/
│   ├── download_models.sh       # 自動自 Hugging Face 下載並校驗 Q4 模型腳本
│   └── init_db.sql              # PostgreSQL 資料庫、最小權限角色與 vector / pg_trgm 擴充初始化腳本
├── models/                      # 存放 ONNX 模型與分詞器檔案
│   ├── model_q4.onnx            # 語言主幹 ONNX 計算圖 (約 479KB)
│   ├── model_q4.onnx_data       # 語言主幹 Q4 量化權重 (約 166MB)
│   ├── vision_encoder_q4.onnx   # 視覺編碼器 ONNX 計算圖 (約 156KB)
│   ├── vision_encoder_q4.onnx_data # 視覺編碼器 Q4 權重 (約 104MB)
│   ├── audio_encoder_q4.onnx    # 音訊編碼器 ONNX 計算圖 (約 240KB)
│   ├── audio_encoder_q4.onnx_data  # 音訊編碼器 Q4 權重 (約 180MB)
│   └── tokenizer.json           # Gemma 2 Fast Tokenizer (約 31MB)
├── src/
│   ├── lib.rs                   # 函式庫入口，導出模組與對外 re-export
│   ├── task.rs                  # 任務類型與官方前綴定義 (kebab-case)
│   ├── model.rs                 # EmbeddingGemma 多模態推論引擎與 MRL 截斷
│   ├── vision.rs                # 純 Rust 圖片前處理與 VisionEncoder
│   ├── audio.rs                 # 純 Rust 聲學 STFT/Mel 濾波器與 AudioEncoder
│   ├── vector_store.rs          # 純記憶體 + JSON 向量儲存庫與 Top-K 檢索實作
│   ├── pgpass.rs                # 相容 libpq 規範的資料庫密碼解析
│   ├── pg_store.rs              # PostgreSQL + pgvector HNSW + pg_trgm 後端儲存
│   ├── store.rs                 # JSON / pgvector 統一 Store 門面與 mtime 熱重載
│   ├── indexer.rs               # 目錄掃描、文字切塊與 BLAKE3 增量索引同步
│   ├── search.rs                # 向量 + 關鍵字（CJK bi-gram）RRF 混合檢索
│   ├── mcp.rs                   # stdio JSON-RPC MCP 伺服器與 Embedder 抽象層
│   ├── http.rs                  # 本機 REST API（axum + hyper + 獨立 OS worker，含 --embed-only 無狀態模式）
│   └── main.rs                  # CLI 介面（embed, similarity, index, search, serve, api...）
├── docs/                        # 示範知識庫文件（包含 Markdown、圖片與音訊測試檔）
│   ├── test_image.ppm           # 示範測試圖片
│   ├── test_tone.wav            # 示範測試音訊 (正弦波音調)
│   └── test_tone.m4a            # 同一段音調的 AAC 版本（測試 symphonia 解碼）
├── tests/
│   ├── multimodal_tests.rs      # 純邏輯單元測試 (MRL, 前綴, 尺寸縮放, 梅爾頻譜, 向量庫)
│   ├── indexer_tests.rs         # 目錄掃描與 BLAKE3 增量索引同步測試
│   ├── search_tests.rs          # CJK bi-gram 關鍵字與 RRF 混合檢索測試
│   ├── pgpass_tests.rs          # libpq ~/.pgpass 解析與權限檢查測試
│   ├── pg_store_tests.rs        # PostgreSQL + pgvector 整合測試（需 PGVECTOR_TEST_URL）
│   ├── mcp_tests.rs             # MCP JSON-RPC 協定與 --allow-dir 沙盒測試
│   └── http_tests.rs            # REST API 認證、Host 檢查與路由測試
├── Cargo.toml
├── Dockerfile
├── compose.yaml
└── README.md
```

---

## 📥 模型準備 (Model Setup)

本專案提供一鍵自動下載腳本，會自 Hugging Face (`onnx-community/embeddinggemma-2-ONNX`) 抓取所有 Q4 量化模型與 Tokenizer：

```bash
chmod +x scripts/download_models.sh
./scripts/download_models.sh
```

---

## 🚀 快速上手 (CLI 指令)

### 1. 向量生成 (`embed`)

**文字嵌入**（套用 `search-query` 任務前綴）：
```bash
cargo run -- embed --text "EmbeddingGemma 2 是 Google 開源的多模態向量嵌入模型"
```

**自訂任務前綴**（例如程式碼檢索）：
```bash
cargo run -- embed --text "如何實作 Rust 所有權？" --task code-retrieval
```

**使用 Matryoshka (MRL) 截斷至 256 維並輸出 JSON**：
```bash
cargo run -- embed --text "這是一段測試文字" -d 256 --json
```

**圖片嵌入**：
```bash
cargo run -- embed --image docs/test_image.ppm
```

**音訊嵌入**（可附加可選提示詞）：
```bash
cargo run -- embed --audio docs/test_tone.wav --prompt "A pure audio tone"
```

---

### 2. 語意相似度比對 (`similarity`)

系統會**自動識別**輸入為文字、圖片路徑或音訊路徑，跨模態自由比對：

**文字 vs 文字**：
```bash
cargo run -- similarity "蘋果是一家知名的科技公司，生產 iPhone 和 Mac 電腦" "Apple 開發了 iOS 作業系統以及各種消費電子產品"
```

**文字 vs 圖片（跨模態）**：
```bash
cargo run -- similarity "A red square graphic with blue background" docs/test_image.ppm
# 輸出：Cosine Similarity: ~0.7789
```

**文字 vs 音訊（跨模態）**：
```bash
cargo run -- similarity "A continuous sine wave sound frequency tone" docs/test_tone.wav
# 輸出：Cosine Similarity: ~0.6303
```

---

### 3. 目錄多模態索引 (`index`)

掃描資料夾，自動將 `.md`、`.txt`、`.rs`、圖片（`.jpg`, `.png`, `.ppm`）與音訊（`.wav`、`.mp3`、`.m4a`、`.flac`、`.ogg` 等）編碼並建立統一索引庫。長錄音會依片段各自建檔（ID 形如 `memo.m4a#t=9.0,17.0`，metadata 含 `start_secs`/`end_secs`），搜尋結果可直接定位到錄音中的時間點；用長錄音當查詢時，則取各片段向量的平均。`--max-file-size` 限制文字檔大小（預設 200 KB），圖片上限 50 MiB、音訊上限 100 MiB；超限的檔案會列為 skipped 並保留舊索引：

```bash
cargo run --release -- index --dir docs --output vector_store.json
```

**增量索引**：重跑 `index` 只處理有變動的檔案。

- 每筆資料的 metadata 會記錄來源檔案的絕對路徑（`file_path`）與內容雜湊（`content_hash`，BLAKE3）。
- 雜湊沒變的檔案直接跳過；有變的檔案會整批替換舊片段（檔案變短時，多出來的舊片段也會一併刪除）；資料夾裡已刪除的檔案會從索引移除。
- 只會動到這次掃描的資料夾底下的資料，所以多個資料夾可以共用同一個索引。
- 沒有任何變動時不會載入模型，一次同步不到一秒。
- 某種檔案的編碼器沒載入時（例如缺少視覺模型），該類檔案的舊資料會保留，不會被刪。
- 以 `.` 開頭的隱藏檔案與資料夾（例如 `.obsidian`、`.git`）不會被索引。
- 加上 `--reset` 會丟掉既有索引（JSON 檔或 pgvector 資料表）並全部重建。

```text
✔ 1 added, 1 updated, 1 unchanged, 1 removed (2 documents written)
```

---

### 4. 跨模態語意搜尋 (`search`)

針對索引好的資料庫進行檢索：

**用文字搜尋圖片或音訊**：
```bash
# 文字搜圖片
cargo run --release -- search --query "A red square graphic with blue background" -k 3

# 文字搜音訊
cargo run --release -- search --query "continuous sine wave frequency sound tone" -k 3
```

**用圖片作為查詢 (Image Query)**：
```bash
cargo run --release -- search --image docs/test_image.ppm -k 3
```

**用音訊作為查詢 (Audio Query)**：
```bash
cargo run --release -- search --audio docs/test_tone.wav -k 3
```

**混合搜尋（文字查詢預設）**：文字查詢會同時跑向量搜尋與關鍵字搜尋，再用 RRF（Reciprocal Rank Fusion，k=60）合併。向量負責「意思相近」，關鍵字負責「字面精確」，人名、專案代號、產品型號這類向量容易排不準的詞，靠關鍵字就能穩定命中。

```bash
cargo run --release -- search --query "陳怡君" --mode hybrid    # 預設
cargo run --release -- search --query "陳怡君" --mode vector    # 只用向量
cargo run --release -- search --query "陳怡君" --mode keyword   # 只用關鍵字（不載入模型，毫秒級）
cargo run --release -- search --query "Zephyrix" --json         # 輸出 JSON，含各排名來源
```

關鍵字規則（JSON 檔與 pgvector 完全一致）：

- 查詢切詞：英文、數字以單字為單位（轉小寫）；中日韓文字沒有空格，連續 3 字以上切成重疊的雙字詞（「咖啡豆和牛奶」→ 咖啡、啡豆、豆和、和牛、牛奶），2 字以內保留原樣。
- 在「標題 + 內容」（不分大小寫）裡做子字串比對，至少要命中三分之一的詞才算相符（避免只因為「和牛」就配到燒肉食譜），依命中詞數、出現次數排序。
- 圖片、音訊查詢沒有文字，一律使用向量搜尋。
- pgvector 後端會自動啟用 `pg_trgm`，並在 `lower(title || ' ' || content)` 上建 GIN trigram 索引，加速 3 字以上詞的比對。

輸出會標示每筆結果來自哪個排名，例如 `(vector #3 0.681 · keyword #1 2/6)`：向量排第 3、相似度 0.681；關鍵字排第 1、命中 6 個詞中的 2 個。混合模式的 Score 是 RRF 分數（約 0.016～0.033），只用來排序。

---

### 4.1 使用 PostgreSQL + pgvector 儲存索引

預設會啟用 cargo feature `pgvector`（不需要的話可用 `--no-default-features` 關閉）。`index` / `search` 加上 `--db-url`（或設定環境變數 `PGVECTOR_URL`），就會改用 pgvector 資料表，不寫 JSON 檔。資料庫需要先安裝 pgvector 擴充；程式會自動執行 `CREATE EXTENSION IF NOT EXISTS vector`，並建立資料表和 HNSW 索引（cosine）。

**密碼**：連線字串不必寫密碼。URL 沒有密碼時，程式會比照 `psql`（libpq）的規則依序找：環境變數 `PGPASSWORD` → `PGPASSFILE` 指定的檔案 → `~/.pgpass`。`~/.pgpass` 每行格式為 `主機:埠:資料庫:使用者:密碼`（可用 `*` 萬用字元），權限必須是 `600`，否則會被忽略；用 Unix socket 連線時，主機欄位要寫 `localhost` 或 `*` 才會配對到：

```bash
echo "*:5432:*:$USER:你的密碼" >> ~/.pgpass && chmod 600 ~/.pgpass
```

macOS 本機安裝（Homebrew）：

```bash
brew install pgvector                    # 含 PostgreSQL 17 / 18 版本
brew services start postgresql@18
createdb egm
```

Ubuntu / Debian 安裝：

```bash
sudo apt-get update
sudo apt-get install -y postgresql-18-pgvector postgresql-contrib
```

使用初始化腳本建立最小權限帳號、資料庫並啟用 `vector` 與 `pg_trgm`（若連線帳號非 superuser，建議先由 superuser 執行一次）：

```bash
sudo -u postgres psql -v egm_password='CHANGE_ME_STRONG_PASSWORD' < scripts/init_db.sql

# 若改走 TCP 密碼驗證（例如 macOS / 遠端主機）：
# psql -h 127.0.0.1 -U postgres -v egm_password='CHANGE_ME_STRONG_PASSWORD' -f scripts/init_db.sql

# 可選自訂資料庫與帳號名稱：
# sudo -u postgres psql -v egm_db=my_egm -v egm_user=my_user -v egm_password='CHANGE_ME' < scripts/init_db.sql
```

```bash
export PGVECTOR_URL="postgres://egm_app@localhost:5432/egm"   # 密碼放 ~/.pgpass，勿寫在 URL

# 執行真實 pgvector 整合測試（共 5 支測試）
PGVECTOR_TEST_URL="$PGVECTOR_URL" cargo test --test pg_store_tests -- --nocapture

# 建立索引（增量更新，規則同上；--reset 會先刪掉資料表再重建）
cargo run --release -- index --dir docs --table embeddings [--dimension 256] [--reset]

# 搜尋（向量維度會從資料表欄位型別 vector(N) 自動讀取）
cargo run --release -- search --query "A red square graphic" --table embeddings -k 3
```

資料表欄位：`id TEXT PRIMARY KEY, title TEXT, content TEXT, metadata JSONB, embedding vector(N)`。如果 MRL 維度和既有資料表不同，程式會報錯；請換一個 `--table`，或加 `--reset` 重建。

---

### 4.2 MCP 伺服器（讓 AI 查詢你的筆記）

`serve` 以 stdio 啟動一個 [Model Context Protocol](https://modelcontextprotocol.io) 伺服器，Claude Desktop、Claude Code 等 AI 客戶端可以直接搜尋、索引你的筆記。

| 工具 | 用途 | 需要 `--allow-dir` |
|---|---|---|
| `search_notes` | 混合搜尋（語意 + 關鍵字），回傳檔案路徑、內容、音訊時間段與命中原因 | 否 |
| `index_stats` | 索引內容統計 | 否 |
| `search_by_file` | 用圖片或錄音找相關筆記（跨模態） | 是 |
| `index_folder` | 增量索引資料夾（只處理有變動的檔案） | 是 |

**權限**：AI 只能索引、讀取 `--allow-dir` 指定的資料夾（可重複指定；`..` 與符號連結會先解析再檢查）。沒有指定時，只提供 `search_notes` 與 `index_stats`。

```bash
cargo build --release
# 先手動測試（Ctrl-D 結束）
./target/release/embedding-gemma-2 -m models serve --db-url postgres://localhost/egm --table notes --allow-dir ~/Notes
```

**加到 Claude Code**（路徑請用絕對路徑，因為客戶端啟動伺服器時的工作目錄不固定）：

```bash
claude mcp add notes -- \
  /絕對路徑/embedding-gemma-2/target/release/embedding-gemma-2 \
  -m /絕對路徑/embedding-gemma-2/models \
  serve --db-url postgres://localhost/egm --table notes --allow-dir /Users/你/Notes
```

**加到 Claude Desktop**（`~/Library/Application Support/Claude/claude_desktop_config.json`）：

```json
{
  "mcpServers": {
    "notes": {
      "command": "/絕對路徑/embedding-gemma-2/target/release/embedding-gemma-2",
      "args": ["-m", "/絕對路徑/embedding-gemma-2/models",
               "serve", "--db-url", "postgres://localhost/egm", "--table", "notes",
               "--allow-dir", "/Users/你/Notes"]
    }
  }
}
```

說明：

- 模型在第一次需要時才載入（約 0.6 秒）；關鍵字搜尋與「沒有變動」的索引不載入模型。
- 資料庫密碼一樣從 `~/.pgpass` 讀取，設定檔裡不用寫密碼。
- 也可以用 JSON 檔（`--index notes.json`，不存在會自動建立）；伺服器寫檔採「先寫暫存檔再改名」，並會偵測 CLI 在外部更新了檔案而自動重新載入。多個程式同時寫入時建議用 pgvector。
- stdout 只輸出 MCP 協定訊息，其他訊息都寫到 stderr。

### 4.3 本機 REST API

`api` 啟動一個只聽本機的 HTTP API，功能與 MCP 工具相同，給網頁、腳本或其他語言的程式呼叫。

```bash
export EGM_API_TOKEN=$(openssl rand -hex 32)   # 不設定的話，每次啟動會隨機產生並印在 stderr
./target/release/embedding-gemma-2 -m models api \
  --db-url postgres://localhost/egm --table notes --allow-dir ~/Notes
# [api] listening on http://127.0.0.1:8787
```

| 方法 | 路徑 | Body | 說明 |
|---|---|---|---|
| GET | `/health` | – | 健康檢查（不需 token，回傳 `mode`：`full` / `embed-only`） |
| GET | `/v1/stats` | – | 索引統計 |
| POST | `/v1/embed` | `{"text": "...", "task": "search-query", "title": "...", "dimension": 768}` | 生成純文字向量（無狀態；`title` 僅用於 `task: "document"`） |
| POST | `/v1/search` | `{"query": "...", "top_k": 5, "mode": "hybrid"}` | 混合搜尋（`mode`：hybrid / vector / keyword） |
| POST | `/v1/search/file` | `{"path": "/Users/你/Notes/photo.jpg", "top_k": 5}` | 用圖片或錄音搜尋（需 `--allow-dir`） |
| POST | `/v1/index` | `{"path": "/Users/你/Notes"}`（可省略） | 增量索引（需 `--allow-dir`） |

**無狀態純文字向量模式（`--embed-only`）**：只開啟 `GET /health` 與 `POST /v1/embed`，不打開任何 JSON 檔或 pgvector 資料庫，且跳過視覺／音訊編碼器並在啟動時預載文字模型（適合當作其他服務的本機 Embedding 微服務）：

```bash
./target/release/embedding-gemma-2 -m models api --embed-only
# 若是一般模式想省掉視覺／音訊模型記憶體，也可單獨加上 --text-only
```

```bash
H="Authorization: Bearer $EGM_API_TOKEN"
curl -s -H "$H" http://127.0.0.1:8787/v1/stats
curl -s -H "$H" -H "Content-Type: application/json" \
     -d '{"text":"Pod OOMKilled exit code 137","task":"document","title":"PodOOMKilled"}' \
     http://127.0.0.1:8787/v1/embed
curl -s -H "$H" -H "Content-Type: application/json" \
     -d '{"query":"北海道旅行","top_k":3}' http://127.0.0.1:8787/v1/search
curl -s -H "$H" -X POST http://127.0.0.1:8787/v1/index
```

回應是 JSON：搜尋結果在 `results` 陣列，每筆含 `id`、`rank`、`title`、`file_path`、`modality`、`content`、`score`、`vector_rank` / `vector_score`、`keyword_rank` / `keyword_score`，音訊另有 `start_secs` / `end_secs`。錯誤格式為 `{"error": {"code": "...", "message": "..."}}`，狀態碼 400（參數錯誤）、401（token）、403（Host）、404、405、413（body 超過 1 MB）、415（不是 JSON）、500（執行失敗）。

安全設計：

- **只能聽 loopback**：`--listen` 預設 `127.0.0.1:8787`，給 `0.0.0.0` 或區網 IP 會拒絕啟動；只有明確加上 `--allow-non-loopback`（給容器用）才允許。
- **一定要 token**：即使只聽本機，瀏覽器裡任何網頁都能對 `localhost` 發請求，所以 `/v1/*` 都要 `Authorization: Bearer <token>`（比對採固定時間）。
- **檢查 Host header**：`/v1/*` 必須是 `localhost`、`127.0.0.1`、`[::1]`，或 `--allowed-host` 明確加入的名稱，擋掉 DNS rebinding 攻擊；`GET /health` 豁免 `Host` 檢查（方便 K8s kubelet Pod IP 探針），且若推論 worker 退出會回 `503`。
- 不送 CORS header，瀏覽器跨網域讀不到回應。
- 限制同時最大 TCP 連線數（預設 `128`，超限立即丟棄）與有界 worker 佇列（預設 `16`，滿載回 `503`），並監聽 `SIGINT` / `SIGTERM` 執行優雅關閉（預設寬限 `10s`；閒置 keep-alive 連線立即關閉，Full 模式下執行中的大資料夾 `/v1/index` 仍會等當前任務結束，可能超過 K8s 預設 30s 寬限，`--embed-only` 不受影響）。
- 請求依序處理（模型一次處理一個請求）。

### 4.4 Docker

專案附有 `Dockerfile` 與 `compose.yaml`（內含 pgvector 資料庫 + REST API）。

```bash
cp .env.example .env            # 填入 POSTGRES_PASSWORD、EGM_API_TOKEN、NOTES_DIR
./scripts/download_models.sh    # 模型放在主機上，以唯讀方式掛進容器
docker compose up -d --build

# 第一次建索引（之後也可以用 API 的 POST /v1/index）
docker compose run --rm egm index --dir /notes --table notes

curl -s -H "Authorization: Bearer $EGM_API_TOKEN" http://127.0.0.1:8787/v1/stats
```

| 項目 | 說明 |
|---|---|
| 映像檔 | `runtime`（預設，不含模型，掛載到 `/models`）與 `full`（內含模型，模型層約 500 MB）：`docker build --target full -t embedding-gemma-2:full .` |
| 基底 | Debian trixie（glibc），以非 root 使用者 `egm` 執行；ONNX Runtime 在 build 時自動下載，支援 amd64 與 arm64。runtime 映像檔約 210 MB |
| 掛載 | `/models`（模型，唯讀）、`/notes`（筆記，唯讀）、`/data`（工作目錄，使用 JSON 索引時存放） |
| 網路 | 容器內綁 `0.0.0.0:8787`（`EGM_ALLOW_NON_LOOPBACK=true`），僅發布到主機 loopback `127.0.0.1:${EGM_PORT:-8787}:8787`（可由 `.env` 的 `EGM_PORT` 調整，預設 `8787`），所以仍然只有本機連得到；token 照樣必要 |
| 其他服務呼叫 | 同一個 compose 裡的服務可以用 `http://egm:8787`（`EGM_ALLOWED_HOSTS=egm`） |
| 資料庫 | `pgvector/pgvector:pg18`，資料存在 `pgdata` volume；密碼透過 `PGPASSWORD` 傳入，不寫在連線字串裡 |

**macOS + Colima 注意事項**

- 編譯需要較多記憶體，Colima 預設的 2 GB 會在 build 途中當掉，建議 `colima start --cpu 4 --memory 8`。
- Colima 預設只分享家目錄給虛擬機，`NOTES_DIR`、`MODELS_DIR` 要放在家目錄底下，否則容器裡會看到空資料夾。
- 用 Homebrew 安裝的 compose，`docker compose` 會出現 `unknown command`：在 `~/.docker/config.json` 加上 `"cliPluginsExtraDirs": ["/opt/homebrew/lib/docker/cli-plugins"]`，或直接改用 `docker-compose`。

**在容器裡跑 MCP**（Claude Desktop / Claude Code 設定的 command 改用 docker）：

```bash
claude mcp add notes -- docker compose -f /絕對路徑/embedding-gemma-2/compose.yaml \
  run --rm -T egm serve --table notes --allow-dir /notes
```

注意：容器內索引的檔案路徑是容器路徑（`/notes/...`）。同一個資料表不要同時用主機 CLI（主機路徑）和容器建索引，否則同一份筆記會被當成兩個不同的來源。

可透過環境變數設定的參數：`EGM_MODEL_DIR`、`EGM_API_TOKEN`、`EGM_LISTEN`、`EGM_ALLOW_NON_LOOPBACK`、`EGM_ALLOWED_HOSTS`、`EGM_EMBED_ONLY`、`EGM_TEXT_ONLY`、`EGM_INTRA_THREADS`、`EGM_MAX_EMBED_TOKENS`（預設 `1024`，`0` 不設 API 上限）、`PGVECTOR_URL`、`PGPASSWORD`。

### 5. 互動式 REPL (`interactive`)

模型保持在記憶體中，提供即時無延遲的測試介面：

```bash
cargo run -- interactive
```

在提示字元下支援指令：
* `:sim <文字或路徑1> | <文字或路徑2>`：比對兩者相似度（支援跨模態）
* `:embed <文字>`：生成文字向量
* `:image <圖片路徑>`：生成圖片向量
* `:audio <音訊路徑>`：生成音訊向量
* `<直接輸入文字>`：以搜尋任務前綴生成向量
* `:quit` 或 `:exit`：離開

---

### 6. 效能基準測試 (`benchmark`)

以 release 最佳化編譯模式評測本機推論延遲與 QPS：

```bash
cargo run --release -- benchmark --iterations 20
```

跨平台 CPU 實測結果：

| 硬體平台 | CPU 限制 | `EGM_INTRA_THREADS` | 26 tok (p50) | 158 tok (p50) | 808 tok (p50) | Peak RSS（embed-only，最長 808 tok） |
|---|---|---:|---:|---:|---:|---:|
| **Apple Silicon M 系列**（Release） | 不限 | 預設 | **19.06 ms**（52.45 QPS；測試文字長度未記錄，不宜直接對照） | — | — | —（Audio ~78 ms） |
| **Intel NUC 11 `i7-1165G7`**（4C/8T） | 1 核 | `1` | **91 ms** | 428 ms | 2,781 ms | **~490 MB** |
| **Intel NUC 11 `i7-1165G7`**（4C/8T） | 1 核 | `2` | 98 ms | 486 ms | 3,108 ms | ~490 MB |
| **Intel NUC 11 `i7-1165G7`**（4C/8T） | 1 核 | 未設定 | 107 ms | 686 ms | 4,842 ms | ~490 MB |
| **Intel NUC 11 `i7-1165G7`**（4C/8T） | **2 核** | **`2`** | **50 ms**（~20 QPS） | **239 ms** | **1,562 ms** | **~490 MB** |
| **Intel NUC 11 `i7-1165G7`**（4C/8T） | 不限 | `4` | 36 ms | 167 ms | 1,009 ms | ~490 MB |
| **Intel NUC 11 `i7-1165G7`**（4C/8T） | 不限 | `8` | 30 ms | 144 ms | 881 ms | ~490 MB |

> **記憶體**：輸入接近 1,024 tok 上限時，容器內實測 Peak RSS 約 **620 MiB**，Memory limit 建議 `1Gi`。
>
> **容器限核建議**：`EGM_INTRA_THREADS` 須與容器 CPU limit 核心數 **1:1 對齊**（設太多會因 CFS throttling 變慢，例如 1 核配 8 緒短文慢至 195 ms）。建議 `replicas: 1`、`CPU limit: 2000m` + `EGM_INTRA_THREADS=2`（不限核 8 並發短文：單副本 8 緒 ~27 QPS vs 8 副本 × 1 緒 ~33 QPS，多開僅提升 ~20% 卻佔 8 倍記憶體）。

---

## 🛠️ 作為 Rust Library 使用

在您的 `Cargo.toml` 中引入本 crate：

```rust
use embedding_gemma_2::{
    cosine_similarity, EmbeddingGemma, TaskType,
};

fn main() -> anyhow::Result<()> {
    // 1. 初始化多模態模型（自動加載 models/ 目錄下的語言、視覺與音訊編碼器）
    let mut model = EmbeddingGemma::new("models")?;

    // 2. 編碼文字查詢（長度上限支援至 8,192 tokens）
    let text_emb = model.encode("A red geometric shape", TaskType::SearchQuery, Some(512))?;

    // 3. 編碼圖片（純 Rust 圖像縮放與 patch 前處理）
    let img_emb = model.encode_image("docs/test_image.ppm", None, Some(512))?;

    // 4. 編碼音訊（純 Rust 聲學 STFT 與梅爾頻譜分析）
    let audio_emb = model.encode_audio("docs/test_tone.wav", None, Some(512))?;

    // 5. 計算跨模態餘弦相似度
    let text_img_sim = cosine_similarity(&text_emb, &img_emb)?;
    println!("文字與圖片相似度: {:.4}", text_img_sim);

    let img_audio_sim = cosine_similarity(&img_emb, &audio_emb)?;
    println!("圖片與音訊相似度: {:.4}", img_audio_sim);

    Ok(())
}
```

---

## 🧪 執行單元測試

專案包含完整的單元測試套件，涵蓋前綴規格、MRL 截斷正規化、圖片長寬比演算法、聲學梅爾濾波器組及向量儲存庫：

```bash
cargo test
```

---

## 📜 授權

* 模型權重採用 Apache-2.0 授權。
* 本 Rust 實作專案採用 MIT 授權。

---

## Subdirectories & System Boundaries
- [src](./src/README.md) — Core Rust library and CLI binary (`lib.rs`, `task.rs`, `model.rs`, `vision.rs`, `audio.rs`, `vector_store.rs`, `pgpass.rs`, `pg_store.rs`, `store.rs`, `indexer.rs`, `search.rs`, `mcp.rs`, `http.rs`, `main.rs`).
- [scripts](./scripts/README.md) — Idempotent model provisioning script (`download_models.sh`) fetching Q4 ONNX models and tokenizer/config artifacts from Hugging Face.

## Global Invariants
- **5-Input ONNX Tensor Contract & Global Environment**: All main-model `session.run` calls share one process-global `ort::Environment` (`OnceLock`, `AutoDevicePolicy::PreferCPU`) and supply all 5 named inputs (`input_ids`, `attention_mask`, `image_features`, `video_features`, `audio_features`) with `(0, 512)` zero tensors for unused modalities (`[src/model.rs:EmbeddingGemma::run_media]`, `[src/model.rs:EmbeddingGemma::encode_raw_batch]`).
- **MRL & Cross-Backend Vector Dimension Consistency**: `truncate_and_normalize` returns an `Err` when `target_dim == 0 || target_dim > vector.len()` (`1..=768` for `BASE_EMBEDDING_DIM`) with `1e-12` L2 norm floor; `VectorStore` and `PgVectorStore` enforce uniform vector dimensions across stored documents and queries (`[src/vector_store.rs:VectorStore::add]`, `[src/pg_store.rs:PgVectorStore::setup]`).
- **Hybrid Search Parity**: `VectorStore` and `PgVectorStore` share identical CJK bi-gram tokenization, `num_terms.div_ceil(3).max(1)` minimum-term thresholds, `RRF_K = 60.0` fusion, and deterministic ranking tie-breakers (`[src/search.rs]`, `[src/pg_store.rs]`).
- **Incremental Content Fingerprinting**: `indexer::fingerprint` hashes `BLAKE3(INDEXER_VERSION || 0x00 || file_bytes)` and `sync_sources` only mutates changed/removed sources under the canonicalized root (`[src/indexer.rs:sync_sources]`).
- **Server Security & Stdio Isolation**: `serve` keeps `stdout` strictly for newline-delimited JSON-RPC (`eprintln!` for diagnostics) and restricts file/folder MCP tools to canonicalized `--allow-dir` roots (`[src/mcp.rs]`); `api` enforces loopback-only binding unless `--allow-non-loopback` is set, constant-time BLAKE3 Bearer token checks on `/v1/*`, `Host` header allowlisting, `1 MiB` body limits, and zero CORS headers (`[src/http.rs]`).

## Global Side Effects
- **Model Provisioning & Inference**: `scripts/download_models.sh` fetches 11 artifacts from `huggingface.co` into `models/`; runtime commands load ONNX sessions and `tokenizer.json` from `models/` and execute CPU inference.
- **Store & Filesystem Persistence**: `index` and MCP/HTTP indexing scan directories, write atomic sibling temp-file renames for JSON stores (`[src/store.rs:Store::finish]`), or execute PostgreSQL DDL (`CREATE EXTENSION`, `CREATE TABLE`, `CREATE INDEX`, `DROP TABLE` on `--reset`) and transactional upserts/deletes (`[src/pg_store.rs]`).
- **Process I/O & Network Listeners**: `serve` reads/writes JSON-RPC over `stdin`/`stdout`; `api` binds an `axum`/`hyper` HTTP/1.1 TCP listener (default `127.0.0.1:8787`, delegating inference/DB calls to a dedicated OS worker thread) and uses `getrandom` to generate an ephemeral Bearer token printed to `stderr`.

## System Verification
- Run: `cargo test` (from `embedding-gemma-2` root; runs pure-logic unit/HTTP/MCP/indexer/search/pgpass tests without requiring ONNX model files; run `PGVECTOR_TEST_URL=postgres://localhost/egm cargo test --test pg_store_tests` for PostgreSQL integration tests)
