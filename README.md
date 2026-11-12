# EmbeddingGemma 2 Rust 多模態語意檢索應用程式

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
  * 在 CPU 上文字推論僅需 **~19ms**，吞吐量高達 **52+ QPS**；音訊推論僅需 **~78ms**。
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
│   └── download_models.sh       # 自動自 Hugging Face 下載 Q4 模型腳本
├── models/                      # 存放 ONNX 模型與分詞器檔案
│   ├── model_q4.onnx            # 語言主幹 ONNX 計算圖 (約 479KB)
│   ├── model_q4.onnx_data       # 語言主幹 Q4 量化權重 (約 166MB)
│   ├── vision_encoder_q4.onnx   # 視覺編碼器 ONNX 計算圖 (約 156KB)
│   ├── vision_encoder_q4.onnx_data # 視覺編碼器 Q4 權重 (約 104MB)
│   ├── audio_encoder_q4.onnx    # 音訊編碼器 ONNX 計算圖 (約 240KB)
│   ├── audio_encoder_q4.onnx_data  # 音訊編碼器 Q4 權重 (約 180MB)
│   └── tokenizer.json           # Gemma 2 Fast Tokenizer (約 31MB)
├── src/
│   ├── lib.rs                   # 函式庫入口，導出模組
│   ├── model.rs                 # EmbeddingGemma 多模態推論引擎與 MRL 截斷
│   ├── vision.rs                # 純 Rust 圖片前處理與 VisionEncoder
│   ├── audio.rs                 # 純 Rust 聲學 STFT/Mel 濾波器與 AudioEncoder
│   ├── task.rs                  # 任務類型與官方前綴定義 (kebab-case)
│   ├── vector_store.rs          # 多模態向量儲存庫與 Top-K 檢索實作
│   └── main.rs                  # CLI 介面（embed, search, index...）
├── docs/                        # 示範知識庫文件（包含 Markdown、圖片與音訊測試檔）
│   ├── test_image.ppm           # 示範測試圖片
│   ├── test_tone.wav            # 示範測試音訊 (正弦波音調)
│   └── test_tone.m4a            # 同一段音調的 AAC 版本（測試 symphonia 解碼）
├── tests/
│   └── multimodal_tests.rs      # 單元測試集 (MRL, 前綴, 尺寸縮放, 梅爾頻譜)
├── Cargo.toml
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

掃描資料夾，自動將 `.md`、`.txt`、`.rs`、圖片（`.jpg`, `.png`, `.ppm`）與音訊（`.wav`、`.mp3`、`.m4a`、`.flac`、`.ogg` 等）編碼並建立統一索引庫。長錄音會依片段各自建檔（ID 形如 `memo.m4a#t=9.0,17.0`，metadata 含 `start_secs`/`end_secs`），搜尋結果可直接定位到錄音中的時間點；用長錄音當查詢時，則取各片段向量的平均。`--max-file-size` 只限制文字檔，圖片與音訊不受限：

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

```bash
export PGVECTOR_URL="postgres://localhost/egm"   # 其他主機：postgres://user@host:5432/mydb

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
| GET | `/health` | – | 健康檢查（不需 token） |
| GET | `/v1/stats` | – | 索引統計 |
| POST | `/v1/search` | `{"query": "...", "top_k": 5, "mode": "hybrid"}` | 混合搜尋（`mode`：hybrid / vector / keyword） |
| POST | `/v1/search/file` | `{"path": "/Users/你/Notes/photo.jpg", "top_k": 5}` | 用圖片或錄音搜尋（需 `--allow-dir`） |
| POST | `/v1/index` | `{"path": "/Users/你/Notes"}`（可省略） | 增量索引（需 `--allow-dir`） |

```bash
H="Authorization: Bearer $EGM_API_TOKEN"
curl -s -H "$H" http://127.0.0.1:8787/v1/stats
curl -s -H "$H" -H "Content-Type: application/json" \
     -d '{"query":"北海道旅行","top_k":3}' http://127.0.0.1:8787/v1/search
curl -s -H "$H" -X POST http://127.0.0.1:8787/v1/index
```

回應是 JSON：搜尋結果在 `results` 陣列，每筆含 `rank`、`title`、`file_path`、`modality`、`content`、`score`、`vector_rank` / `vector_score`、`keyword_rank` / `keyword_score`，音訊另有 `start_secs` / `end_secs`。錯誤格式為 `{"error": {"code": "...", "message": "..."}}`，狀態碼 400（參數錯誤）、401（token）、403（Host）、404、405、413（body 超過 1 MB）、415（不是 JSON）、500（執行失敗）。

安全設計：

- **只能聽 loopback**：`--listen` 預設 `127.0.0.1:8787`，給 `0.0.0.0` 或區網 IP 會拒絕啟動。
- **一定要 token**：即使只聽本機，瀏覽器裡任何網頁都能對 `localhost` 發請求，所以 `/v1/*` 都要 `Authorization: Bearer <token>`（比對採固定時間）。
- **檢查 Host header**：必須是 `localhost`、`127.0.0.1` 或 `[::1]`，擋掉 DNS rebinding 攻擊。
- 不送 CORS header，瀏覽器跨網域讀不到回應。
- 請求依序處理（模型一次處理一個請求）。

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

實測結果（Apple Silicon M 系列 CPU）：
* **Text Latency**：**19.06 ms**
* **Throughput**：**52.45 queries/sec**
* **Audio Latency**：**~78 ms**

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
