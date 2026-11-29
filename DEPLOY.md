# 部署指南

LINE 要求 Webhook 是**公開、有效憑證的 HTTPS 網址**，所以部署的重點是：程式跑起來 + 前面有一層 HTTPS。

另外，這個版本用 PostgreSQL 的 **pgvector** 存教材的語意向量，部署時要多確認一件事：資料庫有沒有裝 pgvector（沒裝也能跑，只是退回 Python 計算，見下面「pgvector」）。

## 方式 A：Docker（建議，需要 VM 上有 Docker）

```bash
git clone <你的 repo>  &&  cd faq-linebot
cp api/.env.example api/.env       # 填 LINE、ADMIN_TOKEN、GEMINI_API_KEY（DATABASE_URL 不用管，compose 會覆蓋）
cp .env.example .env               # 填 DB_PASSWORD
docker compose up -d --build
docker compose exec app python -m app.seed    # 第一次：匯入範例課程（不含 FAQ）
docker compose logs -f app
```

接著打開 `http://主機:7777/admin/kb`，輸入 `ADMIN_TOKEN`，上傳教材 md。

檢查：`curl http://localhost:7777/api/health` 應該回 `{"status":"ok",...,"vector_backend":"pgvector"}`。
更新程式：`git pull && docker compose up -d --build`（資料在 `pgdata` 磁碟區，不會消失）。
備份：`docker compose exec db pg_dump -U faq faq_bot > backup.sql`

`docker-compose.yml` 的資料庫映像檔是 `pgvector/pgvector:pg16`（內建 pgvector）。**如果你之前用 `postgres:16-alpine` 建過資料**，不要直接換映像檔：alpine 與 Debian 的排序規則不同，舊資料的索引可能出問題。要換請先 `pg_dump` 備份，再 `docker compose down -v` 刪掉磁碟區、重新建立並匯入備份。全新的環境不用管。

## 方式 B：直接在 VM 上跑（沒有 Docker 時）

```bash
sudo apt install python3-venv postgresql postgresql-16-pgvector   # 依你的作業系統與 PostgreSQL 版本調整
cd faq-linebot/api && python3 -m venv venv && . venv/bin/activate
pip install -r requirements.txt
cp .env.example .env  # 填好 DATABASE_URL 等
python -m app.create_db && python -m app.seed
./run.sh                                         # 測試能跑；正式要用 systemd 常駐
```

`/etc/systemd/system/faq-bot.service`（路徑與使用者請改成你的）：

```ini
[Unit]
Description=Course FAQ LINE Bot
After=network.target postgresql.service

[Service]
User=ubuntu
WorkingDirectory=/home/ubuntu/faq-linebot/api
ExecStart=/home/ubuntu/faq-linebot/api/venv/bin/uvicorn app.main:app --host 127.0.0.1 --port 7777
Restart=always

[Install]
WantedBy=multi-user.target
```

```bash
sudo systemctl enable --now faq-bot && sudo systemctl status faq-bot
```

## pgvector（向量資料庫）

教材的向量存在 PostgreSQL 的 `chunk.embedding_vec vector(768)` 欄位，用 HNSW 索引找最相似的段落。程式啟動時會自動檢查：

| 狀況 | 結果 |
|---|---|
| 資料庫有 pgvector（或程式的資料庫使用者有權限建立） | 自動 `CREATE EXTENSION`、建欄位與索引，使用 pgvector |
| 資料庫沒裝 pgvector、或沒有權限建立擴充 | **不會出錯**，自動退回 Python 計算（結果相同，只是段落很多時比較慢），原因顯示在後台 `/admin/kb` 上方的「向量引擎」標籤 |
| `.env` 設了 `VECTOR_BACKEND=pgvector` | 一定要用 pgvector；用不了就啟動失敗並印出怎麼辦（不會偷偷退回） |

**檢查有沒有用上**：`/api/health` 的 `vector_backend`，或後台 `/admin/kb` 上方顯示「向量引擎：pgvector（HNSW 索引）」。也可以在資料庫裡查：`SELECT extversion FROM pg_extension WHERE extname = 'vector';`

**自己的 PostgreSQL 要怎麼裝 pgvector**（只要做一次；它不是 PostgreSQL 內建的）：

1. 安裝擴充檔案（要和你的 PostgreSQL 主版本相同）：
   - Debian／Ubuntu：`sudo apt install postgresql-16-pgvector`（16 換成你的版本）。
   - **Windows**：以系統管理員開啟「x64 Native Tools Command Prompt for VS」（要先在 Visual Studio 安裝 C++ 支援），然後（路徑與版本請換成你的；`v0.8.x` 請到 <https://github.com/pgvector/pgvector> 看最新的版本標籤）：

     ```bat
     set "PGROOT=C:\Program Files\PostgreSQL\16"
     cd %TEMP%
     git clone --branch v0.8.5 https://github.com/pgvector/pgvector.git
     cd pgvector
     nmake /F Makefile.win
     nmake /F Makefile.win install
     ```

     這是 pgvector 官方的 Windows 安裝方式（來源：pgvector README）。**我沒有在 Windows 上實測過**；編譯不過時，看 pgvector 官方 README 的 Windows 疑難排解。
2. 用超級使用者在要用的資料庫執行一次（一般使用者沒有權限建擴充）：

   ```sql
   CREATE EXTENSION vector;
   ```
3. 重新啟動程式（或執行 `python -m app.create_db`）。已經上傳過、已經算好向量的教材，啟動時會自動把向量同步到 pgvector 欄位，不用重傳。

HNSW 索引需要 pgvector 0.5.0 以上；更舊的版本沒有索引，只是查詢慢一點，結果一樣。

## 從舊版升級（已經在跑了）

1. 備份：`pg_dump`。
2. 換上新的程式檔，重新啟動。啟動時會**自動建立**新的資料表（`document`、`chunk`、`chat_chunk`），舊資料表不會動，**不需要 `--reset`**。
3. 到 `/admin/kb` 上傳教材。一上傳教材，機器人就只根據教材回答；原本的 FAQ 資料還在，但不再被用來回答，首頁也不再列出（想完全清掉可以在 `/admin` 刪除）。
4. `.env` 不用改（新增的設定都有預設值）；想調整見 `api/.env.example` 的「教材知識庫」那一段。

## 前面的 HTTPS（三選一）

| 情況 | 做法 |
|---|---|
| **學校 IIS 轉發** `/s113321002` → VM:7777 | `.env` 設 `ROOT_PATH=/s113321002`；Webhook URL = `https://學校網域/s113321002/api/webhook`；首頁 = `https://學校網域/s113321002/`；後台 = `.../s113321002/admin`；教材 = `.../s113321002/admin/kb` |
| 自己有網域與主機 | 用 Caddy 或 nginx + Let's Encrypt 反向代理到 `127.0.0.1:7777`（Caddy：`你的網域 { reverse_proxy 127.0.0.1:7777 }` 就自動 HTTPS） |
| 只是 Demo、沒有網域 | Cloudflare Quick Tunnel：`cloudflared tunnel --url http://localhost:7777`（網址每次重開都會變，要回 LINE 後台更新） |

防火牆：只需要讓反向代理對外（80/443）；7777 與 PostgreSQL 的 5432 **不要**對外開放。

## 上線前檢查清單

- [ ] `ADMIN_TOKEN` 是自己產生的長隨機字串（不要用範例）
- [ ] `.env` 沒有被 commit 進 git（`.gitignore` 已排除；GitHub 上搜尋一下確認）
- [ ] LINE channel secret / access token 沒有貼在任何公開的地方（貼過就重新發行）
- [ ] Gemini 金鑰在 Google AI Studio 設了用量上限，並確認免費額度的規則（資料可能被用於改進產品，**教材與問題都會送給 Google，不要放個資或不能公開的內容**）
- [ ] `RATE_LIMIT_PER_MIN` 有設（預設 10）；首頁網頁試問的 `PUBLIC_ASK_PER_MIN`、`PUBLIC_ASK_PER_DAY` 也確認過
- [ ] `LINE_ADD_FRIEND_URL` 填好，首頁才有 QR code
- [ ] 首頁（`/`）公開：會列出收錄的教材章節名稱（不含內文）。只給老師看的段落，在 `/admin/kb` 取消勾選「啟用」
- [ ] `SITE_SAMPLES` 換成你上傳的教材答得出來的範例問題
- [ ] 用 `python -m app.eval_retrieval` 量過檢索，並依結果調整 `CHUNK_THRESHOLD`（預設值沒有用真的教材量過）
- [ ] `python -m app.check_ai` 兩項都 ✔
- [ ] LINE 回應設定已關閉「自動回應訊息」
- [ ] 設定資料庫定期備份（`pg_dump`）

## 常見問題

- **LINE Verify 失敗** → 網址結尾要是 `/api/webhook`；`LINE_CHANNEL_SECRET` 要對；網址要是 HTTPS。
- **後台顯示「Gemini 未啟用」／機器人只回教材原文摘錄** → 沒設 `GEMINI_API_KEY`，或 `SEARCH_MODE=keyword`；摘錄是備用做法（關鍵字比對），不是 RAG。
- **上傳後「向量還沒算完」** → Gemini 逾時或額度用完。到 `/admin/kb` 文件列表按「計算向量」，會從沒算的接著算。
- **`python -m app.check_ai` 顯示模型找不到** → Google 改了模型名稱，到 Google AI Studio 查最新名稱，改 `.env` 的 `GEMINI_MODEL` / `GEMINI_EMBED_MODEL`；換了 embedding 模型要到 `/admin/kb` 按「全部重算」。
- **「向量引擎」標籤顯示 Python，我想用 pgvector** → 標籤的提示文字會寫原因（沒裝擴充、沒權限…）。照上面「pgvector」的步驟裝好、用超級使用者執行 `CREATE EXTENSION vector;`，重新啟動。
- **改了 `EMBED_DIM` 或換了 embedding 模型後，問什麼都找不到** → 舊向量和新向量不能比較。到 `/admin/kb` 對每份文件按「全部重算」。
- **機器人說找不到，但教材明明有** → 到 `/admin/kb`「問問看」問同一題，看正確段落的相似度分數：低於 `CHUNK_THRESHOLD` 就調低門檻（或換個問法）；根本沒出現在候選裡，代表切段或教材文字和問法落差太大。
