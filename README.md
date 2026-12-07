# 課程 FAQ LINE Bot（教材 RAG 版）

學生在 LINE 問課程問題 → 後端從**老師的課程教材（md 檔）**找出最相關的幾段 → **Gemini 只根據這幾段原文回答，並附上出處**。教材裡找不到，就誠實說不知道。

管理者（老師或助教）在網頁上傳 md；系統自動依標題切段（chunk）、算語意向量、存進 PostgreSQL（pgvector）。

```
【建庫】管理者在 /admin/kb 上傳 md
        └▶ 依標題切段（chunk）──▶ 每段轉成語意向量（Gemini embedding）──▶ 存進 PostgreSQL（pgvector）

【回答】學生 ──LINE／網頁──▶ FastAPI
        ① 問題轉成向量（Gemini embedding）
        ② 向量庫找「最相似的前 10 段」（pgvector 的 <=>，cosine 距離）
        ③ 過門檻的前 3 段「教材原文」──▶ Gemini 只根據這幾段回答
        ④ 回覆附上出處（教材的哪一章）；這次檢索到的候選段落與分數記進 chat_chunk
```

> **RAG 是什麼？** Retrieval-Augmented Generation：先「檢索」（從資料庫找出意思最接近的教材段落），再「生成」（讓 LLM 只根據找到的段落寫答案）。LLM 不會憑空編，答案都有出處。
>
> **知識從哪來？** 一律是上傳的教材原文，AI 不會自己產生 FAQ 當資料來源。舊版「手動維護 FAQ」的做法還保留著，但只在「還沒有任何教材」時使用；一上傳教材就自動停用（舊 FAQ 資料不會被刪，也不會被用來回答）。

## 1. 在自己的電腦跑起來（VS Code／Windows）

需要：Python 3.12 以上（Docker 用 3.12，開發時用 3.13 測過）、Gemini API 金鑰（<https://aistudio.google.com/apikey>）。PostgreSQL 不是必要的（不設就用本機 SQLite），但要用 pgvector 就需要 PostgreSQL，見第 3 節。

```bat
cd api
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
```

打開 `api\.env`，至少填這兩個：

| 設定 | 說明 |
|---|---|
| `ADMIN_TOKEN` | **後台密碼**，自己產生：`python -c "import secrets; print(secrets.token_urlsafe(32))"` |
| `GEMINI_API_KEY` | 計算向量與回答都要用。不填也能跑，但只剩關鍵字比對（不是 RAG） |

`DATABASE_URL` 留空 = 用 SQLite；要用 PostgreSQL 填 `postgresql://帳號:密碼@localhost:5432/faq_bot`。`LINE_CHANNEL_SECRET`／`LINE_CHANNEL_ACCESS_TOKEN` 只有接 LINE 時才需要。

```bat
python -m app.create_db      :: 建資料庫與資料表（PostgreSQL 有裝 pgvector 時，也會建好向量欄位與索引）
python -m app.seed           :: 匯入兩門範例課程（不含 FAQ；教材由網頁上傳）
python -m app.check_ai       :: （有填金鑰時）檢查金鑰與模型名稱對不對
run.bat                      :: 啟動，埠號 7777
```

打開 <http://localhost:7777/admin/kb>，輸入 `ADMIN_TOKEN`，上傳教材 md（下一節）。

## 2. 上傳教材（後台「知識庫」頁面 `/admin/kb`）

1. 選一個 UTF-8 編碼的 `.md` 檔（大小預設上限 2 MB），可以選它屬於哪門課，按「上傳並切段」。
2. 程式依**標題**把文件切成一小段一小段（chunk），每一段都記得自己的標題路徑與在原文的行號（例如 `W03 — … › 1.3 環境安裝`，第 398–404 行）。切段規則：
   - 整個章節放得下（預設 ≤ 800 字）就整段留著；放不下才往下一層標題切，還是太長才依段落切，相鄰兩段保留 200 字重疊，避免答案剛好被切在邊界。
   - 程式碼區塊（```）與表格盡量不被切成兩半；程式碼區塊裡的 `#` 註解不會被當成標題。
   - 太短的章節（< 200 字）會和相鄰章節合併，但不會跨週（最上層標題）合併。
   - 只有標題、沒有內容的章節不產生段落，上傳後會列出來（代表教材這一節還沒寫完）。
3. 切完會**自動分批計算向量**（每批 50 段，有進度條）。中途失敗（Gemini 逾時、額度用完）也沒關係：算完的批次已存好，按文件旁的「計算向量」會從沒算的接著算。
4. 上傳完成機器人就改成只根據教材回答。到下方「問問看」輸入一個問題，可以看到**每一段的相似度分數**、哪些段落有交給 Gemini、最後的回覆長什麼樣（不會寫入對話紀錄）。

管理功能：

| 想做的事 | 怎麼做 |
|---|---|
| 某段不想讓機器人用（例如只給老師看的內容） | 段落列表取消勾選「啟用」。向量不用重算，立刻生效 |
| 教材改版了 | 重新上傳同檔名的新版，勾「取代同名舊版」（舊版的段落與檢索紀錄會一起換掉） |
| 同一份內容重複上傳 | 會被擋下（比對內容的 sha256），不會重複計算費用 |
| 換了 embedding 模型或維度（`EMBED_DIM`） | 文件旁按「全部重算」 |
| 刪除一份教材 | 文件旁按「刪除」（它的段落、向量、檢索紀錄一併刪除，無法復原） |

不用網頁也可以：`POST /api/documents?filename=web.md&course=WEB`，body 直接放檔案內容；例如 `curl -X POST -H "Authorization: Bearer $ADMIN_TOKEN" --data-binary @web.md "http://localhost:7777/api/documents?filename=web.md"`，再 `POST /api/documents/{id}/embed` 算向量（Swagger：`/api/docs`）。

## 3. 向量資料庫（pgvector）

**pgvector** 是 PostgreSQL 的擴充，讓資料庫本身能存向量（`vector(768)` 型別）並用索引找「最相似的向量」，所以向量、教材原文、對話紀錄都在同一個資料庫裡，不用另外維護向量資料庫。

| 欄位 | 說明 |
|---|---|
| `chunk.embedding`（JSON） | 向量的**正本**，任何資料庫都能存 |
| `chunk.embedding_vec`（`vector(768)`） | pgvector 的搜尋用副本，加上 **HNSW 索引**（`vector_cosine_ops`）。程式啟動時自動建立；沒有 pgvector 就不建 |

查詢就是（`<=>` 是 cosine 距離，相似度 = 1 − 距離）：

```sql
SELECT chunk_id, 1 - (embedding_vec <=> :問題向量) AS score
FROM chunk WHERE is_active AND embedding_vec IS NOT NULL
ORDER BY embedding_vec <=> :問題向量 LIMIT 10;
```

**沒有 pgvector 也能用**：`VECTOR_BACKEND=auto`（預設）會自動退回「把向量讀進 Python 逐一算 cosine」。結果和 pgvector 一樣（兩種引擎的排序與分數有互相對照測試），只是段落到幾千段以上時比較慢。後台「知識庫」頁面上方的標籤會顯示目前用哪一種，`/api/health` 也有 `vector_backend`。

怎麼裝 pgvector（細節見 [DEPLOY.md](DEPLOY.md)）：

- **Docker**：`docker-compose.yml` 已經用 `pgvector/pgvector:pg16`，什麼都不用做。
- **自己的 PostgreSQL**：安裝擴充檔案後，用超級使用者（`postgres`）在這個資料庫執行一次 `CREATE EXTENSION vector;`，重新啟動程式。一般使用者沒權限建擴充，所以才需要這一步；之後程式用一般使用者就能運作。
- `VECTOR_BACKEND=pgvector` 表示「一定要用 pgvector」，用不了就啟動失敗並告訴你怎麼辦；`python` 表示一律用 Python 算。

## 4. 一個問題怎麼被回答（`app/services/docbot.py`）

1. 每位使用者每分鐘有流量限制（保護 Gemini 額度）；輸入「選單」「說明」會回說明。
2. **R（檢索）**：問題轉成向量（`RETRIEVAL_QUERY`，教材用的是 `RETRIEVAL_DOCUMENT`），向量庫找最相似的前 `CHUNK_CANDIDATES`（10）段當候選。
3. 候選先經過 `rerank()`（**目前不做事**，是預留給 cross-encoder 重排的位置），再留下相似度達到 `CHUNK_THRESHOLD` 的前 `CHUNK_TOP_K`（3）段。
4. **G（生成）**：這幾段教材**原文**交給 Gemini，規定只能根據它們回答；資料不夠就輸出 `NO_ANSWER`。教材內容被當成「資料」而不是「指令」（教材裡常有示範給 AI 的提示詞，不能被執行），學生的問題也一樣。
5. 回覆 = Gemini 的回答 + `📖 出處：【課程】章節`；找不到 = 說找不到 + 「相近的章節」。
6. 這次檢索到的前 10 名候選（分數、名次、有沒有交給 Gemini）全部寫進 `chat_chunk`，沒答出來的題目也留著，之後調門檻、算 Recall 用。

任何一步失敗，學生都看不到錯誤：

| 狀況 | 系統怎麼做 |
|---|---|
| 沒金鑰、Gemini 連不上、段落還沒算向量 | 備用：關鍵字／詞組涵蓋率比對（`LEXICAL_THRESHOLD`），直接回教材原文摘錄＋出處（原因顯示在後台「問問看」） |
| Gemini 生成失敗或逾時 | 直接回最相關那段的教材原文摘錄＋出處 |
| 相似度低於門檻 | 說找不到，列出相近的章節 |
| Gemini 看過段落後判斷答不出來（`NO_ANSWER`） | 視為找不到，不硬撐 |

**隱私**：只有「問題文字」和「被檢索到的教材段落」會送給 Google，LINE userId 不會。

## 5. 實驗：量測檢索的好壞、調整門檻（後台 `/admin/eval`，或 `python -m app.eval_retrieval`）

`CHUNK_THRESHOLD` 的預設值（0.60）只是起點，**一定要用真的教材與真的 embedding 模型量過再調**——不同教材、不同 embedding 模型的分數分布差很多。

**題庫（benchmark）**：一份固定的題目 CSV，每換一種設定（切段參數、embedding 模型、門檻）都用**同一份題庫**重跑，數字才能互相比較。

| 欄位 | 必填 | 說明 |
|---|:-:|---|
| `question` | ✔ | 學生會怎麼問（用學生自己的說法，不要照抄教材標題） |
| `expected` | ✔ | 正確答案所在段落的標題或內文裡的一段文字（要夠具體）；多個可接受的用 `|` 隔開；**教材裡沒有答案的題目留空** |
| `type` | | 題目類型（概念、除錯、口語、教材沒有…），網頁版會依類型分組統計 |
| `week`、`note` | | 週次、備註（例如「我自己問過」） |

範例：[eval/web_benchmark_v1.csv](eval/web_benchmark_v1.csv)（針對 `web.md`，53 題，其中 7 題教材沒有答案）、[eval/questions.example.csv](eval/questions.example.csv)（16 題的簡單範例）。
建議至少 30 題，其中 5～10 題是教材沒有答案的；可以先請 LLM 草擬，但要逐題確認答案真的在那一段，最好換成自己上課真的卡住過的問題。

**網頁版 `/admin/eval`**（建議）：上傳題庫 → 按「開始跑分」→ 看成績 → 改設定後再跑一次，在「歷次比較」裡對照。
每次跑分都會把**當時的設定**（向量模型、門檻、候選數、每份教材的切段參數與段落數）連同成績一起存進資料庫，
並列出依題目類型分組的成績、每一題的結果（答對／答錯章節／漏答／硬答／正確拒答），可以下載成 CSV。

**命令列版**：在 `api` 資料夾執行 `python -m app.eval_retrieval ..\eval\web_benchmark_v1.csv --out 結果.csv`，印出同樣的報告（不存進資料庫）。網頁版和命令列版用的是同一套計算，同樣的題庫與設定，數字會一樣。

兩種都會算出：
- **Recall@1／@3／@10**：正確章節有沒有出現在前 1／3／10 名；**MRR**：正確章節名次的倒數平均。
- **門檻掃描**：每個門檻下，答對、答錯章節、漏答（該答卻說找不到）、硬答（沒答案卻去答）、正確拒答各幾題，並建議一個門檻。
- **要不要加 cross-encoder 重排**：Recall@10 明顯高於 Recall@3（例如差 10 個百分點以上），代表正確段落常常在候選裡卻沒排進前 3，重排才有價值；差不多就不需要。
- **Precision@3**：交給 LLM 的前 3 段裡，正確段落佔幾成；**Weighted Score** ＝ 0.6 × Recall@3 ＋ 0.4 × Precision@3。
  只看 Recall，切越大段一定越容易「剛好包到答案」，所以比較切法時要同時看 Precision。以前的跑分也會補算這兩個數字（從存好的前 k 名重新算，不需要改資料表）。

### 5.1 切段沙盒：比較不同的段落大小／重疊（`/admin/eval` 的「②-2 切段實驗」）

正式知識庫的切法一改，LINE 上同學拿到的答案也跟著變，所以比較切法要用**沙盒**：
勾選要比較的「段落大小／重疊」（例如 200／400／800／1200 × 不重疊／重疊 25%）→ 按「開始沙盒實驗」→
系統在背景把每份教材的原文**另外切一份**、算向量、跑題庫，每一組的成績都存成一次跑分，出現在「歷次比較」和「⑤ 切法比較」長條圖。
**正式的 document／chunk 一筆都不會被改動**（程式在 `app/services/sandbox.py`）。

- **判斷正確段落的方式**：建議用「**行號**」——題目的 `note` 欄寫答案在原文的行號，例如 `web.md L1115-1153, L1227-1245`，
  段落涵蓋的行號和答案有重疊就算對。不管怎麼切，原文的行號都不會變；用 `expected` 文字判斷時，切得很小的段落可能剛好把那段文字切成兩半，被不公平地判成找錯。
  行號要對照**知識庫裡那份教材**（`/admin/kb` 的「看段落」可以看每段的行號）。
- **條件和一般跑分不同**：沙盒用原文重新切（不看段落的「停用」）、在 Python 裡逐段算 cosine（精確，不走 pgvector 的 HNSW 近似）。
  所以比較切法時，**目前的切法（例如 800／200）也要用沙盒跑一次**當基準線。
- 重疊必須小於段落大小的一半；合併門檻 `min_chars` 用目前的 `CHUNK_MIN_CHARS`，但不超過段落大小的 1/4。
  重疊只在「一個章節太長、被切成好幾段」時才有作用，所以有些切法加不加重疊，結果可能一模一樣。
- 每一組都要把整份教材重新算一次向量，段落越小越久。同一時間只跑一個沙盒；伺服器重新啟動時，進行中的沙盒會中斷（已經跑完的組別成績都留著）。
- API：`POST /api/eval/sets/{set_id}/sandbox`（`{"configs":[{"max_chars":800,"overlap_chars":200}], "match":"lines"}`）、
  `GET /api/eval/sandbox/jobs/{job_id}`（進度）、`POST /api/eval/sandbox/jobs/{job_id}/cancel`。

## 6. 後台（/admin）與對外首頁（/）

- **對外首頁 `/`**：不用登入。專案介紹、網頁版試問（不寫入紀錄）、LINE 加好友 QR code、目前收錄的教材章節（只有章節名稱與段落數，不含教材內文；被停用的段落不算）。有教材時顯示教材說法，沒有教材時顯示舊的 FAQ 說法。網頁試問旁的範例問題用 `SITE_SAMPLES` 設定（用 `|` 隔開），建議換成你上傳的教材答得出來的問題。
- **`/admin/kb`**：上面第 2 節。
- **`/admin/eval`**：上面第 5 節（實驗、跑分、歷次比較）。
- **`/admin`**：統計（回答率、👍👎、最常被檢索到的教材段落 `/api/analytics/top-chunks`、沒答出來的問題＝下一批要補進教材的）、對話紀錄，以及舊版的 FAQ 管理與「關鍵字 vs RAG」並排比較（FAQ 模式用）。

## 7. 接上 LINE

Webhook URL 要是公開的 HTTPS，結尾是 `/api/webhook`（部署方式見 [DEPLOY.md](DEPLOY.md)；開發時可用 Cloudflare Tunnel）。
LINE Developers → Messaging API → 填 Webhook URL → **Verify** 要看到 Success → 打開 **Use webhook**。
Official Account Manager → 回應設定 → **關閉「自動回應訊息」**。
答出來的回覆底下會有 **👍 有幫助／👎 沒幫助** 按鈕，按下去會記錄在對話所用的主要教材段落上（`chat_chunk.is_helpful`）。

## 8. 資料表（ER 模型）

教材 RAG 用到的三個實體（`app/models/knowledge.py`）：

```
course 1───N document 1───N chunk N───M chat      （M:N 由 chat_chunk 拆開）
                              └─ chat_chunk：每次提問檢索到的候選（score、rank、used、method、is_helpful）
```

| 表 | 重點欄位 |
|---|---|
| `document` | 一份上傳的 md：`filename`、`content_hash`（sha256，擋重複上傳）、`raw_text`（原文整份留著）、`chunk_params`（切段設定）、`course_id`（可為空） |
| `chunk` | 切出來的一段：`heading_path`（標題路徑）、`text`（原文，一字不改）、`start_line`／`end_line`、`has_code`、`is_active`（管理者可停用）、`embedding`（JSON 正本）、`embedding_model`；用 pgvector 時另有 `embedding_vec vector(768)` 與 HNSW 索引 |
| `chat_chunk` | 主鍵 (`chat_id`, `chunk_id`)；`score`（相似度）、`rank`（名次）、`used`（有沒有交給 LLM）、`method`（`vector`／`lexical`，兩種分數意義不同，調門檻只看 `vector`）、`is_helpful` |

實驗（benchmark）的四張表（`app/models/evaluation.py`）：

```
eval_set 1───N eval_question
eval_set 1───N eval_run 1───N eval_result N───1 eval_question
                                eval_result N───1 chunk（第 1 名的段落；教材重新上傳後變成 NULL，名稱另存在 top_label）
```

| 表 | 重點欄位 |
|---|---|
| `eval_set` | 一份題庫：`name`（不能重複；要改題目就另存新名稱） |
| `eval_question` | 題庫的一題：`question`、`expected`（JSON 清單，空 = 教材沒有答案）、`qtype`、`week`、`position` |
| `eval_run` | 一次跑分：成績（`recall_at_1`／`recall_at_top_k`／`recall_at_k`、`mrr`、`accuracy_at_threshold`、`best_threshold`）＋當時的設定快照（`embed_model`、`threshold`、`k`、`top_k`、`documents`）＋門檻掃描 `sweep`、`note` |
| `eval_result` | 主鍵 (`run_id`, `question_id`)；`first_hit_rank`、`top_score`、`top_chunk_id`、`top_label`、`candidates`（前 k 名） |

「這次有沒有答出來」不另存欄位：**有 `used = true` 的 `chat_chunk`（或舊的 `chat_faq`）就是答出來了**，沒有就是未回答。

舊版 FAQ 模式的資料表（`faq`、`keyword`、`faq_course`、`faq_keyword`、`chat_faq`、`chat_keyword`）與 `course`、`member`（LINE 使用者）、`chat`（每次對話）都還在；`chat` 是兩種模式共用的。

## 9. API

後台與管理 API 都要帶 `Authorization: Bearer <ADMIN_TOKEN>`（Swagger `/api/docs` 右上角 Authorize 貼上即可）。

| 方法 | 路徑 | token | 說明 |
|---|---|:-:|---|
| POST | `/api/webhook` | 簽章 | LINE 送訊息來的入口 |
| GET | `/api/health` | | 健康檢查（資料庫、向量引擎） |
| GET | `/api/courses` | | 課程列表 |
| GET | `/api/public/info` `/sections` | | 首頁用：模式、課程、收錄的教材章節（公開） |
| POST | `/api/public/ask` | | 首頁網頁試問（有限流，不寫入紀錄） |
| GET | `/api/knowledge/status` | ✔ | 目前模式、向量引擎、段落／向量數量、門檻 |
| GET/POST | `/api/documents` | ✔ | 列出教材／上傳（body 是 md 內容，`?filename=&course=&replace=`） |
| GET/DELETE | `/api/documents/{id}` | ✔ | 文件與它的段落列表／刪除 |
| POST | `/api/documents/{id}/embed` | ✔ | 分批算向量（`?limit=50`，`reset=true` 先清掉重算）；回傳 `updated`／`remaining` |
| GET/PATCH | `/api/chunks/{id}` | ✔ | 段落全文／停用或啟用（`{"is_active": false}`） |
| POST | `/api/ask` | ✔ | 試跑：回覆、前 N 名候選與分數，不寫入紀錄 |
| GET | `/api/analytics/summary` `/top-chunks` `/top-faqs` `/unanswered` `/recent` | ✔ | 統計 |
| GET/POST | `/api/eval/sets` | ✔ | 列出題庫／上傳題庫（body 是 CSV 內容，`?name=&filename=`） |
| GET/DELETE | `/api/eval/sets/{id}` | ✔ | 題庫的題目／刪除題庫（連同跑分紀錄） |
| POST | `/api/eval/sets/{id}/runs` | ✔ | 用這份題庫跑一次分（`{"note": "這次改了什麼"}`），回傳完整結果 |
| GET | `/api/eval/runs` | ✔ | 歷次跑分（`?set_id=` 只看某份題庫），比較用 |
| GET/DELETE | `/api/eval/runs/{id}` | ✔ | 某次跑分的每題結果與分類統計／刪除 |
| GET | `/api/eval/runs/{id}/csv` | ✔ | 某次跑分的每題結果（CSV，用 Excel 開） |
| POST | `/api/courses` | ✔ | 新增課程 |
| GET/POST/PUT/DELETE | `/api/faqs` … | ✔ | 舊版 FAQ 管理（FAQ 模式用） |
| POST | `/api/admin/reindex` | ✔ | 重新計算 FAQ 向量（舊版） |

## 10. 設定與測試

所有設定都在 `api/.env.example`（每一項都有註解）；教材相關的有 `KNOWLEDGE_MODE`、`VECTOR_BACKEND`、`CHUNK_*`、`LEXICAL_THRESHOLD`、`MAX_UPLOAD_BYTES`、`SITE_SAMPLES`。

```bat
cd api
pytest
```

共 290 個測試，不需要網路或金鑰（Gemini 以假的替代）：切段、上傳、算向量、檢索、回答流程、後台 API、對外首頁、命令列工具、量測工具。預設用 SQLite：280 個通過，另外 10 個需要真的 PostgreSQL 的測試會自動跳過（顯示 `s`，不是失敗）。

想在真的 PostgreSQL（含 pgvector）上跑：先建一個名稱以 `_test` 結尾的空資料庫（結尾不是 `_test` 會拒絕執行，避免誤清正式資料），用超級使用者在裡面 `CREATE EXTENSION vector;`，再設環境變數：

```bat
set TEST_DATABASE_URL=postgresql://帳號:密碼@localhost:5432/faq_bot_test
pytest
```

這樣 pgvector 的測試（欄位與 HNSW 索引、寫入、和 Python 引擎的排序／分數對照、維度不符、整個機器人跑在 pgvector 上）會一起執行。

還有 1 個測試是驗證「資料庫沒有 pgvector、或帳號沒有權限建立擴充時，會自動退回 Python 計算」。要跑它，另外建一個**沒有**裝 vector 擴充的 `_test` 資料庫，和一個不是超級使用者的帳號，設 `TEST_PLAIN_DATABASE_URL`（格式同上）；沒設就跳過。兩個變數都設時，在開發環境的結果是 287 個通過、3 個跳過（那 3 個只在 SQLite 上有意義）。GitHub Actions 的 `pytest-pgvector` 工作只設 `TEST_DATABASE_URL`，所以會少跑這 1 個。

## 11. 目前的限制（請先看，被問到可以直接講）

- **門檻是起點，不是結論**：`CHUNK_THRESHOLD` 等預設值沒有用真的教材與真的 Gemini 量過（開發環境連不到 Gemini）。上線或 Demo 前請用第 5 節的方法量一次，再調整。
- **Cross-encoder 沒有做**：目前流程是「向量檢索前 10 → 過門檻取前 3 → LLM」。`rerank()` 留好了位置，要不要加，用第 5 節的 Recall@10 與 Recall@3 差距決定。
- **只吃 md**：不處理 PDF／Word／投影片；教材要先轉成 md（標題用 `#`）。標題層級太亂或整份沒有標題，切出來的段落品質會變差。
- **還沒有「AI 草擬問題＋人工審核」**：目前的知識來源只有教材原文。若要加（每段由 AI 草擬 2～3 個學生可能的問法，當作額外的檢索線索，答案仍然是教材原文），需要先和老師確認這樣是否符合他的要求。
- **pgvector 只在 Linux 的 PostgreSQL 16（pgvector 0.6.0）上實測過**；Windows 的 PostgreSQL 要自己裝 pgvector（見 [DEPLOY.md](DEPLOY.md)），沒裝也能用（退回 Python 計算）。

## 12. Demo 建議流程（約 5 分鐘）

0. 打開首頁（`/`），給教授看「目前收錄的教材」與整體說明，用網頁試問問一題。
1. 開 `/admin/kb`，上傳老師的 md：說明「依標題切段 → 每段轉成向量存進 PostgreSQL」，點一段看全文與行號。
2. 在「問問看」問一題教材裡有的問題：指出**候選段落與相似度分數**、哪幾段交給 Gemini、最後回覆附出處（這就是 RAG 的 R 與 G）。
3. 問一題教材裡沒有的（例如「學校餐廳幾點開」）：分數都低於門檻，機器人誠實說不知道，不編答案。
4. 取消勾選一段，再問同一題：那一段不會再被用到（管理者可以控制知識範圍）。
5. 拿手機在 LINE 問一題，按 👍，回後台看統計；再講 ER：`document → chunk → chat_chunk ← chat`，以及 `embedding_vec vector(768)` 與 HNSW 索引。
6. 如果有量測結果，秀 Recall@3／Recall@10 與門檻掃描，說明門檻怎麼來的。


**LINE「輸入中…」動畫**：學生在 1 對 1 聊天室傳訊息後，機器人會先顯示三個點的載入動畫，回覆送出時自動消失。`.env` 的 `LINE_LOADING_SECONDS`（5～60，預設 30，填 0 關閉）。群組不支援；失敗不影響回答。


## 本機 embedding（用開源模型算向量，不呼叫 Gemini）

預設的向量是 Gemini 算的。設定 `EMBEDDING_PROVIDER=local` 後，**向量改由開源模型在自己的機器上算**（ONNX Runtime，不連網、不需要金鑰），只有「最後整理答案」才用 Gemini。

怎麼用（學校 VM 連不到 huggingface.co，所以模型要在你的電腦下載、再複製到 VM）：

1. **你的電腦**：`pip install huggingface_hub`，執行 `python api/tools/download_local_model.py`，會得到 `models/multilingual-e5-small/`（tokenizer.json + .onnx）。
2. 把這個資料夾複製到 VM 的 `api\models\` 底下。
3. **VM**：`pip install -r requirements-local.txt`（onnxruntime、tokenizers、numpy，沒有 PyTorch，比較小）。
4. `api/.env` 設 `EMBEDDING_PROVIDER=local`、`LOCAL_EMBED_MODEL_DIR=models/multilingual-e5-small`、`LOCAL_EMBED_DIM=384`。
5. 關掉伺服器，執行 `python -m app.embed --force`（全部重算；維度從 768 變 384，pgvector 欄位與 HNSW 索引會自動重建），再啟動。

注意：
- **相似度分數的範圍和 Gemini 不同**（e5 系列的分數普遍偏高），`CHUNK_THRESHOLD` 要用 `python -m app.eval_retrieval` 的門檻掃描重新量，不能沿用 0.60。
- 要回到 Gemini：`EMBEDDING_PROVIDER=gemini`，一樣要 `python -m app.embed --force`。
- 沒有填 `GEMINI_API_KEY` 時，檢索照常運作，回答會改成教材原文摘錄（和 Gemini 逾時時的備援相同）。
- 向量模型可以用 `python -m app.check_ai` 檢查是否載入成功。
