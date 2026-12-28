Dự án CDC - Conflict Detection and Classification trong 2 bản revison của Wikipedia

## Cấu trúc

```
CDC/
├── .env                      # cấu hình LLM + embedding (không commit)
├── dataset/
│   └── data/                 # bản copy đầy đủ HKGC dataset_synth (65 bài, dùng toàn bộ để eval)
├── common/
│   ├── llm.py                # client LLM/embedding dùng chung + đếm request/token
│   ├── evaluate.py           # chấm điểm chuẩn theo annotation HKGC (mọi phương pháp)
│   ├── parse.py              # chia đoạn đúng như HKGC (+ bảng, infobox)
│   ├── sections.py           # ghép section của WikiSTAR (fetch + linker) + chiếu nhãn xuống đoạn
│   ├── data.py               # đọc annotation, các đơn vị của bài gốc
│   ├── length_analysis.py    # điểm theo độ dài section, cho mọi phương pháp
│   ├── diff.py               # diff mức câu: hunk + từ bị đổi (diff+LLM và KGC dùng chung)
│   ├── labels.py             # định nghĩa nhãn gửi LLM (lấy từ taxonomy của WikiSTAR + PARAPHRASE)
│   └── llm_json.py           # đọc JSON từ output LLM
├── kgc/                      # KGC (v0 vs vk, cùng đầu vào/đầu ra với WikiSTAR)
│   ├── run.py                # pipeline + CLI
│   ├── chunking.py           # cắt chunk theo token như MiniRAG (1200, chồng lấn 100)
│   ├── facts.py              # trích fact (định dạng KGC cũ) -> node + cạnh của đồ thị
│   ├── minirag.py            # đồ thị thực thể–section (gộp kiểu MiniRAG); record MiniRAG cho --extract records
│   ├── graphdiff.py          # so đồ thị -> nhãn (không có LLM phân loại)
│   ├── values.py             # so giá trị ngày / khoảng thời gian / số đã chuẩn hóa
│   └── ...                   # graph.py, compare.py, extract.py, verify.py: cho --label llm
├── baseline/
│   ├── wikistar/
│   │   ├── run.py            # baseline WikiSTAR
│   │   ├── taxonomy/         # taxonomy nhãn HKGC theo định dạng CSV của WikiSTAR
│   │   └── wikistar_src/     # prompt + parser copy nguyên văn từ WikiSTAR (MIT)
│   └── diff_llm/
│       └── run.py            # baseline đối chứng: diff câu + LLM, không KG
└── result/
    └── <phương pháp>/<model>/   # kết quả từng lần chạy
```

## Cài đặt

Cần `requests` và `tiktoken` (KGC cắt chunk bằng tokenizer gpt-4o giống MiniRAG; baseline không cần `tiktoken`). Prompt và parser của WikiSTAR đã được copy nguyên văn vào `baseline/wikistar/wikistar_src/` (kèm LICENSE và sha256 trong README của thư mục đó), nên CDC chạy độc lập, không cần repo WikiSTAR.

```bash
pip install requests tiktoken
```

Điền `CDC/.env`. Endpoint phải tương thích OpenAI. `*_URL_BASE` là phần URL đứng trước `/chat/completions` hoặc `/embeddings`, thường kết thúc bằng `/v1`. Script tự nối thêm đuôi này:

```
LLM_URL_BASE=https://api.openai.com/v1
LLM_MODEL_NAME=gpt-5-mini
LLM_API_KEY=sk-...

EMBEDDING_URL_BASE=https://api.openai.com/v1
EMBEDDING_MODEL_NAME=text-embedding-3-small
EMBEDDING_API_KEY=sk-...
```

## Baseline WikiSTAR

Chạy pipeline WikiSTAR (fetch → linking → prompt → LLM) trên từng cặp `(v0, vk)`, mặc định `vk ∈ {v1, v2, v3}`. Prompt, parser và logic giữ nguyên WikiSTAR; nhãn dùng của HKGC. Chi tiết những gì giữ nguyên và những gì phải đổi nằm ở docstring đầu file `baseline/wikistar/run.py`.

Chạy từ thư mục cha của `CDC/` (hoặc đổi đường dẫn cho phù hợp):

```bash
# 1. Kiểm tra nhanh: chỉ dựng prompt, không gọi LLM (embedding không bắt buộc)
python CDC/baseline/wikistar/run.py --dry-run

# 2. Chạy thử trên 2 bài
python CDC/baseline/wikistar/run.py --limit-docs 2

# 3. Chạy đầy đủ trên cả 65 bài
python CDC/baseline/wikistar/run.py
```

Các tuỳ chọn hay dùng:

| Cờ | Mặc định | Ý nghĩa |
|---|---|---|
| `--data` | `CDC/dataset/data` | thư mục dữ liệu (`*_annotations.jsonl` + `revisions/`) |
| `--versions` | `v1 v2 v3` | các version so với `v0` |
| `--out` | `CDC/result/wikistar` | thư mục kết quả; mỗi model một thư mục con |
| `--workers` | `4` | số request LLM song song |
| `--limit-docs N` | — | chỉ chạy N bài đầu |
| `--dry-run` | tắt | dựng prompt, ghi `prompts.jsonl`, không gọi LLM |
| `--single-label` | tắt | mỗi section chỉ giữ nhãn đầu tiên trong câu trả lời của model (prompt không đổi); kết quả ghi vào `<model>/single_label/` |
| `--lenient-parse` | tắt | parse lại theo khối `{...}` cuối nếu parser WikiSTAR thất bại (**lệch khỏi WikiSTAR**, chỉ dùng để so sánh) |
| `--title-threshold` / `--content-threshold` / `--lookback` | `0.8` / `0.99` / `1000` | ngưỡng linking của WikiSTAR |

Response của LLM được cache trong `llm_cache.jsonl`. Chạy lại cùng model sẽ không gọi lại LLM (embedding thì vẫn gọi).

### Kết quả

Trong `CDC/result/wikistar/<model>/`:

| File | Nội dung |
|---|---|
| `predictions.jsonl` | mỗi section có thay đổi một dòng: kiểu match của linking, section được ghép làm bản trước, response gốc, nhãn đã parse, `Pred_Names` |
| `paragraph_predictions.jsonl` | dự đoán đã chiếu xuống từng đoạn văn HKGC (đơn vị chấm điểm) |
| `metrics.json` | toàn bộ chỉ số đánh giá + thông tin lần chạy |
| `llm_cache.jsonl` | cache response |
| `prompts.jsonl` | chỉ có khi `--dry-run` |

### In kết quả đánh giá

Báo cáo được in ra ở cuối mỗi lần chạy. Để in lại từ một lần chạy đã xong (không gọi API):

```bash
python CDC/baseline/wikistar/run.py --eval-only CDC/result/wikistar/<model>/metrics.json
```

Báo cáo gồm phần **chấm chuẩn theo annotation HKGC** (mục *Chấm điểm chuẩn* bên dưới), thông tin lần chạy và **LLM usage**.

### Cách WikiSTAR được chấm

WikiSTAR gán nhãn cho cả section, còn HKGC gán nhãn từng đoạn văn. Nhãn của section được chiếu xuống các đoạn văn của nó (`project_to_paragraphs` trong `common/sections.py`, dùng chung cho mọi phương pháp):

| Đoạn văn | Dự đoán |
|---|---|
| giống hệt nhau ở `v0` và `vk` | `NONE` |
| có thay đổi, section được gán nhãn conflict | tập nhãn của section |
| có thay đổi, section được gán nhãn 11 (sửa nhưng không thay đổi nội dung) | `PARAPHRASE` |
| có thay đổi nhưng section không được gửi cho LLM (ví dụ section trùng tên bị ghi đè) | `NONE` |

Mọi đoạn có thay đổi trong cùng section nhận chung tập nhãn của section: đó là độ chi tiết của WikiSTAR, và bộ chấm tính FP cho mỗi nhãn sai. Response không parse được tính là nhãn 11.

Trần điểm của WikiSTAR khi LLM trả lời đúng hoàn toàn ở mức section (kiểm tra bằng oracle): accuracy 0.991, micro-F1 conflict 0.973 trên v1–v3. Phần thiếu đến từ 12 dòng có nhãn conflict nhưng văn bản không đổi và 2 đoạn thuộc section trùng tên.

### Lưu ý về dữ liệu

Bài toán training-free nên **toàn bộ 65 bài đều dùng để đánh giá**; trường `split` trong annotation bị bỏ qua.

HKGC có 13 dòng gán nhãn conflict nhưng `text_old == text_new` (12 dòng thuộc v1–v3). Các dòng này **được giữ nguyên trong gold** như annotation; số lượng được báo trong `metrics.json` → `data_notes`.

## Ghép section (dùng chung cho mọi phương pháp)

Cả ba phương pháp (WikiSTAR, diff + LLM, KGC) xử lý **cùng các cặp section**, do cùng một đoạn code tạo ra: `common/sections.py`, bản port bước *fetch* và `FlexibleRevisionLinker` của WikiSTAR.

- **Fetch:** tách v0 và vk thành section theo heading. Chỉ giữ section của vk có nội dung khác v0, hoặc có tên mới.
- **Linking:** với mỗi section của vk, tìm section trước đó theo tên (Levenshtein ≥ 0.8) **hoặc** nội dung (cosine embedding ≥ 0.99). Bước này **không dùng LLM**; nó chỉ cần model embedding (`EMBEDDING_*`), và lượt gọi embedding không tính vào chi phí LLM. Trên HKGC, 538/538 section được ghép theo tên.
- Section không tìm được section trước → `NO_CHANGE`. WikiSTAR cũng chỉ có thể ra nhãn này, vì taxonomy cho section mới là rỗng.
- **Chiếu nhãn xuống đoạn** (`project_to_paragraphs`, giống nhau cho cả ba): đoạn không đổi → `NONE`; đoạn có đổi → nhãn conflict của section, hoặc `PARAPHRASE` nếu section là `NO_CHANGE`.

Vì cùng bước ghép và cùng cách chiếu nhãn, **trần điểm khi LLM đúng hoàn toàn ở mức section là như nhau** cho cả ba phương pháp (micro-F1 conflict 0.973, xem *Cách WikiSTAR được chấm*). Muốn cải thiện bước ghép thì sửa `common/sections.py`, cả ba phương pháp sẽ đổi theo.

## Baseline đối chứng: diff + LLM (không KG)

`baseline/diff_llm/run.py` là bản đối chứng cho KGC: cùng cặp section, cùng hunk diff, cùng định nghĩa nhãn, nhưng **không có fact và KG**. Khoảng cách giữa hai phương pháp là phần mà fact và KG đóng góp.

Cho mỗi section có thay đổi của mỗi cặp `(v0, vk)`:
1. diff câu giữa section cũ và section mới (`common/diff.py`); không còn hunk → `NO_CHANGE`;
2. 1 request: hunk (câu cũ, câu mới, từ bị đổi) và định nghĩa nhãn (`common/labels.py`: các định nghĩa trong taxonomy của WikiSTAR, cộng `PARAPHRASE`), trả về tập nhãn của section;
3. chiếu xuống đoạn như WikiSTAR.

```bash
python CDC/baseline/diff_llm/run.py --dry-run
python CDC/baseline/diff_llm/run.py --limit-docs 2
python CDC/baseline/diff_llm/run.py
python CDC/baseline/diff_llm/run.py --single-label   # một nhãn mỗi section, ghi vào <model>/single_label/
python CDC/baseline/diff_llm/run.py --eval-only CDC/result/diff_llm/<model>/metrics.json
```

Toàn bộ dữ liệu: 538 section có thay đổi, 535 request (3 section không còn hunk). Kết quả: `CDC/result/diff_llm/<model>/` (`predictions.jsonl` theo section, `paragraph_predictions.jsonl`, `metrics.json`, `llm_cache.jsonl`).

## KGC: SLM chỉ trích xuất, KG quyết định nhãn

Mục tiêu là chạy được với **SLM**. WikiSTAR đưa nguyên section cũ và section mới vào một prompt, rồi bắt model vừa đọc vừa phân loại. Section càng dài thì việc này càng khó với model nhỏ. KGC chia việc ra:
- SLM chỉ **trích fact** từ những đoạn ngắn; đồ thị được dựng và gộp theo kiểu MiniRAG;
- **nhãn do phép so đồ thị quyết định**, không có lần gọi LLM nào để phân loại.

`kgc/run.py` nhận cùng đầu vào với WikiSTAR (`v0` và `vk`), dùng cùng bước ghép section, dự đoán đa nhãn như WikiSTAR, và được chấm bằng cùng bộ chấm. Cache LLM nằm ở `CDC/result/kgc/<model>/llm_cache.jsonl`, dùng chung cho mọi cấu hình. Kết quả của từng cấu hình nằm ở `CDC/result/kgc/<model>/<label>_<context>/` (ví dụ `kg_full/`, `kg_none/`, `llm_full/`).

**Pipeline** (`--label kg`, mặc định), cho mỗi cặp `(v0, vk)`:

1. **Ghép section** (`common/sections.py`): giống WikiSTAR, cho ra các section có thay đổi của vk kèm section trước đó.
2. **Diff câu** (`common/diff.py`): các *hunk* (câu cũ, câu mới). Không còn hunk → `NO_CHANGE`.
3. **Cắt chunk như MiniRAG** (`kgc/chunking.py`, chép `chunking_by_token_size` của MiniRAG): tokenizer `tiktoken` của gpt-4o, mỗi chunk `--chunk-tokens` (1200) token, chunk sau chồng lên chunk trước `--chunk-overlap` (100) token để giữ ngữ cảnh. Hai giá trị mặc định là của MiniRAG.
   - **KG của bài gốc** (`--context`): mỗi section của v0 được cắt **riêng**, nên không chunk nào vắt qua hai section. Text của section là **đúng text section của WikiSTAR** (infobox và bảng ở dạng bảng markdown), cùng text và cùng tên section mà phía chỗ sửa dùng. `full` lấy mọi section, `tables` chỉ lấy các dòng bảng, `none` không dựng KG. Cache dùng chung cho v1–v3.
   - **Hai bên của chỗ sửa** (`--edit-scope`): mặc định `section` cắt **cả section cũ và cả section mới**, nên đồ thị của chỗ sửa thấy toàn bộ section: hàng xóm của thực thể, các quan hệ ở câu không đổi, nhiều lần nhắc hơn để bỏ phiếu loại. Section cũ chính là section của v0, nên các chunk của nó **trùng với chunk của KG và lấy từ cache**. Chunk nào của section mới không bị sửa cũng trùng với v0, nên hai bên nhận cùng một kết quả trích. Ablation `hunks` chỉ cắt các câu bị sửa.
4. **Trích fact** (`kgc/facts.py`, `--extract facts`, mặc định): 1 request cho mỗi chunk, dùng prompt trích fact của KGC cũ (`kgc/prompts.py`, `EXTRACT_PROMPT`). SLM trả về JSON:
   ```
   {"facts": [{"subject", "relation", "object", "value", "type", "time", "evidence"}]}
   ```
   `type` là `TIME/PERSON/LOCATION/QUANTITY/EVENT/OTHER`, định nghĩa bằng chính taxonomy. `value` là **giá trị chuẩn hóa** của ngày, khoảng thời gian và số (ngày `YYYY-MM-DD` với phần chưa biết là `X`, khoảng thời gian theo ISO 8601, số dạng thuần; `kgc/values.py`).

   Code đổi mỗi fact thành phần tử của đồ thị:
   - `subject` → node thực thể **không có loại riêng**. Loại của nó lấy từ phiếu khi nó là `object` của fact khác, trong chỗ sửa hoặc trong KG của bài;
   - `object` → node thực thể có loại `type` và giá trị `value`;
   - `relation` → cạnh `subject — object`, giữ `evidence` để truy ngược;
   - `time` (khi khác `object`) → node thời gian nối với `subject` bằng cùng quan hệ.

   **Chặn sinh quá dài**: `--max-tokens` (mặc định 8192) giới hạn mỗi câu trả lời. Nếu JSON bị cắt, parser vẫn giữ mọi fact đã viết xong. Fact lặp lại (model bị lặp) chỉ tính một lần. Báo cáo in `answers_at_max_tokens` và `salvaged_answers`.

   Ablation `--extract records` dùng định dạng record của MiniRAG (`kgc/minirag.py`): `("entity"<|>tên<|>loại<|>mô tả<|>giá trị)` và `("relationship"<|>nguồn<|>đích<|>mô tả<|>từ khóa)`. Với qwen36_a3b không reasoning, định dạng này hay lặp vô hạn tới trần token.

   **Dựng đồ thị**, gộp theo luật của MiniRAG:
   - loại của thực thể lấy theo đa số phiếu trên mọi lần nhắc;
   - các cạnh giữa cùng một cặp thực thể được gộp, giữ mọi quan hệ (hoặc mô tả và từ khóa với `records`) và evidence;
   - **node thực thể nối với node section** nhắc đến nó (MiniRAG nối với chunk; ở đây chunk chỉ là phần SLM đọc). Thực thể được nhắc lại ở nhiều section là một node nối với nhiều node section; cạnh quan hệ cũng giữ các section của nó;
   - tên gọi khác được gộp bằng embedding (`--alias-threshold`), chỉ so các cặp có chung từ hoặc là chữ viết tắt của nhau;
   - giá trị có kiểu chỉ gộp khi giống hệt nhau. Chunk chồng lấn làm một thực thể được trích hai lần, và hai lần đó tự gộp vào cùng node.
5. **So đồ thị** (`kgc/graphdiff.py`) giữa đồ thị section cũ `G_old` và đồ thị section mới `G_new`. KG của bài dùng để giải tên và bỏ phiếu loại.
   - Thực thể của hai bên được **coi là một** khi: cùng node trong KG, hoặc giá trị tương thích (`1968-07-15` ~ `1968-XX-XX`), hoặc là tên gọi khác của nhau.
   - Chỉ thực thể có chữ bị diff đánh dấu là đổi mới có thể sinh ra phát hiện. Các thực thể còn lại của section cho ngữ cảnh: hàng xóm để ghép thay thế, quan hệ để so, phiếu loại.

   | Phép so đồ thị | Điều kiện | Nhãn |
   |---|---|---|
   | thay thế (*substitution*) | một thực thể cũ mất, một thực thể mới **cùng loại** thế chỗ (cùng hàng xóm trong đồ thị, hoặc cùng câu bị sửa). Nếu một bên chưa có loại (subject của fact), lấy loại của bên kia | `{TYPE}_CONFLICT` |
   | xóa (*removal*) | thực thể cũ mất, không có gì thế chỗ, section mới không còn nhắc đến nó | `INFO_LOSS` |
   | mất trích dẫn | một dấu `[^N]` của bản gốc không còn (taxonomy xếp vào INFO_LOSS) | `INFO_LOSS` |
   | đổi quan hệ | hai đầu giữ nguyên nhưng quan hệ trong câu bị sửa đổi nghĩa (embedding của `relation` < `--relation-threshold`) | `EVENT_CONFLICT` |
   | thêm mâu thuẫn KG | thực thể mới có quan hệ với một thực thể giữ nguyên, nhưng KG của bài nói quan hệ đó là với một thực thể khác cùng loại | `{TYPE}_CONFLICT` |

   Không có phát hiện nào → `NO_CHANGE` (paraphrase).
6. **Nhãn của section**: giữ mọi nhãn khác nhau (đa nhãn), rồi chiếu xuống đoạn như WikiSTAR.

Tri thức về nhãn chỉ gồm ánh xạ của taxonomy (người → PERSON, địa điểm → LOCATION, ngày → TIME, số → QUANTITY, sự kiện/quan hệ → EVENT). Không có luật riêng cho ngôn ngữ, lĩnh vực hay dataset, và không có ví dụ lấy từ dataset trong prompt.

**Ablation**
- `--context none`: không có KG của bài, chỉ còn hai đồ thị của chỗ sửa. Đo phần đóng góp của KG.
- `--edit-scope hunks`: đồ thị của chỗ sửa chỉ dựng từ các câu bị sửa. Đo phần đóng góp của ngữ cảnh section. Kết quả ghi vào `kg_<context>_hunks/`.
- `--extract records`: record MiniRAG thay cho fact. Đo ảnh hưởng của cách biểu diễn. Kết quả ghi vào `kg_<context>_records/`.
- `--label llm`: thiết kế trước đó. Trích cặp fact, rồi 1 request/section để LLM xác minh và gán loại, KG chỉ làm ngữ cảnh. Đo hiệu quả khi để LLM phân loại.
- Baseline `diff_llm`: diff câu rồi LLM phân loại, không có KG.

```bash
python CDC/kgc/run.py --dry-run                  # đếm request, không gọi API
python CDC/kgc/run.py --limit-docs 2             # chạy thử
python CDC/kgc/run.py                            # 65 bài, v1 v2 v3, --label kg --context full
python CDC/kgc/run.py --context none             # ablation: không KG của bài
python CDC/kgc/run.py --edit-scope hunks         # ablation: đồ thị chỗ sửa chỉ từ câu bị sửa
python CDC/kgc/run.py --extract records          # ablation: record MiniRAG thay cho fact
python CDC/kgc/run.py --label llm                # ablation: LLM phân loại
python CDC/kgc/run.py --eval-only CDC/result/kgc/<model>/kg_full/metrics.json
```

Tuỳ chọn: `--edit-scope` (`section`/`hunks`), `--extract` (`facts`/`records`). Siêu tham số: `--max-tokens` (8192; 0 = mặc định của server), `--chunk-tokens` (1200) và `--chunk-overlap` (100) của MiniRAG, `--alias-threshold` (0.9, gộp tên gọi khác), `--relation-threshold` (0.8, quan hệ đổi nghĩa), `--title-threshold`/`--content-threshold`/`--lookback` (của linker, giống WikiSTAR). Chỉ dùng cho `--label llm`: `--top-k`, `--max-candidates`, `--sim-threshold`.

**Số request** trên toàn bộ dữ liệu (v1–v3), sau khi bỏ prompt trùng:

| Cấu hình | KG của bài | Trích chỗ sửa | Phân loại bằng LLM | Tổng |
|---|---|---|---|---|
| `--context full` (mặc định, 847 chunk của v0) | 847 | 707 (chỉ section mới; section cũ lấy từ cache của KG) | 0 | 1.554 |
| `--context none` | 0 | 1.222 | 0 | 1.222 |
| `--context full --edit-scope hunks` | 847 | 1.106 | 0 | 1.953 |
| `--context none --edit-scope hunks` | 0 | 1.127 | 0 | 1.127 |
| WikiSTAR | – | – | 538 | 538 |

KGC tốn nhiều request hơn, nhưng **mỗi request ngắn và bị chặn trên** (chunk ≤ 1200 token, cộng khoảng 550 token hướng dẫn). Đây là điều quyết định với SLM. Số token của prompt đo từ dry-run bằng tokenizer o200k (gpt-4o); số thật phụ thuộc tokenizer của model:

| | trung bình | p50 | p90 | max |
|---|---|---|---|---|
| WikiSTAR (cả section cũ + mới) | 2.833 | 2.275 | 5.072 | **15.254** |
| KGC (mọi request, `--context full`) | 1.245 | 1.188 | 1.764 | 1.887 |

Khi chạy thật, `metrics.json` → `llm_usage.prompt_tokens_per_request` ghi phân bố này theo token của API, và `completion_tokens_per_request` ghi phân bố token output.

So token output giữa fact và record MiniRAG trên cùng các chunk, cùng trần token:
```bash
python CDC/kgc/run.py --limit-docs 10                    # fact (mặc định)
python CDC/kgc/run.py --limit-docs 10 --extract records  # record MiniRAG
```
So `output tokens per request` và `answers_at_max_tokens` của hai lần chạy (in ở cuối, hoặc dùng `--eval-only` với hai file `metrics.json`).

**Đánh giá**: dùng bộ chấm chuẩn giống WikiSTAR. Phần chẩn đoán (`kgc/evaluate.py`) in ra:
- mỗi phép so đồ thị cho ra bao nhiêu phát hiện, bao nhiêu nhãn trong đó là nhãn gold của section, và phân bố nhãn;
- với đoạn contradiction và INFO_LOSS: section có được gửi không, có phát hiện không, có đúng nhãn không;
- số đoạn PARAPHRASE mà section không có phát hiện nào.

Báo cáo in thêm thống kê KG: số node thực thể, cạnh quan hệ, node section, liên kết thực thể–section, số thực thể được nhắc ở nhiều section.

Kết quả: `predictions.jsonl` (mỗi section: nhãn, hunk, thực thể của hai bên, các phát hiện kèm phép so và câu bị sửa), `paragraph_predictions.jsonl`, `metrics.json`.

## Điểm theo độ dài section (mọi phương pháp)

`common/length_analysis.py` trả lời câu hỏi: **khi section dài ra, phương pháp nào bị giảm điểm?**
- Độ dài của một đoạn = số từ của section chứa nó trong vk + section cùng tên trong v0, tức đúng lượng văn bản WikiSTAR đưa vào một prompt.
- Chấm trên các đoạn có văn bản đổi và các đoạn gold là conflict.
- Chia nhóm theo phân vị (`--bins`, mặc định 4), nên ngưỡng lấy từ dữ liệu chứ không chọn tay.

```bash
python CDC/common/length_analysis.py \
    wikistar=CDC/result/wikistar/<model> \
    diff_llm=CDC/result/diff_llm/<model> \
    kgc=CDC/result/kgc/<model>/kg_full \
    --out CDC/result/length_<model>.json
```

Script in micro-F1 (conflict) và F1 có/không conflict theo từng nhóm độ dài cho mỗi phương pháp, kèm phân bố số token input mỗi request. Chạy cho từng kích thước model để có đường "điểm theo độ dài" cho paper.

## Đo chi phí LLM (áp dụng cho mọi phương pháp)

Mọi phương pháp (các baseline và `kgc/run.py`) gọi LLM qua `common/llm.py`, để chi phí được đo cùng một cách:

```python
from common.llm import ChatLLM, load_env, print_llm_usage

llm = ChatLLM(out_dir / "llm_cache.jsonl")
text, usage = llm.complete(prompt)              # hoặc llm.chat(messages, **params)
...
report["llm_usage"] = llm.usage.to_dict()       # ghi vào metrics.json
print_llm_usage(report["llm_usage"])
```

Các trường trong `metrics.json` → `llm_usage` (**không tính request embedding**):

| Trường | Ý nghĩa |
|---|---|
| `llm_requests` | số lần gọi LLM mà phương pháp cần (tính cả lần lấy từ cache) |
| `api_calls_this_run` | số request thực sự gửi lên API trong lần chạy này |
| `cache_hits` | số lần lấy từ cache |
| `failed_requests` | số request vẫn lỗi sau khi thử lại (không có token) |
| `prompt_tokens` | tổng token đầu vào |
| `completion_tokens` | tổng token đầu ra (gồm cả reasoning token nếu API tính vào đây) |
| `reasoning_tokens` | phần reasoning trong `completion_tokens`, nếu API có báo |
| `total_tokens` | `prompt_tokens + completion_tokens` |
| `requests_without_usage` | số response API không trả `usage`; khác 0 nghĩa là tổng token bị thiếu |
| `prompt_tokens_per_request` | phân bố token input của từng request (`mean`, `p50`, `p90`, `p99`, `max`): request có vừa context của SLM không |
| `completion_tokens_per_request` | phân bố token output của từng request: thời gian sinh, và model có bị lặp tới trần token không |

Token lấy từ trường `usage` mà API trả về, được lưu kèm trong cache. Vì vậy chạy lại (lấy từ cache) vẫn báo đúng chi phí của phương pháp, còn `api_calls_this_run` cho biết lần đó thực sự tốn bao nhiêu request. Token của từng request cũng có trong `predictions.jsonl` (trường `Usage`).

## Chấm điểm chuẩn (áp dụng cho mọi phương pháp)

`common/evaluate.py` chấm **đúng theo annotation HKGC**, không gộp và không bỏ đơn vị hay nhãn nào:

- **Đơn vị**: mỗi dòng annotation = `(doc_key, rev_new_id, paragraph_idx)`; mặc định v1–v3 của 65 bài, tức 1632 đơn vị.
- **Gold**: `error_type` (8 nhãn: `NONE`, `PARAPHRASE`, `TIME/PERSON/EVENT/QUANTITY/LOCATION_CONFLICT`, `INFO_LOSS`) và `semantic_transition` (`NO_CHANGE`, `CONTRADICTION`, `DELETE`) lấy nguyên từ dữ liệu.
- **Dự đoán**: mỗi phương pháp trả về một tập nhãn `error_type` cho mỗi đơn vị; đơn vị không có dự đoán tính là `NONE`. Chấm theo tập so với nhãn gold duy nhất: mỗi nhãn dự đoán sai bị tính một FP, `accuracy` yêu cầu tập dự đoán đúng bằng `{gold}`.
- **Chỉ số**: P/R/F1 từng nhãn, accuracy, macro-F1 (8 nhãn), macro-F1 và micro-F1 trên 6 nhãn conflict, conflict detection (có nhãn conflict hay không), cùng các chỉ số đó cho `semantic_transition` và theo từng version.

Một phương pháp mới chỉ cần tạo `preds = {(doc_key, rev_new_id, paragraph_idx): {nhãn, ...}}` rồi gọi:

```python
from common.evaluate import evaluate, gold_units, print_standard_report
report = evaluate(gold_units(annotations), preds)
```
