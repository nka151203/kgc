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
│   ├── diff.py               # diff mức câu: hunk + từ bị đổi (diff+LLM và KGC dùng chung)
│   ├── labels.py             # định nghĩa nhãn gửi LLM (lấy từ taxonomy của WikiSTAR + PARAPHRASE)
│   └── llm_json.py           # đọc JSON từ output LLM
├── kgc/                      # phương pháp KG (v0 vs vk, cùng đầu vào/đầu ra với WikiSTAR)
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

Chỉ cần `requests`. Prompt và parser của WikiSTAR đã được copy nguyên văn vào `baseline/wikistar/wikistar_src/` (kèm LICENSE và sha256 trong README của thư mục đó), nên CDC chạy độc lập, không cần repo WikiSTAR.

```bash
pip install requests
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

## KGC: phát hiện xung đột bằng KG của fact

`kgc/run.py` nhận cùng đầu vào với WikiSTAR (`v0` và `vk`), dùng cùng bước ghép section, dự đoán cùng nhãn và được chấm bằng cùng bộ chấm. Cache LLM nằm ở `CDC/result/kgc/<model>/llm_cache.jsonl`, dùng chung cho mọi cấu hình; kết quả của từng cấu hình nằm ở `CDC/result/kgc/<model>/<label>_<context>[_single]/` (ví dụ `kg_full/`, `kg_full_single/`, `llm_full/`, `kg_none/`).

**Pipeline** (`kgc/run.py`, `kgc/compare.py`), cho mỗi cặp `(v0, vk)`:

1. **Ghép section** (`common/sections.py`, mục trên): các section có thay đổi của vk, mỗi section kèm section trước đó.
2. **Diff câu** (`common/diff.py`): các *hunk* (câu cũ, câu mới) kèm danh sách từ bị đổi, giống hệt baseline diff + LLM. Không còn hunk → `NO_CHANGE`.
3. **KG của bài gốc** (`--context`), dựng một lần cho mỗi bài:
   - `full` (mặc định): trích fact từ mọi đơn vị của `v0` (đoạn văn, infobox, bảng), mỗi đơn vị 1 request, có cache. Loại fact được định nghĩa bằng chính taxonomy (`common/labels.py`); mỗi fact có thêm giá trị chuẩn hóa (`value`) và thời gian chuẩn hóa (`time`);
   - `tables`: chỉ fact của infobox và bảng, đổi bằng luật, không tốn request;
   - `none`: không có ngữ cảnh.

   Đồ thị có hai loại node, theo kiểu MiniRAG (`kgc/graph.py`):
   - **node thực thể**: tên đã chuẩn hóa, các tên gọi khác được gộp bằng embedding (chỉ so các cặp tên có chung từ hoặc là chữ viết tắt của nhau); mỗi node mang loại theo vai trò của nó trong các fact của cả bài;
   - **node chunk**: đơn vị chứa fact (đoạn văn, infobox, bảng), kèm tên section.

   Cạnh *mentioned_in* nối thực thể với mọi chunk nhắc đến nó, nên một thực thể nối được tất cả các section nhắc lại nó. Cạnh fact `thực thể —quan hệ→ giá trị` được **gộp giữa các section**: cùng (thực thể, quan hệ, giá trị, thời gian) thì thành một cạnh, giữ danh sách nguồn (section, câu gốc).
4. **Trích cặp fact:** mỗi section tốn 1 request. LLM đọc các hunk và trả về các cặp `(fact cũ, fact mới)` về cùng một chi tiết, nên hai fact của một cặp thẳng hàng ngay từ đầu.
5. **So mọi trường** của cặp: `subject`, `relation`, `object`, `time`.
   - có trường khác → ứng viên *change*; chỉ có fact cũ → *removal*; chỉ có fact mới → *addition*; không có ứng viên → `NO_CHANGE`, không gọi LLM.
   - Với `--label kg`, một trường chỉ bị coi là khác **sau khi KG giải quyết**: hai tên cùng một node thực thể (đã gộp tên gọi khác) là giống nhau; ngày, giờ, khoảng thời gian và số được so theo **giá trị chuẩn hóa** mà bước trích ghi ra (`kgc/values.py`: ngày `YYYY-MM-DD` với phần chưa biết là `X`, khoảng thời gian theo ISO 8601, số dạng thuần), nên `"1968-07-15"` và `"1968-XX-XX"` tương thích. Một fact bị xóa và một fact được thêm có cùng chủ thể (node) và cùng quan hệ được ghép thành một *change*.
6. **Quyết định nhãn bằng KG** (`--label kg`, mặc định; `kgc/decide.py`). Không có luật riêng cho ngôn ngữ, lĩnh vực hay dataset; tri thức về nhãn chỉ là ánh xạ của taxonomy (ngày → TIME, số → QUANTITY, người/địa điểm → PERSON/LOCATION). Mỗi ứng viên:
   - **neo vào diff**: từ bị đổi theo diff phải nằm trong giá trị bị đổi của ứng viên, nếu không thì là nhiễu của bước trích → `same`; độ chồng lấn dùng để xếp hạng;
   - **loại**: chỗ đổi nằm trong một thực thể của bài → loại của thực thể đó theo các fact của cả bài (PERSON/LOCATION); giá trị ngày → TIME; số → QUANTITY; khoảng thời gian thuộc cả TIME lẫn QUANTITY trong taxonomy nên để LLM chọn; còn lại dùng loại do bước trích gán hoặc để LLM chọn;
   - **luật quyết định chắc chắn** (không gọi LLM), chỉ khi hai fact cùng chủ thể và cùng quan hệ: thực thể bị thay bằng một thực thể khác của bài, hoặc ngày/số bị thay bằng giá trị không tương thích → `conflict`; fact "bị xóa" nhưng vẫn còn trong section mới → `same`;
   - còn lại là **mơ hồ** → 1 request/section cho các ứng viên mơ hồ. LLM nhận hunk, định nghĩa nhãn, ứng viên, ngữ cảnh KG và **ghi chú KG** về giá trị cũ và mới (là thực thể loại gì, được nhắc ở những section nào, hay không xuất hiện ở đâu khác trong bài gốc). LLM phán `conflict`/`removed`/`same`; nếu loại đã do KG hoặc giá trị chuẩn hóa xác định thì giữ loại đó.

   `--label llm` (ablation, thiết kế trước): LLM xác minh và gán loại cho mọi ứng viên, KG chỉ làm ngữ cảnh.
7. **Ngữ cảnh từ KG** cho các ứng viên gửi LLM, bỏ qua các chunk chứa câu bị sửa:
   - các **section** khác có nhắc đến thực thể của ứng viên (qua cạnh *mentioned_in*);
   - tối đa `--top-k` (3) **fact** mà chung node thực thể, **hoặc** có giá trị chuẩn hóa tương thích với giá trị bị sửa, **hoặc** có `subject | relation` gần giống (≥ `--sim-threshold`); xếp theo thứ tự đó. Mỗi fact hiện kèm số nơi nhắc, các section và câu gốc.
8. **Nhãn của section**, xếp hạng theo độ chồng lấn với diff, quyết định chắc chắn đứng trước: `conflict` → `{TYPE}_CONFLICT`, `removed` → `INFO_LOSS`; không có → `NO_CHANGE`. `--single-label` chỉ giữ nhãn đứng đầu. Sau đó chiếu xuống đoạn như WikiSTAR.

**Một nhãn mỗi section** (`--single-label`, cả ba phương pháp): HKGC gán đúng một nhãn cho mỗi đoạn, nên một phương pháp trả 2–5 nhãn sẽ bị tính thêm false positive. Cờ này giữ một nhãn: WikiSTAR và diff + LLM giữ nhãn đầu tiên trong câu trả lời của model; KGC giữ nhãn xếp hạng cao nhất. Đây là quy tắc dựa vào hiểu biết về dữ liệu, nên báo cáo cả hai chế độ.

```bash
python CDC/kgc/run.py --dry-run                  # đếm request từng bước, không gọi API
python CDC/kgc/run.py --limit-docs 2             # chạy thử
python CDC/kgc/run.py                            # 65 bài, v1 v2 v3, --label kg --context full
python CDC/kgc/run.py --single-label             # một nhãn mỗi section
python CDC/kgc/run.py --context none             # ablation: không KG (chỉ còn luật trên giá trị có kiểu)
python CDC/kgc/run.py --label llm                # ablation: LLM quyết mọi ứng viên, KG chỉ là ngữ cảnh
python CDC/kgc/run.py --eval-only CDC/result/kgc/<model>/kg_full/metrics.json
```

Tuỳ chọn: `--label` (`kg`/`llm`), `--single-label`, `--context` (`full`/`tables`/`none`), `--top-k` (3), `--max-candidates` (số ứng viên gửi LLM mỗi section, 12), `--sim-threshold` (0.5), `--alias-threshold` (0.9), `--no-embed` (KG không dùng embedding; bước ghép section vẫn dùng), `--title-threshold`/`--content-threshold`/`--lookback` (của linker, giống WikiSTAR).

**Số request** trên toàn bộ dữ liệu (v1–v3):

| Bước | Request |
|---|---|
| KG của bài gốc (`--context full`) | 606 |
| Trích cặp fact | 533 |
| Xác minh | ≤ 535 (`--label kg`: chỉ các section có ứng viên mơ hồ) |

`--context tables` hoặc `none` bỏ hẳn dòng đầu.

Báo cáo in thêm thống kê KG: số node thực thể, node chunk, cạnh *mentioned_in*, số fact trước và sau khi gộp, số thực thể được nhắc ở nhiều section.

**Đánh giá:** dùng bộ chấm chuẩn giống WikiSTAR. Phần chẩn đoán (`kgc/evaluate.py`) cho biết nhãn gold bị mất ở bước nào:
- với đoạn contradiction: section của nó có được gửi không, chỗ sửa có nằm trong hunk không, có ứng viên không, có ứng viên chạm chỗ sửa không, LLM có xác nhận không, có đúng loại không;
- tương tự cho `INFO_LOSS`, và số ứng viên trung bình của section chứa đoạn `PARAPHRASE` (nhiễu đưa vào bước xác minh);
- với `--label kg`: mỗi luật quyết định bao nhiêu ứng viên (do luật hay do LLM), và bao nhiêu nhãn của luật đó là nhãn gold của section. Đây là số liệu cho thấy phần nào của kết quả do KG quyết định.

`marked_span_*` chỉ dùng trong phần chẩn đoán, không dùng khi dự đoán.

Kết quả: `predictions.jsonl` (mỗi section có thay đổi: nhãn đã xếp hạng, hunk, ứng viên kèm luật, độ chồng lấn, ghi chú KG, ngữ cảnh KG, phán quyết), `paragraph_predictions.jsonl`, `metrics.json`.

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
