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
│   ├── paragraphs.py         # cặp đoạn (v0, vk) cho các phương pháp mức đoạn
│   ├── diff.py               # diff mức câu: hunk + từ bị đổi (diff+LLM và KGC-A dùng chung)
│   ├── labels.py             # định nghĩa nhãn gửi LLM (lấy từ taxonomy của WikiSTAR + PARAPHRASE)
│   └── llm_json.py           # đọc JSON từ output LLM
├── kgc/                      # phương pháp KG (A: v0 vs vk; B: chỉ vk)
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

WikiSTAR gán nhãn cho cả section, còn HKGC gán nhãn từng đoạn văn. Nhãn của section được chiếu xuống các đoạn văn của nó (`project_to_paragraphs` trong `run.py`):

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

## Baseline đối chứng: diff + LLM (không KG)

`baseline/diff_llm/run.py` là bản đối chứng cho KGC thiết lập A: cùng đầu vào, cùng hunk diff, cùng định nghĩa nhãn, nhưng **không có fact và KG**. Khoảng cách giữa hai phương pháp là phần KG đóng góp.

Cho mỗi đoạn của mỗi cặp `(v0, vk)`:
1. văn bản không đổi → `NONE`, không gọi LLM;
2. diff câu (`common/diff.py`); không còn hunk → `PARAPHRASE`;
3. 1 request: hunk (câu cũ, câu mới, từ bị đổi) và định nghĩa nhãn (`common/labels.py`: các định nghĩa trong taxonomy của WikiSTAR, cộng `PARAPHRASE`), trả về tập nhãn.

```bash
python CDC/baseline/diff_llm/run.py --dry-run
python CDC/baseline/diff_llm/run.py --limit-docs 2
python CDC/baseline/diff_llm/run.py
python CDC/baseline/diff_llm/run.py --eval-only CDC/result/diff_llm/<model>/metrics.json
```

Toàn bộ dữ liệu: 538 request, khoảng 0,75 triệu input token. Kết quả: `CDC/result/diff_llm/<model>/` (`predictions.jsonl`, `metrics.json`, `llm_cache.jsonl`).

**Trần điểm khi LLM đúng hoàn toàn** (kiểm tra bằng LLM giả, micro-F1 conflict): WikiSTAR 0.973, diff + LLM 0.958, KGC-A 0.952. Phần thiếu chủ yếu là 12 dòng có nhãn nhưng văn bản không đổi, và vài đoạn mà chỗ sửa không hiện ra trong diff.

## KGC: phát hiện xung đột bằng KG của fact

`kgc/run.py` có hai thiết lập. **Thiết lập A** (mặc định) nhận cùng đầu vào với WikiSTAR (`v0` và `vk`), dự đoán được cả 8 nhãn HKGC, và là phép so sánh chính với WikiSTAR. **Thiết lập B** chỉ nhìn `vk`, là bài toán khó hơn, không so trực tiếp với WikiSTAR được.

Kết quả ghi vào `CDC/result/kgc/<model>/setting_<A|B>/`. Cache LLM `CDC/result/kgc/<model>/llm_cache.jsonl` dùng chung cho cả hai thiết lập.

### Thiết lập A: so `v0` với `vk` (mặc định)

**Pipeline** (`kgc/run.py`, `kgc/compare.py`), cho mỗi cặp `(v0, vk)`:

1. **Diff câu** (`common/diff.py`): đoạn có văn bản giống hệt `v0` → `NONE`, không gọi LLM (cùng tiêu chí WikiSTAR dùng để bỏ qua section không đổi). Đoạn có đổi được diff theo câu: các *hunk* (câu cũ, câu mới) kèm danh sách từ bị đổi. Hunk giống hệt baseline diff + LLM. Đoạn không còn hunk nào (chỉ đổi khoảng trắng, dấu câu) → `PARAPHRASE`.
2. **KG của bài gốc** (`--context`):
   - `full` (mặc định): trích fact từ mọi đơn vị của `v0` (đoạn văn, infobox, bảng), dùng cùng prompt và chung cache với thiết lập B;
   - `tables`: chỉ fact của infobox và bảng, đổi bằng luật, không tốn request;
   - `none`: không có ngữ cảnh.
3. **Trích cặp fact:** mỗi đoạn có thay đổi tốn 1 request. LLM đọc các hunk và trả về các cặp `(fact cũ, fact mới)` về cùng một chi tiết, nên hai fact của một cặp thẳng hàng ngay từ đầu.
4. **So mọi trường** của cặp: `subject`, `relation`, `object`, `time`, so ở mức từ (`"1"` khác `"12"`; `"tháng 7"` và `"15 tháng 7"` coi là giống, vì chỉ cụ thể hơn).
   - có trường khác → ứng viên *change*;
   - chỉ có fact cũ → *removal*; chỉ có fact mới → *addition*;
   - đoạn không có ứng viên → `PARAPHRASE`, không gọi LLM.
5. **Ngữ cảnh từ KG:** với mỗi ứng viên, lấy tối đa `--top-k` (3) fact ở chỗ khác trong bài (trừ chính đoạn đó) mà
   - chung node thực thể (sau khi gộp alias), **hoặc**
   - chứa giá trị bị sửa, cũ hoặc mới, kể cả cụm từ bị đổi (`"15 tháng 7"`), **hoặc**
   - có `subject | relation` gần giống.
6. **Xác minh:** mỗi đoạn có ứng viên tốn 1 request. LLM nhận các hunk, định nghĩa nhãn, các ứng viên và ngữ cảnh KG của từng ứng viên, rồi trả về `conflict` (kèm loại), `removed` hoặc `same`. Nếu LLM không nêu loại thì dùng loại do bước 3 gán; nếu vẫn không có loại thì bỏ, không gán mặc định.
7. **Nhãn:** có `conflict` → `{TYPE}_CONFLICT`; nếu không, có `removed` → `INFO_LOSS`; còn lại → `PARAPHRASE`.

```bash
python CDC/kgc/run.py --dry-run                  # đếm request từng bước, không gọi API
python CDC/kgc/run.py --limit-docs 2             # chạy thử
python CDC/kgc/run.py                            # 65 bài, v1 v2 v3, --context full
python CDC/kgc/run.py --context none             # ablation: không có ngữ cảnh KG
python CDC/kgc/run.py --eval-only CDC/result/kgc/<model>/setting_A/metrics.json
```

Tuỳ chọn: `--context` (`full`/`tables`/`none`), `--top-k` (3), `--max-candidates` (số ứng viên gửi LLM mỗi đoạn, 12), `--sim-threshold` (0.5), `--alias-threshold` (0.9), `--no-embed`.

**Số request** trên toàn bộ dữ liệu (v1–v3), input token ước lượng theo số ký tự:

| Bước | Request | Input token |
|---|---|---|
| KG của bài gốc (`--context full`) | 606 | ~0,71 triệu (chung cache với thiết lập B) |
| Trích cặp fact | 536 | ~0,72 triệu |
| Xác minh | ≤ 538 | ~1,2 triệu |

`--context tables` hoặc `none` bỏ hẳn dòng đầu.

**Đánh giá:** dùng bộ chấm chuẩn giống WikiSTAR. Phần chẩn đoán (`diagnostics_a`) cho biết nhãn gold bị mất ở bước nào:
- với đoạn contradiction: chỗ sửa có nằm trong hunk không, có ứng viên không, có ứng viên chạm chỗ sửa không, LLM có xác nhận không, có đúng loại không;
- tương tự cho `INFO_LOSS`, và số ứng viên trung bình của đoạn `PARAPHRASE` (nhiễu đưa vào bước xác minh).

`marked_span_*` chỉ dùng trong phần chẩn đoán, không dùng khi dự đoán.

Kết quả: `predictions.jsonl` (mỗi đoạn có thay đổi: nhãn, hunk, ứng viên, ngữ cảnh KG, phán quyết), `metrics.json`.

### Thiết lập B: mâu thuẫn bên trong `vk` (`--setting B`)

**Bài toán:** chỉ có `vk`, không có `v0`. Tìm các đoạn của `vk` mâu thuẫn với chỗ khác trong chính tài liệu. HKGC chỉ sửa một đoạn, còn infobox, bảng và các section khác vẫn giữ sự kiện gốc. Khoảng 63% conflict có giá trị cũ vẫn còn ở chỗ khác trong `vk` (ước lượng theo chuỗi).

**Pipeline** (`kgc/run.py --setting B`):

1. `common/parse.py`: chia đoạn giống hệt HKGC (`para_idx` khớp annotation), cộng thêm bảng và infobox. `vk` được dựng từ khối của `v0` và `text_new`, đúng cách notebook HKGC tạo `vk`.
2. `extract.py`: mỗi đơn vị (đoạn hoặc bảng) là 1 request LLM, trích fact `(subject, relation, object, type, time, evidence)`.
3. `graph.py`: KG với node là thực thể đã chuẩn hóa (gộp alias bằng embedding) và cạnh là fact kèm nguồn gốc.
4. Truy hồi: với mỗi fact trong đoạn, tìm fact ở chỗ khác cùng loại, chung node (1-hop) hoặc có subject+relation gần giống, nhưng khác giá trị. Kết quả là các cặp ứng viên.
5. `verify.py`: LLM xác minh theo lô các cặp: có mâu thuẫn không, loại gì, bên nào đáng nghi. Chỉ các cặp ứng viên được gửi cho LLM, không gửi cả tài liệu.
6. Bên đáng nghi được gắn nhãn. Nếu LLM trả `unknown` thì chọn bên có ít fact ủng hộ hơn trong KG; nếu hòa thì gắn cả hai đầu là đoạn văn.

```bash
python CDC/kgc/run.py --setting B --dry-run
python CDC/kgc/run.py --setting B                   # 65 bài, v1 v2 v3
python CDC/kgc/run.py --setting B --include-v0      # chạy thêm trên v0 để đo báo động giả
python CDC/kgc/run.py --eval-only CDC/result/kgc/<model>/setting_B/metrics.json
```

Tuỳ chọn: `--top-k` (ứng viên mỗi fact, mặc định 3), `--max-pairs` (cặp mỗi tài liệu, 80), `--sim-threshold` (0.5), `--alias-threshold` (0.9), `--verify-batch` (cặp mỗi request, 8), `--no-embed` (chỉ dùng độ giống từ vựng).

**Đánh giá:** chấm chuẩn theo annotation HKGC (mục *Chấm điểm chuẩn*), giống mọi phương pháp. Đoạn đáng nghi nhận nhãn conflict của cặp, các đoạn còn lại là `NONE`. Thiết lập B chỉ nhìn `vk` nên **không thể** dự đoán `PARAPHRASE` hay `INFO_LOSS`; các nhãn đó được chấm như annotation (bị tính là sai), không bị loại.

Thêm phần **chẩn đoán riêng của thiết lập B** (`kgc/evaluate.py`), tính trên nhãn gốc:

- **Pair lenient**: cặp được xác minh là đúng nếu chạm một đoạn mang nhãn contradiction (có biến thể yêu cầu đúng loại).
- **Side accuracy**: trong các cặp đúng, tỉ lệ chọn đúng đoạn bị sửa làm bên đáng nghi.
- **Document**: `vk` có mâu thuẫn hay không. Với `--include-v0`: số báo động giả trên bài gốc.

Kết quả ghi vào `CDC/result/kgc/<model>/setting_B/`: `facts.jsonl`, `pairs.jsonl` (cặp, phán quyết, bên đáng nghi), `predictions.jsonl`, `metrics.json`.

## Đo chi phí LLM (áp dụng cho mọi phương pháp)

Mọi phương pháp (các baseline và `kgc.py`) gọi LLM qua `common/llm.py`, để chi phí được đo cùng một cách:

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
