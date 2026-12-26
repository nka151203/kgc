Dự án CDC - Conflict Detection and Classification trong 2 bản revison của Wikipedia

## Cấu trúc

```
CDC/
├── .env                      # cấu hình LLM + embedding (không commit)
├── dataset/
│   └── data/                 # bản copy đầy đủ HKGC dataset_synth (65 bài, dùng toàn bộ để eval)
├── common/
│   └── llm.py                # client LLM/embedding dùng chung + đếm request/token
├── kgc/                      # phương pháp KG (thiết lập B: mâu thuẫn nội tại của vk)
├── baseline/
│   └── wikistar/
│       ├── run.py            # baseline WikiSTAR
│       ├── taxonomy/         # taxonomy nhãn HKGC theo định dạng CSV của WikiSTAR
│       └── wikistar_src/     # prompt + parser copy nguyên văn từ WikiSTAR (MIT)
└── result/
    └── wikistar/<model>/     # kết quả từng lần chạy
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
| `--keep-noop-labels` | tắt | giữ các nhãn conflict mà văn bản không đổi (mặc định tính là `NONE`, xem *Lưu ý về dữ liệu*) |
| `--lenient-parse` | tắt | parse lại theo khối `{...}` cuối nếu parser WikiSTAR thất bại (**lệch khỏi WikiSTAR**, chỉ dùng để so sánh) |
| `--title-threshold` / `--content-threshold` / `--lookback` | `0.8` / `0.99` / `1000` | ngưỡng linking của WikiSTAR |

Response của LLM được cache trong `llm_cache.jsonl`. Chạy lại cùng model sẽ không gọi lại LLM (embedding thì vẫn gọi).

### Kết quả

Trong `CDC/result/wikistar/<model>/`:

| File | Nội dung |
|---|---|
| `predictions.jsonl` | mỗi section có thay đổi một dòng: kiểu match của linking, section được ghép làm bản trước, response gốc, nhãn đã parse, `Pred_Names` |
| `metrics.json` | toàn bộ chỉ số đánh giá + thông tin lần chạy |
| `llm_cache.jsonl` | cache response |
| `prompts.jsonl` | chỉ có khi `--dry-run` |

### In kết quả đánh giá

Báo cáo được in ra ở cuối mỗi lần chạy. Để in lại từ một lần chạy đã xong (không gọi API):

```bash
python CDC/baseline/wikistar/run.py --eval-only CDC/result/wikistar/<model>/metrics.json
```

Báo cáo gồm:

- **Section level (error_type)**: P/R/F1 từng nhãn (`TIME_CONFLICT`, `PERSON_CONFLICT`, `EVENT_CONFLICT`, `QUANTITY_CONFLICT`, `LOCATION_CONFLICT`, `INFO_LOSS`, `NO_CHANGE`), exact match, macro-F1 (tất cả nhãn / chỉ nhãn conflict), micro-F1 nhãn conflict, và binary F1 (có conflict hay không).
- **Section level (semantic_transition)**: gộp nhãn thành `CONTRADICTION` / `DELETE` / `NO_CHANGE`.
- **Document level**: gộp theo `(doc, version)`.
- **Section level by version**: tách theo v1, v2, v3.
- **LLM usage**: số request LLM và tổng token vào/ra (xem mục "Đo chi phí LLM" bên dưới).

### Cách chấm

HKGC gán nhãn theo đoạn văn, còn WikiSTAR gán nhãn theo section. Vì vậy nhãn gold được gộp lên mức `(doc, version, section)`: tập các nhãn conflict trong section, hoặc `NO_CHANGE` nếu không có (`NONE` và `PARAPHRASE` đều tính là `NO_CHANGE`, khớp với nhãn 11 của template WikiSTAR). Section không thay đổi thì WikiSTAR không gửi cho LLM và được tính là dự đoán `NO_CHANGE`. Response không parse được cũng tính là `NO_CHANGE`; số lần parse lỗi được ghi trong `metrics.json` (`run.parse_failures`).

### Lưu ý về dữ liệu

Bài toán training-free nên **toàn bộ 65 bài đều dùng để đánh giá**; trường `split` trong annotation bị bỏ qua.

HKGC có 13 dòng gán nhãn conflict nhưng `text_old == text_new` (thay đổi không được áp vào file; 12 dòng thuộc v1–v3). Không phương pháp nào phát hiện được, nên mặc định các nhãn này được tính là `NONE`. Danh sách nằm trong `metrics.json` → `run.noop_conflict_labels_dropped`. Thêm `--keep-noop-labels` để giữ nguyên nhãn gốc.

## KGC: phát hiện mâu thuẫn bên trong vk bằng KG (thiết lập B)

**Bài toán:** chỉ có `vk`, không có `v0`. Tìm các đoạn của `vk` mâu thuẫn với chỗ khác trong chính tài liệu. HKGC chỉ sửa một đoạn, còn infobox, bảng và các section khác vẫn giữ sự kiện gốc. Khoảng 63% conflict có giá trị cũ vẫn còn ở chỗ khác trong `vk` (ước lượng theo chuỗi).

**Pipeline** (`kgc/run.py`):

1. `parse.py`: chia đoạn giống hệt HKGC (`para_idx` khớp annotation), cộng thêm bảng và infobox. `vk` được dựng từ khối của `v0` và `text_new`, đúng cách notebook HKGC tạo `vk`.
2. `extract.py`: mỗi đơn vị (đoạn hoặc bảng) là 1 request LLM, trích fact `(subject, relation, object, type, time, evidence)`.
3. `graph.py`: KG với node là thực thể đã chuẩn hóa (gộp alias bằng embedding) và cạnh là fact kèm nguồn gốc.
4. Truy hồi: với mỗi fact trong đoạn, tìm fact ở chỗ khác cùng loại, chung node (1-hop) hoặc có subject+relation gần giống, nhưng khác giá trị. Kết quả là các cặp ứng viên.
5. `verify.py`: LLM xác minh theo lô các cặp: có mâu thuẫn không, loại gì, bên nào đáng nghi. Chỉ các cặp ứng viên được gửi cho LLM, không gửi cả tài liệu.
6. Bên đáng nghi được gắn nhãn. Nếu LLM trả `unknown` thì chọn bên có ít fact ủng hộ hơn trong KG; nếu hòa thì gắn cả hai đầu là đoạn văn.

```bash
python CDC/kgc/run.py --dry-run            # đếm đơn vị và ước lượng số request, không gọi API
python CDC/kgc/run.py --limit-docs 2       # chạy thử
python CDC/kgc/run.py                      # 65 bài, v1 v2 v3
python CDC/kgc/run.py --include-v0         # chạy thêm trên v0 để đo báo động giả
python CDC/kgc/run.py --eval-only CDC/result/kgc/<model>/metrics.json
```

Tuỳ chọn: `--top-k` (ứng viên mỗi fact, mặc định 3), `--max-pairs` (cặp mỗi tài liệu, 80), `--sim-threshold` (0.5), `--alias-threshold` (0.9), `--verify-batch` (cặp mỗi request, 8), `--no-embed` (chỉ dùng độ giống từ vựng).

**Đánh giá** (`kgc/evaluate.py`):

- Gold là các đoạn mang nhãn `TIME/PERSON/EVENT/QUANTITY/LOCATION_CONFLICT`. `INFO_LOSS` bị loại vì chỉ nhìn `vk` thì không thấy nội dung đã bị xóa. Nhãn có văn bản không đổi cũng bị loại, như ở baseline.
- **Paragraph strict**: đoạn bị gắn là đáng nghi so với gold (P/R/F1 từng nhãn, macro trên các nhãn có mẫu, micro, binary).
- **Pair lenient**: cặp được xác minh là đúng nếu chạm một đoạn gold (có thêm biến thể yêu cầu đúng loại). Lý do: chỉ có `vk` thì không phải lúc nào cũng biết bên nào là bên bị sửa.
- **Side accuracy**: trong các cặp đúng, tỉ lệ chọn đúng bên bị sửa.
- **Document**: `vk` có mâu thuẫn hay không. Với `--include-v0`: số báo động giả trên bài gốc.
- **LLM usage**: như mọi phương pháp khác.

Kết quả ghi vào `CDC/result/kgc/<model>/`: `facts.jsonl`, `pairs.jsonl` (cặp, phán quyết, bên đáng nghi), `predictions.jsonl`, `metrics.json`, `llm_cache.jsonl`.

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
