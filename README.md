CDC - Conflict Detection and Classification giữa hai revision của Wikipedia

Dữ liệu: HKGC (65 bài; so `v0` với `v1`, `v2`, `v3`; 1632 đoạn được chấm). Ba phương pháp dùng **cùng các cặp section, cùng cách chiếu nhãn xuống đoạn và cùng bộ chấm**:

| Phương pháp | Ý tưởng | Script |
|---|---|---|
| WikiSTAR | đưa section cũ + mới vào một prompt, LLM chọn nhãn (giữ nguyên prompt, parser của WikiSTAR) | `baseline/wikistar/run.py` |
| diff_llm | diff câu rồi LLM chọn nhãn, không KG (đối chứng cho KGC) | `baseline/diff_llm/run.py` |
| **KGC** | SLM tách các câu bị sửa thành câu atomic rồi trích fact → hai đồ thị nhỏ → ghép cặp fact cũ ↔ mới, SLM xác nhận cặp nào mâu thuẫn và loại gì (chỉ thấy fact, không thấy câu) | `kgc/run.py` |

Tài liệu chi tiết (thư mục `.docs/`):
- `.docs/kgc_pipeline.md`: thiết kế KGC (dạng fact, ngày, số lượng, metadata, các luật so đồ thị, bước xác nhận, ablation, toàn bộ tham số);
- `.docs/conflict_detection.md`: từ hai đồ thị đến nhãn (so cặp fact), từng bước, có ví dụ;
- `.docs/shared_settings.md`: thinking, một nhãn mỗi section, baseline WikiSTAR, ghép section, diff_llm, điểm theo độ dài, đo chi phí, chấm điểm;
- `.docs/paraphase_detection.md`: các hướng đã thử cho paraphrase và kết quả.

## Cấu trúc

```
CDC/
├── .env                 # LLM + embedding (không commit)
├── dataset/data/        # HKGC dataset_synth
├── common/              # dùng chung: config.py (THINKING, MULTI_LABEL), llm.py, sections.py (ghép section),
│                        #   diff.py, evaluate.py, labels.py, length_analysis.py
├── kgc/
│   ├── run.py           # CLI (cờ, config)
│   ├── config.py        # hyperparameter
│   ├── pipeline.py      # phương pháp: section -> trích xuất -> hai đồ thị -> quyết định -> nhãn
│   ├── extraction/      # edit.py (mỗi bên 1 request: câu atomic -> fact), facts.py (fact JSON, ground năm),
│   │                    #   chunking.py, prompts.py
│   ├── graph/           # entity_graph.py (node theo tên chuẩn hóa, time/location trên cạnh), values.py (ngày, số)
│   ├── decision/        # factdiff.py (cặp fact của hai đồ thị -> nhãn, chỉ dùng KG), prompts.py, labels.py
│   ├── evaluate.py, util.py
│   ├── ablations/       # rules/ (--decide rules: graphdiff, confirm, cổng paraphrase),
│   │                    #   llm_label/ (--label llm), records.py (--extract records)
│   └── viz/             # xem hai đồ thị trên web
├── baseline/wikistar/   # WikiSTAR (wikistar_src/: copy nguyên văn, MIT)
├── baseline/diff_llm/
└── result/<phương pháp>/<model>/
```

## Cài đặt

```bash
pip install requests tiktoken
```

Điền `CDC/.env` (endpoint tương thích OpenAI, `*_URL_BASE` thường kết thúc bằng `/v1`):

```
LLM_URL_BASE=...
LLM_MODEL_NAME=...
LLM_API_KEY=...
EMBEDDING_URL_BASE=...
EMBEDDING_MODEL_NAME=...
EMBEDDING_API_KEY=...
```

Cài đặt dùng chung nằm ở `common/config.py`: `THINKING = "off"` (tắt thinking; `"server"` cho API không nhận trường này) và `MULTI_LABEL = False` (một nhãn mỗi section, đúng với gold của HKGC; `--multi-label` để giữ mọi nhãn).

## Chạy

Chạy từ thư mục cha của `CDC/`. Mọi script có `--dry-run` (không gọi LLM), `--limit-docs N`, `--eval-only <metrics.json>` (in lại kết quả). Câu trả lời LLM được cache trong `result/<phương pháp>/<model>/llm_cache.jsonl`.

```bash
python CDC/baseline/wikistar/run.py
python CDC/baseline/diff_llm/run.py
python CDC/kgc/run.py                       # kết quả: result/kgc/<model>/kg_split_atomic/ (--no-atomic-facts: kg_split/)
python CDC/kgc/run.py --limit-docs 4        # chạy thử
python CDC/common/length_analysis.py wikistar=CDC/result/wikistar/<model> kgc=CDC/result/kgc/<model>/kg_split_atomic
```

## KGC tóm tắt

1. **Ghép section** và **diff câu** (dùng chung với các baseline). Không còn hunk → `NO_CHANGE` (đoạn đổi chữ thì tính `PARAPHRASE`).
2. **Trích fact**: SLM chỉ đọc câu bị sửa của **một bên** (+1 câu ngữ cảnh), temperature 0. Mỗi fact có 7 trường `subject | subject_type | relation | object | object_type | time | location`; relation viết bằng tiếng Anh, subject/object là thực thể; trường không có thì `X`. Ngày theo dạng `YYYY-MM-DD-hh:mm MÙA BUỔI MỨC`, số lượng theo dạng `SỐ|ĐƠN VỊ`. Năm mà đoạn văn không ghi cùng câu với ngày đó thì code đổi thành `X` (chặn SLM tự đoán năm). Ví dụ trong prompt dùng chủ đề ngoài dữ liệu.
3. **Hai đồ thị nhỏ** (cũ / mới): node theo tên chuẩn hóa, `time` và `location` là metadata của cạnh, dấu chú thích `[^N]` là node chú thích. Từ đây không bước nào đọc văn bản.
4. **Ghép cặp fact** (`--decide facts`, mặc định): bỏ fact trùng hệt; mỗi fact cũ lấy 3 fact mới gần nhất (cosine ≥ 0,6), so từng ô với fact gần nhất. Ô có giá trị trái nhau hoặc tên xa nhau (cosine < 0,8) là **bị thay**.
5. **SLM, chỉ thấy fact**: lọc theo lô 8 cặp (A giống / B mâu thuẫn / C chuyện khác) → xác nhận từng cặp B → chỉ giữ cặp B có tối đa 1 ô bị thay → hỏi loại phần tử bị thay (người / nơi / ngày / số / hành động) để ra nhãn. Chú thích mất → `INFO_LOSS`.
6. **Nhãn**: nhãn được nhiều nghi vấn cho nhất; không còn gì → `PARAPHRASE`. Chiếu xuống đoạn như WikiSTAR.

Ablation `--decide rules`: thiết kế trước, luật so node + câu hỏi có/không + xác nhận kèm câu gốc.

Hyperparameter ở `kgc/config.py` (cờ dòng lệnh > `--config <file>` > `kgc/config.py`); ngưỡng cố định, không tune trên gold. Linker và các ngưỡng của nó không nằm trong config, vì phải giống nhau cho mọi phương pháp.

## Kết quả và đánh giá

Mỗi lần chạy ghi `predictions.jsonl` (theo section; với KGC có các nghi vấn: hai fact, ô bị thay, các câu trả lời của SLM), `paragraph_predictions.jsonl` (theo đoạn, đơn vị chấm) và `metrics.json` (chỉ số, tham số đã dùng, chi phí LLM).

`common/evaluate.py` chấm đúng theo annotation HKGC: P/R/F1 từng nhãn, accuracy, macro-F1 (8 nhãn), macro-F1 và micro-F1 của 6 nhãn conflict, phát hiện có / không conflict, theo từng version. Chi phí LLM (`llm_usage`) đếm request, token vào / ra và phân bố token mỗi request, không tính embedding.
