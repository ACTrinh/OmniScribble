# MPG — Motion Program Guided Trajectory

Method mới nằm trong package `mpg/`. Nó thay thế bước sinh quỹ đạo bằng LLM thô (`auto_pipeline.py` step 3) bằng một pipeline vật lý 8 stage: đọc SVG sketch → hiểu scene → sinh *motion program* (ngữ nghĩa chuyển động, không toạ độ) → verify → cấp phát thời gian → ràng buộc hình học → khởi tạo quỹ đạo bằng động lực học → tối ưu MPPI trên GPU → chấm điểm.

Đầu ra cuối cùng vẫn là `data/<sketch>/<sketch>_traj.txt` — đúng format mà `animate.py` và `animate_omniscribble.py` đang đọc, nên MPG cắm thẳng vào flow cũ mà không phải sửa gì phía sau.

---

## 1. Pipeline

| Stage | Module | Việc làm |
|---|---|---|
| 1 `scene` | `mpg/scene.py` | Dựng scene graph từ `.svg` + `_semantic.txt`: bbox, trục chính, độ thon, quan hệ support/contact, mặt phẳng (ground / ramp / wall) |
| 2 `program` | `mpg/program.py` | Gemini sinh K motion program ứng viên (verb, dynamic type PASSIVE/ACTIVE/CONSTRAINED, target, expected outcome, thời lượng tương đối, causal links) |
| 3 `verify` | `mpg/verify.py` | 7 verifier chấm và chọn program tốt nhất: `structural`, `scene_graph_consistency`, `physics_plausibility`, `temporal_consistency`, `caption_coverage`, `llm_critic`, `vlm_consistency`. Nếu thiếu action mà caption yêu cầu → repair rồi verify lại |
| 5 `geometry` | `mpg/geometry.py` | Neo mỗi phase vào hình học thật: mặt tựa, điểm pivot, hành lang di chuyển |
| 4 `temporal` | `mpg/temporal.py` | Chia `num_frames` cho các phase theo `relative_duration` + thứ tự nhân quả |
| 6 `initialize` | `mpg/initialize.py` | Sinh quỹ đạo khởi tạo bằng tích phân động lực học (rơi, lăn theo dốc, va chạm với `restitution`/`friction`) |
| 7 `optimize` | `mpg/optimize.py`, `mpg/dynamics.py` | MPPI trên torch/CUDA, cost gồm smooth, jerk, boundary, geometry, contact, nopenetrate, discontinuity, dynamics, anchor, intent |
| 8 `validate` | `mpg/validate.py` | 7 metric: `boundary`, `geometry`, `interaction_ordering`, `physical_plausibility`, `smoothness`, `temporal_consistency`, `caption_consistency` → `final_score` + `accepted` |

Stage 5 chạy **trước** stage 4 trong code (`mpg/runner.py:98-99`) — số thứ tự chỉ là nhãn, không phải thứ tự thực thi.

---

## 2. Môi trường

Dùng lại env `animate` của repo (đã có sẵn torch 2.6+cu124, pydiffvg, google-genai, pydantic 2):

```bash
source /home/ltnghia01/anaconda3/etc/profile.d/conda.sh
conda activate animate
cd /raid/ltnghia01/thuhien/workspace/Animation-main
```

Nếu dựng env mới: theo `README.md` (conda + `requirements.txt` + build diffvg), rồi cài thêm các dep mà `requirements.txt` **chưa liệt kê** nhưng `mpg/` cần:

```bash
pip install pydantic google-genai imageio pillow
```

API key đọc từ `.env` ở gốc repo (`mpg/llm/env.py` tự load, không cần export):

```
GEMINI_API_KEY=...
HF_TOKEN=...
```

GPU: stage 7 mặc định `mppi_device="cuda"` (`mpg/config.py:102`). Không có GPU thì sửa field này trong config, hoặc chạy `--stop_after 6` để bỏ qua tối ưu.

---

## 3. Input bắt buộc cho mỗi sketch

Trong `data/<sketch>/`:

| File | Bắt buộc | Dùng cho |
|---|---|---|
| `<sketch>.svg` | ✅ | hình học stroke, scene graph, mặt phẳng |
| `<sketch>_semantic.txt` | ✅ | map `tên_object → danh sách stroke id` (tab-separated) |
| `<sketch>.png` | tuỳ | ảnh cho verifier VLM + nền cho GIF debug |

Sketch đã đủ input: `physic`, `physic2`…`physic7`, `physic9`, `newton`.
Chưa đủ (thiếu `_semantic.txt`): `butterfly`, `physic8`.

Output ghi vào `data/<sketch>/mpg/`: `scene.json`, `program.json`, `geometry.json`, `timeline.json`, `trajectory.json`, `validation.json`, `manifest.json`, cộng với `data/<sketch>/<sketch>_traj.txt`.

---

## 4. CLI

```bash
python -m mpg.runner --sketch <name> [options]
```

| Flag | Mặc định | Ý nghĩa |
|---|---|---|
| `--sketch` | (bắt buộc) | tên thư mục trong `data/` |
| `--caption` | `""` | mô tả cảnh; verifier `caption_coverage` và metric `caption_consistency` dựa vào đây |
| `--num_frames` | 20 | số frame quỹ đạo (phải khớp với `animate.py`, mặc định 20) |
| `--seed` | 0 | seed |
| `--k` | 3 | số program ứng viên Gemini sinh ra để verify chọn |
| `--use_mock` | off | chỉ đọc cache trong `mock-response/`, **không** gọi API |
| `--stop_after` | 8 | dừng sau stage N |
| `--program` | – | nạp Motion Program JSON có sẵn, bỏ hẳn stage 2+3 |
| `--no_write` | off | không ghi artifact ra đĩa (dry run) |
| `--debug` | off | log chi tiết |

`--stop_after` chỉ nhận **6, 7, 8**. Giá trị < 6 sẽ raise `RuntimeError: initialization is mandatory` vì stage 6 là bắt buộc.

- `6` → chỉ khởi tạo động lực học, bỏ MPPI (nhanh, không cần GPU)
- `7` → + tối ưu MPPI
- `8` → + validation report

---

## 5. Lệnh mẫu

Tất cả lệnh dưới đây đã chạy thật trên env `animate`.

### 5.1 Smoke test offline (không tốn quota API)

```bash
python -m mpg.runner \
  --sketch physic \
  --caption "a ball rolls down the ramp and hits the box" \
  --use_mock --num_frames 20 --no_write
```

Kết quả (~7s, stage 7 chiếm ~3s):

```
[MPG] stage 1 (scene) ok in 1.071s
[MPG] stage 2 (program) ok in 1.233s
[MPG] stage 5 (geometry) ok in 0.0s
[MPG] stage 4 (temporal) ok in 0.0s
[MPG] stage 6 (initialize) ok in 0.002s
[MPG] stage 7 (optimize) ok in 3.277s
[MPG] stage 8 (validate) ok in 0.003s
{
  "boundary": 1.0,
  "geometry": 0.372,
  "interaction_ordering": 1.0,
  "physical_plausibility": 1.0,
  "temporal_consistency": 1.0,
  "smoothness": 0.93,
  "caption_consistency": 1.0
}
final_score=0.867 accepted=True
```

### 5.2 Chạy đầy đủ, gọi Gemini thật, ghi artifact

```bash
python -m mpg.runner \
  --sketch physic \
  --caption "a ball rolls down the ramp and knocks the box over" \
  --num_frames 20 --k 3 --seed 0 --debug
```

Response được cache vào `mock-response/<sketch>_<stage>_<hash>.json`, nên lần sau chạy lại cùng tham số sẽ không tốn quota, và có thể chạy `--use_mock` hoàn toàn offline.

### 5.3 Bỏ LLM, nạp Motion Program viết tay

```bash
python -m mpg.runner \
  --sketch physic \
  --program tests/fixtures/physic_program.json \
  --use_mock --num_frames 20 --no_write
```

`final_score=0.958 accepted=True`. Bỏ `--use_mock` thì stage 8 vẫn gọi VLM để chấm `caption_consistency`; hết quota chỉ warning rồi fallback, không crash.

### 5.4 Nhanh, không cần GPU

```bash
python -m mpg.runner --sketch physic2 \
  --caption "a ball falls onto the seesaw" \
  --use_mock --stop_after 6
```

### 5.5 Chạy batch nhiều sketch

```bash
for s in physic physic2 physic3 physic4 physic5 physic6 physic7 physic9 newton; do
  python -m mpg.runner --sketch "$s" --caption "" --use_mock \
    2>&1 | tail -2 | sed "s/^/[$s] /"
done
```

---

## 6. Xem kết quả

### 6.1 GIF debug (nhanh, chỉ vẽ bbox — không cần diffvg)

```bash
python -m mpg.render_debug --sketch physic --fps 8
```

Ghi ra `data/physic/mpg/physic_mpg.gif`: nền là `.png`, xám là các mặt phẳng phát hiện được, hộp màu là bbox từng object qua các frame. Dùng `--out <path>` để đổi chỗ ghi.

### 6.2 GIF animation thật (deform stroke SVG theo quỹ đạo)

```bash
python animate.py --name physic
```

Đọc `physic_traj.txt` + `physic_semantic.txt`, sinh `physic_color.svg` rồi render `data/physic/physic_color.gif` (20 frame, 8 fps). Cần pydiffvg + cairosvg.

### 6.3 Tối ưu SDS (nặng, cần GPU + text-to-video model)

```bash
python animate_omniscribble.py \
  --sketch physic \
  --caption "a ball rolls down the ramp and hits the box" \
  --num_frames 20 --num_iter 500 --seed 130
```

MPG đóng vai trò khởi tạo quỹ đạo cho bước này thay vì để SDS tự mò từ trạng thái tĩnh.

### 6.4 Chuỗi đầy đủ

```bash
python -m mpg.runner --sketch physic --caption "a ball rolls down the ramp and hits the box"
python -m mpg.render_debug --sketch physic
python animate.py --name physic
```

---

## 7. Đọc artifact

```bash
cat data/physic/mpg/manifest.json                          # trạng thái + thời gian từng stage
python -c "import json;d=json.load(open('data/physic/mpg/validation.json'));print(d['final_score'],d['accepted'])"
python -c "import json;[print(m['name'],m['score'],[x['message'] for x in m['diagnostics']]) for m in json.load(open('data/physic/mpg/validation.json'))['metrics']]"
```

Mỗi metric fail kèm `diagnostics` chỉ rõ object / frame / mức độ, ví dụ `ball sinks 4.6px into its support`. Ngưỡng chấp nhận là `accept_threshold = 0.70` (`mpg/config.py:120`).

---

## 8. Tests

```bash
python -m pytest -q
```

83 test, ~7s, chạy offline hoàn toàn. `tests/test_end_to_end_physic.py` chạy nguyên pipeline tới stage 6 với program cố định rồi kiểm tra hợp đồng đầu ra: đúng 20 frame, object không đổi kích thước khi không có phase DEFORM, không lọt khỏi canvas, không chìm dưới đất, bóng lăn xuống dốc và chạm được hộp.

---

## 9. Tinh chỉnh

Không có flag CLI cho các tham số vật lý — sửa trực tiếp `mpg/config.py`:

| Field | Mặc định | Khi nào chỉnh |
|---|---|---|
| `restitution` / `friction` | 0.2 / 0.98 | vật nảy quá nhiều hoặc trượt quá xa |
| `ground_incline_max_deg` / `wall_incline_min_deg` | 15 / 75 | mặt phẳng bị phân loại sai (dốc thành đất, v.v.) |
| `contact_eps_px` | 3.0 | contact không được phát hiện |
| `mppi_iters` / `mppi_samples` | 30 / 512 | đánh đổi chất lượng ↔ tốc độ stage 7 |
| `cost_weights` | xem file | `geometry` thấp → tăng `geometry`/`nopenetrate`; giật cục → tăng `smooth`/`jerk` |
| `verifier_weights` | xem file | đổi trọng số chọn program |
| `use_detector` | `False` | bật GroundingDINO+SAM2 để dựng semantic map tự động (cần `MPG_PERCEPTION_PYTHON` trỏ tới interpreter riêng) |

---

## 10. Lỗi thường gặp

| Triệu chứng | Nguyên nhân | Xử lý |
|---|---|---|
| `RuntimeError: initialization is mandatory` | `--stop_after` < 6 | dùng 6, 7 hoặc 8 |
| `RuntimeError: scene understanding is mandatory` | thiếu `.svg` hoặc `.svg` không parse được | kiểm tra `data/<sketch>/<sketch>.svg` |
| `trajectory is missing objects present in the semantic map` | program bỏ sót object có trong `_semantic.txt` | thêm caption rõ hơn, hoặc tăng `--k` |
| `429 RESOURCE_EXHAUSTED` | hết quota Gemini | `--use_mock`, hoặc `--program <file>` |
| `google-genai is not installed` | thiếu dep | `pip install google-genai` |
| Stage 7 báo lỗi rồi giữ nguyên khởi tạo | thường là CUDA không khả dụng | `--stop_after 6`, hoặc đổi `mppi_device="cpu"` |
| `geometry` score thấp, `surface_penetration` | vật chìm vào mặt tựa | tăng `cost_weights["nopenetrate"]` và `contact_eps_px` |
