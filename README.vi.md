# On-device Recognition Benchmark — Wi Studio Open Lab

Đây là harness offline để đo nhận diện trường dữ liệu từ ảnh/OCR/vision: tỷ lệ dùng được, độ đúng theo field, hallucination khi nhãn không có thông tin và latency single-photo/multi-photo.

Chạy thử:

```bash
python3 score/score.py score/sample_predictions.json score/sample_ground_truth.csv --gates gates/acceptance_gates.json
```

Dữ liệu đi kèm là synthetic. Harness không phải leaderboard và không phải bằng chứng production; cần dataset mở, device run và ngưỡng phù hợp với từng miền.

**Wi Studio Open Lab · by Wi**
