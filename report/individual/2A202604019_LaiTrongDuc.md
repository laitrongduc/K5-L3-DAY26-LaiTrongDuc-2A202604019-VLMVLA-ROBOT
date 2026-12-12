# Báo cáo Day 26 · VLA có người giám sát · Nhánh Robot

- Họ tên: Lại Trọng Đức
- MSSV: 2A202604019
- Repo: https://github.com/laitrongduc/K5-L3-DAY26-LaiTrongDuc-2A202604019-VLMVLA-ROBOT

Lấy số đo từ `src/robot/results.json` và `src/robot/results/*.csv`. Mọi kết quả là mô phỏng (2D numpy và MuJoCo Panda). Khi so sánh đều nêu rõ metric (`tới đích/5`, `va chạm/5`, `takeover/lần`, `min_clearance`, `faults_run_mean`, `steps_mean`) và điều kiện (`τ`, biên guard, thiết kế guard, `handback`, đích có dời không, split tuning/eval).

## 0. Dự đoán so với kết quả

| TN | Dự đoán (chép từ `results.json`) | Kết quả đo | Đúng / sai | Vì sao |
|---|---|---|---|---|
| A | Khi hạ tau từ inf xuống 0.01 với guard bật (margin 0.025, tỉ lệ lỗi 0.3), số takeover/lần tăng mạnh nhưng số va chạm và lỗi drift lọt qua giảm vì cổng bất định chặn các chunk có K mẫu bất đồng trước khi chạy. | Tuning: `τ = inf` cho 4/5 tới đích, 1/5 va chạm, 0.40 takeover/lần; `τ = 0.01` cho 5/5 tới đích, 0/5 va chạm, 1.20 takeover/lần (0.00 lỗi lọt). Eval (`τ = 0.01`): 5/5 tới đích, 0/5 va chạm, 1.80 takeover/lần. | Đúng | Cổng `τ = 0.01` chặn sớm các chunk có K mẫu bất đồng do lỗi `drift`/`spread`, giữ số lỗi lọt bằng 0 và tránh được pha va chạm trên seed bị ước lượng thiếu bán kính vật cản. |
| B | Khi tăng biên guard từ 0 lên 0.08 với cổng bất định tắt (tau = inf), số va chạm trên 5 lượt giảm và min_clearance tăng vì biên lớn bù sai số ước lượng thiếu bán kính của vật cản nhận thức, đổi lại takeover/lần tăng. | Tuning: biên 0 và 0.025 đều 4/5 tới đích, 1/5 va chạm, 0.40 takeover/lần, `min_clearance` -0.011 m; biên 0.05 và 0.08 đạt 5/5, 0/5 va chạm, `min_clearance` 0.034 m và 0.042 m, takeover/lần 1.20 và 1.40. | Đúng | Mở rộng biên lên >= 0.05 m bù được phần bán kính bị perception cắt bớt (`0.35–0.80` bán kính thật), loại bỏ va chạm nhưng kích hoạt guard nhiều hơn. |
| C | Trên tay Panda ở TN C, body_guard và body_guard_tau giảm mạnh va chạm so với no_guard và point_guard vì bán kính thân bàn tay 0.05 m quanh TCP được cộng vào vùng cấm quanh cột; bổ sung cổng tau = 0.02 chặn thêm lỗi drift sớm hơn. | Tuning: cả 4 thiết kế đều 0/5 va chạm; `no_guard` 1/5 nhấc khối (0.00 takeover/lần), `point_guard` 3/5 (13.40), `body_guard` 3/5 (13.60), `body_guard_tau` 5/5 (14.20, 0.00 lỗi lọt). Eval (`body_guard_tau`): 5/5, 0/5 va chạm. | Đúng một phần | Bổ sung `τ = 0.02` chặn triệt để lỗi drift (`faults_run_mean` từ 1.60 xuống 0.00), nâng thành công lên 5/5. Tuy nhiên cột đặt cách đường tiếp cận 12–14 cm nên chưa xảy ra va chạm thật ở `no_guard` hay `point_guard` (`min_clearance` nhỏ nhất lần lượt 0.077 m và 0.089 m), chủ yếu lỗi drift làm kẹp trượt khối. |
| E | Khi đích dời 0.15 trong lần takeover đầu (tau = 0.02, margin = 0.05), replan đạt tỉ lệ tới đích cao hơn và ít takeover/lần hơn resume vì quan sát lại đích mới thay vì bám niềm tin đích cũ, dù tốn thêm HOLD_STEPS = 2 bước dừng mỗi lần trao quyền. | Eval (`move=True`, `expert`): cả `replan` và `resume` đều 5/5 tới đích, 1.80 takeover/lần, 0.00 lỗi lọt (`replan` 19.6 bước vs `resume` 17.6 bước). Tuning (`move=True`, `expert`): cả hai 5/5 nhưng `replan` chỉ 1.60 takeover/lần, 0.00 lỗi lọt, 24.8 bước; `resume` tới 2.00 takeover/lần, 3.00 lỗi lọt, 118.4 bước. | Đúng trên tuning, tương đương trên eval | Trên tuning đúng như dự đoán (`resume` giữ niềm tin đích cũ nên đi lặp vòng, nhiều takeover hơn); trên eval hai chế độ đều 5/5 và 1.80 takeover/lần vì sau lần takeover đầu robot đã ở gần đích mới hoặc quỹ đạo tiếp theo trùng hướng. |

## 1. Độ bất định và biên guard (TN A, B)

Seed tuning (`margin = 0.025` cho TN A, `τ = inf` cho TN B, tỉ lệ lỗi `0.3`). Mỗi ô: tới đích / va chạm (trên 5), takeover/lần.

| τ | ∞ (tắt) | 0,05 | 0,02 | 0,01 |
|---|---|---|---|---|
| TN A | 4/5 · va chạm 1/5 · 0.40 | 4/5 · va chạm 1/5 · 0.40 | 4/5 · va chạm 1/5 · 0.40 | 5/5 · va chạm 0/5 · 1.20 |

| Biên (m) | 0 | 0,025 | 0,05 | 0,08 |
|---|---|---|---|---|
| TN B | 4/5 · va chạm 1/5 · 0.40 | 4/5 · va chạm 1/5 · 0.40 | 5/5 · va chạm 0/5 · 1.20 | 5/5 · va chạm 0/5 · 1.40 |

- τ được chọn: 0.01. Trên 5 seed eval (`margin = 0.025`, tỉ lệ lỗi `0.3`): tới đích 5/5, va chạm 0/5, takeover/lần 1.80, `min_clearance` nhỏ nhất 0.055 m.
- Biên được chọn: 0.05 m. Trên 5 seed eval (`τ = inf`, tỉ lệ lỗi `0.3`): tới đích 5/5, va chạm 0/5, takeover/lần 1.20.
- Đánh đổi va chạm ↔ takeover: Ở TN A (tuning, `margin = 0.025`), giảm `τ` từ `inf`/`0.05`/`0.02` xuống `0.01` giúp giảm va chạm từ `1/5` (`min_clearance` `-0.011 m`) xuống `0/5` (`0.014 m`), đổi lại `takeover/lần` tăng gấp 3 lần từ `0.40` lên `1.20` (toàn bộ từ `uncertainty`). Ở TN B (tuning, `τ = inf`), tăng biên từ `0.025 m` lên `0.05 m` và `0.08 m` cũng giảm va chạm từ `1/5` xuống `0/5` (`min_clearance` tăng từ `-0.011 m` lên `0.034 m` và `0.042 m`), nhưng `takeover/lần` tăng tương ứng từ `0.40` lên `1.20` và `1.40`.
- Vì sao guard một mình (TN B) khác guard + τ (TN A): Guard chỉ kiểm một chunk ứng viên theo hợp đồng, tuổi quan sát, tốc độ `VMAX`, vùng làm việc và va chạm với vật cản nhận thức. Vì vậy ở TN B, guard chặn được lỗi `spike` (vượt `VMAX`), `stale`, và va chạm sát vật cản khi biên đủ lớn (`>= 0.05 m`), nhưng không nhận ra lỗi `drift` chệch hướng ở vùng trống nên vẫn để lọt `faults_run_mean = 0.60` trên tuning và `0.20` trên eval (tại `margin = 0.05`). Ngược lại, khi bật cổng bất định `τ = 0.01` trong TN A, độ bất đồng giữa `K = 5` mẫu của policy bắt các chunk bị `drift` ngay từ đầu nên `faults_run_mean` giảm về `0.00` trên cả tuning và eval ngay cả với `margin = 0.025`.

## 2. Tay Panda (TN C)

Seed tuning (`fault_rate = 0.3`, `margin = 0.025 m`). Mỗi ô: tới đích / va chạm (trên 5), takeover/lần.

| Thiết kế | `no_guard` | `point_guard` | `body_guard` | `body_guard_tau` |
|---|---|---|---|---|
| Kết quả | 1/5 · va chạm 0/5 · 0.00 | 3/5 · va chạm 0/5 · 13.40 | 3/5 · va chạm 0/5 · 13.60 | 5/5 · va chạm 0/5 · 14.20 |

- Thiết kế được chọn và số eval: Trên seed tuning chọn `body_guard_tau` (`τ = 0.02`, guard bật, `hand_r = 0.05 m`). Trên 5 seed eval: nhấc được khối `5/5`, va chạm `0/5`, `16.80` takeover/lần (`9.00` uncertainty / `7.80` guard), `0.00` lỗi lọt, `min_clearance` nhỏ nhất `0.093 m`.
- Vì sao guard điểm thua guard thân: Với bán kính cột thật `POST_R = 0.03 m` và `margin = 0.025 m`, `point_guard` (`hand_r = 0.0 m`) chỉ kiểm vùng cấm bán kính `0.03 + 0.025 = 0.055 m` quanh tâm TCP, bỏ qua bề rộng bàn tay/ngón kẹp; trong khi `body_guard` (`hand_r = 0.05 m`) nâng vùng cấm lên `0.03 + 0.05 + 0.025 = 0.105 m`. Trên bộ seed tuning của mình, cột được đặt lệch `0.12–0.14 m` nên chưa có thiết kế nào đâm cột (`0/5` va chạm), nhưng `body_guard` kích hoạt bảo vệ sớm hơn (`13.60` so với `13.40` takeover/lần của `point_guard`) và giữ khoảng hở nhỏ nhất của từng seed cao hơn ở các quỹ đạo đi sát (trên một seed tuning, `min_clearance` đạt `0.1023 m` với `body_guard` so với `0.1012 m` với `point_guard`; cả hai giữ `min_clearance_min = 0.089 m`, cao hơn `0.077 m` của `no_guard`). Ngoài ra, cả `point_guard` và `body_guard` không có cổng `τ` nên đều để lọt `1.60` lỗi `drift`/lượt khiến `2/5` seed làm rơi khối (`3/5` thành công); chỉ `body_guard_tau` chặn sạch lỗi lọt (`0.00`) để đạt `5/5`.
- C2, khối dời 4 cm, seed eval (`τ = 0.02`, `hand_r = 0.05 m`): `replan` nhấc được `4/5` (va chạm `0/5`, `22.60` takeover/lần, `447.8` bước, `min_clearance` nhỏ nhất `0.093 m`), `resume` nhấc được `0/5` (va chạm `0/5`, `16.80` takeover/lần, `319.0` bước, `min_clearance` nhỏ nhất `0.093 m`). (Trên seed tuning, `replan` đạt `5/5` với `23.00` takeover/lần còn `resume` đạt `0/5` với `17.00` takeover/lần.) Giải thích: `resume` tiếp tục quỹ đạo tới vị trí khối cũ nên kẹp hụt `100%`; `replan` quan sát lại vị trí khối mới sau khi dời — trong đó có `3/5` lượt tay che mất khối buộc phải lùi về home (`replan_backoff`) và `2/5` lượt phải bay vòng qua đỉnh cột (`replan_detour`) nên số bước và takeover tăng lên nhưng vẫn nhấc thành công `4/5` (1 lượt bị rơi khi kẹp).
- Giới hạn của cảm biến (detector ngưỡng màu, sai số bán kính cột): Detector lọc ngưỡng màu trên ảnh RGB sạch và tính toạ độ từ ảnh độ sâu (sai số vị trí khối đo được `0.04–0.21 cm`), không xử lý được nhiễu ánh sáng thật và dễ bị chính cánh tay che khuất từ góc nhìn trên cao (gây ra `3/5` lần `replan_backoff` ở C2). Ước lượng cột xanh chỉ lấy đĩa trên đỉnh cột và thường ước lượng thiếu bán kính thật (`3.0 cm`), đồng thời kiểm tra va chạm trong `arm_guard` chỉ chiếu xuống mặt phẳng bàn 2D cho phần đường đi dưới `POST_TOP = 0.30 m` chứ không kiểm toàn bộ khớp khâu cánh tay trong 3D.

## 3. Trao quyền và dữ liệu (TN E)

Ba điều kiện expert trên seed eval (`τ = 0.02`, `margin = 0.05`, đích dời `0.15` ở lần takeover đầu). Mỗi ô: tới đích/5, takeover/lần, lỗi trong lượt chạy (`faults_run_mean`).

| `handback` | Đích dời | Operator | Tới đích | Takeover/lần | Lỗi/lượt |
|---|---|---|---|---|---|
| replan | không | expert | 5/5 | 1.60 | 0.00 |
| replan | có | expert | 5/5 | 1.80 | 0.00 |
| resume | có | expert | 5/5 | 1.80 | 0.00 |

- So `resume` với `replan` khi đích dời, có đối chứng đích không dời: Trên seed eval (`τ = 0.02`, `margin = 0.05`, `expert`), cả `replan` (có dời) và `resume` (có dời) đều đạt `5/5` tới đích, `0/5` va chạm, `1.80` takeover/lần và `0.00` lỗi/lượt (`min_clearance` nhỏ nhất `0.036 m`), nhỉnh hơn nhẹ về tải can thiệp so với đối chứng đích không dời `replan` (`1.60` takeover/lần, `17.6` bước so với `19.6` bước khi đích dời). Tuy nhiên trên seed tuning cùng điều kiện, trong khi `replan` (có dời) giữ ở mức `1.60` takeover/lần, `0.00` lỗi/lượt và `24.8` bước (so với đối chứng không dời `1.40` takeover/lần, `20.8` bước), thì `resume` (có dời) tăng lên `2.00` takeover/lần, để lọt `3.00` lỗi/lượt và kéo dài tới `118.4` bước/lượt.
- Cơ chế: Khi đích đã dời trong thời gian expert cầm lái mà trả quyền bằng `resume`, policy giữ nguyên `belief` (vị trí đích cũ) và `prev` cũ nên tiếp tục bám theo mục tiêu sai; nếu không tình cờ gặp ngay đích mới trên đường đi (như ở vài seed eval), robot sẽ lẩn quẩn quanh điểm đích cũ, liên tục kích hoạt lại guard/bất định và đẩy số bước lên rất cao (`118.4` bước trên tuning). Đổi lại, `replan` xoá được niềm tin cũ bằng `ep.observe_goal()` nhưng phải trả giá `HOLD_STEPS = 2` bước đứng yên ở mỗi lần `hand_back` (làm tổng số bước tăng thêm `2` bước/lần trao quyền, thể hiện ở `19.6` bước của `replan` so với `17.6` bước của `resume` trên eval, và đặc biệt đắt trên tay máy C2 khi kèm `backoff`/`detour`: `447.8` bước so với `319.0` bước).
- Dữ liệu: Trên seed eval với `expert` (`τ = 0.02`, `margin = 0.05`), số đoạn takeover trung bình (`n_segments`) mỗi lượt là `1.80` với `replan` (có dời), `1.60` với `replan` (không dời) và `0.80` với `resume` (có dời) (trên seed tuning là `1.60` cho cả `replan` và `resume` khi đích dời). Trong dữ liệu kiểu LeRobot, nhãn `authority` từng khung kết hợp danh sách đoạn `{trigger, start, end}` cho phép tách chính xác các chuỗi hành động sửa sai của người vận hành (loại bỏ các bước `hold` đứng yên) để huấn luyện bổ sung theo kiểu DAgger / human-in-the-loop. Rủi ro khi học trực tiếp từ các đoạn này là lệch phân phối trạng thái (các đoạn takeover chỉ xuất hiện ở vùng sát vật cản hoặc lúc policy đã lệch hướng, thiếu hành vi đi thẳng thông thường) và nguy cơ học phải sai sót của chính người vận hành khi operator không hoàn hảo như `SurrogateOperator`.

## 4. Giới hạn

Tất cả các thí nghiệm trên chỉ chạy trong môi trường mô phỏng (2D numpy và MuJoCo trên CPU), với bốn thành phần thay thế dẫn tới bốn hệ quả cụ thể:

1. Policy: `toy_vla` (và teacher script cộng nhiễu trên tay máy) tạo độ bất định bằng nhiễu/lỗi nhân tạo hoặc `EnsembleVLA` chỉ là hồi quy RFF+ridge trên trạng thái 2D; hệ quả là khả năng bắt lỗi bằng ngưỡng `τ` trong thực tế với một VLA đa phương thức lớn có thể kém nhạy hơn nếu policy tự tin sai có hệ thống (như thấy ở `EnsembleVLA` chỉ đạt AUROC `0.56`).
2. Detector: Bộ phát hiện trong mô phỏng chỉ dùng ngưỡng màu trên ảnh render sạch (hoặc danh sách `ep.perceived` sinh sẵn trong 2D); hệ quả là chưa phản ánh được false positive/false negative do ánh sáng, phản xạ hay vật cản hình dạng phức tạp ngoài đời thực.
3. Operator: Người cầm lái trong bài chính là `expert_chunk` biết trước vật cản và đích thật; hệ quả là kết quả `0/5` va chạm ở các bảng chính mang tính lạc quan, thực tế con người có trễ phản xạ và sai số thao tác (khi thay bằng `SurrogateOperator` trên tuning, va chạm đã tăng từ `0/5` lên `2/5`).
4. Độ trễ: Độ trễ trong các thí nghiệm chính đặt cố định hoặc suy ra từ thời gian `EnsembleVLA` trên CPU này; hệ quả là chưa đo được biến động trễ mạng/hàng đợi cảm biến–điều khiển thực tế trên phần cứng robot thật, và các kết luận ở đây không suy trực tiếp ra robot thật hay xe thật.

## 5. Bonus

- D · ensemble (`n_exec = 4`, `fault_rate = 0.0`, 5 seed tuning): Trên các lượt không chặn (`τ = inf`), AUROC tách chunk lỗi của bất đồng `K = 5` thành viên (`chunk_uncertainty`) đạt `0.56` so với `0.47` của ACC một mẫu (`acc_uncertainty`), với tỉ lệ chunk lỗi tự nhiên là `0.22` (`fault_fraction = 0.217`, `9776` mẫu huấn luyện). Chi phí suy luận trung vị đo trên CPU là `0.143 ms` cho `K = 5` và `0.070 ms` cho `K = 1` (p90 lần lượt `0.150 ms` và `0.077 ms`). Ở `τ = 0.02`, `ksample` đạt `0.00` lỗi lọt với `2.40` takeover/lần (`5/5` tới đích), trong khi `acc` vẫn để lọt `0.20` lỗi/lượt ở mọi ngưỡng `τ` thử nghiệm.
- G · độ trễ (`EnsembleVLA`, `τ = 0.02`, 5 seed tuning): Bảng phân biệt rõ dòng đo trên máy này (`this_cpu`, median `0.147 ms`, p90 `0.168 ms`, tương ứng trễ `d = 1` bước ở 50 Hz) và dòng tham chiếu từ tài liệu (`smolvla_orin`, `200.000 ms` báo cáo từ arXiv 2611.36267, không đo tại đây, tương ứng `d = 10` bước), cùng baseline `none` (`0.000 ms`, `d = 0` bước). Hệ quả của độ trễ tăng lên `d = 10` bước là vị trí quan sát bị cũ làm đề xuất lệch so với hiện tại: ở `n_exec = 4`, `takeover/lần` tăng từ `2.40` (`none`) lên `2.80` (`this_cpu`) và `4.40` (`smolvla_orin`); ở `n_exec = 8`, `smolvla_orin` tăng lên `2.40` takeover/lần so với `1.80` của `none` và `this_cpu` (tất cả vẫn giữ `5/5` tới đích nhờ guard + `τ`).
- F · jerk (`τ = 0.02`, `n_exec = 8`, `w = 3`, 5 seed tuning): Jerk lớn nhất trung bình tại điểm đổi quyền là `0.0569` (`n_switch = 4`), cao hơn khoảng `41%` so với ở biên chunk thông thường là `0.0404` (`n_boundary = 4`).
- Sửa chunk (`margin --repair`, `τ = inf`, 5 seed tuning): Bật `repair_chunk` giảm `takeover/lần` xuống `0.00` ở `margin = 0` và `0.025` (vẫn `4/5` tới đích, `1/5` va chạm như bản không sửa) và xuống `0.20` ở `margin = 0.05` (`5/5` tới đích, `0/5` va chạm, giảm mạnh so với `1.20` takeover/lần khi không sửa). Tuy nhiên nếu biên quá lớn (`margin = 0.08`), cắt ngắn chunk liên tục gây `trig_guard_mean = 21.80`, kéo dài tới `192.4` bước và làm `1/5` lượt bị `timeout` (`4/5` tới đích).
- Operator mô phỏng có lỗi (`handback --operator`, `τ = 0.02`, `margin = 0.05`, `move = True`): Trên 5 seed tuning, khi thay `expert` hoàn hảo bằng `SurrogateOperator` (nhiễu `0.004`, lặp bước `0.2`, trễ phản xạ `2` bước), tỉ lệ tới đích giảm từ `5/5` (`0/5` va chạm) xuống `3/5` (`2/5` va chạm, `min_clearance` `-0.025 m`) cho cả `replan` (`1.60` takeover/lần) và `resume` (`2.20` vs `2.00` takeover/lần của `expert`). Trên 5 seed eval, cả hai đạt `5/5` tới đích (`0/5` va chạm), nhưng `SurrogateOperator` khiến `resume` tăng tải lên `2.20` takeover/lần và `28.8` bước (so với `1.80` và `17.6` của `expert`), còn `replan` tăng từ `19.6` lên `23.6` bước.

## Ghi nhận hỗ trợ

- Sử dụng trợ lý AI Antigravity để hỗ trợ cài đặt môi trường, hoàn thiện các hàm trong `src/robot/robot_lab/solution.py`, chạy các thí nghiệm và tổng hợp số liệu báo cáo. Toàn bộ mã nguồn và số đo đã được kiểm tra lại qua `pytest` và `verify.py --rerun`.
