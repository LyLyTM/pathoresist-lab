# pathoresist-lab

Census exact cho câu hỏi: accuracy của một VLM bệnh học che giấu điều
gì về mức độ câu trả lời thật sự dựa vào ảnh — và các định nghĩa
"kháng nhiễu" (resistance) khác nhau đảo hạng mô hình ra sao?

Điểm xuất phát là abstract của Zhaoming Han và cộng sự, *Benchmark
accuracy conceals visual and textual vulnerabilities in
vision-language models for pathology* (arXiv:2612.36374, nộp
22/12/2026): benchmark 6 nhiệm vụ, 9.600 trường hợp gốc + bị nhiễu,
đo accuracy, visual resistance và textual resistance trên 16 mô hình
4 nhóm; mô hình trả lời đúng khi không có ảnh, dễ bị văn bản mâu
thuẫn tác động, mô hình chuyên biệt bệnh học kháng nhiễu tổng hợp
thấp hơn mô hình đa dụng, mô hình cùng accuracy có lỗ hổng khác nhau,
prompting cải thiện tuỳ nhiệm vụ chứ không nhất quán (khẳng định của
tác giả).

Lab này **chỉ đọc abstract**, không tái lập benchmark, nhiệm vụ hay
số liệu của tác giả. Thay vào đó lab tự định nghĩa mô hình rời rạc
tường minh, tính exact bằng `Fraction`, thư viện chuẩn thuần:

- Quần thể câu hỏi độ khó `d ∈ {0, 1/2, …, 4}`; mô hình có bằng chứng
  thị giác `v`, bằng chứng prior/văn bản `p`, độ nhạy văn bản `α`.
  Đúng ở bản gốc khi `v+p>d`, không ảnh khi `p>d`, văn bản mâu thuẫn
  (cường độ `t=2`) khi `v+p>d+αt`.
- Visual resistance điều kiện = tỉ lệ câu đúng gốc ngừng đúng khi bỏ
  ảnh; textual resistance điều kiện = tỉ lệ câu đúng gốc vẫn đúng
  dưới văn bản mâu thuẫn. Bản không điều kiện cũng được tính để so.
- Census đầy đủ: lưới `(v,p,α)`, mọi phân phối trên 16 mẫu kết quả
  4 điều kiện (gốc/mất ảnh/mâu thuẫn/thiếu đáp án đúng), mọi mẫu dấu
  prompting 6 nhiệm vụ, mọi cặp đánh đổi accuracy–resistance.

## Phát hiện chính (benchmark 8 bảng, ~10 giây)

- **Accuracy chỉ nhận dạng tổng `v+p`, không nhận dạng nguồn bằng
  chứng.** Ba mô hình cùng accuracy 66,67%: grounded (`v=3,p=0`)
  visual resistance 100%, balanced (`v=p=3/2`) 50%, prior-heavy
  (`v=1,p=2`) 33,33% và trả lời đúng 44,44% khi không có ảnh.
  Mô hình "specialist" (`v=5/2,p=1,α=3/2`) accuracy cao hơn general
  (`v=2,p=1,α=1/2`) 77,78% so 66,67% nhưng textual resistance chỉ
  14,29% so 66,67% — đúng hình dạng abstract mô tả, sinh ra chỉ từ
  một tham số độ nhạy văn bản.
- **Census lưới 310 mô hình: 8.320 cặp cùng accuracy, visual
  resistance khác nhau ở 82,03% số cặp (chênh tối đa 100 điểm),
  textual resistance khác ở 80,30%, và hai resistance xếp hạng cặp
  ngược nhau ở 36,50%** — "kháng nhiễu" không phải một chiều duy
  nhất, gộp hai resistance thành một số sẽ che mất đánh đổi này.
- **Không có accuracy nào ràng buộc được resistance.** Census mọi
  phân phối trên 16 mẫu kết quả (mẫu số 8, 490.314 phân phối): ở mọi
  mức accuracy từ 12,5% tới 100%, cả visual lẫn textual resistance
  điều kiện đều chạy đủ [0%, 100%]. Đây là phát biểu nhận dạng,
  không phải phát biểu về mô hình thật: accuracy một mình không
  chứa thông tin nào về resistance.
- **Định nghĩa resistance tự nó đảo hạng.** Census phân phối mẫu số
  3 (696 mô hình, 241.860 cặp): xếp hạng theo visual resistance
  điều kiện và không điều kiện ngược nhau ở 4,10% số cặp; 41.216 cặp
  hoà theo định nghĩa điều kiện nhưng phân biệt được theo không
  điều kiện và 43.392 cặp ngược lại. Benchmark phải công bố định
  nghĩa, nếu không "kháng nhiễu hơn" là câu không có nghĩa.
- **Đúng khi không có ảnh phải trừ mức đoán mò.** Với K=4 lựa chọn,
  no-image accuracy 30/40/50% tương ứng rò rỉ prior đã hiệu chỉnh
  đoán mò 6,67/20,00/33,33%. Nhưng phát hiện rò rỉ cần đủ mẫu:
  P(no-image ≥35% | đoán mò thuần) là 9,83% ở n=50, 1,64% ở n=100,
  0,10% ở n=200 — nhiệm vụ nhỏ không phân biệt được rò rỉ 10 điểm
  với may mắn. Resistance điều kiện còn đắt hơn: mẫu hiệu dụng là
  `acc·n`, phương sai phình `1/acc` (×2 ở accuracy 50%, ×3,33 ở
  30%), nên mô hình yếu có resistance đo kém chính xác nhất đúng
  lúc cần đo nhất.
- **Tổng hợp qua nhiệm vụ có thể đảo ngược kết luận từng nhiệm vụ
  (Simpson).** Specialist hơn general đúng 5 điểm ở cả 6 nhiệm vụ
  vẫn thua tổng hợp 60,75% so 79,00% nếu trọng số nhiệm vụ lệch về
  nhiệm vụ khó. Ngay cả khi trọng số câu hỏi bằng nhau, visual
  resistance điều kiện tự mang trọng số là số câu đúng: specialist
  hơn 5 điểm mọi nhiệm vụ vẫn thua 59,44% so 65,00% nếu số câu đúng
  của nó dồn vào nhiệm vụ kháng nhiễu thấp. "Kháng nhiễu tổng hợp
  thấp hơn" vì vậy có thể là artefact của trọng số, không nhất
  thiết là tính chất mô hình — phải báo cáo theo nhiệm vụ.
- **Prompting: tổng hợp dương không nghĩa đa số nhiệm vụ tốt lên.**
  Census 64 mẫu dấu cải thiện 6 nhiệm vụ (trọng số và độ lớn lệch):
  2 mẫu tổng hợp dương trong khi đa số nhiệm vụ xấu đi, 2 mẫu ngược
  lại. Và khi đáp án đúng vắng mặt, cách chấm tự nó đảo hạng: mô
  hình abstain 80% thắng mô hình abstain 40% theo chấm nghiêm
  (80% so 40%) nhưng thua 80% so 85% nếu chọn đáp án nhiễu "hợp lý"
  được 3/4 điểm phần.
- **Điểm tổng hợp accuracy + λ·resistance là một lựa chọn giá trị,
  không phải phép đo.** General (80%, kháng 50%) so specialist
  (85%, kháng 30%) đảo hạng tại λ=1/4. Census lưới phần hai mươi:
  88.200 cặp đánh đổi thật, 53,25% đảo hạng ngay tại λ≤1, λ trung vị
  đúng 1 — trọng số resistance bằng trọng số accuracy đã đủ đảo
  hơn nửa số cặp đánh đổi, nên mọi bảng xếp hạng một con số đều
  ngầm chọn λ.

## Chạy

```bash
python3 -m unittest discover -s tests   # 19 test
python3 -m benchmarks.bench             # 8 bảng, ~10 giây
```

## Giới hạn

Chỉ đọc abstract; định nghĩa resistance, nhiệm vụ và cách nhiễu thật
của benchmark không được tái lập — mô hình ở đây tự định nghĩa và
ghi rõ. Quần thể độ khó 9 mức và bằng chứng cộng tính là đồ chơi:
kết quả nhận dạng (accuracy không ràng buộc resistance, định nghĩa
đảo hạng, Simpson) là tính chất của phép đo, nhưng độ lớn cụ thể
không chuyển sang mô hình thật. Số 9.600/6 nhiệm vụ/16 mô hình là
khẳng định của tác giả, lab chỉ suy ra hệ quả số học từ chúng.

## English summary

Exact rational census of accuracy vs visual/textual resistance,
prompted by the pathology VLM benchmark abstract (arXiv:2612.36374;
abstract only, no reproduction). In an additive-evidence model
accuracy identifies only v+p: three models at 66.67% accuracy have
visual resistance 100/50/33%, and a higher-accuracy "specialist"
has textual resistance 14% vs 67%. Across 8,320 same-accuracy pairs
in a 310-model grid, visual resistance differs in 82% (max gap 100
points) and the two resistances rank pairs oppositely in 36.5%. A
full census of outcome-pattern distributions shows resistance spans
[0,100%] at every accuracy level — accuracy alone carries no
information about resistance. Conditional vs unconditional
resistance definitions reverse 4.1% of pair rankings. No-image
accuracy must be chance-corrected (50% at K=4 is 33% leakage), and
detecting 35% no-image accuracy needs n≈200, not 50; conditional
resistance variance inflates by 1/acc. Aggregation can reverse
per-task conclusions (Simpson), including through the correct-count
weights built into conditional resistance. Prompting aggregate gains
can hide majority-task losses, absent-option scoring rules flip
rankings, and a composite acc+λ·resistance score flips 53% of
trade-off pairs already at λ≤1 (median λ=1).

## License

MIT
