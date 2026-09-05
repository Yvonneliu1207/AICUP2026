# v0.4 10-class preflight baseline

新增五種程序式資料生成器：

- `broken_cell`：裂片／破碎；多邊形碎片暗區 + 放射裂線。
- `solder_failure`：焊接不良／虛焊；沿匯流帶的多個局部接觸失效點。
- `snail_trail`：蝸牛紋；蛇行細長暗紋 + 柔和暈染。
- `delamination`：分層／脫層；跨 cell 的柔邊不規則片狀／氣泡狀低頻區。
- `discoloration`：變色／黃化；RGB 黃褐色低頻色偏 proxy。

> 注意：黃化主要是 RGB 可見光現象。此 baseline 讓 VLM 可看見 RGB 色偏；smoke detector 仍轉灰階，只驗證 pipeline contract，不代表正式黃化辨識能力。

預設 10 類：micro_crack, dead_cell, finger_failure, pid, hotspot, broken_cell, solder_failure, snail_trail, delamination, discoloration。
