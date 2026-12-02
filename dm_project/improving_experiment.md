# SHADE 特徵交互作用改良實驗：實施步驟

## 1. 研究目標與假設

本實驗檢驗：在沒有特徵分組標籤的前提下，於 SHADE encoder 前加入可學習的低秩特徵交互作用，是否能改善嵌入空間中的密度式分群品質，且不破壞原始資料的 density-connectivity 結構。

此設計是本研究提出的改良方向，並非 SHADE 論文已提出或驗證的方法。實驗結論須以多次執行及容量對照組為依據，不以單一資料集或最佳一次結果判斷。

對每筆輸入 \(x \in \mathbb{R}^{D}\)，交互作用模組計算：

\[
q_r(x) = (a_r^\top x)(b_r^\top x), \qquad r=1,\ldots,R
\]

並將 \(x'=[x,q_1(x),\ldots,q_R(x)]\) 傳入 encoder。Decoder 仍須重建原始輸入 \(x\)，而不是擴增後的 \(x'\)。總損失為：

\[
L = L_d + \lambda L_{rec} + \gamma L_{reg}
\]

其中 \(L_d\) 的原始 density-connectivity 距離一律由原始 \(X\) 計算，不可改用 \(x'\)；\(L_{rec}\) 重建原始 \(x\)；\(L_{reg}\) 用來控制交互作用權重的複雜度。

## 2. 現有程式與資料位置

- `shade/shade.py`：SHADE 的訓練流程。`_SHADE_Module._loss` 以原始資料建立／查詢 DCTree 距離，並以嵌入的平方歐氏距離計算 density loss；這是加入模組時必須保留的基準行為。
- `dcdist/dctree_clusterer.py`：以 DCTree 階層穩定度選取群集，保留其自動估計群數與噪聲標籤行為。
- `experiments/benchmarks/benchmark_shade.py`：已有多資料集、多次重複、ARI/NMI 等指標及 runtime、群數輸出，但目前評估演算法清單使用 `SHADE_SHiP`，不是 `SHADE`。本實驗在 `dm_project` 建立獨立 runner，不改動此 benchmark，也不把 `SHADE_SHiP` 誤當成原始 SHADE。
- `experiments/datasets/datasets.py`：原本提供資料集載入與標準化；新 runner 讀取原有 Synth_low、Synth_high、TCGA 檔案，HAR 與 Pendigits 使用 OpenML data IDs 1478 與 32，並在 `dm_project` 內套用表格資料逐特徵標準化，避免原載入器在原資料夾建立 cache。
- `experiments/motivation/dcsi.py`：已有 DCSI 實作。`dcsiscore` 會修改傳入的 `partition`，呼叫時先傳入標籤副本，避免污染其他指標。
- SHADE README 所列的 `clustpy` 在目前 Windows/Python 3.12 環境須編譯 native extension，安裝失敗於缺少 MSVC。為避免安裝大型編譯工具，本實驗 runner 在 `dm_project` 內依原始 SHADE 網路結構與 loss 重現 A 組，再實作 B–D；此 A 組是本地重現，並非直接呼叫 `SHADE` 類別。原論文程式維持唯讀。
- 合成資料 `experiments/datasets/low_data_100.npy`、`high_data_100.npy` 已存在。DENSIRED 產生器目前不是此資料夾已確認的依賴；列為合成資料擴增，而非第一階段的必要條件。
- TCGA 特徵檔目前是 `TCGA_PANCAN_HiSeq_data.csv.zip`，但載入程式預期未壓縮的 `TCGA_PANCAN_HiSeq_data.csv`。執行 TCGA 前須確認並處理解壓／載入路徑，不要將大型解壓副本加入版本控制。

## 3. 實施階段

### 階段 0：建立可重現的原始 SHADE 基準

1. 先確認 `dm_project` 的環境可執行本地 SHADE 基準，並能載入 Synth_low、Synth_high；記錄 Python、PyTorch、CUDA（若使用）、資料版本及執行裝置。
2. 以目前 SHADE 的設定建立 A 組本地基準：batch size 500、embedding size 10、Adam、learning rate \(10^{-3}\)、100 個 clustering epochs、`min_points=5`、不預訓練、隱藏層 LeakyReLU。這些值對齊論文／程式的預設，不要在不同模型組間變動。
3. 每個資料集使用十個固定且不同的 random seed；同一資料集、同一 repetition 的所有模型共用 seed。標籤只用於事後評估。
4. 確認原始 SHADE 的 ARI、NMI、DCSI、群數、噪聲比例和執行時間可寫入結果檔。若論文重現數值與論文報告有差異，先記錄資料處理、版本或實作差異，不要在改良模型中途調整基準設定。

### 階段 1：實作低秩交互作用自編碼器

1. 在 `dm_project/interaction.py` 新增交互作用自編碼器與訓練 wrapper；重現原始 SHADE 的必要訓練路徑，但不修改或擴充 `shade/` 核心程式。
2. 模組輸入維度為 \(D\)，交互作用輸出維度為 \(R\)。Encoder 接收 \(D+R\) 維的串接向量；Decoder 輸出維度固定為 \(D\)，重建目標仍是原始 batch。
3. \(a_r,b_r\) 設為可訓練參數。初始版本使用無偏置的投影，且不額外指定特徵配對或使用標籤資訊。
4. 主要比較先固定 `R=16`；若要做 rank sweep，候選值預先固定為 8、16、32，且不得用真實標籤挑選。
5. 確認交互作用參數與 encoder 一起由改良版 optimizer 更新；避免預訓練或初始化流程意外將交互作用參數凍結。
6. 保持現有 \(L_d\) 路徑不變：DCTree 與 batch density-connectivity 距離只接收原始 \(X\)；嵌入距離照常由新 encoder 輸出的 \(z\) 計算。保留原始 reconstruction loss 的係數與定義。
7. 先不加入稀疏正則化，確認新 encoder 可訓練、輸出形狀正確、loss 有限，且訓練／推論皆不需要標籤。

### 階段 2：加入稀疏正則化

1. 在交互作用權重上加入明確的正則項，例如
   \(L_{reg}=(\lVert A\rVert_1+\lVert B\rVert_1)/(2DR)\)，並將 \(\gamma L_{reg}\) 納入總損失。
2. 主要比較先固定 \(\gamma=10^{-4}\)；若要 sweep，候選值預先固定為 \(0,10^{-5},10^{-4},10^{-3}\)，並完整報告，不以真實標籤挑選。若輸入資料尺度不同，須先確認正則項與既有 loss 的量級並記錄選擇依據。
3. 報告非零權重比例或權重稀疏度，並檢查加正則化後的結果是否更穩定；不能只以權重變稀疏推論分群改善。

### 階段 3：建立公平的模型對照與消融

以同樣資料切分／預處理、seed、訓練 epoch、optimizer、embedding size、DCTree 與初始 SHADE loss 比較：

| 組別 | 設定 | 要回答的問題 |
|---|---|---|
| A | 原始 SHADE | 基準表現 |
| B | SHADE + 低秩交互作用，\(\gamma=0\) | 加入交互作用是否有效 |
| C | SHADE + 低秩交互作用 + 稀疏正則化 | 稀疏限制是否改善品質或穩定性 |
| D | SHADE + 無交互作用的容量對照模組 | B/C 的提升是否只是參數量增加 |

D 組保留與交互作用分支相同的輸出寬度及參數量，但不做投影間乘法，改用兩組獨立的 LeakyReLU 線性投影相加（例如 \(\operatorname{LeakyReLU}(A^\top x)+\operatorname{LeakyReLU}(B^\top x)\)）。逐組記錄可訓練參數總量；若無法做到完全相同，報告實際差值並避免宣稱嚴格等參數。

### 階段 4：依序執行資料集

1. **合成資料：Synth_low、Synth_high。** 先確認改良模型不會明顯破壞 density-connectivity 結構。若效果只在其中一種合成條件出現，延伸測試不同維度、密度及噪聲比例；DENSIRED 僅在確認可用後加入，並保存產生參數與 seed。
2. **主要表格資料：Pendigits。** 作為真實高維資料的主要評估資料集。
3. **限制案例：HAR、TCGA。** HAR 可能含彼此 density-connected 的活動類別；TCGA 可能更接近 Gaussian-like clusters。將它們用於分析適用範圍，不預設 SHADE 或改良版必定勝出。
4. 若 TCGA 尚未能正確解壓／載入，先將該資料集標為未執行並記錄原因，不以其他資料冒充 TCGA 結果。

### 階段 5：評估、統計與結果保存

每個資料集、模型、seed 至少保存一筆逐次結果，欄位建議如下：

`dataset, model, seed, ari, nmi, dcsi_input, dcsi_embedding, dcsi_sample_size, n_clusters, noise_ratio, runtime_seconds, dc_tree_setup_seconds, parameter_count, interaction_rank, gamma`

- **外部指標：** ARI、NMI；使用真實標籤只作事後評估。
- **密度結構：** DCSI；明確記錄計算所用表示（原始標準化 \(X\) 或嵌入 \(z\)）及 `min_pts`。該計算為平方複雜度，對超過 2,000 筆的資料使用按 seed 固定、各模型共用的 2,000 筆子樣本，並記錄樣本數。由於現有實作會改動 labels，傳入 `labels.copy()`。
- **自動分群行為：** 非噪聲群數及噪聲比例（`label == -1` 的比例）。
- **成本：** 訓練／總執行時間及可訓練參數量。固定硬體及計時範圍，並分開記錄資料前處理時間（若包含）。
- **穩定性：** 對十次執行報告平均值與標準差；需要時對同 seed 的模型差異做配對比較。不可只報最佳 run。
- 若要同時報告原始空間與嵌入 DCSI，使用不同欄位名稱（例如 `dcsi_input`、`dcsi_embedding`），避免混為同一指標。

主要結果固定使用 `R=16`、\(\gamma=10^{-4}\)，並在所有資料集保持一致。結果保存逐次設定、共享 DCTree 建置時間及預測 labels；DCSI 在最多 2,000 筆固定子樣本計算，避免平方記憶體需求。新增 runner 明確執行 A–D；不沿用目前 benchmark 中只列 `SHADE_SHiP` 的演算法清單。

## 4. 驗收條件與停止規則

- A–D 對同一資料集使用完全一致的預處理和 seed；標籤不進入訓練、參數選擇或 DCSI 以外的分群程序。
- 單元測試確認交互作用輸出維度、decoder 重建維度、正則項有限，並確認 density loss 收到的仍是原始 \(X\) 所建／查詢的距離。
- A 組可獨立重現；B/C/D 的參數量、loss 權重及執行設定均有紀錄。
- Synth_low、Synth_high 的十次結果完整後才進入主要表格資料；TCGA 資料載入確認前不開始該資料集的正式比較。
- 若 B/C 未優於 A，或未優於 D，照實報告為未證明交互作用帶來增益；若 ARI/NMI 上升但 DCSI、噪聲比例或穩定性惡化，需一併呈現並討論取捨。

## 5. 建議執行順序摘要

1. 驗證資料載入與原始 SHADE 基準。
2. 實作低秩交互作用自編碼器，確認 loss 資料流及形狀正確。
3. 執行 B 與容量對照 D。
4. 固定驗證流程後加入稀疏正則化，執行 C。
5. 依序完成合成資料、Pendigits、HAR 與 TCGA。
6. 彙整平均值、標準差、容量、成本及限制案例，依證據判斷是否支持研究假設。
