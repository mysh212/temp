# 實驗日誌

## 2026/3/22

寫出了第一版框架

## 2026/3/23

 - 發現了一堆 bug ，改掉
 - 從 ***Jupyter Notebook*** 升級成正常的 ***Python* 專案**
 - 完成自動化流水線(訓練 -> 測試 -> 上傳)
 - Learning Rate 固定在 $10 ^ {-4}$
 - EPOCH 設定在 $3$

## 2026/3/24

讓它跑一天:D

> 大概跑到了 EPOCH 30 附近

## 2026/3/25

### General

 - 用了 `torch_lr_finder` 發現 ***learning rate*** 根本在亂設， $200\%$ 卡在 ***local minimum***
 - 寫好 ***Validation Testcase***
 - 讓 ***learning rate*** 自動化

### Others

 - 目前設定讓 ***learning rate*** 自己從 $10 ^ {-2}$ 慢慢下降。
 - 發布了 ***Ver. 3.0***
 - 又從頭開始訓練了
