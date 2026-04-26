# AI HW2

## Project

This is ysh's homework project at class `人工智慧概論及實作` .

The goal of this project is to make the training process in Homework 2 easier.

The advantage using this project is listed below:

 - Automatic submission
 - Automatic ***learning rate*** adjustment
 - Automatic running tests / encoding
 - Adjustable environment variable
 - Interruptable training process
 - ... (plenty)

## Files

```
.
├── README.md
├── core
│   ├── general.py
│   ├── log.py
│   └── web.py
├── lib
│   ├── encode.py
│   ├── env.py
│   ├── model.py
│   ├── pre.py
│   ├── run.py
│   ├── submit.py
│   └── type.py
├── main.py
├── pyproject.toml
└── uv.lock
```

Above is the file structure of this project, as we can see, this project comes in standard ***Python*** format, using `uv` for environment magnagement.

## Usage

> In order to use this project, please follow the steps below to set up.

### Submodule

There's a submodule called `core` included in this project, remember to initialize it.

```bash
git submodule update --init
```

### Environment

The only environment file you have to set up by your self is `.env`, which should be placed in the root directory of this project.

And the format should look like this:

```
KAGGLE_API_TOKEN=<your-token>
```

We need this token from ***Kaggle*** just for submission purpose, if you don't really need this function, just left it blank.

And there's another environment file which we've already set up some hyper-parameters for you. It's located at `lib/env.py`, the reason I've put it in a ***Python*** file is that we can include and record the hyper-parameters into version control system just for laboratory tracking.

### File structures

And as a training bot, you should get it a Dataset obviously, so before you run any script in this project, just remember to download the dataset and put it into `data` directory.

And after you finished the doenloading process, the `data` directory should look like this:

```
data
├── test
│   ├── imgs
│   └── masks <- Not really
├── train
│   ├── imgs
│   └── masks
└── valid
    ├── imgs
    └── masks
```

And in order to make it easier to track the result after each modification or version, I personally suggest you to make a directory outside this project and use the ***symbolic link*** to link it into `data`.

### Dependencies

And as above, this project select `uv` as the environment manager, we can set the dependencies up easily using the following command:

```bash
python3 -m pip install uv
uv init
uv sync --no-dev
```

Note that if you need to use ***Jupyter Notebook*** for debugging purpose, just feel free to remove the `--no-dev` flag in the third line above.

### Run

And we all set up finally, just enter the command below:

```bash
uv run main.py
```

And if you're on a UNIX-based system, you can use a `screen` with the following command:

```bash
uv run main.py 2>&1 | tee -a data/t.out
```

Just for background job and make sure that you can attach to this session by typing:

```bash
tail -f data/t.out
```

## Results

After you finished training the very first ***EPOCH***, you should notice there are some new files generated `data`:

```
data
├── counts.json
├── losses.json
├── model.0.mdl
├── optr.st
├── pre.csv
├── sedr.st
├── t.out
├── test
│   ├── imgs
│   └── masks
├── train
│   ├── imgs
│   └── masks
└── valid
    ├── imgs
    └── masks
```

And below are the purpose of each file:

 - `counts.json` if you've turned on the flag `WEIGHT_BALANCE` then this file would appear, recording the total numbers of pixels among each classes.
 - `losses.json` recording ***loss*** value for each ***EPOCH*** and current ***learning rate***
 - `optr.st` the state dict of ***Optimizer***
 - `sedr.st` the state dict of ***Scheduler***

That's all, have fun.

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
 - 發現從 ***EPOCH 2*** 開始，速度呈倍數下降。
    - 決定暫時 ***Rollback*** 回 ***Ver. 2.1*** 。

## 2026/3/26

### Problem Figuring

 - 為了解決速度問題，開始從 ***Ver. 2.1*** 翻程式碼。
 - 發現問題出在 ***commit 2377da568a42d7ce49c987df67fbbfaa5f69904d*** ，也就是 ***Ver. 3.0*** 的前一版。
 - 這版更新了四個東西: `Validation` `train_val_split` `scheduler` `optimizer` -> 超多==
 - 一個一個拆開試 -> 發現問題出在 `Pytorch` 內建的 `random_split`

### Fixes

 - 回到最新版，砍掉 `random_split` ，改成手動分割，發布 ***Ver. 3.1*** 。

## 2026/4/2

 - 經過好幾天沒日沒夜的訓練後，發現準確度完全沒有提高。
 - 開了一個新分支 `pretrained` ，用來放別人 ***pretrain*** 好的 `UNET`
 - 更新了 `Python` 版本
 - 偽發布了 ***Ver. 3.5***
 - 修掉了 **在跑 *Test* 的時候需要重新 *load* 一次 *model* 的問題**
 - 更新了 ***LABEL***
 - 使用了 **先訓練 *decoder* 再訓練 *encoder* 的策略**
 - 先用 `ResNet` 當 ***pretrained model***

### More

 - 發現雖然 `ResNet` 很快但成效依舊不彰
 - 拿 `EfficientNet-B3` 來用

## 2026/4/3

 - 拿 `EfficientNet-b3` 來測試，效果奇佳(?)
 - 但跑到 ***EPOCH 27*** 的時候就差不多收斂了，但還是讓它跑完了就是。
 - 睡前把 `ResNet50` 給跑下去了

## 2026/4/4

 - 兒童節，來寫個 ***Image Transformation***
 - 因為 `ResNet50` 還沒跑完，所以打算等收斂後再來正式啟用
 - 發布了 ***Ver. 4.0***
 - 睡前把程式跑下去了，效果奇佳，但因為 ***learning rate*** 現在是 $3 \times 10 ^ {-4}$ ，感覺有點卡 ***local minimum***

## 2026/4/5

 - 一覺醒來發現過 ***baseline*** 了，而且分數最高的是最新的 ***submission*** ，相當不錯
 - 但發現明明準確度一直提升，但 ***learning rate*** 已經掉到 $3 \times 10 ^ {-6}$ 附近了，感覺 ***penalty*** 有點重或 ***patience*** 有點太低。
 - 發現了類別嚴重不平均的問題，決定採用 `Weighted Cross Entropy`
 - 發布了 ***Ver. 5.0***
 - 維護了一下程式碼
 - ~~但打算保持使用 ***Ver. 4.0*** ，並且把 ***patience*** 改高再跑一次後再用最新的程式碼~~。

### Epilogue

 - 把 ***Ver. 4.0*** 的第一次訓練停在了 ***EPOCH 79*** ，因為它看起來似乎收斂了(?
 - 發現 ***Ver. 4.0*** 有個 ***bug*** ，就是它會在 ***Validating Dataset*** 上做 ***Transformation*** ，導致 ***loss function*** 不準。
 - 暫時把 ***bug*** 擱著，拿著 ***EPOCH 79*** 的模型直接給 ***Ver. 5.0*** 重新做訓練(因為模型架構沒動到)。

### Epilogue II

 - 然後 ***Ver. 5.0*** 效果奇爛，看起來應該是因為權重太不平均了(反比)，所以對它做了 $f(x) = log ^ x$
 - 先繼續訓練 ***Ver. 4.0*** (重設了 ***learning rate*** 以確認不是卡在 ***local minimum***)
 - 睡前把新版的跑下去了， ***learning rate*** $3 \times 10 ^ {-3}$ 、 ***patience*** $3$

### 2026/4/6

 - 早上起來看結果不是很好，懷疑是 ***patience*** 太高導致它無法收斂
    - EPOCH 8 -> 0.29
    - EPOCH 24 -> 0.37
 - 先跑一個關掉 ***Weight Balance*** 的當對照組。

### 2026/4/10

 - 跑了好幾天發現大概到 ***EPOCH 292*** 得時候才會收斂?_?
 - 嘗試開始跑新的模型 / UNET 變體 - `DeepLabV3+`
 - 因為新模型嚴格要求輸入圖片長寬要是 $16$ 的倍數，因此寫了 ***Padding Function***

### 2026/4/11

 - 早上起來發現準確度竄升得比 ***Ver. 5.0*** 還快ouo
 - 確認版本穩定了，發布 ***Ver. 6.0***

### 2026/4/13

 - 變體還在跑
 - 將 ***Loss function*** 改為與 ***mIOU*** 更相近的 ***DiceLoss***
 - 發布了 ***Ver. 7.0***
