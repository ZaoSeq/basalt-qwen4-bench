# Basalt + Qwen4-35B-A3B on an RTX PRO 6000

Benchmark script and raw data for running Qwen4-35B-A3B (NVFP4 pack) with [Basalt](https://github.com/jesdga95/basalt) 0.7.2 on one RTX PRO 6000 Blackwell Max-Q (300 W): single-request decode speed in Traditional Chinese, English and Python with the DFlash 2 drafter, the MTP drafter and drafting off, plus concurrency 1 to 4.

中文：Basalt 在 RTX PRO 6000 Max-Q 上跑 Qwen4-35B-A3B（NVFP4）的實測腳本與原始數據。

完整說明：<https://compute.zaoseq.com/articles/basalt-qwen4-35b-a3b/>

## 結果摘要

![單人解碼速度](figures/fig1-single.png)

單人解碼速度（token/s），中位數（三次的最小–最大）：

| 推測解碼 | 繁體中文 | 英文 | 程式碼 |
|---|---|---|---|
| DFlash 2（預設） | 240.7（239.5–252.3） | 335.4（313.7–337.9） | 756.2（726.9–841.6） |
| MTP | 283.7（282.3–287.2） | 310.9（268.9–326.0） | 646.9（516.8–689.7） |
| 關閉 | 237.6（235.9–249.7） | 233.6（189.7–241.9） | 280.2（249.7–281.1） |

- 推測解碼主要幫到程式碼（2.7 倍）；繁中用 DFlash 2 幾乎沒有加速，MTP 快 18%。
- DFlash 2 設定下並發 4 總輸出 654.6 token/s，每個請求 177 到 181 token/s。
- 9 篇繁中輸出中 8 篇混入簡體字（每篇 0 到 67 個），7 篇夾雜一般英文單字（`check_text.py`）。
- MXFP8 版本沒有測：下載到 35 / 61.9 GB 時速度降到每秒 2 到 7 MB。

## 測試條件

| 項目 | 內容 |
|---|---|
| GPU | NVIDIA RTX PRO 6000 Blackwell Max-Q 96GB，功耗上限 300 W，驅動 595.112.07 |
| 主機 | Xeon Platinum 8352Y、64 執行緒、995 GB RAM，Ubuntu 22.04 |
| 引擎 | Basalt 0.7.2（git c696074aa），從原始碼編譯，`-DBASALT_MODELS=qwen4exp` |
| 啟動 | `bin/basalt serve Qwen4-35B-A3B-NVFP4.basalt --kv int8 --max-context 32768 --max-running 4`，另測 `--drafter mtp` 與 `--spec 0` |
| 取樣 | 每請求最多輸出 512 token、temperature 0.7、關閉思考模式 |
| 次數 | 單人每種提示 3 次取中位數；並發每點 1 次（只在 DFlash 2 設定） |
| 機器 | 租自 ZaoSeq Compute；細節見 `data/env.json`；2026/12/10 實測 |

解碼速度 = 輸出 token 數 ÷（結束時間 − 第一個字出現的時間），不含 prefill 與排隊。

## 限制

- 只在一台 300 W 的 Max-Q 卡、一天內測過，只測到並發 4。
- 沒有評估輸出品質與正確率，沒有測思考模式、長上下文與 MXFP8 版本。

## 重現

Ubuntu 24.04 可以直接用 Basalt Releases 的壓縮檔。Ubuntu 22.04 的官方壓縮檔需要 glibc 2.38 跑不了，要從原始碼編譯：

```bash
sudo apt-get install -y software-properties-common
sudo add-apt-repository -y ppa:ubuntu-toolchain-r/test
sudo apt-get install -y gcc-13 g++-13 ninja-build git aria2
pip install cmake
# binutils 2.38 組譯不了 AVX-VNNI-INT8，另外裝新版 as 並用 -B 指給 GCC
micromamba create -y -p ~/bu -c conda-forge binutils && mkdir -p ~/asbin && ln -s ~/bu/bin/as ~/asbin/as

git clone https://github.com/jesdga95/basalt && cd basalt && git checkout v0.7.2
CC=gcc-13 CXX=g++-13 cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DBASALT_MODELS=qwen4exp \
  -DCMAKE_CUDA_HOST_COMPILER=g++-13 -DCMAKE_CXX_FLAGS="-B$HOME/asbin" -DCMAKE_C_FLAGS="-B$HOME/asbin"
cmake --build build
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt

aria2c -x16 -s16 -o Qwen4-35B-A3B-NVFP4.basalt \
  https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt/resolve/main/Qwen4-35B-A3B-NVFP4.basalt
bin/basalt serve Qwen4-35B-A3B-NVFP4.basalt --kv int8 --max-context 32768 --max-running 4 --port 8080

STRATA_MODEL=Qwen4-35B-A3B REPEAT=3 LEVELS=1,2,4 python3 bench.py nvfp4-dflash2

pip install opencc-python-reimplemented
python3 check_text.py data/nvfp4-dflash2.json
```

`bench.py` 與 [strata-qwen4-bench](https://github.com/ZaoSeq/strata-qwen4-bench) 是同一支，環境變數沿用 `STRATA_BASE`、`STRATA_MODEL`，可以指向任何 OpenAI 相容端點，結果寫到 `results/<名稱>.json`。原始數據包含每次請求的首字延遲、輸出 token 數與完整輸出文字；輸出文字中模型提到的雲端業者名稱已改成 `[VENDOR]`，其餘未更動。

## License

MIT
