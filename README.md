[进入 EXT-03-A1 研究、代码与结果](a1/README.md) · 下文保留 A0 版本说明。

# quant-math · EXT-03-A0

研究现货区域与价格路径。先读 [定义](docs/method.md)，再看 [区域统计](results/zones.csv)、[方向概率](results/prediction.csv) 和 [首次到达](results/first.csv)。模型参数在 results/logit.json。均为历史探索。

2024–2025 的 168 小时支撑触及后，12 小时平均毛收益在 SOL、BTC、ETH 分别为 +45.8、+19.2、−22.6 bp。48 小时支撑分别为 +15.6、+15.3、+4.5 bp。高量节点分别为 +13.1、+13.9、+3.7 bp。事件可重叠，不能把均值连乘。三个币种的 168 小时阻力反向收益均为负。阻力统计仅为方向诊断，未模拟融券。

方向 logit 仅在 ETH 上降低 Brier 误差，0.24880 降至 0.24814。把目标改为 12 小时内先到 +2 ATR 后，BTC、ETH 的 AUC 分别为 0.571、0.578，Brier 相对各自常数基线降低 0.00238、0.00327。SOL 误差增加。超时也算未成功，分数可反映波动而非纯方向。

[复跑](experiments/README.md) · [经济回放](https://github.com/kei4131/quant-fusion)
