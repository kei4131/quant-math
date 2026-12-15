# A0 区域接口

输入按 UTC 小时升序的 RangeIndex DataFrame，列 t,o,h,l,c,v。输出 measure 与输入同行，valid 要求连续历史。ATR 为 24 根真实波幅算术均值。fast 和 slow 取此前 48、168 根极值，node 为前 72 根最大成交量 K 线的典型价，作为价格密集区的简化代理，未使用逐价成交分布。后缀 1 表示支撑，-1 表示阻力。前收在带外，当根最低或最高触入或穿过前 ATR 的 0.35 倍带宽即触发。三类可重复。实体、收盘相对上下影位置、6/24/168 小时动量、相对量、波动、振幅和均价偏离用于收盘后判断。趋势取 168 小时变动除当时 ATR，±2 内为横盘。

label 为下一根开盘至第 12 根收盘简单收益。支撑并集按币训练 L2 logit，C=0.1，特征顺序见模型文件。正收益及对称 1、2 ATR 上障碍先达分别拟合，同根触双线判失败。路径模型不参与主网格。训练和探索各留出末段 27 小时以统一最长路径。数据断档前后不跨窗，探索期无缺口。

独立实现参考 [Density Levels](https://github.com/rosemarycox5334-debug/Detect_support_and_resistance_levels/tree/4a61584c22b94aba79a6e363b3f6360a40bb2b07) 的极值、成交量和 ATR，以及 [PA Agent](https://github.com/rosemarycox5334-debug/PA_Agent/tree/51e9036b4fa61e518547ccbb8113d4e482942ab7) 的状态诊断和决策分离。未引入外部源码。
