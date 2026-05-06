# 短线ML选股系统开发文档 v2.0

> **版本**: v2.0
> **日期**: 2026-04-20
> **数据基础**: 通达信本地5分钟K线（2024年至今）+ 日线数据
> **交易约束**: T+1制度、盘后选股、次日开盘买入、一字板过滤
> **策略方向**: 龙空龙（只做最强，无龙空仓）
> **核心目标**: 高胜率（>55%）、高盈亏比（>1.8）、日均信号3-5只

---

## 目录

1. [项目概述与核心矛盾](#1-项目概述与核心矛盾)
2. [系统架构](#2-系统架构)
3. [数据层设计](#3-数据层设计)
4. [防前瞻性偏差规范](#4-防前瞻性偏差规范)
5. [情绪择时系统](#5-情绪择时系统)
6. [强势股筛选与弱势股排除](#6-强势股筛选与弱势股排除)
7. [候选龙头池构建](#7-候选龙头池构建)
8. [特征工程体系](#8-特征工程体系)
9. [概率预测模型](#9-概率预测模型)
10. [动态阈值系统](#10-动态阈值系统)
11. [买卖点规则](#11-买卖点规则)
12. [标签定义](#12-标签定义)
13. [回测引擎](#13-回测引擎)
14. [风控与过滤系统](#14-风控与过滤系统)
15. [部署与监控](#15-部署与监控)
16. [自适应与动态策略调整](#16-自适应与动态策略调整)
17. [迭代路线](#17-迭代路线)
18. [附录](#附录)

---

## 1. 项目概述与核心矛盾

### 1.1 交易约束

本系统面临以下刚性约束：

| 约束 | 影响 | 应对策略 |
|------|------|---------|
| **T+1制度** | 当日买入次日才能卖出 | 持有周期至少跨1个交易日，最短持仓为"今日尾盘/开盘→明日盘中" |
| **盘后选股** | 只能用T日收盘后的信息做决策 | T日收盘生成候选池，T+1日开盘后根据竞价结果二次筛选 |
| **次日开盘买入** | 买入价=开盘价或开盘后几分钟 | 回测中严格用T+1日开盘价作为买入价，不可使用前视偏差 |
| **一字板过滤** | 次日一字涨停无法成交 | 回测和实盘都必须过滤次日开盘涨幅≥9.5%的样本 |
| **涨跌停限制** | 卖出时可能一字跌停 | 次日低开<-3%直接放弃买入 |

### 1.2 策略定位：龙空龙

**核心哲学**：永远只买最强的，没有最强的就空仓。

- **龙**：只做市场最高辨识度个股（连板龙头、板块先锋、气质首板）
- **空**：情绪退潮、无明确龙头、次日一字板过多时强制空仓
- **龙**：下一个龙头出现后再次出手

### 1.3 核心矛盾

短线交易面临"信号多但噪音更多"的困境。本系统通过以下设计解决：

1. **情绪择时**：只在"修复期"和"发酵期"出手，退潮期强制空仓
2. **候选池压缩**：全市场5000只→每日≤10只候选→竞价后≤3只实际买入
3. **概率预测**：不做"涨跌预测"，做"未来价格分布预测"
4. **动态阈值**：止盈/止损/买入区间根据个股波动率和市场环境动态计算
5. **多级退出**：买入后5分钟/15分钟/盘中/尾盘分层监控

### 1.4 预期性能指标

| 指标 | 目标值 | 最低可接受值 |
|------|--------|-------------|
| 胜率 | >55% | >50% |
| 盈亏比 | >1.8 | >1.3 |
| 日均信号数 | 3-5只 | <10只 |
| 最大单笔亏损 | <-4% | <-6% |
| 最大回撤 | <8% | <15% |
| 夏普比率 | >1.5 | >0.8 |

---

## 2. 系统架构

### 2.1 整体流程

```
T日 15:00 收盘
    │
    ├── 1. 数据解析（通达信5分钟+日线）
    │
    ├── 2. 情绪择时模块
    │     └── 判断次日是否出手（空仓 or 可做）
    │
    ├── 3. 候选龙头池构建（≤10只）
    │     ├── 炸板回封候选
    │     ├── 放量突破候选
    │     ├── 龙头反包候选
    │     ├── 弱转强候选
    │     └── 龙回头候选
    │
    ├── 4. 特征工程（三层架构）
    │     └── 生成每只股票的高维特征向量
    │
    ├── 5. 概率预测模型
    │     └── 预测未来2天价格分布（10%/50%/90%分位数）
    │
    ├── 6. 动态阈值系统
    │     └── 计算每只票的最优：买入区间/止损/止盈/持有时间
    │
    └── 7. 生成交易预案
          └── 候选票 + 预测参数 + 买入区间 + 退出策略

T+1日 9:25 集合竞价结束
    │
    ├── 8. 竞价二次筛选
    │     └── 根据实际开盘价是否在买入区间内决定是否买入
    │
    └── 9. 生成最终交易指令（≤3只）

T+1日 9:30-15:00 盘中
    │
    ├── 10. 多级退出监控
    │      ├── 5分钟验证层
    │      ├── 硬止损/止盈层
    │      ├── 移动止盈层
    │      ├── 市场环境层
    │      └── 时间强制退出层
    │
    └── 11. 清仓或持有至T+2日
```

### 2.2 目录结构

```
short_term_ml/
├── config/
│   └── config.yaml              # 全局参数配置
├── data/
│   ├── raw_tdx/                 # 通达信原始数据
│   │   ├── sh/                  # 上海市场
│   │   ├── sz/                  # 深圳市场
│   │   └── bj/                  # 北京市场
│   ├── processed/               # 清洗后数据（Parquet）
│   ├── features/                # 特征数据（Parquet）
│   └── labels/                  # 标签数据（Parquet）
├── src/
│   ├── data_ingestion/          # 通达信数据解析
│   │   ├── tdx_parser.py        # .fzline / .lday 解析
│   │   └── resampler.py         # 5分钟→15/30/60分钟合成
│   ├── market_regime/           # 情绪择时
│   │   ├── sentiment_calculator.py
│   │   └── regime_classifier.py
│   ├── stock_pool/              # 候选池构建
│   │   ├── bomb_reseal.py       # 炸板回封筛选
│   │   ├── breakout.py          # 放量突破筛选
│   │   └── dragon_rebound.py    # 龙头反包筛选
│   ├── feature_engineering/     # 特征工程
│   │   ├── base_features.py     # 基础动量特征
│   │   ├── microstructure.py    # 5分钟微观结构
│   │   ├── cross_timeframe.py   # 多周期一致性
│   │   └── five_lines.py        # 五轨线特征
│   ├── models/                  # 概率预测模型
│   │   ├── quantile_regressor.py # 分位数回归
│   │   └── distribution_predictor.py
│   ├── dynamic_threshold/       # 动态阈值系统
│   │   ├── atr_calculator.py
│   │   ├── cluster_optimizer.py # 分群Grid Search
│   │   └── expectation_maximizer.py
│   ├── backtest/                # 回测引擎
│   │   ├── engine.py
│   │   └── report_generator.py
│   └── risk/                    # 风控
│       ├── position_sizer.py
│       └── exit_manager.py
├── scripts/
│   ├── daily_pipeline.py        # 每日收盘后自动运行
│   ├── train_model.py           # 模型训练
│   └── backtest.py              # 回测执行
└── notebooks/                   # 分析笔记本
```

---

## 3. 数据层设计

### 3.1 数据源

| 数据类型 | 来源 | 路径 | 用途 |
|---------|------|------|------|
| 5分钟K线 | 通达信本地 | `D:\tdx\vipdoc\{market}\fzline\` | 微观结构、分时特征、K线合成 |
| 日线数据 | 通达信本地 | `D:\tdx\vipdoc\{market}\lday\` | 涨停/连板判断、趋势特征、情绪统计 |
| 板块分类 | 通达信本地 | `D:\tdx\blocknew\` | 题材归属、板块强度计算 |

### 3.2 数据解析

通达信 `.fzline` 为二进制格式，需解析为结构化数据：

```
每根5分钟K线字段：
- trade_time: 交易时间（datetime）
- open: 开盘价
- high: 最高价
- low: 最低价
- close: 收盘价
- volume: 成交量（股）
- amount: 成交额（元）
```

通达信 `.lday` 为日线二进制格式，解析字段同上（日线级别）。

### 3.3 K线合成规则

将5分钟K线合成为15/30/60分钟：

| 字段 | 合成方法 | 约束 |
|------|---------|------|
| open | 周期首根5分钟open | 不跨交易日、不跨午休 |
| high | 周期内5分钟high最大值 | 同上 |
| low | 周期内5分钟low最小值 | 同上 |
| close | 周期末根5分钟close | 同上 |
| volume | 周期内5分钟volume求和 | 同上 |
| amount | 周期内5分钟amount求和 | 同上 |

**关键约束**：
- 09:30-11:30、13:00-15:00为有效交易时段
- 午休11:30-13:00不参与合成
- 交易日边界严格切断

### 3.4 数据预处理

1. **除权除息处理**：用后复权价格计算特征和标签，前复权用于展示
2. **停牌处理**：停牌日数据标记为NaN，前向填充不超过5个交易日
3. **ST/退市过滤**：剔除ST/*ST/退市整理期股票
4. **次新股过滤**：上市不满60日的股票不参与选股
5. **涨跌停标记**：标记每根K线是否触及涨跌停
6. **已退市股票处理（幸存者偏差）**：
   - 从通达信导出全量股票列表（含已退市），建立退市标识
   - 训练数据**必须包含**已退市股票在退市前的历史数据
   - 已退市股票在退市前60日的数据仍参与训练（让模型学习"什么特征预示退市风险"）
   - 但已退市股票**不参与选股**（不能买入不存在的股票）
   - 如果数据缺失已退市股票，需明确记录："训练集存在幸存者偏差，回测收益可能虚高10%-30%"

### 3.5 样本量评估与风险警示

**当前数据：2024年4月至今（约2年，500个交易日）**

| 评估维度 | 现状 | 专家判断 |
|---------|------|---------|
| 总交易日 | ~500日 | ✅ **达标**，满足LightGBM最低要求 |
| 总样本预估 | ~2500-5000个（每日候选池5-10只） | ✅ **充足** |
| 正样本预估 | ~500-1000个（按20%正样本率） | ✅ **达标**，理想阈值>1000 |
| 市场状态覆盖 | 2-3种 | 🟡 **基本够用**，覆盖了2024年流动性危机、2024年9月政策底反弹、2025年震荡市 |
| 未经历极端行情 | 2015股灾、2016熔断、2018贸易战、2020疫情暴跌 | 🔴 **仍需警惕**，尾部风险未验证 |
| 策略容量验证 | 未进行 | 🔴 **待补充** |

**样本量结论**：
- ✅ **对LightGBM足够**：500日、1000个正样本，树模型可以充分学习
- ✅ **时序CV可行**：可以进行5折时序交叉验证，每折约100个交易日
- ⚠️ **深度学习仍不足**：如需神经网络，建议>2000个正样本
- 🔴 **极端行情仍是盲区**：2年数据覆盖了正常牛熊转换，但未覆盖"黑天鹅"级别的系统性风险

**风险警示与建议**：
- 模型复杂度可以适度放开：`max_depth=6`，`num_leaves=63`
- 但仍需保持强正则化（`reg_alpha=0.1`, `reg_lambda=0.1`）
- **必须保留**压力测试模块（附录E.8），用模拟弥补极端行情的缺失

---

## 4. 防前瞻性偏差规范

> **这是本系统的生命线。** 任何前瞻性偏差（Lookahead Bias）都会让回测结果虚高50%-200%，实盘却完全不可复制。

### 5.1 核心原则：时间墙

```
T日 09:30-15:00 交易时段
    └── 只能使用 T-1日及之前 的数据做决策

T日 15:00 收盘后
    └── 可以使用 T日 的全量数据（K线、成交量、涨停信息等）
    └── 用于生成候选池、计算特征、训练标签

T+1日 09:25 集合竞价后
    └── 可以使用 T+1日 的开盘价/竞价数据
    └── 用于最终买入决策（是否在买入区间内）

T+1日 09:30 开盘后
    └── 只能按时间顺序看到 当前及之前 的K线
    └── 用于止损止盈监控（不可提前看到T+1日收盘价）
```

**绝对红线**：
- ❌ 用T日数据预测T日是否买入（T日盘中不知道T日收盘是什么）
- ❌ 用T+1日收盘价作为T+1日的买入价（只能开盘价买）
- ❌ 用T+1日全天的信息决定T+1日早盘是否卖出（只能逐K线监控）
- ❌ 用未来数据的统计量（全局均值/标准差）做特征标准化

### 4.2 数据层防Lookahead

| 风险点 | 错误示例 | 正确做法 |
|--------|---------|---------|
| 复权因子 | 用T日之后发布的除权除息信息调整T日价格 | 只用T日及之前已公告的除权除息信息 |
| 停牌填充 | 用T日复牌后的价格填充T日停牌数据 | 停牌日标记为NaN，前向填充不超过5日 |
| ST标记 | 用T日之后被ST的信息剔除T日数据 | 只用T日及之前的ST状态 |
| 涨停价计算 | 用T日收盘价计算T+1日涨停价（正确） | 不可用T+1日实际涨停价反推T日数据 |

### 4.3 特征工程防Lookahead

#### 4.3.1 滚动窗口必须右对齐

```python
# ❌ 错误：用未来数据计算当前特征
def wrong_rolling_mean(df, window=20):
    return df['close'].rolling(window, center=True).mean()  # center=True会用未来！

# ✅ 正确：只用过去数据
def correct_rolling_mean(df, window=20):
    return df['close'].rolling(window, min_periods=window).mean()
```

#### 4.3.2 标准化只能用训练集统计量

```python
# ❌ 错误：用全量数据的标准化
mean = df['feature'].mean()  # 包含了测试集！
std = df['feature'].std()
df['feature_norm'] = (df['feature'] - mean) / std

# ✅ 正确：训练集fit，测试集transform
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
scaler.fit(X_train)  # 只用训练集
X_train_scaled = scaler.transform(X_train)
X_test_scaled = scaler.transform(X_test)  # 测试集不可参与fit
```

**关键**：在时序交叉验证中，每一折都必须重新fit scaler，且只能用该折的训练集。

#### 4.3.3 跨股票特征的时间对齐

```python
# 板块强度计算
# ❌ 错误：用T+1日板块数据计算T日的板块强度
sector_strength_t = sector_data.loc[t+1, 'avg_change']

# ✅ 正确：板块强度必须用T日收盘后统计的T日数据
sector_strength_t = sector_data.loc[t, 'avg_change']

# 情绪指标同理：T日情绪 = T日收盘后统计的T日全市场数据
```

#### 4.3.4 涨停质量特征的时间边界

涨停质量特征（如`limit_up_minute`、`open_count`）基于T日5分钟数据计算：
- ✅ **合法**：T日收盘后复盘，统计T日盘中的涨停时间、炸板次数
- ❌ **非法**：用T+1日的开盘情况来修正T日的涨停质量判断

### 4.4 标签防Lookahead

标签基于T+1日及之后的数据，但必须严格定义时间边界：

```python
# ✅ 正确的标签定义
def correct_label(stock, t_date):
    entry_price = get_open(stock, t+1)  # T+1日开盘价买入
    
    # 观察T+1日开盘后的走势
    future_high = get_high_between(stock, t+1_open, t+1_close)
    future_low = get_low_between(stock, t+1_open, t+1_close)
    
    # 标签基于买入后的走势
    label = 1 if future_high >= entry_price * 1.03 else 0
    return label

# ❌ 错误的标签定义（用T+1日收盘价反推最优买入点）
def wrong_label(stock, t_date):
    best_entry = get_low(stock, t+1)  # 假设能买到T+1日最低点！
    best_exit = get_high(stock, t+1)  # 假设能卖到T+1日最高点！
    return (best_exit - best_entry) / best_entry  # 严重高估收益
```

### 4.5 模型训练防Lookahead

#### 4.5.1 时序交叉验证

```python
# ❌ 错误：随机打乱（导致未来数据泄露到训练集）
from sklearn.model_selection import KFold
kf = KFold(n_splits=5, shuffle=True)  # 绝对禁止！

# ✅ 正确：时间顺序划分
from sklearn.model_selection import TimeSeriesSplit
tscv = TimeSeriesSplit(n_splits=5)

# 更严格：带清除期的时序划分（Purged CV）
def purged_split(df, n_splits=5, purge_gap=20):
    n = len(df)
    fold_size = n // (n_splits + 1)
    for i in range(n_splits):
        train_end = fold_size * (i + 1)
        val_start = train_end + purge_gap
        val_end = min(val_start + fold_size, n)
        if val_start >= n:
            break
        yield range(0, train_end), range(val_start, val_end)
```

#### 4.5.2 超参数搜索不可用测试集

```python
# ❌ 错误：用测试集调参
for param in param_grid:
    model.fit(X_train, y_train)
    score = model.score(X_test, y_test)  # 用测试集选参 = 信息泄露
    
# ✅ 正确：嵌套交叉验证
# 外层：评估模型性能（测试集只用于最终评估）
# 内层：Grid Search选参（验证集用于调参）
for train_idx, test_idx in outer_cv.split(X):
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    
    # 内层CV选参
    best_param = None
    best_score = -999
    for param in param_grid:
        scores = []
        for inner_train_idx, inner_val_idx in inner_cv.split(X_train):
            model.fit(X_train.iloc[inner_train_idx], ...)
            score = model.score(X_train.iloc[inner_val_idx], ...)
            scores.append(score)
        avg_score = np.mean(scores)
        if avg_score > best_score:
            best_score = avg_score
            best_param = param
    
    # 用最优参数在训练集上重新训练
    model = Model(best_param)
    model.fit(X_train, y_train)
    
    # 只在测试集上评估一次
    test_score = model.score(X_test, y_test)
```

#### 4.5.3 特征选择不可用测试集

```python
# ❌ 错误：用全量数据算相关性，然后选特征
correlations = X.corrwith(y)  # 包含了测试集！
top_features = correlations.nlargest(20).index

# ✅ 正确：每折训练集独立做特征选择
for train_idx, test_idx in tscv.split(X):
    X_train = X.iloc[train_idx]
    y_train = y.iloc[train_idx]
    
    # 只用训练集做特征选择
    correlations = X_train.corrwith(y_train)
    selected_features = correlations.nlargest(20).index
    
    X_train_selected = X_train[selected_features]
    model.fit(X_train_selected, y_train)
```

### 4.6 回测防Lookahead

#### 4.6.1 买入价必须是T+1日开盘价

```python
# ❌ 错误：用T+1日收盘价或最低价买入
entry_price = df.loc[t+1, 'close']  # 收盘后才能知道收盘价！
entry_price = df.loc[t+1, 'low']    # 盘中不知道最低点！

# ✅ 正确：开盘价是T+1日最早可成交价
entry_price = df.loc[t+1, 'open']

# 滑点处理（模拟实际成交）
entry_price = open_price * (1 + slippage)  # 滑点千1
```

#### 4.6.2 一字板过滤必须严格执行

```python
# ❌ 错误：假设能买到一字板
if next_day_open >= limit_up_price:
    entry_price = next_day_open  # 实际上买不到！

# ✅ 正确：一字板直接跳过
def can_buy_at_open(prev_close, next_open):
    limit_up = round(prev_close * 1.1, 2)
    if next_open >= limit_up * 0.999:
        return False  # 一字涨停，无法成交
    return True

# 回测中：跳过所有一字板样本
trades = []
for signal in signals:
    if not can_buy_at_open(signal.prev_close, signal.next_open):
        continue  # 跳过，不记录为交易
    trades.append(execute_trade(signal))
```

**注意**：一字板过滤的缺失会导致回测收益虚高 **30%-100%**（取决于策略频率）。

#### 4.6.3 止损止盈必须逐K线检查

```python
# ❌ 错误：用T+1日全天的最高/最低价判断是否触发止损止盈
# 这相当于提前知道了T+1日全天的走势！
if next_day_low <= stop_price:
    exit_price = stop_price  # 假设能在止损价精准卖出

# ✅ 正确：按时间顺序逐K线推进
for timestamp, bar in next_day_5min.iterrows():
    current_high = bar['high']
    current_low = bar['low']
    
    # 先检查止损
    if current_low <= stop_price:
        exit_price = stop_price
        exit_time = timestamp
        break
    
    # 再检查止盈
    if current_high >= profit_price:
        exit_price = profit_price
        exit_time = timestamp
        break
```

#### 4.6.4 情绪指标不可用未来数据

```python
# ❌ 错误：T日选股时用了T+1日才知道的情绪数据
sentiment = calc_sentiment(t+1)  # T日收盘时不知道T+1日情绪！

# ✅ 正确：T日选股只能用T日收盘后统计的T日情绪
sentiment = calc_sentiment(t)  # T日收盘后计算T日情绪
```

### 4.7 常见Lookahead Bias检查清单

在模型训练和回测代码提交前，必须逐项检查：

| 检查项 | 检查方法 | 通过标准 |
|--------|---------|---------|
| 滚动窗口方向 | 搜索所有`.rolling()` | 没有`center=True` |
| 标准化范围 | 搜索所有`StandardScaler`、`MinMaxScaler` | 训练集fit，测试集transform |
| 交叉验证方式 | 搜索所有`KFold`、`train_test_split` | 使用时序划分，无`shuffle=True` |
| 买入价来源 | 搜索所有`entry_price` | 必须是`open`，不能是`close`/`low` |
| 一字板过滤 | 搜索所有`limit_up`相关逻辑 | 回测中有明确的跳过逻辑 |
| 标签计算 | 检查标签函数 | 不涉及T+1日收盘后的反推 |
| 全局统计量 | 搜索`.mean()`、`.std()` | 无全局统计量用于特征计算 |
| 超参数调优 | 检查Grid Search代码 | 有嵌套CV或独立验证集 |
| 特征选择 | 检查特征筛选逻辑 | 无测试集参与特征选择 |
| 情绪/板块数据 | 检查时序对齐 | 情绪指标日期与选股日期一致 |

### 4.8 自动化Lookahead检测工具

```python
def detect_lookahead_bias(features_df, labels_df, trades_df):
    """
    自动化检测前瞻性偏差
    """
    issues = []
    
    # 1. 检查特征是否包含未来信息
    for col in features_df.columns:
        if 'future' in col or 'next' in col:
            issues.append(f"特征{col}疑似包含未来信息")
    
    # 2. 检查标签是否用到了收盘价之后的信息
    if 'low' in str(labels_df.columns) or 'high' in str(labels_df.columns):
        issues.append("标签计算可能使用了日内极值")
    
    # 3. 检查回测中是否存在一字板买入
    suspicious_trades = trades_df[
        (trades_df['entry_price'] / trades_df['prev_close'] - 1) > 0.095
    ]
    if len(suspicious_trades) > 0:
        issues.append(f"发现{len(suspicious_trades)}笔疑似一字板买入")
    
    # 4. 检查买入价是否为收盘价
    close_buys = trades_df[
        abs(trades_df['entry_price'] - trades_df['day_close']) < 0.01
    ]
    if len(close_buys) > len(trades_df) * 0.1:
        issues.append(f"{len(close_buys)}笔买入价为收盘价，疑似Lookahead")
    
    if issues:
        raise LookaheadBiasError("\n".join(issues))
    
    return "No lookahead bias detected"
```

---

## 5. 情绪择时系统

### 4.1 核心原则

**龙空龙的"空"由情绪系统决定。** 情绪不好时，候选池再优秀也不出手。

### 5.2 情绪指标体系

每日收盘后计算以下指标：

| 指标 | 计算方法 | 用途 |
|------|---------|------|
| 涨停家数 | 当日收盘涨幅≥9.9%的股票数 | 衡量市场赚钱效应 |
| 跌停家数 | 当日收盘跌幅≤-9.9%的股票数 | 衡量市场恐慌程度 |
| 炸板率 | 盘中曾涨停但未封住的股票数 / 曾涨停股票总数 | 衡量接力意愿 |
| 昨日涨停表现 | 昨日涨停股今日平均开盘溢价 | 衡量溢价持续性 |
| 连板高度 | 市场最高连板数 | 衡量风险偏好 |
| 连板家数 | 2连板及以上股票数 | 衡量接力生态 |
| 两市成交额 | 上海+深圳总成交额 | 衡量市场流动性 |
| 涨跌比 | 上涨家数 / 下跌家数 | 衡量整体情绪 |

### 5.3 市场阶段分类

基于上述指标，将市场分为5个阶段：

| 阶段 | 判断条件 | 操作建议 |
|------|---------|---------|
| **冰点** | 涨停<30家 or 跌停>50家 or 最高板≤2 | **强制空仓** |
| **退潮** | 炸板率>50% or 昨日涨停今日平均收益<0 | **强制空仓** |
| **修复** | 跌停<10家 and 涨跌比>1 and 昨日涨停收益回升 | 谨慎出手，只做前排 |
| **发酵** | 涨停>50家 and 炸板率<30% and 连板高度≥4 | **积极做龙** |
| **高潮** | 涨停>100家 and 昨日涨停收益>3% and 无跌停 | 只卖不买，准备撤退 |

### 5.4 空仓规则

以下任一条件触发，次日无条件空仓：

1. 跌停家数 > 20家
2. 昨日涨停股今日平均开盘溢价 ≤ 0%
3. 市场最高连板数 ≤ 2板
4. 炸板率 > 50%
5. 两市成交额 < 8000亿（流动性不足）

---

## 6. 强势股筛选与弱势股排除

> **核心原则：只做强势股，弱势股连看都不看。**
>
> 弱势股（无量、无波动、无人问津）持股体验极差，且即使判断正确，也可能因为流动性不足而无法获利。强势股虽然有追高风险，但至少有资金关注、有波动、有退出通道。

### 6.1 强势股定义：五维量化模型

强势股不是简单的"涨得多"，而是在**价格、量能、结构、地位、情绪**五个维度上同时表现出强势特征的股票。

| 维度 | 核心含义 | 关键指标 |
|------|---------|---------|
| **价格强势** | 涨幅领先，趋势向上 | 当日涨幅、连板高度、突破形态、均线多头排列 |
| **量能强势** | 资金关注，成交活跃 | 成交量、换手率、成交额排名、资金净流入 |
| **结构强势** | 收盘坚决，抛压小 | 收盘/最高价比值、K线形态、分时走势 |
| **地位强势** | 市场核心，引领风向 | 市场排名、板块地位、带动性、抗跌性 |
| **情绪强势** | 资金共识，承接有力 | 封板质量、竞价强度、回调承接 |

### 6.2 强势股分级评分制（弹性门槛）

> **为什么不用硬性门槛？** 8条全过可能每天剩0只，特别是在熊市或震荡市。分级评分制更灵活，通过率更高，同时不降低质量。

**评分规则**：8条门槛每条有对应分数，满分15分，**≥10分通过**。

```python
def is_strong_stock(stock, t_date):
    """
    强势股分级评分：满分15分，≥10分通过
    """
    score = 0
    checks = {}
    
    # 1. 价格门槛：当日涨幅 > 3%（3分）
    if daily_change(stock, t_date) > 0.03:
        score += 3
        checks['price_change'] = True
    elif daily_change(stock, t_date) > 0.015:  # 涨1.5-3%得1分
        score += 1
    
    # 2. 量能门槛：当日成交量 > 近20日均量 × 1.2（3分）
    if daily_volume(stock, t_date) > avg_volume(stock, 20) * 1.2:
        score += 3
        checks['volume'] = True
    elif daily_volume(stock, t_date) > avg_volume(stock, 20):
        score += 1
    
    # 3. 流动性门槛：当日成交额 > 1亿（2分）
    if daily_amount(stock, t_date) > 100_000_000:
        score += 2
        checks['amount'] = True
    elif daily_amount(stock, t_date) > 50_000_000:
        score += 1
    
    # 4. 收盘强度：收盘/最高价 > 0.97（2分）
    if close(stock, t_date) / high(stock, t_date) > 0.97:
        score += 2
        checks['close_strength'] = True
    elif close(stock, t_date) / high(stock, t_date) > 0.93:
        score += 1
    
    # 5. 趋势门槛：价格 > 5日均线（1分）
    if close(stock, t_date) > ma(stock, t_date, 5):
        score += 1
        checks['trend'] = True
    
    # 6. 换手率门槛：2% < 换手率 < 30%（1分）
    turnover = daily_turnover(stock, t_date)
    if 0.02 < turnover < 0.30:
        score += 1
        checks['turnover'] = True
    
    # 7. 活跃度门槛：近5日至少1日涨幅 > 5%（1分）
    if max([daily_change(stock, t_date - i) for i in range(5)]) > 0.05:
        score += 1
        checks['activity'] = True
    
    # 8. 相对强势门槛：个股涨幅 > 所属板块涨幅（2分）
    if daily_change(stock, t_date) > sector_change(stock, t_date):
        score += 2
        checks['relative'] = True
    elif daily_change(stock, t_date) > sector_change(stock, t_date) * 0.8:
        score += 1
    
    is_strong = score >= 10
    
    return is_strong, score, checks
```

**分级评分设计逻辑**：

| 门槛 | 满分 | 及格分 | 设计意图 |
|------|------|--------|---------|
| 涨幅>3% | 3分 | >1.5%得1分 | 允许轻微强势股进入（1.5-3%） |
| 成交量>1.2倍 | 3分 | >1倍得1分 | 允许温和放量 |
| 成交额>1亿 | 2分 | >5000万得1分 | 小票可酌情进入 |
| 收盘强度>0.97 | 2分 | >0.93得1分 | 允许轻微回落 |
| 价格>5日均线 | 1分 | 无 | 趋势门槛不可妥协 |
| 换手2-30% | 1分 | 无 | 僵尸股/疯狂股一票否决 |
| 近5日有>5% | 1分 | 无 | 活跃度不可妥协 |
| 跑赢板块 | 2分 | 跑输<20%得1分 | 允许轻微跑输 |

**通过率预估**：全市场5000只 → **约80-120只通过**（比硬性门槛的50只更充裕）

### 6.3 弱势股排除清单（Kill List）

以下任一特征触发，**直接剔除**，无需进入后续筛选：

| 类型 | 排除条件 | 原因 |
|------|---------|------|
| **无量股** | 当日成交量 < 近20日均量 × 0.5 | 无人问津，进出困难 |
| **无波动股** | 当日振幅 < 2% | 死气沉沉，持股体验差 |
| **僵尸股** | 换手率 < 1% 且 近5日平均振幅 < 3% | 完全没有活性 |
| **随波逐流股** | 近20日个股与大盘相关系数 > 0.9 且 Beta ≈ 1 | 没有独立走势，完全跟风 |
| **趋势向下股** | 价格 < 20日均线 且 20日均线斜率 < 0 | 处于下降通道 |
| **无板块效应股** | 所属板块当日无涨停股 且 板块涨幅 < 大盘涨幅 | 孤军奋战，缺乏支撑 |
| **机构抛弃股** | 近5日主力资金连续净流出 | 大资金在撤退 |
| **长上影股** | 当日上影线长度 > 实体长度 × 2 | 抛压沉重，资金出逃 |
| **尾盘跳水股** | 14:30后跌幅 > 2% 或 从最高点回落 > 4% | 资金尾盘抢跑 |
| **一字跌停股** | 当日一字跌停或开盘跌停 | 流动性枯竭，无法交易 |

### 6.4 强势股评分卡（用于候选池内排序）

通过硬性门槛后，对强势股进行评分，用于候选池内的优先级排序：

```python
def strong_stock_score(stock, t_date):
    """
    强势股五维评分卡，满分100分
    """
    score = 0
    
    # === 维度1：价格强势（25分）===
    # 当日涨幅排名（全市场）
    rank_pct = get_price_rank_percentile(stock, t_date)  # 0-1，1=最强
    score += rank_pct * 15  # 涨幅排名前1%=15分
    
    # 连板高度
    height = consecutive_limit_up(stock, t_date)
    score += min(height, 5) * 2  # 每连板+2分，最多10分
    
    # === 维度2：量能强势（25分）===
    # 量比
    vol_ratio = daily_volume(stock, t_date) / avg_volume(stock, 20)
    score += min(vol_ratio, 5) * 3  # 量比5倍=15分
    
    # 成交额排名
    amount_rank = get_amount_rank(stock, t_date)  # 1-5000
    score += max(0, (5000 - amount_rank) / 5000) * 10  # 前10名=10分
    
    # === 维度3：结构强势（20分）===
    # 收盘强度
    close_ratio = close(stock, t_date) / high(stock, t_date)
    score += close_ratio * 10  # 收盘=最高=10分
    
    # K线形态
    if is_bald_positive(stock, t_date):  # 光头阳线
        score += 10
    elif body_pct(stock, t_date) > 0.05:  # 大实体阳线
        score += 7
    else:
        score += 3
    
    # === 维度4：地位强势（20分）===
    # 市场地位
    if is_market_leader(stock, t_date):  # 总龙头
        score += 20
    elif is_sector_leader(stock, t_date):  # 板块龙头
        score += 15
    elif is_sector_top3(stock, t_date):  # 板块前3
        score += 10
    else:
        score += 5
    
    # === 维度5：情绪强势（10分）===
    # 封板质量（仅涨停股）
    if is_limit_up(stock, t_date):
        if limit_up_style(stock, t_date) == '一字板':
            score += 10
        elif limit_up_style(stock, t_date) == '秒板':
            score += 8
        elif open_count(stock, t_date) == 0:
            score += 6
        else:
            score += 3
    else:
        # 非涨停股看分时承接
        if vwap_bounce_count(stock, t_date) >= 2:
            score += 6
        else:
            score += 3
    
    return min(score, 100)
```

**评分结果应用**：

| 分数区间 | 评级 | 处理方式 |
|---------|------|---------|
| 80-100 | 🔥 极度强势 | 优先进入候选池，仓位可加重 |
| 60-79 | ✅ 强势 | 正常进入候选池 |
| 40-59 | ⚠️ 一般 | 仅在有明确模式信号时进入 |
| <40 | ❌ 弱势 | 不进入候选池 |

### 6.5 当前5种模式与强势股的关系

| 模式 | 是否天然强势 | 需要补充的强势股过滤 |
|------|-----------|-------------------|
| **炸板回封** | ✅ 是（曾涨停） | 需补充：回封后收盘强度>0.97 |
| **放量突破** | ⚠️ 可能是（突破但未必强势） | 必须叠加：当日涨幅>5%、收盘强度>0.97 |
| **龙头反包** | ✅ 是（前期龙头） | 需补充：断板当日跌幅<5%（不能是A杀） |
| **弱转强** | ✅ 是（超预期高开） | 本身就是强势股筛选器 |
| **龙回头** | ⚠️ 可能是（前期龙头但当前调整） | 必须叠加：启动日涨幅>5%、放量>2倍 |

**结论**：5种模式都倾向于选强势股，但**放量突破和龙回头**可能混入"伪强势"（突破后回落、启动力度不足）。必须在模式筛选前，先通过**6.2的硬性门槛**和**6.3的排除清单**。

### 6.6 强势股筛选流程

```
全市场5000只
    │
    ├── 6.3 弱势股排除清单（Kill List）
    │     └── 排除无量/无波动/僵尸/趋势向下等股票
    │     └── 剩余约500-800只
    │
    ├── 6.2 强势股硬性门槛（Universal Filter）
    │     └── 8条全部通过
    │     └── 剩余约50-100只
    │
    ├── 6.4 强势股评分卡
    │     └── 评分排序，取Top 30
    │
    └── 进入第7章：候选龙头池模式筛选
```

---

## 7. 候选龙头池构建

### 7.1 构建原则

- 每日候选池 **≤ 10只**
- 全市场5000只 → 经过情绪过滤 → **经过强势股筛选** → 经过模式筛选 → 候选池
- 五种模式互不冲突，可共存

### 7.2 模式A：炸板回封

**定义**：T日盘中曾涨停，后打开涨停，尾盘再次封住或接近涨停。

**筛选条件**：
1. T日最高价触及涨停价
2. 盘中炸板次数 ≥ 1
3. 收盘价 ≥ 涨停价 × 0.99（回封或接近回封）
4. 换手率 ∈ [15%, 40%]（充分换手，非一字板）
5. 流通市值 < 200亿（小盘更易接力）
6. 近60日涨停次数 ≥ 1（有连板基因）

**加分项**：
- 回封时间越早越好（14:00前回封 > 14:30后回封）
- 所属板块当日涨停家数 ≥ 3家（有板块效应）
- 炸板后回落幅度 < 3%（承接强劲）

### 7.3 模式B：放量突破

**定义**：T日放量突破近20日整理平台上沿，收盘站稳。

**筛选条件**：
1. 收盘价 > 近20日最高价 × 1.02（突破2%以上）
2. 成交量 > 近20日均量 × 1.5
3. 收盘价/最高价 > 0.97（收盘在高点附近，非冲高回落）
4. 涨幅 ∈ [5%, 9%]（强势但非涨停，次日有空间）
5. 近5日无涨停（首次突破，非连板股）

### 7.4 模式C：龙头分歧反包

**定义**：近期市场高辨识度龙头T日断板，但收盘仍维持强势，次日有反包预期。

**筛选条件**：
1. 近5日涨停次数 ≥ 2（高辨识度）
2. T日未涨停（断板）
3. 收盘价 > 开盘价（收阳线）
4. 收盘价 > 5日均线（趋势未破坏）
5. 盘中最低价有承接（分时低点放量）
6. 所属板块仍有涨停股（板块未退潮）

### 7.5 模式D：弱转强

**定义**：T日烂板/炸板/长上影（弱势收盘），T+1日竞价却高开，说明市场对它的认知从弱变强。这是A股超短最高胜率模式之一。

**T日筛选条件**：
1. 曾涨停 but 炸板次数 >= 2（烂板）
2. 或收盘为长上影线（上影线 > 2%，收盘 < 最高价 × 0.97）
3. 或尾盘回落（收盘价 < 最高价 × 0.97）
4. 但收盘价 > 开盘价（收阳线，不能是光脚阴线）
5. 换手率 ∈ [10%, 35%]（充分换手，非一字板）
6. 所属板块当日涨停家数 >= 3家（有板块效应支撑）

**T+1日竞价确认**：
- 开盘价 > T日收盘价（高开）
- 最好高开 > 2%
- 竞价成交量 > T日同期平均竞价量 × 1.5

**为什么胜率高**：
- 烂板 = 散户恐慌卖出，筹码在T日充分换手
- 次日高开 = 大资金隔夜挂单抢筹，解放所有套牢盘
- 说明资金志在高远，不是一日游

### 7.6 模式E：龙回头

**定义**：前期龙头调整后，缩量止跌+放量启动，博弈二波。

**前期条件（近20日内）**：
1. 有过 >= 3连板（市场辨识度极高）
2. 或曾作为板块内最先涨停的龙头

**调整期（3-8个交易日）**：
1. 最大回调幅度 < 30%（不能太深，否则人气散了）
2. 缩量（成交量 < 上涨期平均量的50%）
3. 在20日均线或前期平台处止跌（有技术支撑）
4. 调整期间未出现跌停（温和调整）

**启动日（T日）**：
1. 放量阳线（成交量 > 调整期平均量 × 2）
2. 涨幅 > 5% 或 盘中触及涨停
3. 收盘价 > 20日均线（趋势重新站上）
4. 所属板块当日有涨停股（板块未退潮）

**T+1日买入区间**：
- 高开 1%-5%：✅ 可买入（二波启动确认）
- 平开/低开 -2%-0%：⏳ 观察5分钟，翻红则买入
- 低开 < -3%：❌ 放弃，启动失败

### 7.7 候选池去重与排序

```
候选池 = 炸板回封候选 ∪ 放量突破候选 ∪ 龙头反包候选 ∪ 弱转强候选 ∪ 龙回头候选

去重：同一只股票出现在多个模式中，保留最强模式标签

排序优先级：
1. **第一性原则（龙头层级）**：总龙头 > 主线龙头 > 支线龙头 > 非龙头
   - 来源经验："有总龙头就不做分龙头，有主升龙头就不做反抽龙头"
   - `dragon_level=3`（总龙头）的票，无视模式优先级，直接置顶
2. **模式优先级**：弱转强 > 炸板回封 > 龙头反包 > 龙回头 > 放量突破
3. **同模式内按"板块强度"排序**
4. **同板块内按"涨停时间/突破质量/烂板程度"排序**

**硬性剔除规则**（经验驱动）：
- 有总龙头时，删除所有非龙头候选（只做最强）
- 有主升龙头时，删除所有反抽/反包候选（不做二流）
- 有主线龙头时，删除所有支线板块候选（聚焦主线）

最终取Top 10进入特征工程环节
```

---

## 8. 特征工程体系

### 8.1 三层特征架构

```
Layer 1: 单周期动量（日线 + 15分钟）
    └── 价格动量、K线形态、量能异动、五轨线位置

Layer 2: 多周期一致性（30/60分钟趋势确认）
    └── 大周期均线状态、MACD状态、共振得分

Layer 3: 盘口微观结构（5分钟提取主力痕迹）
    └── 封板质量、分时承接、时段异动、买卖压力
```

### 8.2 Layer 1：单周期动量特征

**价格动量**：
- `return_1d`：T日涨跌幅
- `return_5d`：近5日累计涨跌幅
- `return_accel`：T日涨幅 - T-1日涨幅（加速度）
- `return_zscore_20d`：近20日涨跌幅Z-Score

**K线形态**：
- `upper_shadow_pct`：上影线 / 前收盘价
- `lower_shadow_pct`：下影线 / 前收盘价
- `body_pct`：实体 / 前收盘价
- `range_pct`：日内振幅 / 前收盘价
- `is_hammer`：锤子线形态标识
- `is_shooting_star`：射击之星形态标识

**量能异动**：
- `vol_ratio`：T日成交量 / 近20日均量
- `amount_ratio`：T日成交额 / 近20日均额
- `amount_zscore`：成交额Z-Score
- `vol_price_divergence`：价格涨幅 × 量比（量价背离度量）

**五轨线特征**：
- `price_position`：（收盘价 - 中轨）/（0.5 × STD）
- `break_up1`：突破第一压力线标识
- `break_down1`：跌破第一支撑线标识

### 8.3 Layer 2：多周期一致性特征

- `trend_30m_bull`：30分钟收盘价 > 30分钟10周期均线
- `trend_60m_bull`：60分钟收盘价 > 60分钟10周期均线
- `macd_30m_bull`：30分钟MACD金叉
- `macd_60m_bull`：60分钟MACD金叉
- `alignment_score`：多周期共振得分（0-6分）
- `rsi_30m_safe`：30分钟RSI < 70（非超买）
- `rsi_60m_safe`：60分钟RSI < 70

### 8.4 Layer 3：盘口微观结构特征（核心）

基于T日5分钟K线提取：

**涨停质量特征**（仅涨停股）：
- `limit_up_minute`：首次涨停时间（距9:30的分钟数）
- `limit_style`：封板方式（0=一字板, 1=秒板, 2=快速板, 3=午后板, 4=烂板）
- `open_count`：炸板次数
- `board_turnover`：涨停后换手率
- `board_volume_ratio`：涨停后成交量 / 全天成交量
- `reseal_time`：最后一次回封时间（分钟数）

**分时承接特征**：
- `support_at_low`：日内低点是否有放量（低点5分钟成交量 vs 同期平均）
- `thrust_speed`：拉涨停前最后一波拉升速度（5分钟涨幅 / 5分钟）
- `afternoon_trend`：13:00-15:00价格趋势（尾盘方向）
- `close_to_high`：收盘价 / 最高价（是否回落）

**时段异动特征**：
- `morning_thrust`：9:30-10:00累计涨幅
- `afternoon_thrust`：13:00-13:30累计涨幅
- `last_30min_trend`：14:30-15:00涨跌幅

**买卖压力估算**：
- `buy_pressure`：阳线时 estimate = volume × (close-low)/(high-low)
- `sell_pressure`：volume - buy_pressure
- `pressure_ratio`：buy_pressure / sell_pressure

### 8.5 Layer 4：深入特征工程（高阶Alpha）

在前三层基础上，挖掘更深层的市场微观结构和行为金融学特征。

#### 8.5.1 筹码结构特征

**原理**：股价上涨需要上方套牢盘少、下方获利盘稳。通达信无直接筹码数据，用5分钟VWAP近似估算。

| 特征名 | 计算方法 | 用途 |
|--------|---------|------|
| `vwap_position` | (收盘价 - 5分钟VWAP) / VWAP | >0说明收盘强于平均成本 |
| `vwap_deviation` | 5分钟收盘价围绕VWAP的标准差 | 越小说明筹码越集中 |
| `avg_cost_5d` | 近5日成交额加权平均价 | 当前价 > 平均成本1.05倍=主力有利润 |
| `cost_support_dist` | (当前价 - 近5日最低成交密集区) / 当前价 | 距离支撑越远越安全 |

#### 8.5.2 主力行为特征

**原理**：大资金进出的痕迹留在5分钟K线中。

| 特征名 | 计算方法 | 用途 |
|--------|---------|------|
| `volume_imbalance` | 阳线时 volume×(close-low)/(high-low)，阴线时 volume×(high-close)/(high-low) | 估算主动买盘占比 |
| `pressure_ratio` | 主动买盘 / 主动卖盘 | >2说明买盘主导 |
| `absorption` | 价格下跌但成交量萎缩（缩量调整） | 缩量调整=主力未出货 |
| `climax_volume` | 当日成交量是否是近20日最高 | 天量可能是顶或启动 |
| `big_bar_ratio` | 大阳线(涨幅>3%)数量 / 近20日K线数 | 大阳线占比高=股性活跃 |

#### 8.5.3 波动率曲面特征

**原理**：不同时段的波动率蕴含不同信息。

| 特征名 | 计算方法 | 用途 |
|--------|---------|------|
| `morning_vol` | 9:30-10:00的5分钟收益率标准差 | 早盘波动大=股性活 |
| `afternoon_vol` | 13:00-14:00的5分钟收益率标准差 | 午后波动大=有资金介入 |
| `vol_of_vol` | 近5日日内振幅的标准差 | 波动率的波动，衡量不确定性 |
| `skewness_5d` | 近5日5分钟收益率的偏度 | 正偏=上涨冲动强 |
| `kurtosis_5d` | 近5日5分钟收益率的峰度 | 高峰度=容易出现极端行情 |

#### 8.5.4 关联网络特征

**原理**：龙头股和跟风股存在联动，识别独立走势的票。

| 特征名 | 计算方法 | 用途 |
|--------|---------|------|
| `leader_correlation` | 与板块龙头近5日5分钟收益率相关性 | 相关性弱=可能独立成妖 |
| `beta_to_sector` | 个股收益对板块收益的回归系数 | Beta>1.2说明弹性大 |
| `leader_lag` | 相对板块龙头启动的延迟（分钟数） | 率先启动=真龙头 |
| `index_residual` | 个股涨幅 - 大盘涨幅×Beta | 正残差=强于大盘 |

#### 8.5.5 顶底背离与分时结构特征（经验驱动）

> 本组特征来源于实盘交易经验（`exe.md`），将定性经验转化为可量化的ML特征。

**底背离强度特征**：

| 特征名 | 计算方法 | 来源经验 |
|--------|---------|---------|
| `bottom_divergence_strength` | (第一个低点 - 第二个低点) / 第一个低点 | 底背第二个低点更低，杀出割肉盘 |
| `bottom_div_vol_ratio` | 第二个低点成交量 / 第一个低点成交量 | 底背离时放量=筹码断层，易拉升 |
| `bottom_div_rsi_diff` | RSI第二个低点 - RSI第一个低点 | 价格新低但RSI未新低=底背离确认 |
| `kill_speed` | 第二个低点前5分钟跌幅 | 杀得越凶，反弹越猛 |

**顶背离强度特征**：

| 特征名 | 计算方法 | 来源经验 |
|--------|---------|---------|
| `top_divergence_strength` | (第二个高点 - 第一个高点) / 第一个高点 | 价格新高但指标未新高 |
| `top_div_volume_drop` | 第二个高点成交量 / 第一个高点成交量 | 顶背离时缩量=上攻乏力 |

**分时结构特征**：

| 特征名 | 计算方法 | 来源经验 |
|--------|---------|---------|
| `vwap_bounce_count` | T日回踩分时均线(VWAP)且不破的次数 | 趋势大票回踩分时均线不破=承接强 |
| `vwap_deviation_max` | T日最高价偏离VWAP的最大幅度 | 偏离小=围绕均线健康运行 |
| `surge_7pct_no_limit` | 1 if (盘中冲高≥7% but 未涨停) else 0 | 情绪票冲高7%不涨停=资金分歧，需规避 |
| `low_raise_streak` | 连续N日低点抬高的天数 | 低点不断抬高=上升趋势确认 |
| `gap_down_unfilled` | 低开>3%后，翻红所需分钟数（未翻红=999） | 低开超3%，5分钟不翻红=弱势 |

**趋势阶段特征**：

| 特征名 | 计算方法 | 来源经验 |
|--------|---------|---------|
| `trend_stage` | 1=主升浪(价格>MA20且斜率>0), 2=中途休息(价格>MA20但斜率趋平), 3=回调完(价格从下方突破MA20) | 趋势一/二/三的量化 |
| `ma20_slope` | 20日均线近5日斜率 | 斜率>0=主升，≈0=休息，<0=回调 |
| `distance_to_ma20` | (收盘价 - MA20) / MA20 | 偏离度衡量趋势强度 |

#### 8.5.6 龙头层级特征（经验驱动）

> 来源经验："有总龙头就不做分龙头，有主升龙头就不做反抽龙头"

| 特征名 | 计算方法 | 来源经验 |
|--------|---------|---------|
| `dragon_level` | 0=非龙头, 1=支线龙头, 2=主线分龙头, 3=总龙头 | 龙头层级决定优先级 |
| `is_main_dragon` | 1 if 市场最高连板 or 板块最先涨停 else 0 | 市场选出的龙头 > 自己选的龙头 |
| `is_main_trend` | 1 if 所属板块为当日最强板块 else 0 | 主线龙头 > 支线龙头 |
| `is_continuation` | 1 if 处于主升浪(连板中) else 0 | 主升龙头 > 反抽龙头 |
| `is_pullback` | 1 if 断板后反包 else 0 | 反包龙头的优先级低于连板龙头 |

#### 8.5.7 筹码与情绪特征（经验驱动）

> 来源经验："市场95%时间震荡目的是让散户交出筹码"

| 特征名 | 计算方法 | 来源经验 |
|--------|---------|---------|
| `retail_sentiment` | 涨停家数 / (涨停家数+跌停家数+100) | 市场情绪反向指标 |
| `churn_rate` | 当日换手率 / 近20日平均换手率 | 高换手=筹码在交换 |
| `retail_trap_score` | 长上影线 + 放量 + 冲高回落 | 震荡市诱多信号 |
| `holdability_index` | 近5日低点抬高天数 × 成交量稳定性 | 衡量"是否能拿住" |
| `shakeout_intensity` | (日内振幅 - 近20日平均振幅) × 换手率 | 震荡洗盘强度，越高越可能是主力吸筹 |
| `retail_exodus_signal` | 放量下跌 + 次日缩量企稳 | 散户割肉后筹码归主力 |

#### 8.5.8 散户行为反向特征（经验驱动）

> 来源经验："散户之所以不挣钱：第一票多，第二拿不住，第三不知道自己在搏傻"

| 特征名 | 计算方法 | 来源经验 |
|--------|---------|---------|
| `concentration_score` | 1 / (持仓分散度 + 1) | 散户票多→分散→不挣钱，系统应集中持仓 |
| `conviction_score` | 模型置信度 × 趋势强度 × 龙头层级 | 高信念才能拿住，低信念的票不碰 |
| `dumb_money_proxy` | 融资买入额 / 总成交额 | 融资占比高=散户追高风险大 |
| `fomo_index` | 近3日涨幅 × 近3日成交量增幅 | FOMO（害怕错过）情绪指标，过高=反向信号 |

> **回测验证**：经验驱动特征（7.5.5-7.5.8）需在回测中单独AB Test。若加入后OOF AUC提升<1%或回测Sharpe无改善，则暂时弃用。经验未必总是正确的，数据才是最终裁判。

### 8.6 市场环境特征

- `market_limit_up_count`：当日全市场涨停家数
- `market_limit_down_count`：当日全市场跌停家数
- `market_sentiment_score`：情绪综合得分（0-1）
- `sector_limit_count`：所属板块当日涨停家数
- `sector_rank`：板块内涨停时间排名
- `yest_limit_perf`：昨日涨停股今日平均表现

---

## 9. 概率预测模型

### 9.1 模型定位

**不做涨跌预测，做价格分布预测。**

传统ML模型输出"涨 or 跌"，本系统输出"未来2天价格的概率分布"。交易系统基于分布计算最优阈值。

### 9.2 模型架构：分位数回归森林

训练多个分位数回归模型，预测未来持有期内关键价格的分布：

```
输入：T日特征向量（Layer 1 + Layer 2 + Layer 3 + 市场环境）
      ↓
分位数回归模型组
      ↓
输出：未来2天内
      - 最高价 的 10%/50%/90% 分位数预测
      - 最低价 的 10%/50%/90% 分位数预测
      - 收盘价 的 10%/50%/90% 分位数预测
```

**模型选择**：
- 主模型：LightGBM Quantile Regression（支持分位数损失函数）
- 辅助：Random Forest Quantile Regression（鲁棒性验证）

**分位数含义**：
- `q=0.10`（悲观）：只有10%概率实际值会低于此预测
- `q=0.50`（中位数）：最可能达到的价位
- `q=0.90`（乐观）：有90%概率实际值不会超过此预测

### 9.3 训练数据构建

对每只股票、每个交易日（满足候选池条件的样本）：

```
X = T日特征向量

Y_high_q10 = T+1~T+2日最高价的10%分位实际值
Y_high_q50 = T+1~T+2日最高价的50%分位实际值
Y_high_q90 = T+1~T+2日最高价的90%分位实际值

Y_low_q10 = T+1~T+2日最低价的10%分位实际值
Y_low_q50 = T+1~T+2日最低价的50%分位实际值

Y_close_q50 = T+1~T+2日收盘价的50%分位实际值
```

**时序约束**：
- 必须使用TimeSeriesSplit，严禁随机打乱
- 训练集：2024年5月-2025年6月
- 验证集：2025年7月-2025年10月
- 测试集：2025年11月-2026年4月

### 9.4 模型评估指标

| 指标 | 计算方法 | 目标 |
|------|---------|------|
| Pinball Loss | 分位数损失函数均值 | 越小越好 |
| Coverage | 预测区间实际覆盖率 | 90%区间应覆盖约90%实际值 |
| Interval Width | 预测区间宽度 | 越窄越好（精度高） |
| Directional Accuracy | 中位数预测方向与实际方向一致率 | >55% |

---

## 10. 动态评分与阈值系统

> **架构说明**：本章节采用 **"分群Grid Search动态权重"（推荐方案1-B）** 作为评分核心，保留接口可升级到LightGBM Ranker（方案1-A）。同时，买卖点阈值保留ATR自适应框架。

### 10.1 核心思想

**所有评分和阈值（买入区间、止损、止盈、持有时间）都是个股特征和市场状态的函数，而非固定常数。**

系统提供**四层递进方案**，由浅入深：

```
L1: 固定权重基线（第1天即可运行，零延迟）
L2: 分群Grid Search动态权重（第1-2周，历史外推）
L3: LightGBM Ranker排序（第3-4周，机器学习排序）
L4: 分布优化最终版（第5周起，完整历史数据）
```

### 10.2 L1：固定权重基线（Day 1-5）

**第一天即可运行的基础版本**，使用经过经验验证的固定权重：

```python
class StockScorer:
    """L1: 固定权重评分器——所有评分器的基类"""
    
    # 固定权重（经验值，后续可被动态权重覆盖）
    WEIGHTS = {
        # 基础动量 (30%)
        'price_change_5d': 0.15,
        'price_vs_ma5': 0.15,
        
        # 量能质量 (20%)
        'volume_ratio': 0.10,
        'volume_vs_20d': 0.10,
        
        # 多周期一致性 (20%)
        'multi_timeframe_trend': 0.10,
        'consistency_score': 0.10,
        
        # 盘口微观结构 (20%)
        'closing_momentum': 0.10,
        'volume_imbalance': 0.05,
        'resilience_score': 0.05,
        
        # 深度特征 (10%)
        'concentration_index': 0.05,
        'volume_stability': 0.05,
    }
    
    def score(self, features: dict, **kwargs) -> float:
        """
        计算综合评分（0-100分）
        kwargs预留：market_state, mode等，供子类扩展
        """
        score = 0.0
        for feature_name, weight in self.WEIGHTS.items():
            if feature_name in features:
                normalized = self._normalize(features[feature_name], feature_name)
                score += normalized * weight * 100
        return score
    
    def _normalize(self, value, feature_name):
        """根据历史分布归一化到0-1（滚动窗口，不引入未来）"""
        pass  # 实现略
```

### 10.3 L2：分群Grid Search动态权重（Week 1-2）

**第一阶段动态权重**：将市场状态分为若干组合，用Grid Search寻找最优权重。

```python
class DynamicStockScorer(StockScorer):
    """
    L2: 分群Grid Search动态权重
    继承StockScorer，替换权重为动态计算
    """
    
    # 分群维度
    MARKET_STATES = ['bull', 'bear', 'oscillating']
    MODES = ['bomb_reseal', 'breakout', 'dragon_rebound', 'weak_to_strong', 'dragon_comeback']
    
    # 预定义的权重网格（经验值搜索空间）
    WEIGHT_GRID = {
        'momentum_weight': [0.25, 0.30, 0.35, 0.40],
        'volume_weight': [0.15, 0.20, 0.25],
        'microstructure_weight': [0.15, 0.20, 0.25],
        'consistency_weight': [0.10, 0.15, 0.20],
        'depth_weight': [0.05, 0.10, 0.15],
    }
    
    def __init__(self):
        super().__init__()
        # 权重缓存：{(market_state, mode): {feature: weight}}
        self.dynamic_weights = {}
    
    def fit_weights(self, historical_data, market_state, mode):
        """
        对特定市场状态+模式组合，Grid Search最优权重
        
        输入：历史数据（截止到当前日期的历史，不引入未来）
        输出：该组合的最优权重
        """
        best_score = -999
        best_weights = None
        
        for weights in self._generate_grid():
            performance = self._backtest_weights(historical_data, weights)
            
            # 评分 = Sharpe × 胜率 × 收益稳定性
            score = (performance['sharpe'] * 
                    performance['win_rate'] * 
                    performance['stability'])
            
            if score > best_score:
                best_score = score
                best_weights = weights
        
        self.dynamic_weights[(market_state, mode)] = best_weights
        return best_weights
    
    def score(self, features: dict, market_state: str = 'bull', mode: str = 'breakout') -> float:
        """使用动态权重评分"""
        key = (market_state, mode)
        weights = self.dynamic_weights.get(key, self.WEIGHTS)
        
        score = 0.0
        for feature_name, weight in weights.items():
            if feature_name in features:
                normalized = self._normalize(features[feature_name], feature_name)
                score += normalized * weight * 100
        return score
```

### 10.4 L3：LightGBM Ranker排序（Week 3-4）

**机器学习排序**：将选股问题转化为"学习排序"(Learning to Rank)问题。

```python
class MLRankerScorer(StockScorer):
    """
    L3: LightGBM Ranker排序评分
    输入：特征向量；输出：排序分数
    """
    
    def __init__(self):
        super().__init__()
        self.model = None
        self.feature_names = list(self.WEIGHTS.keys())
    
    def prepare_ranking_data(self, historical_signals):
        """
        准备Learning to Rank训练数据
        
        格式：每个query = 一天的候选股列表
        标签：按实际收益排序（高收益 = 高label）
        """
        train_data = []
        
        for date, signals in historical_signals.items():
            signals_sorted = sorted(signals, key=lambda x: x['actual_return'])
            
            for i, signal in enumerate(signals_sorted):
                label = min(4, int(i / max(1, len(signals_sorted) / 5)))
                train_data.append({
                    'features': [signal['features'].get(f, 0) for f in self.feature_names],
                    'label': label,
                    'query_id': date
                })
        
        return train_data
    
    def fit(self, train_data):
        """训练LightGBM Ranker"""
        import lightgbm as lgb
        import numpy as np
        
        queries = {}
        for item in train_data:
            qid = item['query_id']
            queries.setdefault(qid, {'X': [], 'y': []})
            queries[qid]['X'].append(item['features'])
            queries[qid]['y'].append(item['label'])
        
        X, y, group = [], [], []
        for data in queries.values():
            X.extend(data['X'])
            y.extend(data['y'])
            group.append(len(data['X']))
        
        train_dataset = lgb.Dataset(np.array(X), label=np.array(y), group=group)
        
        params = {
            'objective': 'lambdarank',
            'metric': 'ndcg',
            'ndcg_eval_at': [1, 3, 5],
            'learning_rate': 0.05,
            'num_leaves': 31,
            'min_data_in_leaf': 20,
            'feature_fraction': 0.8,
            'bagging_fraction': 0.8,
            'bagging_freq': 5,
        }
        
        self.model = lgb.train(params, train_dataset, num_boost_round=100)
    
    def score(self, features: dict, **kwargs) -> float:
        """使用Ranker预测排序分数"""
        if self.model is None:
            return super().score(features)
        
        import numpy as np
        X = np.array([features.get(f, 0) for f in self.feature_names]).reshape(1, -1)
        return self.model.predict(X)[0]
```

### 10.5 L4：分布优化最终版（Week 5+）

结合第9章的概率预测模型，直接计算风险调整后的最优分数：

```python
class DistributionOptimizedScorer(MLRankerScorer):
    """
    L4: 基于预测分布的优化
    输入：概率分布预测（P10/P50/P90 of 未来high/low/close）
    输出：考虑风险调整后的最优分数
    """
    
    def score(self, features: dict, distribution_pred: dict = None, **kwargs) -> float:
        """
        distribution_pred = {
            'high_p10': 1.01, 'high_p50': 1.05, 'high_p90': 1.12,
            'low_p10': 0.97, 'low_p50': 0.99, 'low_p90': 1.02,
            'close_p10': 0.99, 'close_p50': 1.03, 'close_p90': 1.08,
        }
        """
        # 基础排序分数
        base_score = super().score(features) if self.model else super(MLRankerScorer, self).score(features)
        
        if distribution_pred is None:
            return base_score
        
        # 风险调整：下行空间越大，扣分越多
        downside_risk = 1 - distribution_pred['low_p10']
        upside_potential = distribution_pred['high_p90'] - 1
        
        # 风险调整分数
        risk_adjusted = base_score * (1 + upside_potential - 2 * downside_risk)
        
        return max(0, risk_adjusted)
```

### 10.6 升级路径总结

| 阶段 | 时间 | 方法 | 优势 | 劣势 |
|------|------|------|------|------|
| L1 | Day 1-5 | 固定权重 | 立即可用，无需历史 | 不够精准 |
| L2 | Week 1-2 | 分群Grid Search | 适配不同市场环境 | 搜索空间大，可能过拟合 |
| L3 | Week 3-4 | LightGBM Ranker | 自动学习特征交互 | 需要足够历史数据 |
| L4 | Week 5+ | 分布优化 | 考虑完整风险收益 | 依赖预测模型精度 |

**关键设计**：所有评分器继承自 `StockScorer` 基类，调用方无需关心底层实现：

```python
# 使用方代码（无需修改，仅切换类）
scorer = StockScorer()                    # L1
# scorer = DynamicStockScorer()          # L2
# scorer = MLRankerScorer()              # L3
# scorer = DistributionOptimizedScorer() # L4

score = scorer.score(features, market_state='bull', mode='breakout')
```

### 10.7 ATR动态阈值（买卖点层面）

评分完成后，买卖点阈值仍使用ATR自适应：

```
atr_pct = ATR(14) / 收盘价

买入区间下限 = 0.5 × atr_pct
买入区间上限 = 2.0 × atr_pct
止损幅度     = -1.5 × atr_pct
止盈幅度     = +3.0 × atr_pct  （盈亏比2:1）
持有时间     = max(4, int(6 / atr_pct)) 根15分钟K线
```

**示例**：
- 高波动股（ATR=5%）：买入区间-2.5%~10%，止损-7.5%，止盈15%，持有时间约4根K线
- 低波动股（ATR=2%）：买入区间-1%~4%，止损-3%，止盈6%，持有时间约12根K线

---

## 11. 买卖点规则

### 11.1 买入规则：竞价后的价格区间

T日收盘后生成候选池和预测参数，T+1日9:25集合竞价后根据实际开盘价做最终决策。

#### 11.1.1 炸板回封模式买入区间

| 开盘溢价 | 处理方式 | 原因 |
|---------|---------|------|
| ≥9.5%（一字板） | **放弃** | 无法成交 |
| 5%-9% | **放弃** | 溢价过高，性价比不足 |
| **2%-5%** | ✅ **重点买入** | 资金认可，仍有空间 |
| 0%-2% | ✅ **可买入** | 有预期差，可能反包 |
| -2%-0% | ⏳ 观察5分钟 | 可能是洗盘，看承接 |
| <-3% | **放弃** | T日强势不被认可 |

**开盘后5分钟二次确认（低开/平开时）**：
```
if 开盘后5分钟收盘价 > 开盘价 and 5分钟成交量 > 近期同期平均1.5倍:
    → 买入（承接强劲）
else:
    → 放弃（无承接）
```

#### 11.1.2 放量突破模式买入区间

| 开盘溢价 | 处理方式 |
|---------|---------|
| >5% | 放弃，突破后高开太多容易回落 |
| 1%-5% | ✅ 可买入 |
| -2%-1% | ✅ **重点买入**，突破后回踩是最佳买点 |
| <-3% | 放弃，突破失败 |

#### 11.1.3 龙头反包模式买入区间

| 开盘溢价 | 处理方式 |
|---------|---------|
| >5% | 放弃，容易高开兑现 |
| 2%-5% | ✅ **重点买入**，弱转强确认 |
| -2%-2% | ⏳ 观察5分钟，快速翻红则买入 |
| <-3% | 放弃，反包无望 |

#### 11.1.4 弱转强模式买入区间

**弱转强的核心在"超预期"**，次日高开本身就是最强信号。

| 开盘溢价 | 处理方式 | 原因 |
|---------|---------|------|
| ≥9.5%（一字板） | **放弃** | 无法成交 |
| 5%-9% | ⏳ **谨慎买入** | 超预期但溢价太高，仓位减半 |
| **2%-5%** | ✅ **重点买入** | 超预期高开，资金抢筹确认 |
| 0%-2% | ✅ **可买入** | 弱转强但力度一般，观察5分钟确认 |
| -2%-0% | ⏳ 观察5分钟 | 低于预期，必须5分钟内翻红才买 |
| <-2% | **放弃** | 弱转强失败，市场不认可 |

**开盘后5分钟二次确认**：
```
if 开盘后5分钟收盘价 > 开盘价 and 5分钟成交量 > T日同期平均1.5倍:
    → 买入（承接强劲，弱转强确认）
else:
    → 放弃（无承接，假弱转强）
```

#### 11.1.5 龙回头模式买入区间

| 开盘溢价 | 处理方式 |
|---------|---------|
| >7% | 放弃，二波启动后高开太多 |
| 2%-7% | ✅ **重点买入**，二波启动确认 |
| -2%-2% | ✅ **可买入**，回踩是上车机会 |
| <-3% | 放弃，启动失败 |

#### 11.1.6 基于分时结构的二次确认（经验驱动）

> 来源经验："趋势大票回踩分时均线不破，强势信号可以上车"

无论哪种模式，买入后**前5分钟**的走势决定当日成败：

| 信号 | 条件 | 操作 |
|------|------|------|
| 回踩确认 | 买入后价格回踩分时均线(VWAP)且不破，同时缩量 | ✅ 加仓或持有 |
| 承接强劲 | 买入后5分钟内放量翻红 | ✅ 持有 |
| 冲高不封 | 买入后冲高≥7%但未能涨停 | ⚠️ 减仓50%（情绪分歧） |
| 低开不回 | 买入后低开>3%，5分钟内未翻红 | ❌ 立即止损 |
| 跌破VWAP | 买入后价格跌破分时均线，且15分钟内未收回 | ❌ 止损 |

### 11.2 卖出规则：多级退出体系

买入后实时监控，分层退出：

#### 第一层：买入后短期验证（5-15分钟）

| 时间 | 信号 | 操作 |
|------|------|------|
| 买入后5分钟 | 股价 < 买入价，跌幅 > 1.5% | ⚠️ 预警 |
| 买入后15分钟 | 跌幅 > 2% | ❌ **立刻止损** |
| 买入后15分钟 | 涨幅 > 2% | ✅ 验证通过，继续持有 |
| 买入后30分钟 | 股价仍未翻红（< 买入价） | ❌ **强制卖出** |

**逻辑**：强势股买入后应快速脱离成本区，15分钟还不能红盘说明资金不认可。

#### 第二层：盘中硬止损与止盈

基于动态阈值系统（第10章）计算的个性化阈值：

```
硬止损：股价触及 买入价 × (1 + stop_loss_pct)
固定止盈：股价触及 买入价 × (1 + take_profit_pct)
移动止盈：盈利曾超 trailing_trigger，后回撤 trailing_retain 比例利润
时间退出：持有满 hold_time 根K线，微利也走
```

**移动止盈示例**：
```
买入价 = 10.00
动态止损 = -4% → 9.60元
动态止盈 = +6% → 10.60元
移动止盈触发 = 盈利超3% → 10.30元触发
回撤保留50%利润 → 止损线上移至 10.15元

实际走势：
  10:00 冲高到 10.50（盈利5%，移动止盈启动）
  10:30 回调到 10.10（跌破10.15移动止盈线）
  → 卖出，盈利1.5%
```

#### 第三层：市场环境恶化信号

| 信号 | 阈值 | 操作 |
|------|------|------|
| 同板块龙头大跌 | 板块龙头跌幅 > 5% | 跟风股全部清仓 |
| 市场跌停激增 | 盘中跌停 > 20家 | 全部持仓清仓 |
| 大盘快速跳水 | 沪深300 30分钟跌幅 > 1% | 减仓或清仓 |
| 炸板率飙升 | 涨停股炸板率 > 50% | 情绪退潮，清仓 |
| 昨日涨停今日表现差 | 昨日涨停股平均跌幅 > 2% | 接力氛围差，不新开仓 |

#### 第四层：极端情绪反向信号（经验驱动）

> 来源经验："一定会涨到不相信回调，才跳水；一定会跌到不相信牛市，才拉升"

当市场出现**极端一致情绪**时，往往是反转前兆：

| 信号 | 判断条件 | 操作 |
|------|---------|------|
| 情绪过热 | 连续3日涨停家数>150家 + 无跌停 | 只卖不买，准备撤退 |
| 情绪过冷 | 连续3日跌停家数>100家 + 无涨停 | 恐慌极点，准备抄底（但仓位<10%） |
| 散户狂热 | 融资余额单日增幅>5% + 新股民开户数激增 | 市场顶部预警，减仓50% |
| 散户绝望 | 融资余额单日降幅>5% + 销户潮 | 市场底部预警，但不开新仓（等右侧确认） |
| 一致性预期 | 所有财经媒体/大V看涨/看跌一致率>90% | 反向操作准备 |

#### 第四层：个股异常信号

| 信号 | 判断方法 | 操作 |
|------|---------|------|
| 放量滞涨 | 成交量是近期3倍，但涨幅 < 1% | 减仓 |
| 长上影线 | 冲高回落，上影线 > 3% | 清仓 |
| 跌破分时均线 | 连续3根5分钟K线 < VWAP | 清仓 |
| 尾盘跳水 | 14:30后跌幅 > 2% | 清仓 |

---

## 12. 标签定义

### 12.1 核心原则

标签不再是简单的"涨跌"，而是**"在完整的买卖规则下，这笔交易能否获利"**。

### 12.2 标签生成流程

```python
对每只股票每个交易日（满足候选池条件）：

Step 1: 判断次日是否可买入
    - 次日开盘价是否一字涨停？→ 无效样本
    - 次日开盘价是否在买入区间内？→ 否=无效样本

Step 2: 模拟实际买入
    entry_price = T+1日开盘价

Step 3: 模拟完整的多级退出
    遍历T+1日每根5分钟K线：
        - 5分钟验证层
        - 硬止损/止盈层
        - 移动止盈层
        - 时间退出层
    记录实际退出价、退出原因、持有时间

Step 4: 计算实际收益
    actual_return = (exit_price - entry_price) / entry_price

Step 5: 生成标签
    label = 1 if actual_return >= 0.02 else 0  # 正样本=实际盈利≥2%
```

### 12.3 样本权重

```python
# 时间衰减权重（近期样本更重要）
time_weight = exp(linear_scale(date_index, 0, 1))

# 市场阶段平衡权重
regime_weight = 1 / regime_counts[regime_label]

# 最终权重
sample_weight = time_weight * regime_weight
sample_weight = sample_weight / sample_weight.sum()
```

---

## 13. 回测引擎

### 13.1 核心要求

1. **无未来信息**：T日选股只能用T日及之前的数据
2. **一字板过滤**：次日开盘一字涨停的样本必须跳过
3. **真实成本**：佣金万3（双向万6）+ 印花税千1（卖出）+ **滑点统一千1**（见13.4滑点方案）
4. **逐日推进**：按交易日顺序逐日运行，不可向量化回测
5. **严格现金账户**：T+1制度下，今日买入的资金次日才能释放，回测必须精确跟踪可用现金

### 13.2 回测流程（T+1严格资金逻辑）

> ⚠️ **关键修正**：以下回测流程严格模拟T+1现金账户。每日顺序为：**先卖（释放现金）→ 后买（消耗现金）**。可用现金不足时，后续买入信号跳过。

```python
class BacktestEngine:
    """T+1回测引擎——严格现金账户模拟"""
    
    def __init__(self, initial_capital=1_000_000):
        self.initial_capital = initial_capital
        self.cash = initial_capital           # 可用现金（可立即用于买入）
        self.positions = {}                    # {stock: {'shares': N, 'cost': P, 'can_sell_date': date}}
        self.total_assets_history = []         # 每日总资产
        self.trades = []                       # 交易记录
    
    def run(self, date_range, signal_generator, market_data):
        for today in date_range:
            next_day = get_next_trading_day(today)
            
            # ========== Step 0: 开盘前，先计算昨日持仓的当前市值 ==========
            # 这一步用于计算当日总资产，但现金不变（T+1）
            
            # ========== Step 1: 早盘——卖出可卖出持仓 ==========
            # T日买入的持仓，can_sell_date = T+1，即今日可以卖出
            for stock, pos in list(self.positions.items()):
                if pos['can_sell_date'] <= today:
                    # 检查是否触发卖出条件
                    if self._should_exit(stock, today, pos, market_data):
                        sell_price = self._get_exit_price(stock, today, pos, market_data)
                        
                        # 计算卖出金额（扣除交易成本）
                        gross_amount = sell_price * pos['shares']
                        costs = self._calc_sell_costs(gross_amount)
                        net_amount = gross_amount - costs
                        
                        # 现金增加
                        self.cash += net_amount
                        
                        # 记录交易
                        self.trades.append({
                            'stock': stock,
                            'action': 'SELL',
                            'date': today,
                            'price': sell_price,
                            'shares': pos['shares'],
                            'amount': gross_amount,
                            'costs': costs,
                            'reason': self._get_exit_reason(stock, today, pos)
                        })
                        
                        # 移除持仓
                        del self.positions[stock]
            
            # ========== Step 2: 早盘——根据T日信号买入 ==========
            # 注意：T日收盘生成的信号，T+1日（today）开盘执行买入
            # 但这里的信号是昨日生成的，所以需要signal_generator基于昨日数据
            signals = signal_generator.get_signals_for_date(today)  # 基于昨日收盘数据的信号
            
            # 按优先级排序（评分从高到低）
            signals.sort(key=lambda x: x['score'], reverse=True)
            
            buy_count = 0
            max_daily_buys = 3
            
            for signal in signals:
                if buy_count >= max_daily_buys:
                    break
                
                stock = signal['stock']
                next_day_open = market_data.get_open(stock, today)
                prev_close = market_data.get_close(stock, get_prev_trading_day(today))
                premium = (next_day_open - prev_close) / prev_close
                
                # 一字板过滤
                if premium >= 0.095:
                    continue
                
                # 买入区间过滤
                low, high = signal['thresholds']['buy_zone']
                if not (low <= premium <= high):
                    continue
                
                # 计算买入金额（凯利公式 + 约束）
                buy_amount = self._calc_buy_amount(signal, self._calc_total_assets(today, market_data))
                
                # 检查可用现金是否足够
                if buy_amount > self.cash:
                    continue  # 现金不足，跳过
                
                # 执行买入
                entry_price = next_day_open * (1 + SLIPPAGE_BUY)  # 千1滑点
                shares = int(buy_amount / entry_price / 100) * 100  # 手数取整
                actual_cost = entry_price * shares
                buy_costs = self._calc_buy_costs(actual_cost)
                total_cost = actual_cost + buy_costs
                
                if total_cost > self.cash:
                    continue
                
                self.cash -= total_cost
                self.positions[stock] = {
                    'shares': shares,
                    'cost': entry_price,
                    'can_sell_date': next_day,  # T+1后才能卖
                    'entry_date': today,
                    'signal': signal,
                }
                buy_count += 1
                
                self.trades.append({
                    'stock': stock,
                    'action': 'BUY',
                    'date': today,
                    'price': entry_price,
                    'shares': shares,
                    'amount': actual_cost,
                    'costs': buy_costs,
                })
            
            # ========== Step 3: 收盘——计算当日总资产 ==========
            total_assets = self.cash + self._calc_positions_value(today, market_data)
            self.total_assets_history.append({
                'date': today,
                'cash': self.cash,
                'positions_value': total_assets - self.cash,
                'total_assets': total_assets,
            })
    
    def _calc_total_assets(self, today, market_data):
        """计算总资产 = 可用现金 + 所有持仓市值"""
        positions_value = self._calc_positions_value(today, market_data)
        return self.cash + positions_value
    
    def _calc_positions_value(self, today, market_data):
        """计算持仓市值（按当日收盘价）"""
        value = 0
        for stock, pos in self.positions.items():
            close_price = market_data.get_close(stock, today)
            value += close_price * pos['shares']
        return value
    
    def _calc_buy_amount(self, signal, total_assets):
        """
        计算买入金额（凯利公式 + 多层约束）
        """
        # 基础仓位 = 半凯利
        kelly_fraction = 0.5 * signal['kelly_fraction']
        
        # 置信度调整
        confidence_adj = signal['confidence']  # 0.5-1.0
        
        # 波动率调整
        volatility_adj = 1.0 / (1 + signal['atr_pct'] * 10)
        
        # 计算目标仓位
        target_amount = total_assets * kelly_fraction * confidence_adj * volatility_adj
        
        # 硬性约束
        max_single = total_assets * 0.25   # 单只最多25%
        max_total = total_assets * 0.75    # 总仓位最多75%
        
        # 当前已用仓位
        current_exposure = total_assets - self.cash
        available_for_buy = min(max_single, max_total - current_exposure)
        
        return min(target_amount, available_for_buy)
```

### 13.3 回测报告指标

| 指标 | 说明 |
|------|------|
| 总收益率 | 期末资金/期初资金 - 1 |
| 年化收益率 | 总收益率^(252/交易日数) - 1 |
| 胜率 | 盈利交易数 / 总交易数 |
| 盈亏比 | 平均盈利 / \|平均亏损\| |
| 最大回撤 | (累计收益 - 累计最大收益) / 累计最大收益 |
| 夏普比率 | 日均收益/日均波动 × √252 |
| 日均信号数 | 总交易数 / 交易日数 |
| 空仓天数占比 | 空仓日 / 总交易日 |
| 平均持有时间 | 所有交易的平均持有K线数 |
| 各退出原因占比 | 止损/止盈/移动止盈/时间退出/异常退出的比例 |
| **资金利用率** | 平均持仓市值 / 总资产（反映T+1对资金效率的影响） |
| **跳单率** | 因现金不足跳过的买入信号 / 总信号数 |

### 13.4 滑点方案

**默认方案：统一千1固定滑点**

```python
# 默认固定滑点
SLIPPAGE_BUY = 0.001   # 买入滑点千1（买入价上浮千1）
SLIPPAGE_SELL = 0.001  # 卖出滑点千1（卖出价下浮千1）
```

**滑点设计依据**：
- 短线股日成交额通常 > 1亿，千1滑点 = 冲击成本约0.1%
- 考虑到涨停打开股的高波动性和T+1制度的流动性约束，千1偏保守但合理
- 回测结果偏悲观 = 实盘超预期 = 安全边际

**保留动态滑点接口**（未来可扩展）：

```python
class SlippageModel:
    """滑点模型接口，可替换为更精细的实现"""
    
    def get_slippage(self, stock, date, direction, amount, market_data):
        """
        direction: 'buy' or 'sell'
        amount: 成交金额
        
        可基于以下因素动态调整：
        - 订单金额 / 日成交额（冲击成本）
        - 股票波动率（高波动→大滑点）
        - 市场流动性（换手率）
        """
        turnover = market_data.get_turnover(stock, date)
        impact_ratio = amount / turnover
        
        if impact_ratio > 0.1:
            # 订单占成交额10%以上，滑点放大
            return 0.003  # 千3
        elif impact_ratio > 0.05:
            return 0.002  # 千2
        else:
            return 0.001  # 千1
```

**建议**：V1.0阶段统一使用千1固定滑点，简化回测逻辑。动态滑点接口保留，V2.0阶段根据实际成交数据校准。

### 13.3 回测报告指标

| 指标 | 说明 |
|------|------|
| 总收益率 | 期末资金/期初资金 - 1 |
| 年化收益率 | 总收益率^(252/交易日数) - 1 |
| 胜率 | 盈利交易数 / 总交易数 |
| 盈亏比 | 平均盈利 / |平均亏损| |
| 最大回撤 | (累计收益 - 累计最大收益) / 累计最大收益 |
| 夏普比率 | 日均收益/日均波动 × √252 |
| 日均信号数 | 总交易数 / 交易日数 |
| 空仓天数占比 | 空仓日 / 总交易日 |
| 平均持有时间 | 所有交易的平均持有K线数 |
| 各退出原因占比 | 止损/止盈/移动止盈/时间退出/异常退出的比例 |

---

## 14. 风控与过滤系统

### 14.1 七层硬过滤

| 层级 | 过滤条件 | 目的 |
|------|---------|------|
| Layer 1 | 情绪系统判断为"空仓" | 避开系统性风险 |
| Layer 2 | 次日开盘一字涨停 | 无法成交 |
| Layer 3 | 次日开盘溢价不在买入区间内 | 防止追高/接盘 |
| Layer 4 | 期望收益 < 1% or 盈亏比 < 2.0 | 数学上的负期望 |
| Layer 5 | 15分钟成交额 < 5000万 | 确保流动性 |
| Layer 6 | 流通市值 > 500亿 | 过滤大盘 sluggish 股 |
| Layer 7 | 顶背离预警 or 板块退潮 | 技术面的风险信号 |

### 14.2 板块联动退出机制

**原理**：跟风股的涨跌70%由板块情绪决定。板块龙头大跌时，跟风股无论自身走势如何都应退出。

**监控对象**：
- 持仓股所属板块的"龙头"（板块内连板最高或涨停时间最早的那只）

**退出信号（持仓股非板块龙头时）**：
| 信号 | 阈值 | 操作 |
|------|------|------|
| 板块龙头盘中大跌 | 龙头跌幅 > 5% | 持仓跟风股全部清仓 |
| 板块龙头炸板 | 曾涨停后打开且回落 > 3% | 跟风股减仓50%或清仓 |
| 板块内昨日涨停股今日表现 | 平均跌幅 > 3% | 板块退潮，清仓 |
| 板块指数快速跳水 | 板块指数30分钟跌幅 > 1.5% | 全部持仓清仓 |

**例外**：如果持仓股本身就是板块龙头，放宽标准，多给1-2根K线观察，龙头有韧性。

### 14.3 资金管理优化

#### 14.3.1 凯利公式动态仓位

**原理**：根据各模式的历史胜率和盈亏比，计算理论最优仓位。

```
f* = (p × b - q) / b

其中：
  p = 该模式的历史胜率
  q = 1 - p
  b = 平均盈利 / 平均亏损

例：
  弱转强模式：胜率65%，盈亏比2.5:1
  f* = (0.65 × 2.5 - 0.35) / 2.5 = 0.51 = 51%
  
  炸板回封模式：胜率55%，盈亏比1.8:1
  f* = (0.55 × 1.8 - 0.45) / 1.8 = 0.30 = 30%
```

**实际应用**（半凯利，降低波动）：
```python
# 各模式历史统计（每月更新）
mode_stats = {
    'weak_to_strong':   {'win_rate': 0.65, 'profit_ratio': 2.5},
    'bomb_reseal':      {'win_rate': 0.55, 'profit_ratio': 1.8},
    'dragon_rebound':   {'win_rate': 0.50, 'profit_ratio': 2.0},
    'breakout':         {'win_rate': 0.48, 'profit_ratio': 1.6},
    'dragon_comeback':  {'win_rate': 0.45, 'profit_ratio': 2.2},
}

# 半凯利仓位
p = mode_stats[mode]['win_rate']
b = mode_stats[mode]['profit_ratio']
kelly = (p * b - (1 - p)) / b
mode_position_pct = min(kelly * 0.5, 0.30)  # 半凯利且不超过30%
```

#### 14.3.2 信号置信度加权

**原理**：模型预测的概率越高，仓位越大。

```python
# 基础仓位（由凯利公式决定）
base_position = account_value * mode_position_pct

# 置信度调整系数
confidence = model_predicted_win_prob  # 模型预测的胜率

if confidence >= 0.75:
    confidence_adj = 1.2
elif confidence >= 0.65:
    confidence_adj = 1.0
elif confidence >= 0.55:
    confidence_adj = 0.7
else:
    confidence_adj = 0.0  # 低于55%不交易

# 期望收益调整
expected_return = calc_expected_return(pred_dist, thresholds)
if expected_return < 0.01:
    confidence_adj = 0.0  # 期望收益<1%不交易

final_position = base_position * confidence_adj
```

#### 14.3.3 板块分散约束

```python
# 硬性规则
max_same_sector = 2      # 最多2只同板块
max_sector_pct = 0.40    # 单板块总仓位不超过40%

# 执行逻辑
sector_count = count_current_positions_by_sector()
if sector_count[sector] >= max_same_sector:
    skip_this_stock = True

sector_value = sum(pos.value for pos in positions if pos.sector == sector)
if sector_value + final_position > account_value * max_sector_pct:
    final_position = account_value * max_sector_pct - sector_value
```

#### 14.3.4 波动率平价（Volatility Parity）

**原理**：高波动股票给低仓位，低波动股票给高仓位，使每只票对组合的风险贡献相等。

```python
# 目标风险贡献 = 账户的1%
target_risk = account_value * 0.01

# 个股预期波动 = ATR% × 1.5
stock_volatility = atr_pct * 1.5

# 波动率平价仓位
vol_parity_position = target_risk / stock_volatility

# 例：
#   票A ATR=5%，仓位 = 1% / 7.5% = 13.3%
#   票B ATR=2%，仓位 = 1% / 3% = 33.3%
```

#### 14.3.5 最终仓位合成

```python
def calculate_position_size(account_value, mode, confidence, 
                            expected_return, atr_pct, sector, 
                            existing_positions):
    
    # 1. 凯利公式
    kelly = calc_kelly(mode)
    base = account_value * kelly * 0.5
    
    # 2. 置信度调整
    adj = confidence_adjuster(confidence, expected_return)
    pos = base * adj
    
    # 3. 波动率平价
    vol_parity = calc_vol_parity(account_value, atr_pct)
    pos = min(pos, vol_parity)
    
    # 4. 板块约束
    pos = apply_sector_constraint(pos, sector, existing_positions, account_value)
    
    # 5. 单标的上限
    pos = min(pos, account_value * 0.25)
    
    # 6. 总仓位上限
    total = sum(p.value for p in existing_positions)
    pos = min(pos, account_value * 0.75 - total)
    
    return max(pos, 0)
```

### 14.4 交易纪律与心态规则（经验驱动）

> 来源经验：`exe.md` 中关于交易心态和纪律的总结，转化为系统的硬性规则。

**纪律1：盘中不做临时决策**

> "人与人的差距，不在盘中，在收盘后；盘中只是跟踪一下就行，但凡盘中临时决定的，一般都是错误的"

```python
# 硬性规则
if 交易信号不是T日收盘后生成的:
    raise Forbidden("盘中临时决策被禁止")

if 交易计划没有写入交易日志:
    raise Forbidden("无计划不交易")
```

**纪律2：承认自己是在搏傻**

> "做短线的自己不知道自己是在搏傻，短线活性一般都大，波动大，涨跌快，意义在于你要知道你在搏傻，知道你后面还有傻子接你盘，如果破位，你要承认自己傻，先跑"

```python
# 转化为风控规则：破位即走，不幻想
# 止损规则不是建议，是纪律
if current_price <= stop_loss_price:
    execute_sell(immediate=True)
    log_reason("承认自己错了，先跑")
    # 禁止："再等等看会不会反弹"
```

**纪律3：趋势不坏就不走（但趋势坏了必须走）**

> "趋势不坏就不走" + "如果破位，你要承认自己傻，先跑"

```python
# 矛盾统一：移动止盈保住利润，硬止损保住本金
# 盈利时：给趋势空间（移动止盈）
# 亏损时：机械执行（硬止损）
```

**纪律4：遇事不决就空仓**

> "遇事不决是一种纠结的行情，不买吧，害怕踏空，买的，害怕被套。不买吧，看着别人赚钱，买吧，又不知道买什么"

```python
def check_indecision_market():
    """
    检测"遇事不决"市场行情
    """
    signals = 0
    
    # 条件1：涨跌比接近1:1（多空分歧大）
    if 0.8 <= up_down_ratio <= 1.2:
        signals += 1
    
    # 条件2：炸板率 30%-50%（不高不低，最纠结）
    if 0.3 <= bomb_rate <= 0.5:
        signals += 1
    
    # 条件3：昨日涨停今日表现接近0（无赚钱效应也无亏钱效应）
    if -0.5 <= yest_limit_perf <= 0.5:
        signals += 1
    
    # 条件4：连板高度 = 3-4板（不高不低）
    if 3 <= max_height <= 4:
        signals += 1
    
    # 3个及以上条件满足 = 遇事不决市场
    if signals >= 3:
        return True, "市场处于纠结状态，强制空仓"
    
    return False, None
```

**纪律5：市场永远是对的，模型失效先找自己的原因**

> "市场永远是对的，啥时候学会找自己的原因了，知道自己不行了，知道自己啥也不是了，知道尊重体系，尊重市场了，啥时候就和百分之九十九的人划清界限了"

```python
# 模型失效诊断流程（当实盘连续亏损时）
def diagnose_failure():
    issues = []
    
    # 步骤1：检查自己是否违规（而非怪市场）
    if has_lookahead_bias():
        issues.append("存在前瞻性偏差，回测虚高")
    if has_overfitting():
        issues.append("模型过拟合，参数对历史过度优化")
    if feature_drift_detected():
        issues.append("特征分布漂移，模型未适应新市场")
    
    # 步骤2：检查市场状态是否在训练分布内
    current_regime = classify_market_regime()
    if current_regime not in trained_regimes:
        issues.append(f"进入未训练过的市场状态: {current_regime}，这不是市场的错，是模型覆盖不足")
    
    # 步骤3：检查自己是否尊重了纪律
    if violated_stop_loss_rules():
        issues.append("未严格执行止损规则")
    if traded_without_plan():
        issues.append("盘中临时决策")
    
    return issues
```

**纪律6：学技术的目的是测量行情，跟随行情，不是左右行情**

> "学技术的目的不是为了左右行情，就我们这点钱，做不到。也不是预判行情，都不是预言家。学技术的目的是测量行情，跟随行情，提前作出警惕"

```python
# ML模型定位：测量 + 跟随 + 预警
# ❌ 不是：预测"明天一定涨"
# ✅ 是：测量"当前处于什么趋势阶段"，跟随"强势股的惯性"，预警"破位风险"

model_purpose = {
    "测量": "当前市场情绪、个股强度、板块效应的量化评分",
    "跟随": "识别已经形成的趋势，顺势上车，不逆势抄底",
    "预警": "当特征分布异常或模型置信度骤降时，提前减仓或空仓"
}
```

### 14.5 单日最大亏损限制

- 单日累计亏损达到账户的 **-3%** → 当日停止开新仓
- 连续3日亏损 → 强制空仓一周，检查模型是否失效
- 单票亏损达到 **-6%** → 触发全仓强制检查，审视止损逻辑

- 单日累计亏损达到账户的 **-3%** → 当日停止开新仓
- 连续3日亏损 → 强制空仓一周，检查模型是否失效

---

## 15. 部署与监控

### 15.1 每日运行流程

```
15:00 收盘
    │
    ├── 15:05 数据导出（通达信数据落地）
    ├── 15:10 数据解析与清洗
    ├── 15:15 情绪择时计算
    ├── 15:20 候选池构建
    ├── 15:25 特征工程
    ├── 15:30 概率预测模型推理
    ├── 15:35 动态阈值计算
    └── 15:40 生成交易预案（写入文件/推送通知）

次日 9:25 集合竞价结束
    │
    ├── 读取竞价数据
    ├── 根据实际开盘价二次筛选
    └── 生成最终交易指令

次日 9:30 开盘
    └── 执行买入 + 启动盘中监控

次日盘中
    └── 多级退出监控（可手动或程序化）
```

### 15.2 实时监控指标

| 指标 | 监控频率 | 告警阈值 |
|------|---------|---------|
| 日胜率 | 每日 | <40%连续3天 |
| 盈亏比 | 每周 | <1.0 |
| 最大回撤 | 实时 | >10% |
| 日均信号数 | 每日 | <1或>20 |
| 模型预测区间覆盖率 | 每周 | 偏离理论值>10% |
| 滑点成本 | 每周 | >0.3% |

### 15.3 模型迭代

```
每周收盘后自动执行：
1. 合并本周新数据
2. 更新标签（应用完整的多级退出规则）
3. 增量训练分位数回归模型
4. 回测验证（最近1个月作为测试集）
5. 对比线上模型：Pinball Loss下降>2%则替换
6. 动态阈值系统重新Grid Search
```

---

## 16. 自适应与动态策略调整

### 16.1 核心思想：市场进化，策略必须跟随进化

A股市场的生态在不断变化：
- 2024年的炸板回封模式和2025年的炸板回封模式，参与者结构不同
- 量化资金占比提升后，传统模式的胜率会衰减
- 不同市场阶段（发酵期/退潮期），各模式的表现差异巨大

**静态策略必然失效。** 系统必须能够：
1. **持续监控**各模式在近N个交易日的表现
2. **动态调整**模式优先级、仓位权重、阈值参数
3. **自动禁用**连续失效的模式，**启用**表现优异的模式
4. **周期性重训练**模型，适应新的市场分布

### 16.2 模式表现评分卡（Mode Scorecard）

每个交易日收盘后，对当日触发的每个模式交易（含实际成交和错过的一字板），计算表现指标：

```
评分维度：
├─ 胜率（Win Rate）：近N日盈利交易 / 近N日总交易
├─ 盈亏比（Profit/Loss Ratio）：平均盈利 / |平均亏损|
├─ 期望收益（Expected Return）：胜率×平均盈利 - (1-胜率)×|平均亏损|
├─ 最大回撤（Max Drawdown）：近N日该模式的最大连续回撤
├─ 信号质量（Signal Quality）：实际买到数 / 候选信号数（衡量一字板过滤的影响）
└─ 夏普比率（Sharpe）：日均收益 / 日均波动 × √252
```

**滑动窗口长度**：
- 短期窗口：5个交易日（捕捉最新趋势）
- 中期窗口：20个交易日（1个月，过滤噪音）
- 长期窗口：60个交易日（3个月，判断模式是否彻底失效）

### 16.3 动态优先级调整机制

#### 16.3.1 模式优先级重排序

候选池排序不再使用固定优先级，而是基于**中期窗口（20日）评分**动态调整：

```python
# 原始固定优先级：弱转强 > 炸板回封 > 龙头反包 > 龙回头 > 放量突破
# 动态优先级：根据20日表现评分排序

mode_scores = {
    'weak_to_strong':  calc_score('weak_to_strong', window=20),
    'bomb_reseal':     calc_score('bomb_reseal', window=20),
    'dragon_rebound':  calc_score('dragon_rebound', window=20),
    'dragon_comeback': calc_score('dragon_comeback', window=20),
    'breakout':        calc_score('breakout', window=20),
}

# 按期望收益排序，期望收益<0的模式直接降级
dynamic_priority = sorted(
    mode_scores.items(), 
    key=lambda x: x[1]['expected_return'], 
    reverse=True
)

# 期望收益<0的模式，降低50%仓位或暂时禁用
for mode, score in mode_scores.items():
    if score['expected_return'] < 0:
        mode_weight[mode] *= 0.5
    if score['win_rate'] < 0.35 and score['trade_count'] >= 10:
        mode_weight[mode] = 0  # 连续失效，禁用
```

#### 16.3.2 仓位权重动态分配

在凯利公式基础上，叠加**模式表现衰减系数**：

```python
def calc_dynamic_mode_weight(mode, account_value):
    # 1. 基础：半凯利公式
    base_weight = calc_kelly_half(mode)
    
    # 2. 短期动量调整（近5日表现）
    short_score = calc_score(mode, window=5)
    short_adj = 1.0
    if short_score['expected_return'] > 0.03:
        short_adj = 1.3  # 近期极强，加仓30%
    elif short_score['expected_return'] < -0.01:
        short_adj = 0.5  # 近期走弱，减仓50%
    
    # 3. 中期趋势调整（近20日表现）
    mid_score = calc_score(mode, window=20)
    mid_adj = 1.0
    if mid_score['sharpe'] > 2.0:
        mid_adj = 1.2
    elif mid_score['sharpe'] < 0.5:
        mid_adj = 0.6
    
    # 4. 长期健康度检查（近60日）
    long_score = calc_score(mode, window=60)
    if long_score['win_rate'] < 0.45:
        # 长期胜率不达标，进入观察期
        mid_adj *= 0.7
    
    # 合成
    final_weight = base_weight * short_adj * mid_adj
    
    # 保底与上限
    final_weight = max(0, min(final_weight, 0.30))
    
    return final_weight
```

### 16.4 动态阈值自动调优

不仅是模式权重，每个模式内部的**买入区间、止损、止盈**也应随市场自适应。

#### 16.4.1 滑动窗口Grid Search

每周收盘后，对每个模式在最近20个交易日的成交样本，重新Grid Search最优阈值：

```python
# 每周自动执行
for mode in all_modes:
    recent_trades = get_trades(mode, window=20)
    
    if len(recent_trades) < 5:
        continue  # 样本不足，保持原参数
    
    best_sharpe = -999
    best_params = None
    
    for stop in np.arange(-0.03, -0.08, -0.005):
        for profit in np.arange(0.04, 0.12, 0.01):
            for hold in [4, 6, 8, 12, 16]:
                returns = simulate_with_params(recent_trades, stop, profit, hold)
                sharpe = calc_sharpe(returns)
                
                if sharpe > best_sharpe:
                    best_sharpe = sharpe
                    best_params = {'stop': stop, 'profit': profit, 'hold': hold}
    
    # 只有当新参数Sharpe比当前参数高>10%时才切换
    current_sharpe = calc_sharpe(recent_trades, current_params[mode])
    if best_sharpe > current_sharpe * 1.10:
        current_params[mode] = best_params
        log_param_change(mode, best_params, reason='rolling_optimization')
```

#### 16.4.2 市场环境自适应

不同市场阶段，同一模式的最优参数不同。系统维护一张**环境-参数映射表**：

```python
# 示例：弱转强模式在不同市场阶段的最优参数（由历史回测统计得出）
weak_to_strong_params = {
    '发酵期': {'stop': -0.04, 'profit': 0.08, 'hold': 8,  'buy_zone': (0.02, 0.06)},
    '修复期': {'stop': -0.03, 'profit': 0.05, 'hold': 12, 'buy_zone': (0.01, 0.04)},
    '高潮期': {'stop': -0.03, 'profit': 0.04, 'hold': 4,  'buy_zone': (0.01, 0.03)},
    '退潮期': {'stop': -0.05, 'profit': 0.06, 'hold': 6,  'buy_zone': (0.02, 0.05)},
    '冰点期': None,  # 禁用
}

# T日收盘后，先判断市场阶段，再加载对应参数
regime = classify_market_regime(today)
params = weak_to_strong_params.get(regime, default_params)
```

### 16.5 模型在线学习与增量训练

#### 16.5.1 增量训练策略

分位数回归模型不是一次性训练完就固定，而是**每周增量更新**：

```python
# 每周收盘后执行
def weekly_model_update():
    # 1. 获取本周新数据
    new_data = load_data(last_week)
    
    # 2. 生成新标签（应用完整的多级退出规则）
    new_labels = generate_labels(new_data)
    
    # 3. 增量训练（warm start）
    model.fit(
        new_data.features, 
        new_labels,
        init_model=current_model,  # 用旧模型初始化
        learning_rate=0.01         # 小学习率，防止遗忘历史
    )
    
    # 4. 回测验证（最近1个月作为测试集）
    test_results = backtest(model, test_set)
    
    # 5. 新旧模型对比
    if test_results['sharpe'] > current_model_results['sharpe'] * 1.02:
        # 新模型Sharpe提升>2%，灰度发布
        deploy_model(model, rollout_pct=0.3)
        
        # 观察3天
        if live_results_3d['sharpe'] > current_model_results['sharpe']:
            deploy_model(model, rollout_pct=1.0)
            current_model = model
    else:
        # 新模型不如旧模型，废弃
        discard_model(model)
```

#### 16.5.2 遗忘机制（Forgetting Mechanism）

市场结构变化时，旧数据可能有害。引入**时间加权采样**：

```python
# 训练时，近期样本权重更高
sample_weight = exp(-decay_rate * days_ago)

# decay_rate控制遗忘速度
# 0.01 = 约100天后权重衰减到37%
# 0.02 = 约50天后权重衰减到37%
# 市场变化快时，decay_rate调高；市场稳定时，调低

# 自适应decay_rate
if recent_volatility > long_term_volatility * 1.5:
    decay_rate = 0.02  # 市场变化快，快速遗忘
else:
    decay_rate = 0.01  # 市场稳定，保留更多历史
```

### 16.6 策略失效检测与自动切换

#### 16.6.1 模式失效判定

```python
def check_mode_failure(mode, window=20):
    trades = get_recent_trades(mode, window)
    
    # 失效信号1：连续亏损
    if len(trades) >= 5 and all(t['pnl'] < 0 for t in trades[-5:]):
        return 'CONSECUTIVE_LOSS', '连续5笔亏损'
    
    # 失效信号2：胜率跌破底线
    win_rate = sum(1 for t in trades if t['pnl'] > 0) / len(trades)
    if len(trades) >= 10 and win_rate < 0.35:
        return 'LOW_WIN_RATE', f'近{len(trades)}笔胜率{win_rate:.1%}'
    
    # 失效信号3：盈亏比恶化
    avg_profit = mean([t['pnl'] for t in trades if t['pnl'] > 0])
    avg_loss = mean([abs(t['pnl']) for t in trades if t['pnl'] <= 0])
    pl_ratio = avg_profit / avg_loss if avg_loss > 0 else 999
    if len(trades) >= 10 and pl_ratio < 0.8:
        return 'LOW_PL_RATIO', f'盈亏比{pl_ratio:.2f}'
    
    # 失效信号4：与历史分布偏离（KS检验）
    recent_returns = [t['pnl'] for t in trades]
    historical_returns = get_historical_returns(mode)
    ks_stat, p_value = ks_test(recent_returns, historical_returns)
    if p_value < 0.05:
        return 'DISTRIBUTION_SHIFT', '收益分布发生显著漂移'
    
    return 'HEALTHY', None
```

#### 16.6.2 自动降级与恢复

```python
# 每日收盘后检查
for mode in all_modes:
    status, reason = check_mode_failure(mode)
    
    if status != 'HEALTHY':
        # 降级处理
        mode_status[mode] = 'DEGRADED'
        mode_weight[mode] *= 0.3  # 仓位降至30%
        
        send_alert(f"模式降级: {mode}, 原因: {reason}")
        
        # 如果连续降级超过10个交易日，彻底禁用
        if days_degraded[mode] >= 10:
            mode_status[mode] = 'DISABLED'
            mode_weight[mode] = 0
            send_alert(f"模式禁用: {mode}, 连续失效10天")
    else:
        # 恢复处理
        if mode_status[mode] == 'DEGRADED':
            days_degraded[mode] = 0
            mode_weight[mode] = min(mode_weight[mode] * 2, base_weight[mode])
            
            if mode_weight[mode] >= base_weight[mode] * 0.9:
                mode_status[mode] = 'HEALTHY'
                send_alert(f"模式恢复: {mode}")
```

### 16.7 元策略（Meta-Strategy）框架

最高层次的自适应：系统不仅调整参数，还能**学习"什么市场该用什么策略"**。

```python
# 元策略：根据市场环境，自动选择最优模式组合
class MetaStrategy:
    def __init__(self):
        # 历史数据：每种市场环境下，各模式的表现
        self.regime_mode_performance = load_historical_regime_performance()
    
    def select_mode_portfolio(self, regime, date):
        """
        根据当前市场环境，选择最优的模式组合
        """
        performance = self.regime_mode_performance[regime]
        
        # 选择Sharpe最高的前3个模式
        top_modes = sorted(
            performance.items(),
            key=lambda x: x[1]['sharpe'],
            reverse=True
        )[:3]
        
        # 按Sharpe比例分配权重
        total_sharpe = sum(m[1]['sharpe'] for m in top_modes)
        portfolio = {}
        for mode, perf in top_modes:
            portfolio[mode] = perf['sharpe'] / total_sharpe
        
        return portfolio
    
    def update_regime_performance(self, date):
        """
        每周末更新：当前市场环境下各模式的实际表现
        """
        regime = classify_market_regime(date)
        
        for mode in all_modes:
            recent_trades = get_trades(mode, window=20)
            self.regime_mode_performance[regime][mode] = {
                'sharpe': calc_sharpe(recent_trades),
                'win_rate': calc_win_rate(recent_trades),
                'pl_ratio': calc_pl_ratio(recent_trades),
            }
```

### 16.8 人工干预接口

全自动有失控风险，系统保留**人工覆盖**能力：

```python
# 人工命令接口
override_commands = {
    # 强制禁用某个模式
    'DISABLE_MODE': {'mode': 'breakout', 'until': '2026-05-01'},
    
    # 强制提高某个模式优先级
    'BOOST_MODE': {'mode': 'weak_to_strong', 'weight_multiplier': 2.0},
    
    # 强制空仓（重大事件）
    'FORCE_EMPTY': {'reason': '五一假期前', 'until': '2026-05-06'},
    
    # 手动调整参数
    'ADJUST_PARAM': {'mode': 'bomb_reseal', 'param': 'stop_loss', 'value': -0.05},
}
```

### 16.9 自适应系统的监控指标

| 指标 | 监控频率 | 告警阈值 |
|------|---------|---------|
| 各模式20日Sharpe | 每日 | <0.5连续5天 |
| 模式权重变化幅度 | 每日 | 单日变化>50% |
| 参数漂移速度 | 每周 | 周变化>30% |
| 模型预测分布漂移 | 每周 | KS检验p<0.05 |
| 禁用模式数量 | 每日 | >2个模式被禁用 |
| 人工干预次数 | 每周 | >3次/周（说明系统不稳定） |

---

## 17. 迭代路线

### Phase 1：数据与基础框架（1-2周）

- [ ] 通达信 `.fzline` / `.lday` 解析器
- [ ] 5分钟 → 15/30/60分钟K线合成
- [ ] 涨停/炸板/连板识别
- [ ] 情绪择时指标计算
- [ ] 候选池五种模式筛选（炸板回封、放量突破、龙头反包、弱转强、龙回头）

### Phase 2：特征与标签（1周）

- [ ] 四层特征工程实现（含深入特征Layer 4）
- [ ] 筹码结构特征AB Test验证
- [ ] 多级退出标签生成
- [ ] 一字板过滤验证
- [ ] 样本权重计算

### Phase 3：概率预测模型（1-2周）

- [ ] 分位数回归模型训练
- [ ] 预测区间覆盖率验证
- [ ] 与固定阈值对比回测

### Phase 4：动态评分系统（1周）

> **方案选择**：采用"分群Grid Search动态权重"（1-B），保留接口升级到LightGBM Ranker（1-A）。

- [ ] L1：固定权重基线（Day 1-5立即可用）
- [ ] L2：分群Grid Search动态权重（市场状态 × 模式组合）
- [ ] L3：LightGBM Ranker排序（Learning to Rank）
- [ ] L4：分布优化最终版（概率预测 + 风险调整）

### Phase 5：回测与优化（1周）

- [ ] 完整回测引擎
- [ ] 参数敏感性分析
- [ ] 过拟合检测
- [ ] 实盘模拟（模拟盘运行1个月）

### Phase 6：实盘部署（持续）

- [ ] 每日自动运行pipeline
- [ ] 盘中监控工具
- [ ] 交易记录与复盘系统
- [ ] 模型持续迭代

### Phase 7：自适应系统（长期迭代）

- [ ] 模式表现评分卡系统（每日自动计算各模式Sharpe/胜率）
- [ ] 动态优先级调整（根据20日表现重排序模式权重）
- [ ] 滑动窗口Grid Search（每周自动优化各模式阈值参数）
- [ ] 市场环境-参数映射表（统计不同市场阶段的最优参数）
- [ ] 模型增量训练pipeline（每周warm start更新）
- [ ] 遗忘机制实现（时间加权采样，自适应decay_rate）
- [ ] 模式失效检测与自动禁用（连续亏损/胜率跌破底线自动降级）
- [ ] 元策略框架（根据市场环境自动选择最优模式组合）
- [ ] 人工干预接口（紧急禁用/ Boost模式/强制空仓命令）

---

## 附录

### A. 关键参数速查表

| 参数 | 初始值 | 动态来源 | 调优方向 |
|------|--------|---------|---------|
| 止损幅度 | -4% | ATR × 1.5 | 分群Grid Search优化 |
| 止盈幅度 | +6% | ATR × 3.0 | 分群Grid Search优化 |
| 移动止盈触发 | +3% | ATR × 1.5 | 固定为止盈的50% |
| 移动止盈保留 | 50%利润 | 固定 | 可尝试30%/60% |
| 买入区间下限 | 0% | ATR × 0.5 | 按模式分别优化 |
| 买入区间上限 | +5% | ATR × 2.0 | 按模式分别优化 |
| 持有时间 | 8根15分钟 | 6 / ATR% | 按模式分别优化 |
| 单笔风险 | 1%账户 | 固定 | 不建议调整 |
| 最大持仓 | 3只 | 固定 | 可尝试2-5只 |
| 期望收益门槛 | 1% | 固定 | 可尝试0.5%-2% |
| 盈亏比门槛 | 2.0 | 固定 | 可尝试1.5%-3.0 |
| 凯利仓位上限 | 30% | 半凯利 | 根据模式胜率动态调整 |
| 板块集中度 | 40% | 固定 | 不超过账户40% |
| 同板块上限 | 2只 | 固定 | 分散风险 |

### C. 筹码结构特征回测验证方案

筹码结构特征（vwap_position、avg_cost_5d等）因属估算性质，不直接加入主模型，而是采用**AB Test**验证：

**验证流程**：
```
Baseline模型：不含筹码特征
Treatment模型：加入筹码特征

1. 同训练集、同验证集、同标签
2. 对比OOF AUC：提升<1% → 弃用
3. 对比回测Sharpe：无改善 → 弃用
4. 对比特征重要性：Top 20中无筹码特征 → 弃用

通过标准（需同时满足）：
- OOF AUC提升 >= 1%
- 回测Sharpe提升 >= 5%
- 至少1个筹码特征进入Top 20
```

### D. 模型监控清单

- [ ] 预测区间覆盖率是否在理论范围内？
- [ ] 特征分布是否发生漂移？
- [ ] 实盘收益与回测收益差距是否>20%？
- [ ] 是否存在过度集中于某板块的情况？
- [ ] 一字板过滤是否有效（实盘未买到回测跳过的票）？
- [ ] 凯利公式各模式胜率统计是否及时更新？
- [ ] 板块联动退出是否触发过于频繁（导致过度交易）？

### E. 模型训练与验证专家规范

> **本附录回答一个问题：你如何证明你的模型不是拟合了历史噪音的幻觉？**

#### E.1 样本量与统计显著性

**问题**：500个交易日、约1000个正样本，训练出的模型可信吗？

**量化标准**：

| 指标 | 最低要求 | 当前状态 | 风险等级 |
|------|---------|---------|---------|
| 正样本数 | >1000 | ~1000 | 🟡 临界可用 |
| 覆盖完整牛熊周期 | 是 | 基本（2年，500日） | 🟡 中风险 |
| 测试集交易数 | >100笔 | 估计100-150笔 | 🟡 中风险 |
| 策略尝试次数（Trials） | 记录 | 未记录 | 🔴 高风险 |

**Deflated Sharpe Ratio（DSR）**：

如果测试了N个策略版本才找到一个Sharpe=1.5的策略，真实Sharpe可能接近于0。

```python
# 粗略估算：如果尝试了10个特征组合 × 5个模型参数 × 3个阈值策略 = 150次
# 回测Sharpe=1.5，观察期=500日
# DSR ≈ 0.3（统计不显著）

# 结论：Sharpe必须>2.0，或者减少策略尝试次数到<10次，才能统计显著
```

**应对措施**：
1. **降低模型复杂度**：`max_depth=5`，`num_leaves=31`，强制正则化
2. **提高置信门槛**：只交易模型置信度>70%的信号
3. **记录所有尝试**：每次特征改动、参数调整都必须记录，用于计算DSR
4. **承认局限**：在报告中明确标注"模型未经历2015/2018/2020级极端行情，尾部风险未验证"

#### E.2 多重比较偏差控制（Multiple Comparison Bias）

**问题**：试了100种参数组合，第101种"刚好"在回测中表现好——这是运气还是实力？

**控制流程**：

```
Step 1: 确定研究假设（Hypothesis）
        └── 在修改任何代码前，写下："我认为加入X特征能提升Y%胜率"
        └── 禁止：边试边改，不设假设

Step 2: 限定搜索空间
        └── 最多尝试5个模型架构
        └── 每组最多尝试20组超参数
        └── 总共不超过100次实验

Step 3: 分离测试集
        └── 测试集只能用于最终评估，不可用于调参
        └── 调参只能用验证集

Step 4: 计算调整后的显著性水平
        └── Bonferroni校正：α_adj = 0.05 / N_trials
        └── 如果试了100次，α_adj = 0.0005
        └── 只有p<0.0005的结果才被认为是显著的

Step 5: 报告DSR
        └── 任何策略报告必须附带DSR值
        └── DSR<0.95 → 策略不可信
```

#### E.3 特征共线性检测

**问题**：如果"量比"和"成交额Z-Score"相关性0.95，模型会重复学习同一个信息。

**检测流程**：

```python
# 1. 相关系数矩阵
import pandas as pd
corr_matrix = X_train.corr().abs()
upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
high_corr = [(i, j, corr_matrix.loc[i, j]) 
             for i in upper.index 
             for j in upper.columns 
             if corr_matrix.loc[i, j] > 0.9]

# 2. VIF（方差膨胀因子）
from statsmodels.stats.outliers_influence import variance_inflation_factor
vif = pd.Series([variance_inflation_factor(X_train.values, i) 
                 for i in range(X_train.shape[1])], 
                index=X_train.columns)
high_vif = vif[vif > 10].index.tolist()

# 3. 处理策略
# 相关系数>0.9的特征对，保留特征重要性更高的那个
# VIF>10的特征，考虑PCA降维或手动剔除
```

**共线性处理原则**：
- 相关系数>0.9：保留1个，删除其余
- 相关系数0.8-0.9：保留2个，但监控稳定性
- 相关系数<0.8： acceptable

#### E.4 标签设计的根本问题

**问题**：当前标签（未来N天能否获利）依赖于止损止盈规则。如果止损止盈规则变了，标签全变。

**这导致模型在学什么？**
- 不是在学"股票会不会涨"
- 是在学"给定这套止损止盈规则，哪些票能赚钱"
- 如果规则变了，模型可能完全失效

**更稳健的标签方案**：

**方案A：概率标签（推荐）**
```python
# 不硬分0/1，而是计算正样本概率
# 基于蒙特卡洛模拟价格路径

n_simulations = 1000
future_returns = simulate_price_paths(entry_price, volatility, drift, n_simulations)

# 正样本概率 = 触及止盈路径数 / 总路径数
# 负样本概率 = 触及止损路径数 / 总路径数
# 模糊样本概率 = 1 - 正样本概率 - 负样本概率

label_prob = hit_target_count / n_simulations  # 0-1之间的概率值
```

**方案B：排序学习（Learning to Rank）**
```python
# 不预测绝对收益，只预测相对排名
# 每天候选池内的股票，按预期收益排序
# 只买Top 3，不问具体收益率是多少

# 标签：pairwise preference
# 如果股票A的实际收益 > 股票B的实际收益，则 label(A,B) = 1
# 模型学习：给定特征，预测A是否优于B
```

**方案C：连续收益标签（回归）**
```python
# 标签 = 实际持有期收益（连续值）
# 模型：预测预期收益
# 只交易预测收益>2%的票

# 优点：不依赖硬性的止损止盈阈值
# 缺点：对异常值敏感，需做Winsorize处理（截断到1%-99%分位）
```

#### E.5 过拟合的量化检测

**不仅仅是"训练/验证差距<15%"，还要有更严格的检测**：

**检测1：训练-验证-测试三级差距**
```
训练AUC: 0.82
验证AUC: 0.75  → 差距7% ✅
测试AUC: 0.68  → 与验证差距9% ⚠️ 与训练差距17% 🔴

判定：模型在测试集上表现明显差于验证集，存在过拟合
```

**检测2：参数敏感性分析（Monte Carlo扰动）**
```python
# 对最优参数施加随机扰动，观察回测Sharpe变化
base_sharpe = backtest(best_params)

sharpe_changes = []
for _ in range(100):
    perturbed_params = {
        'stop_loss': best_params['stop_loss'] * np.random.normal(1, 0.1),
        'take_profit': best_params['take_profit'] * np.random.normal(1, 0.1),
    }
    sharpe = backtest(perturbed_params)
    sharpe_changes.append((sharpe - base_sharpe) / base_sharpe)

# 如果参数扰动10%，Sharpe下降>30% → 策略对参数过于敏感，过拟合
if np.std(sharpe_changes) > 0.3:
    flag_overfitting("参数过于敏感")
```

**检测3：CSCV p值（Combinatorially Symmetric Cross-Validation）**
```python
# 将回测期分成N段，计算所有可能的组合性能
# 如果策略在所有组合上都表现一致，p值低 → 策略稳健
# 如果只在某些组合上表现好，p值高 → 过拟合

from mlfinlab import CSCV

cscv = CSCV(n_splits=10)
p_value = cscv.test(strategy_returns)

# p > 0.05 → 策略过拟合，不可信
# p < 0.05 → 策略统计显著
```

#### E.6 冲击成本与容量约束（流动性限制）

**问题**：回测假设千1滑点，但100万资金买入一只日成交额5000万的股票，实际冲击成本可能达到千3。

**冲击成本估算（Almgren-Chriss模型简化版）**：

```python
def estimate_impact_cost(daily_volume, daily_volatility, order_value, participation_rate=0.1):
    """
    估算冲击成本
    
    participation_rate: 订单占日成交额的百分比（建议不超过10%）
    """
    if order_value / daily_volume > participation_rate:
        # 超过建议参与率，冲击成本急剧上升
        return 0.01  # 1%冲击成本
    
    # 简化公式：冲击成本 ∝ 波动率 × sqrt(订单占比)
    impact = 0.3 * daily_volatility * np.sqrt(order_value / daily_volume)
    return impact

# 示例
# 日成交额 = 5000万，日波动率 = 3%，订单金额 = 50万
impact = estimate_impact_cost(50_000_000, 0.03, 500_000)
# impact ≈ 0.3 × 3% × sqrt(0.01) = 0.3 × 3% × 0.1 = 0.09% = 千0.9

# 但如果订单金额 = 200万
impact = estimate_impact_cost(50_000_000, 0.03, 2_000_000)
# impact ≈ 0.3 × 3% × sqrt(0.04) = 0.3 × 3% × 0.2 = 0.18% = 千1.8
```

**策略容量上限**：

```python
# 单票容量 = 日成交额 × 可接受冲击比例 / 换手率
capacity_per_stock = daily_amount * 0.1 / turnover_rate

# 示例：日成交额1亿，换手率20%，可接受冲击10%
# 容量 = 1亿 × 10% / 20% = 500万

# 如果策略要求3只票，每只最多500万
# 策略总容量 ≈ 1500万
# 超过此规模，需要扩大候选池或降低单票仓位
```

**回测中的流动性约束**：

```python
# 回测中必须加入流动性过滤
def liquidity_filter(stock, date, intended_position_value):
    daily_amount = get_daily_amount(stock, date)
    
    # 订单金额不超过日成交额的10%
    if intended_position_value > daily_amount * 0.1:
        # 要么降低仓位到日成交额的10%
        adjusted_position = daily_amount * 0.1
        # 要么跳过这只票
        return False, adjusted_position
    
    return True, intended_position_value
```

#### E.7 样本不平衡与类别偏向

**问题**：短线交易中，"能获利"的票可能只占20%，模型会偏向预测"不涨"。

**当前文档的方案**：`is_unbalance=True`

**专家级方案**：

```python
# 方案1：样本权重（已采用，但需细化）
# 正样本权重 = 总样本数 / (2 × 正样本数)
# 负样本权重 = 总样本数 / (2 × 负样本数)

# 方案2：焦点损失（Focal Loss）
# 让模型更关注难分类的样本
# 比简单的样本权重更先进

# 方案3：阈值调整（Platt Scaling）
# 模型输出概率后，不直接用0.5作为阈值
# 用验证集校准最优阈值
from sklearn.calibration import CalibratedClassifierCV
calibrated = CalibratedClassifierCV(model, method='isotonic')
calibrated.fit(X_val, y_val)

# 在验证集上找到最优阈值
from sklearn.metrics import precision_recall_curve
precisions, recalls, thresholds = precision_recall_curve(y_val, calibrated.predict_proba(X_val)[:, 1])
# 选择F1-Score最大的阈值
f1_scores = 2 * (precisions * recalls) / (precisions + recalls)
best_threshold = thresholds[np.argmax(f1_scores)]
```

#### E.8 压力测试（极端行情模拟）

**问题**：模型只在正常市场（2024年）训练过，没有经历过极端行情。

**虽然不能获得2020年的数据，但可以模拟**：

```python
# 压力测试1：开盘跌停无法卖出
# 假设持仓股次日开盘跌停（-10%），无法成交
# 计算策略在这种场景下的最大回撤

def stress_test_gap_down(trades, gap_down_prob=0.05):
    """
    模拟5%的概率次日开盘跌停
    """
    stressed_pnl = []
    for trade in trades:
        if np.random.random() < gap_down_prob:
            # 开盘跌停，当日无法卖出，亏损-10%
            stressed_pnl.append(-0.10)
        else:
            stressed_pnl.append(trade['pnl'])
    
    return calc_sharpe(stressed_pnl), calc_max_drawdown(stressed_pnl)

# 压力测试2：连续N日无信号（流动性枯竭）
# 模拟市场情绪冰点，连续10日无交易信号
# 策略是否能在空仓期存活？

# 压力测试3：板块集体跌停
# 假设某日持仓板块内50%股票跌停
# 板块联动退出是否能有效控制损失？
```

**压力测试通过标准**：
- 压力测试下的最大回撤 < 15%
- 压力测试下的年化收益仍为正
- 否则：策略在正常市场中的收益只是承担了未被定价的尾部风险

#### E.9 模型失效诊断流程

**当实盘表现低于回测20%时，自动触发诊断**：

```python
def diagnose_model_failure():
    issues = []
    
    # 诊断1：特征分布漂移
    drift_features = check_feature_drift(current_features, baseline_features)
    if len(drift_features) > 0:
        issues.append(f"特征漂移: {drift_features}")
    
    # 诊断2：Top特征重要性变化
    importance_shift = check_importance_shift(current_model, baseline_model)
    if importance_shift > 0.3:
        issues.append("特征重要性发生显著变化")
    
    # 诊断3：预测分布变化
    pred_dist_shift = check_prediction_distribution(current_preds, baseline_preds)
    if pred_dist_shift:
        issues.append("预测概率分布漂移")
    
    # 诊断4：模式失效
    for mode in all_modes:
        if mode_win_rate[mode] < 0.35:
            issues.append(f"模式失效: {mode}")
    
    # 诊断5：市场环境变化
    current_regime = classify_market_regime()
    if current_regime not in trained_regimes:
        issues.append(f"进入未训练过的市场状态: {current_regime}")
    
    return issues
```

#### E.10 专家级检查清单（训练前必须逐项确认）

| # | 检查项 | 检查方法 | 通过标准 |
|---|--------|---------|---------|
| 1 | 已退市股票 | 检查训练集中退市标识比例 | >5%或明确记录幸存者偏差风险 |
| 2 | 样本量 | 正样本数 | >500（最低），>1000（理想） |
| 3 | 测试集使用次数 | 检查实验日志 | 仅用于最终评估，未用于调参 |
| 4 | 交易成本 | 回测中包含佣金+印花税+滑点 | 佣金万6+印花税千1+滑点千1 |
| 5 | 冲击成本 | 订单金额/日成交额 | <10%，否则调整仓位 |
| 6 | 特征共线性 | 相关系数矩阵+VIF | 无>0.9特征对，VIF均<10 |
| 7 | 时序CV | 检查交叉验证代码 | TimeSeriesSplit或Purged CV |
| 8 | 训练-验证差距 | 计算AUC/Accuracy差距 | <10% |
| 9 | 验证-测试差距 | 计算AUC/Accuracy差距 | <10% |
| 10 | 参数敏感性 | Monte Carlo扰动测试 | 扰动10%，Sharpe下降<20% |
| 11 | DSR | 计算Deflated Sharpe Ratio | >0.95 |
| 12 | CSCV p值 | 计算组合交叉验证p值 | <0.05 |
| 13 | 样本不平衡 | 检查正样本比例 | 若<20%，使用Focal Loss或阈值校准 |
| 14 | 极端行情 | 压力测试 | 最大回撤<15% |
| 15 | `.shift(-n)` | 全文搜索 | 无任何未来函数 |
| 16 | 流动性约束 | 检查回测中的成交额过滤 | 订单金额<日成交额10% |
| 17 | 策略容量 | 估算单票容量 | 策略总规模<容量上限 |
| 18 | 模式尝试次数 | 检查实验日志 | 记录所有尝试，N_trials<100 |
| 19 | 标签泄露 | 检查特征与标签的相关性 | 特征与标签无直接因果反转 |
| 20 | 模型复杂度 | 检查树模型参数 | max_depth<=6, num_leaves<=64 |

### F. 方案选择记录（开发决策备忘）

> **日期**: 2026-04-20
> **背景**: 对4个关键设计问题进行了方案评估，以下是最终决策记录。

#### F.1 问题1：强势股评分方式

| 方案 | 描述 | 决策 |
|------|------|------|
| **A. 固定权重** | 人工设定特征权重 | ❌ 过于僵化 |
| **B. 分群Grid Search** | 市场状态×模式组合，Grid Search最优权重 | ✅ **选中** |
| C. LightGBM Ranker | Learning to Rank自动学习排序 | 🔄 保留升级接口 |
| D. 端到端学习 | 神经网络直接输出买卖决策 | ❌ 数据量不足 |

**理由**：固定权重不够精准，但直接上Ranker数据量不够。Grid Search在500日数据上可执行，同时为后续升级保留接口。

#### F.2 问题2：筛选门槛类型

| 方案 | 描述 | 决策 |
|------|------|------|
| A. 8条硬性门槛 | 全过才入选 | ❌ 通过率太低 |
| **B. 分级评分制** | 15分制，≥10分通过（弹性门槛） | ✅ **选中** |

**理由**：硬性门槛在熊市/震荡市可能每天剩0只。分级评分允许部分条件放宽，保证信号充足性。

#### F.3 问题3：标签定义

| 方案 | 描述 | 决策 |
|------|------|------|
| **A. 单一标签** | 盈利≥2%=1，否则0 | ✅ **选中** |
| B. 多标签 | 大盈/小盈/小亏/大亏 | 🔄 保留升级接口 |
| C. 连续标签 | 实际收益率 | ❌ 过于复杂 |
| D. 生存分析 | 首次触及止盈/止损的时间分布 | ❌ 过于复杂 |

**理由**：单一标签最简单直接，1000正样本足够训练。多标签拆得太细会导致每类样本不足。保留接口未来可升级。

#### F.4 问题4：回测滑点

| 方案 | 描述 | 决策 |
|------|------|------|
| **A. 统一千1** | 所有交易固定千1滑点 | ✅ **选中（V1.0）** |
| B. 按波动率动态 | 高波动股千2，低波动股千0.5 | 🔄 保留接口 |
| C. 按成交额动态 | 冲击成本模型 | 🔄 保留接口 |
| D. 真实滑点校准 | 实盘成交后校准 | 🔄 V2.0阶段 |

**理由**：统一千1最简单可靠，回测偏悲观=实盘超预期。动态滑点接口已预留，未来可用实盘数据校准。

#### F.5 方案依赖关系图

```
数据层（Phase 1）
    ↓
特征工程（Phase 2）→ 100+特征 → 训练前互信息筛选Top 30-50
    ↓
标签生成（Phase 2）→ 单一标签（≥2% profit = 1）
    ↓
模型训练（Phase 3）→ LightGBM分类器 → 预测买入后2日收益≥2%的概率
    ↓
评分系统（Phase 4）→ L1固定权重 → L2分群Grid Search → L3 Ranker → L4分布优化
    ↓
回测引擎（Phase 5）→ T+1严格现金账户 + 统一千1滑点
    ↓
实盘部署（Phase 6）
```

#### F.6 待解决的技术债务

| 问题 | 影响 | 解决计划 |
|------|------|---------|
| `dumb_money_proxy`依赖融资数据 | 该特征不可用 | V1.0去掉；V2.0接入融资数据后恢复 |
| 500日数据未覆盖极端行情 | 尾部风险未验证 | 附录E.8压力测试模块必须实现 |
| 特征数100+，样本1000 | 过拟合风险 | 训练前互信息筛选，保留Top 30-50 |
| T+1资金利用率低 | 日均可用资金可能<50% | 回测中监控资金利用率指标，必要时放宽单日买入上限 |

---

> **免责声明**：本系统仅供技术研究使用，不构成投资建议。股市有风险，入市需谨慎。
