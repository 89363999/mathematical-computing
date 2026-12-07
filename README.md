# mathematical-computing
Python practice for mathematical computing, numerical methods, and machine learning.


# Machine Learning Projects

## 1. 项目简介

本项目通过多个机器学习回归任务，探索不同回归模型的建立、优化与评价方法。

项目使用 Scikit-learn 提供的 Diabetes Dataset 和 California Housing Dataset，分别进行糖尿病疾病进展预测和加利福尼亚州房屋价值预测。

项目主要研究不同回归模型在不同数据集上的预测表现，并通过特征分析、交叉验证、超参数搜索和误差分析，进一步理解模型的预测能力与局限性。

**项目类型：** 机器学习回归任务

**开发语言：** Python

**主要工具：** NumPy、Pandas、Matplotlib、Scikit-learn、Statsmodels

## 2. 项目一：Diabetes Progression Prediction

### 数据集介绍

使用 Scikit-learn 内置的 Diabetes Dataset。

- 样本数量：442
- 特征数量：10
- 预测目标：基线测量一年后的疾病进展程度量化指标

主要特征包括：

`age`、`sex`、`bmi`、`bp`、`s1`、`s2`、`s3`、`s4`、`s5`、`s6`。

### 项目主要内容

**数据探索与可视化**

- 数据基本统计分析
- 目标变量分布分析
- 特征与目标变量的相关性分析
- 特征相关性热力图
- 方差膨胀因子（VIF）分析

**模型建立**

- Multiple Linear Regression
- Ridge Regression
- Random Forest Regression

**模型优化**

- 特征标准化
- Ridge 正则化
- 5-Fold Cross Validation
- GridSearchCV 超参数搜索
- 训练集与测试集表现比较

### 实验结果

数据按照 80% 训练集、20% 测试集进行划分，使用 `random_state=42` 保证划分可复现。

| Model | MSE | MAE | R² |
|---|---:|---:|---:|
| Multiple Linear Regression | 2900.17 | 42.79 | 0.4526 |
| Ridge Regression | 2875.77 | 42.86 | 0.4572 |
| Random Forest | 2945.29 | 44.06 | 0.4441 |
| Optimized Random Forest | **2781.01** | **42.79** | **0.4751** |

优化后的随机森林使用以下参数：

- `n_estimators = 200`
- `max_depth = 3`
- `min_samples_leaf = 2`

### 实验结论

在本次实验的数据划分下，经过超参数优化的随机森林模型取得了最高的测试集 R² 和最低的 MSE。

实验表明，模型复杂度更高并不一定意味着预测效果更好，合理的超参数选择和交叉验证对模型性能具有重要影响。

## 3. 项目二：California Housing Price Prediction

### 数据集介绍

使用 Scikit-learn 内置的 California Housing Dataset。

- 样本数量：20,640
- 特征数量：8
- 预测目标：加利福尼亚州不同街区的房屋价值中位数
- 目标变量单位：10万美元

主要特征包括：

`MedInc`、`HouseAge`、`AveRooms`、`AveBedrms`、`Population`、`AveOccup`、`Latitude`、`Longitude`。

### 项目主要内容

**数据探索与可视化**

- 数据基本统计分析
- 目标变量分布分析
- 特征与目标变量的相关性分析
- 特征相关性热力图
- 方差膨胀因子（VIF）分析

**模型建立**

- Multiple Linear Regression
- Ridge Regression
- Random Forest Regression

**模型优化**

- 特征标准化
- Ridge 正则化
- 随机森林超参数实验
- 5-Fold Cross Validation
- GridSearchCV 超参数搜索

重点研究以下参数：

- `n_estimators`
- `max_depth`
- `min_samples_leaf`

**特征重要性分析**

- Mean Decrease in Impurity (MDI)
- Permutation Importance
- 经纬度联合置换实验

**模型评价与误差分析**

- Mean Squared Error (MSE)
- Mean Absolute Error (MAE)
- R² Score
- Actual vs Predicted 可视化
- Residual Plot
- 不同预测房价区间的误差分析

### 实验结果

数据按照 80% 训练集、20% 测试集进行划分，使用 `random_state=42` 保证划分可复现。

| Model | MSE | MAE | R² |
|---|---:|---:|---:|
| Multiple Linear Regression | 0.5559 | 0.5332 | 0.5758 |
| Ridge Regression | 0.5559 | 0.5332 | 0.5758 |
| Random Forest (Baseline) | 0.2554 | 0.3275 | 0.8051 |
| Random Forest (Tuned) | **0.2532** | **0.3255** | **0.8068** |

交叉验证选出的随机森林参数：

- `n_estimators = 500`
- `max_depth = None`
- `min_samples_leaf = 2`

优化后的随机森林模型在测试集上取得 R² = 0.8068，MAE 约为 0.3255 个目标单位，即约 32,554 美元。

### 实验结论

在本次实验中，随机森林模型明显优于线性回归和 Ridge 回归，表明其能够更好地捕捉该数据集中的非线性关系。

特征重要性分析显示，`MedInc` 是最重要的预测特征，地理位置特征也对模型预测具有较大贡献。

残差分析显示，不同预测房价区间的误差存在差异，中高房价区间出现了更明显的误差波动。此外，数据集目标值存在上限截断，需要谨慎解释高房价区间的预测误差。

### 项目局限性

- 特征重要性不代表因果关系。
- 高度相关的特征可能影响特征重要性分析结果。
- 目标变量的上限截断限制了高房价区域的误差分析。
- 测试集曾参与早期模型比较，最终测试指标应结合这一点解释。

## 4. 使用的技术

- **Python**：主要开发语言
- **NumPy**：数值计算
- **Pandas**：数据处理与分析
- **Matplotlib**：数据可视化
- **Scikit-learn**：机器学习模型、交叉验证与超参数搜索
- **Statsmodels**：统计分析与 VIF 计算

## 5. 学习目标与后续计划

通过这些项目逐步掌握机器学习回归任务的完整流程，包括：

- 探索性数据分析（EDA）
- 线性回归与正则化方法
- 决策树与随机森林
- 特征相关性与多重共线性分析
- 模型评价与交叉验证
- 超参数优化
- 特征重要性与模型解释
- 残差分析与模型诊断

后续计划：

- 尝试 Gradient Boosting、XGBoost 等模型
- 学习更深入的数学计算与机器学习方法
- 探索 PyTorch 和神经网络模型
- 进一步研究模型泛化能力与模型解释方法
