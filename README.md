# mathematical-computing
Python practice for mathematical computing, numerical methods, and machine learning.


# Diabetes Progression Prediction

## 1. 项目简介

本项目使用 Scikit-learn 提供的 Diabetes Dataset，建立机器学习回归模型，预测糖尿病患者的疾病进展程度。

项目主要探索不同回归模型在同一数据集上的预测表现，并通过交叉验证和超参数搜索优化模型。

**项目类型：** 机器学习回归任务

**开发语言：** Python

**主要工具：** NumPy、Pandas、Matplotlib、Scikit-learn

## 2. 数据集介绍

使用 Scikit-learn 内置的 Diabetes Dataset。

- 样本数量：442
- 特征数量：10
- 预测目标：基线测量一年后的疾病进展程度量化指标

主要特征包括：

`age`、`sex`、`bmi`、`bp`、`s1`、`s2`、`s3`、`s4`、`s5`、`s6`。

## 3. 项目主要内容

### 数据探索与可视化

- 数据基本统计分析
- 目标变量分布分析
- 特征与目标变量的相关性分析
- 特征相关性热力图
- 方差膨胀因子（VIF）分析

### 模型建立

尝试了以下回归模型：

- Multiple Linear Regression
- Ridge Regression
- Random Forest Regression

### 模型优化

- 特征标准化
- Ridge 正则化
- 5-Fold Cross Validation
- GridSearchCV 超参数搜索
- 训练集与测试集表现比较

### 模型评价

使用以下指标评价预测效果：

- Mean Squared Error (MSE)
- Mean Absolute Error (MAE)
- R² Score

## 4. 实验结果

数据按照 80% 训练集、20% 测试集进行划分，使用 `random_state=42` 保证划分可复现。

| Model | MSE | MAE | R² |
|---|---:|---:|---:|
| Multiple Linear Regression | 2900.17 | 42.79 | 0.4526 |
| Ridge Regression | 2875.77 | 42.86 | 0.4572 |
| Random Forest | 2945.29 | 44.06 | 0.4441 |
| Optimized Random Forest | 2781.01 | 42.79 | 0.4751 |

优化后的随机森林使用以下参数：

- `n_estimators = 200`
- `max_depth = 3`
- `min_samples_leaf = 2`

其测试集 R² 达到 0.4751。

## 5. 实验结论

在本次实验的数据划分下，经过超参数优化的随机森林模型取得了最高的测试集 R² 和最低的 MSE。

实验表明，模型复杂度更高并不一定意味着预测效果更好，合理的超参数选择和交叉验证对模型性能具有重要影响。

## 6. 后续计划

- 尝试更多机器学习回归算法
- 进一步研究模型泛化能力
- 学习特征选择与模型解释方法
- 尝试 PyTorch 和神经网络模型

## 7. 环境要求

- Python
- NumPy
- Pandas
- Matplotlib
- Scikit-learn
- Statsmodels

本项目主要用于机器学习与数学计算学习，不用于临床诊断。
