"""
端到端异常检测 Pipeline

该模块提供统一的训练和推理 Pipeline，确保：
1. 训练与推理阶段的数据变换完全一致
2. 类别特征编码处理未知类别
3. 超参自动选择
4. 完整的多模型评估
"""

import pandas as pd
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import StandardScaler, OneHotEncoder, RobustScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
from scipy import stats
from typing import Dict, List, Tuple, Optional, Any, Union
import warnings
import json
from dataclasses import dataclass, asdict


@dataclass
class AnomalyDetectionConfig:
    """异常检测模型配置类"""
    contamination: float = 0.02
    random_state: int = 42
    iso_n_estimators: int = 300
    iso_max_samples: Union[str, float] = 'auto'
    iso_max_features: float = 1.0
    lof_n_neighbors: int = 35
    lof_metric: str = 'minkowski'
    lof_algorithm: str = 'auto'
    zscore_threshold: float = 3.5
    
    def to_dict(self) -> Dict:
        return asdict(self)


# =============================================================================
# 特征工程 Transformers
# =============================================================================

class DataCleaner(BaseEstimator, TransformerMixin):
    """数据清洗"""
    
    def __init__(self, id_column='tx_id', amount_column='amount', min_amount=-1000):
        self.id_column = id_column
        self.amount_column = amount_column
        self.min_amount = min_amount
    
    def fit(self, X, y=None):
        return self
    
    def transform(self, X):
        X = X.copy()
        X = X.drop_duplicates(subset=[self.id_column])
        X = X[X[self.amount_column] > self.min_amount]
        return X


class DateTimeFeatureExtractor(BaseEstimator, TransformerMixin):
    """从日期特征中提取时间相关特征"""
    
    def __init__(self, date_column='date'):
        self.date_column = date_column
    
    def fit(self, X, y=None):
        return self
    
    def transform(self, X):
        X = X.copy()
        if self.date_column in X.columns:
            X['dayofweek'] = X[self.date_column].dt.dayofweek
            X['month'] = X[self.date_column].dt.month
            X['day'] = X[self.date_column].dt.day
            X['is_weekend'] = (X['dayofweek'] >= 5).astype(int)
        return X


class RollingStatisticsExtractor(BaseEstimator, TransformerMixin):
    """计算滚动统计特征（按客户分组）"""
    
    def __init__(self, group_column='customer_id', target_column='amount',
                 windows=[7, 14, 30], min_periods=1):
        self.group_column = group_column
        self.target_column = target_column
        self.windows = windows
        self.min_periods = min_periods
    
    def fit(self, X, y=None):
        return self
    
    def transform(self, X):
        X = X.copy()
        X = X.sort_values([self.group_column, 'date'])
        
        for window in self.windows:
            # 滚动均值
            X[f'roll_mean_{window}'] = X.groupby(self.group_column)[self.target_column].transform(
                lambda s: s.rolling(window, min_periods=self.min_periods).mean()
            )
            # 滚动标准差
            X[f'roll_std_{window}'] = X.groupby(self.group_column)[self.target_column].transform(
                lambda s: s.rolling(window, min_periods=self.min_periods).std()
            ).fillna(0.0)
            # Z-score
            X[f'zscore_{window}'] = (X[self.target_column] - X[f'roll_mean_{window}']) / \
                                    X[f'roll_std_{window}'].replace(0, 1e-9)
            # 滚动最大值和最小值
            X[f'roll_max_{window}'] = X.groupby(self.group_column)[self.target_column].transform(
                lambda s: s.rolling(window, min_periods=self.min_periods).max()
            )
            X[f'roll_min_{window}'] = X.groupby(self.group_column)[self.target_column].transform(
                lambda s: s.rolling(window, min_periods=self.min_periods).min()
            )
            # 与滚动均值的比率
            X[f'amount_to_mean_ratio_{window}'] = X[self.target_column] / X[f'roll_mean_{window}'].replace(0, 1e-9)
        
        return X


class CustomerBehaviorExtractor(BaseEstimator, TransformerMixin):
    """提取客户行为统计特征"""
    
    def __init__(self, group_column='customer_id', target_column='amount'):
        self.group_column = group_column
        self.target_column = target_column
        self.customer_stats_ = None
    
    def fit(self, X, y=None):
        self.customer_stats_ = X.groupby(self.group_column)[self.target_column].agg([
            'mean', 'std', 'median', 'count'
        ]).rename(columns={
            'mean': 'cust_hist_mean',
            'std': 'cust_hist_std',
            'median': 'cust_hist_median',
            'count': 'cust_tx_count'
        })
        self.customer_stats_['cust_hist_std'] = self.customer_stats_['cust_hist_std'].fillna(0)
        return self
    
    def transform(self, X):
        X = X.copy()
        X = X.merge(self.customer_stats_, left_on=self.group_column, right_index=True, how='left')
        # 对于新客户，使用全局统计填充
        global_mean = self.customer_stats_['cust_hist_mean'].mean()
        global_std = self.customer_stats_['cust_hist_std'].mean()
        X['cust_hist_mean'] = X['cust_hist_mean'].fillna(global_mean)
        X['cust_hist_std'] = X['cust_hist_std'].fillna(global_std)
        X['cust_hist_median'] = X['cust_hist_median'].fillna(global_mean)
        X['cust_tx_count'] = X['cust_tx_count'].fillna(0)
        
        X['amount_vs_cust_mean'] = (X[self.target_column] - X['cust_hist_mean']) / \
                                    X['cust_hist_std'].replace(0, 1e-9)
        return X


class CategoryStatsExtractor(BaseEstimator, TransformerMixin):
    """提取类别统计特征"""
    
    def __init__(self, cat_column='category', target_column='amount'):
        self.cat_column = cat_column
        self.target_column = target_column
        self.category_stats_ = None
    
    def fit(self, X, y=None):
        self.category_stats_ = X.groupby(self.cat_column)[self.target_column].agg([
            'mean', 'std'
        ]).rename(columns={
            'mean': 'cat_mean',
            'std': 'cat_std'
        })
        self.category_stats_['cat_std'] = self.category_stats_['cat_std'].fillna(0)
        return self
    
    def transform(self, X):
        X = X.copy()
        X = X.merge(self.category_stats_, left_on=self.cat_column, right_index=True, how='left')
        # 对于未知类别，使用全局统计填充
        global_mean = self.category_stats_['cat_mean'].mean()
        global_std = self.category_stats_['cat_std'].mean()
        X['cat_mean'] = X['cat_mean'].fillna(global_mean)
        X['cat_std'] = X['cat_std'].fillna(global_std)
        
        X['amount_vs_cat_mean'] = (X[self.target_column] - X['cat_mean']) / \
                                   X['cat_std'].replace(0, 1e-9)
        return X


# =============================================================================
# 端到端 Pipeline
# =============================================================================

class AnomalyDetectionPipeline(BaseEstimator, TransformerMixin):
    """
    端到端异常检测 Pipeline
    
    整合数据预处理、特征工程、标准化、模型训练和推理的统一对象
    """
    
    def __init__(self, 
                 config: Optional[AnomalyDetectionConfig] = None,
                 numeric_features: Optional[List[str]] = None,
                 categorical_features: Optional[List[str]] = None,
                 auto_tune: bool = False):
        """
        Args:
            config: 模型配置
            numeric_features: 数值特征列表
            categorical_features: 类别特征列表
            auto_tune: 是否自动调参
        """
        self.config = config or AnomalyDetectionConfig()
        self.numeric_features = numeric_features
        self.categorical_features = categorical_features or ['category']
        self.auto_tune = auto_tune
        
        # Pipeline组件
        self.preprocessing_pipeline_ = None
        self.feature_scaler_ = None
        self.category_encoder_ = None
        self.iso_model_ = None
        self.lof_model_ = None
        self.is_fitted_ = False
        
        # 评估结果
        self.evaluation_results_ = {}
        self.best_params_ = None
        
    def _build_preprocessing_pipeline(self) -> Pipeline:
        """构建预处理Pipeline"""
        return Pipeline(steps=[
            ('cleaner', DataCleaner(id_column='tx_id', amount_column='amount', min_amount=-1000)),
            ('datetime_extractor', DateTimeFeatureExtractor(date_column='date')),
            ('rolling_stats', RollingStatisticsExtractor(
                group_column='customer_id',
                target_column='amount',
                windows=[7, 14, 30],
                min_periods=1
            )),
            ('customer_behavior', CustomerBehaviorExtractor(
                group_column='customer_id',
                target_column='amount'
            )),
            ('category_stats', CategoryStatsExtractor(
                cat_column='category',
                target_column='amount'
            ))
        ])
    
    def _get_default_numeric_features(self) -> List[str]:
        """获取默认数值特征列表"""
        return [
            'amount', 'dayofweek', 'month', 'day', 'is_weekend',
            'roll_mean_7', 'roll_std_7', 'zscore_7', 'roll_max_7', 'roll_min_7', 'amount_to_mean_ratio_7',
            'roll_mean_14', 'roll_std_14', 'zscore_14', 'roll_max_14', 'roll_min_14', 'amount_to_mean_ratio_14',
            'roll_mean_30', 'roll_std_30', 'zscore_30', 'roll_max_30', 'roll_min_30', 'amount_to_mean_ratio_30',
            'cust_hist_mean', 'cust_hist_std', 'cust_hist_median', 'cust_tx_count', 'amount_vs_cust_mean',
            'cat_mean', 'cat_std', 'amount_vs_cat_mean'
        ]
    
    def _build_feature_scaler(self, X: pd.DataFrame) -> ColumnTransformer:
        """构建特征标准化器（包含类别特征编码）"""
        # 确定数值特征
        if self.numeric_features is None:
            numeric_features = [col for col in self._get_default_numeric_features() if col in X.columns]
        else:
            numeric_features = [col for col in self.numeric_features if col in X.columns]
        
        self.numeric_features_ = numeric_features
        
        # 数值特征标准化
        numeric_transformer = Pipeline(steps=[
            ('scaler', RobustScaler())
        ])
        
        transformers = [('num', numeric_transformer, numeric_features)]
        
        # 类别特征编码
        if self.categorical_features:
            available_cat_features = [col for col in self.categorical_features if col in X.columns]
            if available_cat_features:
                self.categorical_features_ = available_cat_features
                categorical_transformer = Pipeline(steps=[
                    ('onehot', OneHotEncoder(
                        handle_unknown='ignore',  # 关键：处理未知类别
                        sparse_output=False,
                        drop='first'  # 避免共线性
                    ))
                ])
                transformers.append(('cat', categorical_transformer, available_cat_features))
        
        return ColumnTransformer(transformers=transformers, remainder='drop')
    
    def fit(self, X: pd.DataFrame, y=None):
        """
        训练端到端Pipeline
        
        Args:
            X: 原始输入数据
            y: 不使用，保持接口一致性
        """
        print("[INFO] 开始训练端到端异常检测Pipeline...")
        
        # 步骤1: 预处理（特征工程）
        print("[INFO] 步骤1: 执行特征工程...")
        self.preprocessing_pipeline_ = self._build_preprocessing_pipeline()
        X_processed = self.preprocessing_pipeline_.fit_transform(X)
        print(f"[INFO] 特征工程完成，生成 {len(X_processed.columns)} 个特征")
        
        # 步骤2: 超参调优（如果启用）
        if self.auto_tune:
            print("[INFO] 步骤2: 执行超参调优...")
            self._hyperparameter_tuning(X_processed)
        
        # 步骤3: 构建特征标准化器
        print("[INFO] 步骤3: 构建特征标准化器...")
        self.feature_scaler_ = self._build_feature_scaler(X_processed)
        X_scaled = self.feature_scaler_.fit_transform(X_processed)
        print(f"[INFO] 标准化后特征维度: {X_scaled.shape[1]}")
        
        # 步骤4: 训练异常检测模型
        print("[INFO] 步骤4: 训练异常检测模型...")
        self._train_models(X_scaled)
        
        # 步骤5: 评估模型
        print("[INFO] 步骤5: 评估模型性能...")
        self._evaluate_models(X_scaled)
        
        self.is_fitted_ = True
        print("[INFO] Pipeline训练完成!")
        return self
    
    def transform(self, X: pd.DataFrame) -> np.ndarray:
        """转换数据（用于sklearn兼容）"""
        if not self.is_fitted_:
            raise ValueError("Pipeline not fitted. Call fit() first.")
        
        X_processed = self.preprocessing_pipeline_.transform(X)
        X_scaled = self.feature_scaler_.transform(X_processed)
        return X_scaled
    
    def predict(self, X: pd.DataFrame) -> Dict[str, Any]:
        """
        对新样本进行异常检测预测
        
        Args:
            X: 原始输入数据
            
        Returns:
            包含预测结果的字典
        """
        if not self.is_fitted_:
            raise ValueError("Pipeline not fitted. Call fit() first.")
        
        # 应用完整的预处理流程
        X_scaled = self.transform(X)
        
        # 各模型预测
        results = self._compute_predictions(X_scaled)
        
        return results
    
    def fit_predict(self, X: pd.DataFrame) -> Dict[str, Any]:
        """训练并预测"""
        self.fit(X)
        return self.predict(X)
    
    def _train_models(self, X_scaled: np.ndarray):
        """训练异常检测模型"""
        config = self.config
        
        # Isolation Forest
        self.iso_model_ = IsolationForest(
            n_estimators=config.iso_n_estimators,
            contamination=config.contamination,
            random_state=config.random_state,
            max_samples=config.iso_max_samples,
            max_features=config.iso_max_features,
            n_jobs=-1
        )
        self.iso_model_.fit(X_scaled)
        
        # Local Outlier Factor (novelty mode)
        self.lof_model_ = LocalOutlierFactor(
            n_neighbors=config.lof_n_neighbors,
            contamination=config.contamination,
            metric=config.lof_metric,
            algorithm=config.lof_algorithm,
            novelty=True,
            n_jobs=-1
        )
        self.lof_model_.fit(X_scaled)
    
    def _compute_predictions(self, X_scaled: np.ndarray) -> Dict[str, Any]:
        """计算各模型预测结果"""
        # Isolation Forest
        iso_labels = self.iso_model_.predict(X_scaled)
        iso_scores = -self.iso_model_.decision_function(X_scaled)
        
        # LOF
        lof_labels = self.lof_model_.predict(X_scaled)
        lof_scores = -self.lof_model_.decision_function(X_scaled)
        
        # Z-score based on scaled features
        zscore_scores = np.mean(np.abs(X_scaled), axis=1)
        zscore_labels = (zscore_scores >= self.config.zscore_threshold).astype(int) * 2 - 1
        
        # 投票
        iso_binary = (iso_labels == -1).astype(int)
        lof_binary = (lof_labels == -1).astype(int)
        zscore_binary = (zscore_labels == -1).astype(int)
        votes = iso_binary + lof_binary + zscore_binary
        
        # 聚合严重性分数（使用sigmoid映射）
        iso_norm = 1 / (1 + np.exp(-(iso_scores - np.median(iso_scores)) / (np.std(iso_scores) + 1e-9)))
        lof_norm = 1 / (1 + np.exp(-(lof_scores - np.median(lof_scores)) / (np.std(lof_scores) + 1e-9)))
        zscore_norm = 1 / (1 + np.exp(-(zscore_scores - np.median(zscore_scores)) / (np.std(zscore_scores) + 1e-9)))
        
        severity = 0.4 * iso_norm + 0.4 * lof_norm + 0.2 * zscore_norm
        
        return {
            'iso_label': iso_labels,
            'lof_label': lof_labels,
            'zscore_label': zscore_labels,
            'iso_score': iso_scores,
            'lof_score': lof_scores,
            'zscore_score': zscore_scores,
            'votes': votes,
            'severity': severity,
            'is_anomaly': votes >= 2
        }
    
    def _hyperparameter_tuning(self, X_processed: pd.DataFrame):
        """
        基于无监督评估指标的超参调优
        
        搜索策略：
        1. 尝试不同的 contamination 值
        2. 评估 Silhouette Score 和分布一致性
        3. 选择最优参数组合
        """
        print("[INFO] 开始超参调优...")
        
        # 构建临时标准化器
        temp_scaler = self._build_feature_scaler(X_processed)
        X_scaled = temp_scaler.fit_transform(X_processed)
        
        # 参数搜索空间
        contamination_values = [0.01, 0.02, 0.05, 0.1]
        iso_n_estimators_values = [100, 300]
        lof_n_neighbors_values = [20, 35, 50]
        
        best_score = -np.inf
        best_params = None
        results = []
        
        for contamination in contamination_values:
            for iso_n_estimators in iso_n_estimators_values:
                for lof_n_neighbors in lof_n_neighbors_values:
                    config = AnomalyDetectionConfig(
                        contamination=contamination,
                        iso_n_estimators=iso_n_estimators,
                        lof_n_neighbors=lof_n_neighbors,
                        random_state=self.config.random_state
                    )
                    
                    # 临时训练模型
                    iso = IsolationForest(
                        n_estimators=config.iso_n_estimators,
                        contamination=config.contamination,
                        random_state=config.random_state,
                        n_jobs=-1
                    )
                    iso.fit(X_scaled)
                    labels = iso.predict(X_scaled)
                    scores = -iso.decision_function(X_scaled)
                    
                    # 评估
                    eval_result = self._evaluate_single_model(X_scaled, labels, scores)
                    
                    # 综合评分（越高越好）
                    composite_score = (
                        eval_result['silhouette_score'] * 0.3 +
                        eval_result['distribution_consistency']['separation'] * 0.3 +
                        (1 - eval_result['davies_bouldin_score'] / 10) * 0.2 +
                        eval_result['calinski_harabasz_score'] / 10000 * 0.2
                    )
                    
                    result = {
                        'contamination': contamination,
                        'iso_n_estimators': iso_n_estimators,
                        'lof_n_neighbors': lof_n_neighbors,
                        'composite_score': composite_score,
                        **eval_result
                    }
                    results.append(result)
                    
                    if composite_score > best_score:
                        best_score = composite_score
                        best_params = {
                            'contamination': contamination,
                            'iso_n_estimators': iso_n_estimators,
                            'lof_n_neighbors': lof_n_neighbors
                        }
        
        # 更新配置
        if best_params:
            print(f"[INFO] 最优参数: {best_params}, 综合评分: {best_score:.4f}")
            self.config.contamination = best_params['contamination']
            self.config.iso_n_estimators = best_params['iso_n_estimators']
            self.config.lof_n_neighbors = best_params['lof_n_neighbors']
            self.best_params_ = best_params
            self.tuning_results_ = results
    
    def _evaluate_single_model(self, X: np.ndarray, labels: np.ndarray, 
                               scores: np.ndarray) -> Dict[str, Any]:
        """评估单个模型"""
        result = {
            'silhouette_score': 0.0,
            'calinski_harabasz_score': 0.0,
            'davies_bouldin_score': 0.0,
            'distribution_consistency': {},
            'threshold_analysis': {},
            'n_anomalies': int(np.sum(labels == -1)),
            'anomaly_ratio': float(np.mean(labels == -1))
        }
        
        try:
            if len(np.unique(labels)) > 1:
                result['silhouette_score'] = silhouette_score(X, labels)
                result['calinski_harabasz_score'] = calinski_harabasz_score(X, labels)
                result['davies_bouldin_score'] = davies_bouldin_score(X, labels)
        except Exception as e:
            warnings.warn(f"Evaluation error: {e}")
        
        # 分布一致性
        normal_scores = scores[labels == 1]
        anomaly_scores = scores[labels == -1]
        
        if len(anomaly_scores) > 0 and len(normal_scores) > 0:
            ks_stat, p_value = stats.ks_2samp(normal_scores, anomaly_scores)
            separation = (np.mean(anomaly_scores) - np.mean(normal_scores)) / (np.std(scores) + 1e-9)
            result['distribution_consistency'] = {
                'ks_statistic': float(ks_stat),
                'p_value': float(p_value),
                'separation': float(separation)
            }
        
        # 阈值分析
        result['threshold_analysis'] = {
            'p90': float(np.percentile(scores, 90)),
            'p95': float(np.percentile(scores, 95)),
            'p99': float(np.percentile(scores, 99))
        }
        
        return result
    
    def _evaluate_models(self, X_scaled: np.ndarray):
        """评估所有模型和聚合结果"""
        predictions = self._compute_predictions(X_scaled)
        
        # 评估各模型
        models_to_eval = [
            ('isolation_forest', predictions['iso_label'], predictions['iso_score']),
            ('lof', predictions['lof_label'], predictions['lof_score']),
            ('zscore', predictions['zscore_label'], predictions['zscore_score'])
        ]
        
        self.evaluation_results_ = {
            'individual_models': {},
            'ensemble': {},
            'config': self.config.to_dict()
        }
        
        for name, labels, scores in models_to_eval:
            self.evaluation_results_['individual_models'][name] = self._evaluate_single_model(
                X_scaled, labels, scores
            )
        
        # 评估聚合结果（基于投票）
        ensemble_labels = np.where(predictions['votes'] >= 2, -1, 1)
        self.evaluation_results_['ensemble'] = self._evaluate_single_model(
            X_scaled, ensemble_labels, predictions['severity']
        )
        
        # 添加投票分布
        vote_counts = pd.Series(predictions['votes']).value_counts().to_dict()
        self.evaluation_results_['vote_distribution'] = {int(k): int(v) for k, v in vote_counts.items()}
        
        # 打印评估摘要
        self._print_evaluation_summary()
    
    def _print_evaluation_summary(self):
        """打印评估摘要"""
        print("\n" + "=" * 60)
        print("模型评估报告")
        print("=" * 60)
        
        for model_name, metrics in self.evaluation_results_['individual_models'].items():
            print(f"\n【{model_name.upper()}】")
            print(f"  轮廓系数: {metrics['silhouette_score']:.4f}")
            print(f"  CH指数: {metrics['calinski_harabasz_score']:.2f}")
            print(f"  DB指数: {metrics['davies_bouldin_score']:.4f}")
            print(f"  异常数: {metrics['n_anomalies']:,} ({metrics['anomaly_ratio']:.2%})")
            if metrics['distribution_consistency']:
                dc = metrics['distribution_consistency']
                print(f"  分离度: {dc['separation']:.4f}")
        
        print(f"\n【ENSEMBLE (投票>=2)】")
        ensemble = self.evaluation_results_['ensemble']
        print(f"  轮廓系数: {ensemble['silhouette_score']:.4f}")
        print(f"  CH指数: {ensemble['calinski_harabasz_score']:.2f}")
        print(f"  DB指数: {ensemble['davies_bouldin_score']:.4f}")
        print(f"  异常数: {ensemble['n_anomalies']:,} ({ensemble['anomaly_ratio']:.2%})")
        
        print(f"\n投票分布:")
        for votes, count in sorted(self.evaluation_results_['vote_distribution'].items()):
            print(f"  {votes} 票: {count:,}")
        
        if self.best_params_:
            print(f"\n最优参数:")
            for k, v in self.best_params_.items():
                print(f"  {k}: {v}")
        
        print("=" * 60)
    
    def get_evaluation_report(self) -> Dict[str, Any]:
        """获取评估报告"""
        return self.evaluation_results_
    
    def save(self, filepath: str):
        """保存Pipeline"""
        import pickle
        with open(filepath, 'wb') as f:
            pickle.dump({
                'pipeline': self,
                'config': self.config,
                'evaluation_results': self.evaluation_results_
            }, f)
        print(f"[INFO] Pipeline已保存至: {filepath}")
    
    @classmethod
    def load(cls, filepath: str):
        """加载Pipeline"""
        import pickle
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
        print(f"[INFO] Pipeline已从 {filepath} 加载")
        return data['pipeline']
