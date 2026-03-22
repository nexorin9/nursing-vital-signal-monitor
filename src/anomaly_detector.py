"""
异常检测模块（轻量级ML）
使用 IsolationForest 和 z-score 检测时序异常点，作为规则引擎的补充
"""

import numpy as np
import pandas as pd
from typing import Optional, Dict, List, Tuple, Any
import logging

from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)


class AnomalyDetector:
    """异常检测器 - 使用 IsolationForest 和 z-score 检测异常"""

    # 生命体征指标列表
    VITAL_SIGNS = ['temperature', 'pulse', 'respiration', 'bp_sys', 'bp_dia']

    # Z-score 阈值配置
    ZSCORE_THRESHOLD = 3.0  # 大于3个标准差视为异常

    # IsolationForest 参数
    IF_CONTAMINATION = 0.1  # 预期异常比例
    IF_RANDOM_STATE = 42

    def __init__(self, contamination: float = IF_CONTAMINATION):
        """
        初始化异常检测器

        Args:
            contamination: IsolationForest 污染参数，预期异常比例
        """
        self.contamination = contamination
        self.isolation_forest: Optional[IsolationForest] = None
        self.scaler: Optional[StandardScaler] = None
        self.feature_columns: List[str] = []
        self.is_fitted = False
        self.feature_means: Dict[str, float] = {}
        self.feature_stds: Dict[str, float] = {}

    def fit(self, df: pd.DataFrame) -> 'AnomalyDetector':
        """
        使用患者数据训练异常检测模型

        Args:
            df: 包含生命体征数据的 DataFrame，应包含 VITAL_SIGNS 中的列

        Returns:
            self
        """
        # 提取特征列
        self.feature_columns = [col for col in self.VITAL_SIGNS if col in df.columns]
        if not self.feature_columns:
            logger.error("数据中未找到任何生命体征指标列")
            return self

        # 准备训练数据（移除包含缺失值的行）
        train_data = df[self.feature_columns].dropna()
        if len(train_data) < 10:
            logger.warning(f"有效数据点不足（{len(train_data)} < 10），无法训练 IsolationForest")
            self.is_fitted = False
            return self

        # 标准化数据
        self.scaler = StandardScaler()
        scaled_data = self.scaler.fit_transform(train_data)

        # 训练 IsolationForest
        self.isolation_forest = IsolationForest(
            contamination=self.contamination,
            random_state=self.IF_RANDOM_STATE,
            n_estimators=100,
            max_samples='auto'
        )
        self.isolation_forest.fit(scaled_data)

        # 计算并保存各特征的均值和标准差（用于 z-score 计算）
        for col in self.feature_columns:
            self.feature_means[col] = train_data[col].mean()
            self.feature_stds[col] = train_data[col].std()

        self.is_fitted = True
        logger.info(f"异常检测模型训练完成，使用 {len(train_data)} 条数据")

        return self

    def fit_predict(self, patient_data: pd.DataFrame) -> pd.DataFrame:
        """
        对患者数据进行异常检测（训练+预测）

        Args:
            patient_data: 单个患者的时序 DataFrame

        Returns:
            包含异常检测结果的 DataFrame，新增列：
            - is_anomaly_if: IsolationForest 判定结果（-1为异常，1为正常）
            - anomaly_score_if: IsolationForest 异常分数（越低越异常）
            - zscore_*: 各指标的 z-score
            - is_anomaly_zscore_*: 各指标 z-score 异常标记
            - combined_anomaly_score: 综合异常分数
            - is_combined_anomaly: 综合异常标记
        """
        df = patient_data.copy()

        # 确保有必要的列
        if not self.feature_columns:
            self.feature_columns = [col for col in self.VITAL_SIGNS if col in df.columns]

        if not self.feature_columns:
            logger.error("数据中未找到生命体征指标列")
            return df

        # 如果模型未训练，先用全部数据训练
        if not self.is_fitted:
            all_data = patient_data.copy()
            self.fit(all_data)

        # 检查模型是否训练成功
        if not self.is_fitted:
            logger.warning("模型训练失败（数据不足），无法进行 IsolationForest 异常检测")
            # 仍然计算 z-score
            for col in self.feature_columns:
                mean_val = patient_data[col].mean() if col in patient_data.columns else 0
                std_val = patient_data[col].std() if col in patient_data.columns else 1
                if std_val > 0:
                    df[f'zscore_{col}'] = (patient_data[col] - mean_val) / std_val
                    df[f'is_anomaly_zscore_{col}'] = np.abs(df[f'zscore_{col}']) > self.ZSCORE_THRESHOLD
            return df

        # 初始化结果列
        df['is_anomaly_if'] = 0
        df['anomaly_score_if'] = 0.0
        df['combined_anomaly_score'] = 0.0
        df['is_combined_anomaly'] = False

        # 初始化 z-score 相关列
        for col in self.feature_columns:
            df[f'zscore_{col}'] = np.nan
            df[f'is_anomaly_zscore_{col}'] = False

        # 准备特征数据
        valid_mask = df[self.feature_columns].notna().all(axis=1)
        valid_indices = df[valid_mask].index

        if len(valid_indices) == 0:
            logger.warning("没有有效的完整数据点进行异常检测")
            return df

        # Type narrowing: after this point, mypy knows is_fitted is True but
        # it doesn't know the Optional types are not None. Use assert.
        assert self.scaler is not None and self.isolation_forest is not None

        # IsolationForest 预测
        X = df.loc[valid_indices, self.feature_columns].values
        X_scaled = self.scaler.transform(X)

        # 获取异常判定和分数
        predictions = self.isolation_forest.predict(X_scaled)
        scores = self.isolation_forest.score_samples(X_scaled)

        df.loc[valid_indices, 'is_anomaly_if'] = predictions
        df.loc[valid_indices, 'anomaly_score_if'] = scores

        # 计算各指标的 z-score
        for col in self.feature_columns:
            if col in self.feature_means and self.feature_stds[col] > 0:
                mean_val = self.feature_means[col]
                std_val = self.feature_stds[col]
                z_scores = (df.loc[valid_indices, col].values - mean_val) / std_val
                df.loc[valid_indices, f'zscore_{col}'] = z_scores
                df.loc[valid_indices, f'is_anomaly_zscore_{col}'] = np.abs(z_scores) > self.ZSCORE_THRESHOLD

        # 计算综合异常评分
        df.loc[valid_indices, 'combined_anomaly_score'] = df.loc[valid_indices].apply(
            self._compute_combined_score, axis=1
        )

        # 设定综合异常阈值（分数低于 -0.5 或任一 z-score 异常）
        threshold = -0.5 * self.ZSCORE_THRESHOLD
        zscore_anomaly_cols = [col for col in df.columns if col.startswith('is_anomaly_zscore_')]
        df['is_combined_anomaly'] = (
            (df['anomaly_score_if'] < threshold) |
            df[zscore_anomaly_cols].any(axis=1)
        )

        # 统计异常情况
        anomaly_count_if = (df['is_anomaly_if'] == -1).sum()
        anomaly_count_combined = df['is_combined_anomaly'].sum()
        logger.info(
            f"IterationForest 检测到 {anomaly_count_if} 个异常点，"
            f"综合判定 {anomaly_count_combined} 个异常点"
        )

        return df

    def _compute_combined_score(self, row: pd.Series) -> float:
        """
        计算单行数据的综合异常分数

        综合分数 = IsolationForest 分数 + z-score 加权分数

        Args:
            row: 包含 anomaly_score_if 和 zscore_* 列的数据行

        Returns:
            综合异常分数（越低越异常）
        """
        # IsolationForest 分数已经是负值（越低越异常）
        if_score = row.get('anomaly_score_if', 0.0)

        # Z-score 加权分数（绝对值越大越异常）
        zscore_cols = [col for col in self.VITAL_SIGNS if f'zscore_{col}' in row.index]
        zscore_sum = 0.0
        for col in zscore_cols:
            zscore_val = row.get(f'zscore_{col}', 0.0)
            if pd.notna(zscore_val):
                zscore_sum += abs(zscore_val)

        # 综合分数：IF分数 - zscore总和（IF分数越低越异常，zscore绝对值越大越异常）
        combined = if_score - (zscore_sum / len(zscore_cols) if zscore_cols else 0)

        return round(combined, 4)

    def compute_zscore(self, series: pd.Series) -> pd.Series:
        """
        计算单指标 series 的 z-score

        Args:
            series: 数值型 Series

        Returns:
            z-score Series
        """
        mean_val = series.mean()
        std_val = series.std()

        if std_val == 0 or pd.isna(std_val):
            logger.warning("标准差为0或NaN，无法计算 z-score")
            return pd.Series([np.nan] * len(series), index=series.index)

        z_scores = (series - mean_val) / std_val
        return z_scores

    def combined_anomaly_score(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        计算多指标综合异常评分

        Args:
            df: 包含生命体征数据的 DataFrame

        Returns:
            包含综合异常评分的 DataFrame
        """
        result_df = df.copy()

        # 计算各指标的 z-score
        for col in self.VITAL_SIGNS:
            if col in df.columns:
                result_df[f'zscore_{col}'] = self.compute_zscore(df[col])
                result_df[f'is_anomaly_zscore_{col}'] = (
                    np.abs(result_df[f'zscore_{col}']) > self.ZSCORE_THRESHOLD
                )

        # 如果已训练过，使用 IsolationForest 分数
        if self.is_fitted and 'anomaly_score_if' in df.columns:
            result_df['combined_anomaly_score'] = result_df.apply(
                self._compute_combined_score, axis=1
            )
        else:
            # 仅使用 z-score 计算综合分数
            zscore_cols = [col for col in result_df.columns if col.startswith('zscore_')]
            result_df['combined_anomaly_score'] = result_df[zscore_cols].abs().mean(axis=1)

        return result_df

    def get_anomaly_summary(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        获取异常检测摘要

        Args:
            df: 包含异常检测结果的 DataFrame

        Returns:
            异常检测摘要字典
        """
        summary: Dict[str, Any] = {
            'total_records': len(df),
            'isolation_forest_anomalies': 0,
            'zscore_anomalies_by_indicator': {},
            'combined_anomalies': 0,
            'anomaly_rate': 0.0,
        }

        if 'is_anomaly_if' in df.columns:
            summary['isolation_forest_anomalies'] = int((df['is_anomaly_if'] == -1).sum())

        for col in self.VITAL_SIGNS:
            zscore_col = f'is_anomaly_zscore_{col}'
            if zscore_col in df.columns:
                count = int(df[zscore_col].sum())
                summary['zscore_anomalies_by_indicator'][col] = count

        if 'is_combined_anomaly' in df.columns:
            summary['combined_anomalies'] = int(df['is_combined_anomaly'].sum())
            summary['anomaly_rate'] = round(
                summary['combined_anomalies'] / len(df) * 100, 2
            ) if len(df) > 0 else 0.0

        return summary

    def get_anomaly_patients(
        self,
        patient_data_dict: Dict[str, pd.DataFrame],
        min_anomaly_rate: float = 0.1
    ) -> List[Tuple[str, int, float]]:
        """
        从多个患者数据中找出异常患者

        Args:
            patient_data_dict: 患者ID -> 时序 DataFrame 的字典
            min_anomaly_rate: 最小异常率阈值（异常记录数/总记录数）

        Returns:
            异常患者列表 [(patient_id, anomaly_count, anomaly_rate), ...]
        """
        anomaly_patients = []

        for patient_id, patient_df in patient_data_dict.items():
            if patient_df.empty:
                continue

            # 对患者数据进行异常检测
            result_df = self.fit_predict(patient_df)
            summary = self.get_anomaly_summary(result_df)

            anomaly_count = summary['combined_anomalies']
            anomaly_rate = summary['anomaly_rate'] / 100.0

            if anomaly_rate >= min_anomaly_rate:
                anomaly_patients.append((patient_id, anomaly_count, anomaly_rate))

        # 按异常率排序
        anomaly_patients.sort(key=lambda x: x[2], reverse=True)

        logger.info(f"发现 {len(anomaly_patients)} 个异常患者（异常率 >= {min_anomaly_rate*100}%）")
        return anomaly_patients
