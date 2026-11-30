from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted

class GroupImputer(TransformerMixin, BaseEstimator):

    def __init__(self, columns, group_by, strategy='median'):
        self.columns = columns
        self.group_by = group_by
        self.strategy = strategy

    def fit(self, X, y=None):

        self.group_stats_ = (
            X.groupby(self.group_by)[self.columns]
            .agg(self.strategy)
        )

        self.global_stats_ = X[self.columns].agg(self.strategy)

        return self

    def transform(self, X):

        check_is_fitted(self, ['group_stats_', 'global_stats_'])

        X = X.copy()

        for col in self.columns:
            group_values = X[self.group_by].map(
                self.group_stats_[col]
            )

            X[col] = X[col].fillna(group_values)
            X[col] = X[col].fillna(self.global_stats_[col])

        return X