import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from scipy.stats import pearsonr

geno_df = pd.read_csv(r"file_path", sep=',')
pheno_df = pd.read_csv(r"file_path", sep=',')

merged_df = pd.merge(pheno_df, geno_df, on='Taxa')
y = merged_df['PH'].values
X = merged_df.drop(columns=['Taxa', 'PH']).values
feature_names = merged_df.drop(columns=['Taxa', 'PH']).columns.tolist()

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

rf_model = RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)
rf_model.fit(X_train, y_train)

y_pred_test = rf_model.predict(X_test)
mse = mean_squared_error(y_test, y_pred_test)
mae = mean_absolute_error(y_test, y_pred_test)
r2 = r2_score(y_test, y_pred_test)
pearson_corr, pval = pearsonr(y_test, y_pred_test)
print(f"测试集 MSE: {mse:.4f}, R²: {r2:.4f}, Pearson r: {pearson_corr:.4f}, p-value: {pval:.2e}, MAE：{mae:.4f}")

result_df = pd.DataFrame({
    'dataset': 'test',
    'actual': y_test,
    'predicted': y_pred_test,
    'residual': y_test - y_pred_test
})

output_path = r"output_path"
result_df.to_csv(output_path, index=False)

print(f"预测结果已保存至：{output_path}")