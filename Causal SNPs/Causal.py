import pandas as pd
import numpy as np
from lightgbm import LGBMRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from tqdm import tqdm
from scipy.stats import norm

df_lgb = pd.read_csv()
df_xgb = pd.read_csv()
df_rf = pd.read_csv()

snp_intersection = set(df_lgb['SNP']) & set(df_xgb['SNP']) & set(df_rf['SNP'])

df_genotype = pd.read_csv()
df_pheno = pd.read_csv()

# 对齐样本
df_genotype = df_genotype.loc[df_pheno.index]

# 只保留交集SNP
X_all = df_genotype[list(snp_intersection)].copy()
Y = df_pheno.iloc[:, 0].astype(float)

# 标准化 Y
scaler_y = StandardScaler()
Y_std = scaler_y.fit_transform(Y.values.reshape(-1, 1)).ravel()

def estimate_causal_effect_dml_pca(Y_vec, D_vec, X_ctrl, n_pca=20, alpha=0.05, clip=3.0):
    n = len(Y_vec)

    if X_ctrl.shape[1] > n_pca:
        pca = PCA(n_components=n_pca)
        X_pca = pca.fit_transform(X_ctrl)
    else:
        X_pca = X_ctrl.values

    model_d = LGBMRegressor(n_estimators=100, reg_alpha=0.1, reg_lambda=0.1, verbose=-1)
    model_d.fit(X_pca, D_vec)
    d_hat = model_d.predict(X_pca)
    d_resid = D_vec.values - d_hat

    model_y = LGBMRegressor(n_estimators=100, reg_alpha=0.1, reg_lambda=0.1, verbose=-1)
    model_y.fit(X_pca, Y_vec)
    y_hat = model_y.predict(X_pca)
    y_resid = Y_vec - y_hat
    d_std = np.std(d_resid)
    y_std = np.std(y_resid)
    d_resid = np.clip(d_resid, -clip * d_std, clip * d_std)
    y_resid = np.clip(y_resid, -clip * y_std, clip * y_std)

    denom = np.sum(d_resid ** 2)
    if denom < 1e-8:
        return np.nan, np.nan, np.nan
    ate = np.sum(d_resid * y_resid) / denom

    # 置信区间计算
    sigma2 = np.sum((y_resid - d_resid * ate) ** 2) / (n - 1)
    se = np.sqrt(sigma2 / denom)
    z = norm.ppf(1 - alpha / 2)
    ci_lower = ate - z * se
    ci_upper = ate + z * se

    return ate, ci_lower, ci_upper


results = []
for snp in tqdm(X_all.columns, desc="Estimating DML ATE with PCA"):
    D = X_all[snp]
    X_ctrl = X_all.drop(columns=[snp])
    ate, ci_l, ci_u = estimate_causal_effect_dml_pca(Y_std, D, X_ctrl, n_pca=20)
    results.append({'SNP': snp, 'ATE': ate, 'CI_lower': ci_l, 'CI_upper': ci_u})

df_out = pd.DataFrame(results)
df_out.to_csv()