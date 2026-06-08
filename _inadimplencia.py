import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import roc_auc_score, f1_score, classification_report
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from imblearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE
import xgboost as xgb

# ── 1. CARREGAMENTO ────────────────────────────────────────────────────────────
df = pd.read_csv('default_of_credit_card_clients.csv', sep=';')
df = df.rename(columns={'default payment next month': 'TARGET'})

# ── 2. PRÉ-PROCESSAMENTO ──────────────────────────────────────────────────────
CAT_COLS = ['SEX', 'EDUCATION', 'MARRIAGE']
encoders = {}
for col in CAT_COLS:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col].astype(str))
    encoders[col] = le

pay_cols      = ['PAY_0','PAY_2','PAY_3','PAY_4','PAY_5','PAY_6']
bill_cols     = ['BILL_AMT1','BILL_AMT2','BILL_AMT3','BILL_AMT4','BILL_AMT5','BILL_AMT6']
pay_amt_cols  = ['PAY_AMT1','PAY_AMT2','PAY_AMT3','PAY_AMT4','PAY_AMT5','PAY_AMT6']

df['MAX_ATRASO']       = df[pay_cols].max(axis=1)
df['MESES_ATRASO']     = (df[pay_cols] > 0).sum(axis=1)
df['UTILIZACAO_MEDIA'] = df[bill_cols].mean(axis=1) / (df['LIMIT_BAL'] + 1)
df['RAZAO_PAGAMENTO']  = df[pay_amt_cols].mean(axis=1) / (df[bill_cols].mean(axis=1).abs() + 1)

FEATURE_COLS = [c for c in df.columns if c not in ['ID', 'TARGET']]
X = df[FEATURE_COLS]
y = df['TARGET']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ── 3. TREINAMENTO E SELEÇÃO DO MELHOR MODELO ─────────────────────────────────
def make_pipeline(clf):
    return Pipeline([('smote', SMOTE(random_state=42)), ('clf', clf)])

candidates = {
    'Logistic Regression': make_pipeline(
        Pipeline([('scaler', StandardScaler()),
                  ('lr', LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42))])
    ),
    'Random Forest': make_pipeline(
        RandomForestClassifier(n_estimators=200, class_weight='balanced', random_state=42, n_jobs=-1)
    ),
    'Gradient Boosting': make_pipeline(
        GradientBoostingClassifier(n_estimators=200, learning_rate=0.05, max_depth=4, random_state=42)
    ),
    'XGBoost': make_pipeline(
        xgb.XGBClassifier(n_estimators=200, learning_rate=0.05, max_depth=5,
                          eval_metric='auc', verbosity=0, random_state=42)
    ),
}

results = {}
for name, model in candidates.items():
    model.fit(X_train, y_train)
    proba = model.predict_proba(X_test)[:, 1]
    pred  = model.predict(X_test)
    results[name] = {
        'model':   model,
        'AUC-ROC': roc_auc_score(y_test, proba),
        'F1':      f1_score(y_test, pred),
    }
    print(f"{name}: AUC={results[name]['AUC-ROC']:.4f}  F1={results[name]['F1']:.4f}")

best_name  = max(results, key=lambda k: results[k]['AUC-ROC'])
best_model = results[best_name]['model']
print(f"\nMelhor modelo: {best_name} (AUC={results[best_name]['AUC-ROC']:.4f})")

y_pred  = best_model.predict(X_test)
y_proba = best_model.predict_proba(X_test)[:, 1]
print(classification_report(y_test, y_pred, target_names=['Adimplente', 'Inadimplente']))

# ── 4. DISTRIBUIÇÃO DE PROBABILIDADE ──────────────────────────────────────────
scores = best_model.predict_proba(X_test)[:, 1]
print("Distribuição de scores no conjunto de teste:")
print(pd.Series(scores).describe().round(4))

# Histograma por classe
for label, mask in [('Adimplentes', y_test == 0), ('Inadimplentes', y_test == 1)]:
    hist, edges = np.histogram(scores[mask], bins=10, range=(0, 1))
    print(f"\n{label}:")
    for i, count in enumerate(hist):
        print(f"  {edges[i]:.1f}-{edges[i+1]:.1f}: {'█' * (count // 20)} ({count})")

# ── 5. MÓDULO DE INFERÊNCIA ───────────────────────────────────────────────────
def predict_risk(client: dict) -> dict:
    """
    Recebe um dict com os dados brutos do cliente (mesmas colunas do CSV,
    sem ID e TARGET) e retorna o score de risco e a probabilidade de default.
    """
    df_c = pd.DataFrame([client])

    for col in CAT_COLS:
        val = df_c[col].iloc[0]
        if not isinstance(val, (int, float)):
            df_c[col] = encoders[col].transform(df_c[col].astype(str))

    df_c['MAX_ATRASO']       = df_c[pay_cols].max(axis=1)
    df_c['MESES_ATRASO']     = (df_c[pay_cols] > 0).sum(axis=1)
    df_c['UTILIZACAO_MEDIA'] = df_c[bill_cols].mean(axis=1) / (df_c['LIMIT_BAL'] + 1)
    df_c['RAZAO_PAGAMENTO']  = df_c[pay_amt_cols].mean(axis=1) / (df_c[bill_cols].mean(axis=1).abs() + 1)

    df_c = df_c[FEATURE_COLS]
    proba = best_model.predict_proba(df_c)[0]

    p_default = float(proba[1])
    score     = round(p_default * 100, 1)

    nivel = (
        'Baixo'     if score < 20 else
        'Médio'     if score < 40 else
        'Alto'      if score < 65 else
        'Muito Alto'
    )

    return {
        'score_risco':            score,
        'probabilidade_default':  round(p_default, 4),
        'probabilidade_adimplente': round(float(proba[0]), 4),
        'inadimplente':           p_default >= 0.5,
        'nivel_risco':            nivel,
    }

# ── Teste com 3 amostras do conjunto de teste ─────────────────────────────────
print("\nExemplos de inferência:")
for i in range(3):
    cliente = X_test.iloc[i].to_dict()
    resultado = predict_risk(cliente)
    real = y_test.iloc[i]
    print(f"  Cliente {i+1} | real: {'INADIMPLENTE' if real else 'ADIMPLENTE'} "
          f"| score: {resultado['score_risco']} | {resultado['nivel_risco']} "
          f"| P(default)={resultado['probabilidade_default']:.1%}")
