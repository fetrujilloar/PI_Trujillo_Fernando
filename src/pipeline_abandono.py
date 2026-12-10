"""Funciones reutilizables del proyecto integrador.

Reúne, en un solo módulo, el código de los notebooks de la tesis que usa el notebook
PI_Trujillo_Fernando.ipynb: carga de la base limpia, bloques de variables, los cuatro
clasificadores de A1 (con los hiperparámetros elegidos en los notebooks 3 y 4), el
remuestreo pareado, el esquema y los algoritmos de agrupamiento de A3 (k-prototipos,
K-medias, mezcla gaussiana y k-medoides con Gower), el índice de Jaccard de Hennig, el
contraste de la hipótesis, el PSI y el estimador de Shapley por permutaciones.
Todo lo aleatorio recibe la semilla SEED = 2026.
"""
import numpy as np
import pandas as pd
from scipy.stats import norm, chi2_contingency
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, OrdinalEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import (roc_auc_score, average_precision_score, brier_score_loss, confusion_matrix, f1_score)

SEED = 2026

# =============================================================== datos (notebooks 3 y 4)
BLOQUES = {  # (numéricas, categóricas)
    "academico": (["promedio_general", "sin_promedio", "reprob_por_sem"], []),
    "socioeconomico": (["ingreso_fam", "ingreso_si"], []),
    "demografico": (["hombre", "edad_ingreso_imp", "edad_si"], ["residencia", "nacimiento", "municipio_res_g"]),
}
CONTROL = ([], ["area"])  # El área entra en todos los modelos como control
VARIANTES = {  # Bloques que conserva cada variante del modelo (A1)
    "completo": ["academico", "socioeconomico", "demografico"],
    "sin_academico": ["socioeconomico", "demografico"],
    "sin_socio_demo": ["academico"],
    "sin_socioeconomico": ["academico", "demografico"],
    "sin_demografico": ["academico", "socioeconomico"],
}


def columnas(bloques):
    num = [c for b in bloques for c in BLOQUES[b][0]]
    cat = [c for b in bloques for c in BLOQUES[b][1]] + CONTROL[1]
    return num, cat


NUM, CAT = columnas(VARIANTES["completo"])
VARS = NUM + CAT  # Las 12 variables del modelo completo
BLOQUE_DE = {v: b for b, (n, c) in BLOQUES.items() for v in n + c} | {"area": "control"}


def cargar(ruta):
    """Base limpia del notebook 01 → (base, cohortes 2015–2020, entrenamiento 2015–2019, prueba 2020)."""
    df = pd.read_csv(ruta, low_memory=False)
    cer = df[(df["cohorte_cerrada"] == 1) & df["y"].notna()].copy()
    cer["y"] = cer["y"].astype(int)
    cer["hombre"] = cer["hombre"].fillna(0)  # Un registro sin sexo: categoría de referencia
    cer["espacio"] = cer["espacio"].fillna("Sin espacio específico")
    cer["estrato_sem"] = pd.cut(cer["semestres_cursados"], [-1, 2, 4, 7, 9, 30], labels=["0–2", "3–4", "5–7", "8–9", "≥10"])
    entr = cer[cer["anio_ingreso"] <= 2019].reset_index(drop=True)
    prue = cer[cer["anio_ingreso"] == 2020].reset_index(drop=True)
    return df, cer, entr, prue


# =============================================================== clasificadores de A1 (mismo código de la tesis)
def pipeline_lr(num, cat, C=1.0):
    pre = ColumnTransformer([("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("esc", StandardScaler())]), num),
                             ("cat", OneHotEncoder(handle_unknown="ignore", drop="first"), cat)], sparse_threshold=0)
    return Pipeline([("pre", pre), ("modelo", LogisticRegression(C=C, class_weight="balanced", max_iter=5000))])


def _pre_onehot(num, cat):
    return ColumnTransformer([("num", SimpleImputer(strategy="median"), num),
                              ("cat", OneHotEncoder(handle_unknown="ignore"), cat)], sparse_threshold=0)


def pipeline_dt(num, cat, **hp):
    return Pipeline([("pre", _pre_onehot(num, cat)),
                     ("modelo", DecisionTreeClassifier(class_weight="balanced", random_state=SEED, **hp))])


def pipeline_rf(num, cat, **hp):
    return Pipeline([("pre", _pre_onehot(num, cat)),
                     ("modelo", RandomForestClassifier(n_estimators=200, class_weight="balanced", n_jobs=-1, random_state=SEED, **hp))])


def pipeline_gb(num, cat, **hp):
    pre = ColumnTransformer([("num", "passthrough", num),
                             ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan), cat)], sparse_threshold=0)
    gb = HistGradientBoostingClassifier(class_weight="balanced", categorical_features=[False] * len(num) + [True] * len(cat),
                                        early_stopping=False, random_state=SEED, **hp)
    return Pipeline([("pre", pre), ("modelo", gb)])


CONSTRUYE = {"LR": pipeline_lr, "DT": pipeline_dt, "RF": pipeline_rf, "GB": pipeline_gb}
NOMBRE = {"LR": "Regresión logística", "DT": "Árbol de decisión", "RF": "Bosque aleatorio", "GB": "Potenciación por gradiente"}

# Hiperparámetros elegidos en la tesis para cada variante (notebook 3: LR y GB; notebook 4: DT y RF).
# El notebook PI repite la búsqueda del modelo completo y comprueba que salen los mismos.
HP_TESIS = {
    # Notebook 3 (búsqueda de LR en rejilla y de GB aleatoria, 20 configuraciones)
    ('LR', 'completo'): {'C': 0.1},
    ('GB', 'completo'): {'l2_regularization': 0.0099, 'learning_rate': 0.0354, 'max_iter': 400, 'max_leaf_nodes': 63, 'min_samples_leaf': 20},  # redondeados, como en el notebook 4 y el clasificador guardado
    ('LR', 'sin_academico'): {'C': 0.1},
    ('GB', 'sin_academico'): {'l2_regularization': 0.01813296517364405, 'learning_rate': 0.045374947560190476, 'max_iter': 200, 'max_leaf_nodes': 7, 'min_samples_leaf': 50},
    ('LR', 'sin_socio_demo'): {'C': 1.0},
    ('GB', 'sin_socio_demo'): {'l2_regularization': 2.6205827180435883, 'learning_rate': 0.20878348316733678, 'max_iter': 200, 'max_leaf_nodes': 15, 'min_samples_leaf': 50},
    ('LR', 'sin_socioeconomico'): {'C': 0.1},
    ('GB', 'sin_socioeconomico'): {'l2_regularization': 0.009917069714768701, 'learning_rate': 0.035413249266872886, 'max_iter': 400, 'max_leaf_nodes': 63, 'min_samples_leaf': 20},
    ('LR', 'sin_demografico'): {'C': 100.0},
    ('GB', 'sin_demografico'): {'l2_regularization': 2.6205827180435883, 'learning_rate': 0.20878348316733678, 'max_iter': 200, 'max_leaf_nodes': 15, 'min_samples_leaf': 50},
    # Notebook 4 (búsqueda aleatoria agrupada por persona: DT 20 y RF 10 configuraciones)
    ('DT', 'completo'): {'min_samples_leaf': 50, 'max_depth': 15, 'ccp_alpha': 0.0},
    ('RF', 'completo'): {'min_samples_leaf': 10, 'max_samples': 0.3, 'max_features': 0.3, 'max_depth': None},
    ('DT', 'sin_academico'): {'min_samples_leaf': 50, 'max_depth': None, 'ccp_alpha': 0.0001},
    ('RF', 'sin_academico'): {'min_samples_leaf': 10, 'max_samples': 0.3, 'max_features': 0.3, 'max_depth': None},
    ('DT', 'sin_socio_demo'): {'min_samples_leaf': 50, 'max_depth': 15, 'ccp_alpha': 0.0},
    ('RF', 'sin_socio_demo'): {'min_samples_leaf': 10, 'max_samples': 0.3, 'max_features': 0.3, 'max_depth': None},
    ('DT', 'sin_socioeconomico'): {'min_samples_leaf': 50, 'max_depth': 15, 'ccp_alpha': 0.0},
    ('RF', 'sin_socioeconomico'): {'min_samples_leaf': 10, 'max_samples': 0.3, 'max_features': 0.3, 'max_depth': None},
    ('DT', 'sin_demografico'): {'min_samples_leaf': 50, 'max_depth': 15, 'ccp_alpha': 0.0},
    ('RF', 'sin_demografico'): {'min_samples_leaf': 10, 'max_samples': 0.3, 'max_features': 0.3, 'max_depth': None},
}


def construir(alg, variante="completo", extra=None, **hp):
    """Pipeline de la tesis para un algoritmo y una variante; extra = etapa previa opcional (perfiles)."""
    num, cat = columnas(VARIANTES[variante])
    params = {**HP_TESIS.get((alg, variante), {}), **hp}
    if extra is not None:
        n2, c2 = extra.columnas_nuevas(); num, cat = num + n2, cat + c2
    pipe = CONSTRUYE[alg](num, cat, **params)
    return Pipeline([("perfiles", extra)] + pipe.steps) if extra is not None else pipe


# =============================================================== métricas e incertidumbre
def metricas(y, p, umbral=0.5):
    """Métricas del protocolo de la tesis (umbral fijo de 0.5) más precisión y FPR."""
    yhat = (p >= umbral).astype(int); tn, fp, fn, tp = confusion_matrix(y, yhat, labels=[0, 1]).ravel()
    return {"AUC_ROC": roc_auc_score(y, p), "AUC_PR": average_precision_score(y, p), "sensibilidad": tp / (tp + fn),
            "especificidad": tn / (tn + fp), "precision": tp / max(tp + fp, 1), "F1": f1_score(y, yhat), "Brier": brier_score_loss(y, p)}


def auc_rapido(y, p):
    """AUC por rangos (Mann-Whitney); igual a roc_auc_score, más rápido en el remuestreo."""
    r = pd.Series(p).rank().values; n1 = y.sum(); n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def delong_pareado(y, p1, p2):
    """Prueba de DeLong para dos AUC correlacionadas (algoritmo de Sun y Xu)."""
    pos, neg = y == 1, y == 0; m, n = pos.sum(), neg.sum(); v10, v01 = [], []
    for p in (p1, p2):
        xs, ys = p[pos], p[neg]
        rz = pd.Series(np.r_[xs, ys]).rank().values; rx = pd.Series(xs).rank().values; ry = pd.Series(ys).rank().values
        v10.append((rz[:m] - rx) / n); v01.append(1 - (rz[m:] - ry) / m)
    s10, s01 = np.cov(np.vstack(v10)), np.cov(np.vstack(v01))
    auc = [v.mean() for v in v10]; var = (s10[0, 0] + s10[1, 1] - 2 * s10[0, 1]) / m + (s01[0, 0] + s01[1, 1] - 2 * s01[0, 1]) / n
    z = (auc[0] - auc[1]) / np.sqrt(var)
    return auc[0] - auc[1], z, 2 * norm.sf(abs(z))


def umbral_para_recall(y, p, objetivo=0.80):
    """Umbral más alto que alcanza el recall objetivo (con predicciones fuera de pliegue)."""
    for t in np.sort(np.unique(p))[::-1]:
        if ((p >= t) & (y == 1)).sum() / y.sum() >= objetivo:
            return float(t)
    return float(p.min())


def psi(a, b, bins=10):
    """Índice de estabilidad poblacional (mismo cálculo del notebook 4)."""
    a, b = pd.Series(a), pd.Series(b)
    if not pd.api.types.is_numeric_dtype(a) or a.nunique() <= 12:
        pa, pb = a.fillna("S/I").astype(str).value_counts(normalize=True), b.fillna("S/I").astype(str).value_counts(normalize=True)
    else:
        cortes = np.unique(np.nanquantile(a, np.linspace(0, 1, bins + 1))); cortes[0], cortes[-1] = -np.inf, np.inf
        pa = pd.cut(a, cortes).value_counts(normalize=True); pb = pd.cut(b, cortes).value_counts(normalize=True)
    pa, pb = pa.align(pb, fill_value=0); pa, pb = pa.clip(lower=1e-4), pb.clip(lower=1e-4)
    return float(((pb - pa) * np.log(pb / pa)).sum())


def shapley_permutacion(pipe, d, fondo, variables, n_perm=32, semilla=SEED):
    """Shapley intervencional por permutaciones antitéticas (mismo estimador de los notebooks 4 a 6)."""
    r = np.random.default_rng(semilla); n, M = len(d), len(variables)
    X, Z = d[variables].reset_index(drop=True), fondo[variables].reset_index(drop=True)
    phi = np.zeros((n, M)); f = lambda D: pipe.predict_proba(D)[:, 1]
    for _ in range(n_perm // 2):
        perm = r.permutation(M); z = Z.iloc[r.integers(0, len(Z), n)].reset_index(drop=True)
        for orden in (perm, perm[::-1]):
            actual = z.copy(); previo = f(actual)
            for j in orden:
                actual[variables[j]] = X[variables[j]].values; nuevo = f(actual)
                phi[:, j] += nuevo - previo; previo = nuevo
    return pd.DataFrame(phi / (2 * (n_perm // 2)), columns=variables)


# =============================================================== A3: perfiles de abandono (notebook 6)
ESQUEMA_B = {  # Registrado antes de agrupar (notebook 6, sección 1.3)
    "numericas": ["promedio_general", "reprob_por_sem", "semestres_cursados", "edad_ingreso_imp", "ingreso_fam"],
    "binarias": [],
    "categoricas": ["residencia"],
}
GAMMA = 0.5


class Esquema:
    """Representaciones del esquema para cada familia de algoritmos (igual que en el notebook 6)."""
    def __init__(self, d, esq):
        self.num, self.bin, self.cat, self.d = esq["numericas"], esq["binarias"], esq["categoricas"], d
        Xn = d[self.num].astype(float); lo, hi = Xn.quantile(0.01), Xn.quantile(0.99)
        Xn = Xn.clip(lo, hi, axis=1)
        self.med = Xn.median(); Xz = Xn.fillna(self.med); self.zn = ((Xz - Xz.mean()) / Xz.std()).values
        self.zb = d[self.bin].astype(float).values
        oh = pd.get_dummies(d[self.cat].fillna("S/I").astype(str)).astype(float).values / np.sqrt(2) if self.cat else np.empty((len(d), 0))
        self.E = np.hstack([self.zn, self.zb, oh])
        self.Xc = np.column_stack([d[c].fillna("S/I").astype("category").cat.codes.values for c in self.bin + self.cat])
        self.g_num = Xn.values; self.g_rango = (hi - lo).values; self.g_cat = self.Xc


def gower(E, i, j=None):
    j = i if j is None else j
    num, den = np.zeros((len(i), len(j))), np.zeros((len(i), len(j)))
    for c in range(E.g_num.shape[1]):
        a, b = E.g_num[i, c][:, None], E.g_num[j, c][None, :]
        ok = ~(np.isnan(a) | np.isnan(b)); num += np.where(ok, np.abs(a - b) / E.g_rango[c], 0); den += ok
    for c in range(E.g_cat.shape[1]):
        num += (E.g_cat[i, c][:, None] != E.g_cat[j, c][None, :]); den += 1
    return num / np.maximum(den, 1)


def kmedias(E, k, idx=None, semilla=SEED):
    X = E.E if idx is None else E.E[idx]
    return KMeans(k, n_init=10, random_state=semilla).fit_predict(X)


def mezcla(E, k, idx=None, semilla=SEED, cov="diag"):
    X = E.zn if idx is None else E.zn[idx]
    return GaussianMixture(k, covariance_type=cov, reg_covar=1e-3, n_init=3, random_state=semilla).fit(X).predict(X)


def kprototipos(E, k, idx=None, semilla=SEED, gamma=GAMMA, n_init=5, max_iter=60):
    """k-prototipos de Huang (1998): euclidiana en numéricas + gamma × desacuerdos en categóricas."""
    Xn = E.zn if idx is None else E.zn[idx]; Xc = E.Xc if idx is None else E.Xc[idx]; n = len(Xn)
    mejor, costo_min = None, np.inf
    for s in range(n_init):
        r = np.random.default_rng(semilla + s); c = r.choice(n, k, replace=False); Cn, Cc = Xn[c].copy(), Xc[c].copy(); lab = None
        for _ in range(max_iter):
            D = ((Xn[:, None, :] - Cn[None]) ** 2).sum(2) + gamma * (Xc[:, None, :] != Cc[None]).sum(2)
            nuevo = D.argmin(1)
            if lab is not None and (nuevo == lab).all(): break
            lab = nuevo
            for g in range(k):
                m = lab == g
                if not m.any():
                    lab[D.min(1).argmax()] = g; m = lab == g
                Cn[g] = Xn[m].mean(0)
                Cc[g] = [np.bincount(col).argmax() for col in Xc[m].T] if Xc.shape[1] else Cc[g]
        costo = D[np.arange(n), lab].sum()
        if costo < costo_min: mejor, costo_min = lab.copy(), costo
    return mejor


def _pam(D, k):
    med = [int(D.sum(1).argmin())]; dmin = D[:, med[0]].copy()
    for _ in range(1, k):
        ganancia = np.maximum(dmin[:, None] - D, 0).sum(0); ganancia[med] = -1
        nuevo = int(ganancia.argmax()); med.append(nuevo); dmin = np.minimum(dmin, D[:, nuevo])
    for _ in range(100):
        lab = D[:, med].argmin(1); nuevos = []
        for g in range(k):
            m = np.where(lab == g)[0]; nuevos.append(int(m[D[np.ix_(m, m)].sum(1).argmin()]) if len(m) else med[g])
        if nuevos == med: break
        med = nuevos
    return med


def clara(E, k, idx=None, semilla=SEED, n_muestras=5, tam=2000):
    """k-medoides con distancia de Gower (CLARA de Kaufman y Rousseeuw)."""
    base = np.arange(len(E.d)) if idx is None else np.asarray(idx); r = np.random.default_rng(semilla); mejor, costo_min = None, np.inf
    for _ in range(n_muestras):
        s = base[r.choice(len(base), min(tam, len(base)), replace=False)]
        med = s[_pam(gower(E, s), k)]
        Dall = gower(E, base, med); costo = Dall.min(1).sum()
        if costo < costo_min: mejor, costo_min = Dall.argmin(1), costo
    return mejor


ALGORITMOS = {"K-medias": kmedias, "Mezcla gaussiana": mezcla, "k-prototipos": kprototipos, "k-medoides (Gower)": clara}


def jaccard_hennig(E, f, k, lab, B=25, semilla=SEED):
    """Jaccard medio de cada grupo bajo remuestreo bootstrap (Hennig, 2007)."""
    r = np.random.default_rng(semilla); n = len(lab); J = np.zeros((B, k))
    for b in range(B):
        idx = r.integers(0, n, n); u = np.unique(idx)
        lab_b = f(E, k, idx=idx, semilla=semilla + b + 1)
        pos = pd.Series(lab_b).groupby(idx).first()
        orig = lab[u]; nuevo = pos.loc[u].values
        for g in range(k):
            A = orig == g
            if A.sum() == 0: continue
            J[b, g] = max(((A & (nuevo == h)).sum() / (A | (nuevo == h)).sum()) for h in np.unique(nuevo))
    return J.mean(0)


def contraste_h3(fila, col):
    """Ji cuadrada, V de Cramér (y su corrección de Bergsma) y residuos ajustados (notebook 6)."""
    tab = pd.crosstab(fila, col); chi, p, gl, esp = chi2_contingency(tab)
    n = tab.values.sum(); r, c = tab.shape; V = np.sqrt(chi / (n * (min(r, c) - 1)))
    phi2 = max(0, chi / n - (c - 1) * (r - 1) / (n - 1)); rc, cc = r - (r - 1) ** 2 / (n - 1), c - (c - 1) ** 2 / (n - 1)
    V_corr = np.sqrt(phi2 / max(min(rc, cc) - 1, 1e-12))
    pf, pc = tab.sum(1).values[:, None] / n, tab.sum(0).values[None, :] / n
    res = (tab - esp) / np.sqrt(esp * (1 - pf) * (1 - pc))
    return {"n": int(n), "ji2": chi, "gl": int(gl), "p": p, "V": V, "V_corregida": V_corr, "esperada_min": esp.min()}, tab, res


# =============================================================== extensión del curso: perfiles para todos los estudiantes
VARS_PERFIL = ["promedio_general", "sin_promedio", "reprob_por_sem", "edad_ingreso_imp", "ingreso_fam", "ingreso_si"]


class PerfilesKMeans(BaseEstimator, TransformerMixin):
    """Perfil de K-medias y distancias a los centroides como variables nuevas, ajustado solo con el pliegue de entrenamiento.

    Usa únicamente variables disponibles al predecir (sin semestres cursados ni la etiqueta), por eso puede
    alimentar al clasificador; los perfiles de A3 no, porque se forman con quienes ya abandonaron.
    """
    def __init__(self, k=6, variables=tuple(VARS_PERFIL), seed=SEED):
        self.k, self.variables, self.seed = k, variables, seed

    def _matriz(self, X):
        Z = X[list(self.variables)].astype(float).fillna(self.med_).clip(self.lo_, self.hi_, axis=1)
        return ((Z - self.mu_) / self.sd_).values

    def fit(self, X, y=None):
        Z = X[list(self.variables)].astype(float)
        self.med_ = Z.median(); self.lo_, self.hi_ = Z.quantile(0.01), Z.quantile(0.99)
        Z = Z.fillna(self.med_).clip(self.lo_, self.hi_, axis=1)
        self.mu_, self.sd_ = Z.mean(), Z.std().replace(0, 1)
        self.km_ = KMeans(self.k, n_init=10, random_state=self.seed).fit(((Z - self.mu_) / self.sd_).values)
        return self

    def transform(self, X):
        X = X.copy(); M = self._matriz(X)
        X["perfil_km"] = self.km_.predict(M).astype(str)
        D = self.km_.transform(M)
        for j in range(self.k):
            X[f"dist_{j}"] = D[:, j]
        return X

    def columnas_nuevas(self):
        return [f"dist_{j}" for j in range(self.k)], ["perfil_km"]
