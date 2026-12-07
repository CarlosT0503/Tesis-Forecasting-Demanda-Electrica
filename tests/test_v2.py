"""
Pruebas de la campana V2: plan de corridas, regiones por
configuracion, validador con subconjunto de regiones y corridas "sin exogenas".

Uso: python -m pytest tests/test_v2.py
"""

import json
import os
import sys
import tempfile

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from tesis_forecast import ventanas_tools as vt  # noqa: E402
from tesis_forecast.config import ExperimentConfig, resolved_config_dict  # noqa: E402
from tesis_forecast.regions import REGIONS_ALL  # noqa: E402
from tesis_forecast.runner import resolve_run  # noqa: E402
from tesis_forecast.validator import validar_resultado  # noqa: E402


# ---------------------------------------------------------------------------
# plan
# ---------------------------------------------------------------------------

def _pronosticos_por_modelo(ventana):
    out = {}
    for c in vt.construir_configs_v2(ventana):
        out[c.modelo] = out.get(c.modelo, 0) + len(resolve_run(c).regiones)
    return out


def test_plan_v2_conteos_por_semana():
    n = _pronosticos_por_modelo("S1")
    # 8 (sin exogenas) + 8 temp + 8 IGAE + 8 gen + 3 imp + 4 exp + 8 temp+IGAE + 8 comun + 3 + 1 = 59
    for m in ("sarimax", "xgboost", "lightgbm", "lstm_direct"):
        assert n[m] == 59, (m, n[m])
    # generacion sola se conserva de la campana original en estos tres
    for m in ("fcnn", "lstm_resid", "ensemble_stl"):
        assert n[m] == 51, (m, n[m])


def test_plan_v2_todo_a_3600_y_horizonte_168():
    for v in sorted(vt.windows.VENTANAS):
        for c in vt.construir_configs_v2(v):
            r = resolve_run(c)
            assert r.train_hours == 3600 and r.forecast_horizon == 168, (r.run_name, r.train_hours)


def test_plan_v2_regiones_de_importacion_y_exportacion():
    for c in vt.construir_configs_v2("S2"):
        r = resolve_run(c)
        ex = set(c.exogenas)
        if "Importacion" in ex:
            assert r.regiones == ["BCA", "NES", "ORI"], (r.run_name, r.regiones)
        elif "Exportacion" in ex and len(ex) > 1:
            assert r.regiones == ["PEN"], (r.run_name, r.regiones)  # paso 4 de PEN: comun + exportacion
        elif "Exportacion" in ex:
            assert r.regiones == ["BCA", "NES", "ORI", "PEN"], (r.run_name, r.regiones)
        else:
            assert r.regiones == list(REGIONS_ALL), (r.run_name, r.regiones)


def test_plan_v2_nombres_unicos_y_mismas_exogenas_en_todos():
    for v in sorted(vt.windows.VENTANAS):
        nombres = [resolve_run(c).run_name for c in vt.construir_configs_v2(v)]
        assert len(nombres) == len(set(nombres))
    sectores = {"Primarias", "Secundarias", "Terciarias"}
    for c in vt.construir_configs_v2("S1"):
        assert not sectores & set(c.exogenas), (c.modelo, c.exogenas)
    por_modelo = {}
    for c in vt.construir_configs_v2("S1"):
        por_modelo.setdefault(c.modelo, set()).add(tuple(c.exogenas))
    assert por_modelo["xgboost"] == por_modelo["sarimax"] == por_modelo["lstm_direct"]
    sin_exog = [c for c in vt.construir_configs_v2("S1") if c.exogenas == []]
    assert len(sin_exog) == len(vt.MODELOS_EXOG_V2)


def test_construir_configs_nivel_v2_y_campania_original_intacta():
    assert len(vt.construir_configs(vt.NIVEL_V2, "S3")) == 67
    # la campana original conserva sus ventanas de entrenamiento (y por tanto sus RUN_NAME)
    t3 = {resolve_run(c).run_name for c in vt.construir_configs("T3", "S4")}
    assert "XGBoost_train336h_fh168h_Temp" in t3
    assert "SARIMAX_train1440h_fh168h_Temp-IGAE" in t3
    assert "LSTM_Directa_train2160h_fh168h_Gen" in t3


def test_resolve_run_rechaza_region_desconocida():
    try:
        resolve_run(ExperimentConfig(modelo="sarimax", exogenas=[], regiones=["XXX"]))
    except ValueError:
        return
    raise AssertionError("debio rechazar una region desconocida")


# ---------------------------------------------------------------------------
# validador con subconjunto de regiones
# ---------------------------------------------------------------------------

def _escribir_corrida(run_dir, config, regiones_con_metricas):
    os.makedirs(run_dir, exist_ok=True)
    r = resolve_run(config)
    with open(os.path.join(run_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(resolved_config_dict(config, r.run_name, 3600, 168, None, config.exogenas), f)
    pd.DataFrame({"serie": [g + "_DEMANDA" for g in regiones_con_metricas], "region": regiones_con_metricas,
                  "MAPE": 1.0, "sMAPE": 1.0, "MAE": 1.0, "RMSE": 1.0}).to_csv(os.path.join(run_dir, "metricas.csv"), index=False)
    pd.DataFrame({"serie": ["x"], "valor": [1.0]}).to_csv(os.path.join(run_dir, "series.csv"), index=False)


def test_validador_usa_regiones_de_config_json():
    cfg = ExperimentConfig(modelo="sarimax", exogenas=["Importacion"], train_hours=3600, forecast_horizon=168,
                           regiones=["BCA", "NES", "ORI"])
    with tempfile.TemporaryDirectory() as d:
        run_dir = os.path.join(d, "corrida")
        _escribir_corrida(run_dir, cfg, ["BCA", "NES"])
        rep = validar_resultado(run_dir)
        assert not rep.es_completo and rep.regiones_faltantes == ["ORI"]
        _escribir_corrida(run_dir, cfg, ["BCA", "NES", "ORI"])
        assert validar_resultado(run_dir).es_completo
        # una corrida de 8 regiones (sin "regiones" en config.json) sigue exigiendo las 8
        cfg8 = ExperimentConfig(modelo="sarimax", exogenas=[], train_hours=3600, forecast_horizon=168)
        run8 = os.path.join(d, "ocho")
        _escribir_corrida(run8, cfg8, ["BCA", "NES", "ORI"])
        assert not validar_resultado(run8).es_completo


# ---------------------------------------------------------------------------
# corridas sin exogenas
# ---------------------------------------------------------------------------

def test_sarimax_sin_exogenas():
    from tesis_forecast.models import sarimax_model as sm

    assert sm.SARIMA_ORDER == (1, 1, 0) and sm.SARIMA_SEASONAL_ORDER == (1, 0, 0, 168)
    assert sm.TRAIN_LAST_HOURS_DEFAULT == 3600
    vacia = sm.construir_matriz_exogena_region("BCA", {}, [], ".")
    fechas = pd.date_range("2026-01-01", periods=400, freq="h")
    X = sm.alinear_exogenas_con_fechas(fechas, vacia, [])
    assert X.shape == (400, 0)
    X_fut = sm.construir_exogenas_futuras(X, 380, 20, [])
    assert X_fut.shape == (20, 0)
    y = 100 + np.sin(np.arange(380) / 4.0) + np.random.default_rng(0).normal(0, 0.1, 380)
    pred, aic, bic = sm.entrenar_predecir_sarimax(y, 20, (1, 1, 0), (0, 0, 0, 0), X.iloc[:380], X_fut)
    assert len(pred) == 20 and np.isfinite(pred).all()


def test_xgboost_y_lightgbm_sin_exogenas_construyen_features():
    from tesis_forecast.models import lightgbm_model as lg
    from tesis_forecast.models import xgboost_model as xg

    for mod in (xg, lg):
        vacia = mod.merge_exogenas("BCA", {}, [], ".")
        fechas = pd.date_range("2026-01-01", periods=600, freq="h")
        ex = mod.alinear_exogenas_a_fechas(fechas, vacia, [])
        assert ex.shape == (600, 0)
    y = 100 + np.sin(np.arange(600) / 4.0)
    df = xg.create_feature_df(y, 168, [], ex)
    assert len(df) == 600 - 168 and "lag_168" in df.columns
    fut = xg.construir_future_exog(ex, 500, 24, [])
    assert fut.shape == (24, 0)


def test_lstm_directa_sin_exogenas_construye_red_de_una_rama():
    try:
        from tesis_forecast.models import lstm_direct as ld
    except ImportError:  # sin TensorFlow en este entorno
        return
    m = ld.construir_modelo_lstm_directo(window=24, n_features_hist=1, n_exog=0, units=8, dropout=0.0,
                                         learning_rate=0.001, forecast_horizon=168)
    assert len(m.inputs) == 1
    m2 = ld.construir_modelo_lstm_directo(window=24, n_features_hist=3, n_exog=2, units=8, dropout=0.0,
                                          learning_rate=0.001, forecast_horizon=168)
    assert len(m2.inputs) == 2
    esc = ld._nuevo_escalador_exog([]).fit(pd.DataFrame(index=range(5)))
    assert esc.transform(pd.DataFrame(index=range(5))).shape == (5, 0)


def test_sarimax_rapido_misma_verosimilitud_y_pronostico():
    """_SARIMAXRapido (X*beta restado de la demanda) da la misma verosimilitud y el mismo pronostico
    que SARIMAX con X*beta como intercepto (cambio de velocidad del 28/11/2026)."""
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    from tesis_forecast.models import sarimax_model as sm

    rng = np.random.default_rng(1)
    n, h = 400, 24
    t = np.arange(n + h)
    X = np.column_stack([np.sin(2 * np.pi * t / 24) + rng.normal(0, .1, n + h), rng.normal(size=n + h)])
    y = 100 + 10 * np.sin(2 * np.pi * t / 12) + X @ [5.0, -2.0] + np.cumsum(rng.normal(size=n + h))
    kw = dict(order=(1, 1, 0), seasonal_order=(1, 0, 0, 12), enforce_stationarity=False,
              enforce_invertibility=False, simple_differencing=False)
    normal = SARIMAX(y[:n], exog=X[:n], **kw)
    rapido = sm._SARIMAXRapido(y[:n], exog=X[:n], **kw)
    for p in (normal.start_params, normal.start_params * 1.1 + 0.01):
        assert np.isclose(rapido.loglike(p), normal.loglike(p), rtol=1e-10)
    p = normal.start_params
    assert rapido.filter(p).filter_results.period_converged > 0  # el filtro se estabiliza...
    assert normal.filter(p).filter_results.period_converged == 0  # ...y el normal no

    pred, aic, bic = sm.entrenar_predecir_sarimax(y[:n], h, kw["order"], kw["seasonal_order"], X[:n], X[n:])
    ref = normal.fit(disp=False, maxiter=100, cov_type="none")
    np.testing.assert_allclose(pred, ref.forecast(h, exog=X[n:]), rtol=1e-6)
    assert np.isclose(aic, ref.aic, rtol=1e-8)


# ---------------------------------------------------------------------------
# experimento de 30 trials (T30)
# ---------------------------------------------------------------------------

def test_t30_cuatro_redes_comun_30_trials_y_sufijo():
    cfgs = vt.construir_configs(vt.NIVEL_T30, "S3")
    assert sorted(c.modelo for c in cfgs) == sorted(["fcnn", "lstm_resid", "ensemble_stl", "lstm_direct"])
    for c in cfgs:
        r = resolve_run(c)
        assert r.optuna_n_trials == 30
        assert r.run_name.endswith("_Temp-IGAE-Gen_t30"), r.run_name
        assert r.train_hours == 3600 and len(r.regiones) == 8
    # no colisiona con ningun run de V2 (5 trials)
    v2 = {resolve_run(c).run_name for c in vt.construir_configs(vt.NIVEL_V2, "S3")}
    assert not v2 & {resolve_run(c).run_name for c in cfgs}


def test_t30_pasa_por_la_cola_de_colab():
    from tesis_forecast.distribuido import construir_cola
    cfgs = vt.filtrar_por_entorno(vt.construir_configs(vt.NIVEL_T30, "S1"), "colab")
    asignacion = [{"ventana": "S1", "nivel": vt.NIVEL_T30, "run_name": resolve_run(c).run_name} for c in cfgs]
    assert len(construir_cola(asignacion)) == 4


def test_t30_el_json_del_subproceso_conserva_trials_y_sufijo():
    c = vt.construir_configs(vt.NIVEL_T30, "S2")[0]
    r = resolve_run(c)
    d = resolved_config_dict(c, r.run_name, r.train_hours, r.forecast_horizon, r.optuna_n_trials, r.exogenas)
    assert d["optuna_n_trials"] == 30 and d["sufijo_run_name"] == "t30"


def test_redes_usan_muestreador_con_semilla():
    base = os.path.join(os.path.dirname(__file__), "..", "src", "tesis_forecast", "models")
    for f, n in (("fcnn_model.py", 1), ("lstm_resid_model.py", 1), ("ensemble_stl.py", 2)):
        txt = open(os.path.join(base, f), encoding="utf-8").read()
        assert txt.count("TPESampler(seed=SEED)") == n, f
