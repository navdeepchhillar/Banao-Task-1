"""Kestrel Home returns-risk model (Variant A).

Run:  python src/model.py          (reads data/, writes predictions.csv + reports/)

Everything here uses only what the warehouse can see at dispatch.
Data files live in data/ and are git-ignored (ops policy section 10: customer data
must not go to a public repository).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA, REPORTS = ROOT / "data", ROOT / "reports"

# Costs from ops-policy.pdf v4.1, section 4 and section 7.
RETURN_COST = 1150      # Rs per returned order, all-in, excluding the refund (Finance's figure)
RITU_RETURN_COST = 600  # Rs, Ritu's own estimate, shown as a sensitivity check
CALL_COST = 45          # Rs per completed pre-dispatch confirmation call
CALL_PREVENTS = 0.35    # share of would-be returns a call prevented in the spring pilot
HOLD_CANCEL = 0.12      # share of orders held >24h that the customer cancels
ORDERS_PER_MONTH = 700

LEAKY = ["last_service_event_type", "pickup_scheduled_at"]  # written AFTER a return starts
CAT = ["sales_channel", "payment_mode", "family", "sku", "state", "is_gift", "shield_member"]
NUM = ["discount_pct", "qty", "log_value", "promised_delivery_days", "pincode_missing",
       "customer_prior_orders", "customer_prior_returns", "prior_return_rate", "list_price_inr",
       "warranty_months", "product_age_days", "tenure_days", "has_note"]


def load() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    tr = pd.read_csv(DATA / "train.csv")
    te = pd.read_csv(DATA / "test_unlabelled.csv")
    cu = pd.read_csv(DATA / "customers.csv")
    pr = pd.read_csv(DATA / "products.csv")
    log = {"train_rows_raw": len(tr)}

    # 1. Partner-outlet orders appear twice (crm + partner_feed re-import). Same order, same outcome.
    tr = tr[tr.source == "crm"].copy()
    log["partner_feed_duplicates_dropped"] = log["train_rows_raw"] - len(tr)
    assert tr.order_id.is_unique and te.order_id.is_unique

    out = []
    for df in (tr, te):
        df = df.merge(pr, on="sku", how="left").merge(cu, on="customer_id", how="left")
        df["t"] = pd.to_datetime(df.order_placed_at)
        # 2. October 2025 went through the new gateway and stored paise, not rupees (exactly 100x
        #    list price x qty x (1 - discount) on every October row). Detect by ratio, not by month.
        expected = df.list_price_inr * df.qty * (1 - df.discount_pct / 100)
        bad = (df.order_value_inr / expected) > 20
        df.loc[bad, "order_value_inr"] /= 100
        log.setdefault("order_values_divided_by_100", []).append(int(bad.sum()))
        # 3. Pincode 000000 = no address captured; a flag, never a location.
        df["pincode_missing"] = (df.delivery_pincode == 0).astype(int)
        df["log_value"] = np.log1p(df.order_value_inr)
        df["prior_return_rate"] = df.customer_prior_returns / df.customer_prior_orders.clip(lower=1)
        df["product_age_days"] = (df.t - pd.to_datetime(df.launch_date)).dt.days
        df["tenure_days"] = (df.t - pd.to_datetime(df.signup_date)).dt.days
        df["has_note"] = df.delivery_note.notna().astype(int)
        out.append(df)
    tr, te = out
    log["test_rows"] = len(te)
    return tr, te, log


def make_model(kind: str):
    pre = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=20), CAT),
        ("num", StandardScaler(), NUM),
    ])
    if kind == "logreg":
        return make_pipeline(pre, LogisticRegression(C=0.3, max_iter=2000))
    return make_pipeline(pre, HistGradientBoostingClassifier(
        max_iter=300, learning_rate=0.04, max_leaf_nodes=15, min_samples_leaf=60,
        l2_regularization=1.0, random_state=0))


def boot_ci(y, p, fn, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    y, p = np.asarray(y), np.asarray(p)
    vals = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() != y[i].max():
            vals.append(fn(y[i], p[i]))
    return [round(float(np.percentile(vals, 2.5)), 3), round(float(np.percentile(vals, 97.5)), 3)]


def call_value(y, p, threshold, return_cost=RETURN_COST):
    """Realised net rupees of calling every order with score >= threshold, on known outcomes."""
    called = p >= threshold
    saved = CALL_PREVENTS * return_cost * y[called].sum()
    cost = CALL_COST * called.sum()
    return dict(calls=int(called.sum()), returns_in_called=int(y[called].sum()),
                returns_prevented=round(CALL_PREVENTS * y[called].sum(), 1),
                saved=round(saved), cost=round(cost), net=round(saved - cost))


def main():
    REPORTS.mkdir(exist_ok=True)
    tr, te, log = load()
    rep: dict = {"cleaning": log, "train_return_rate": round(tr.returned.mean(), 4)}

    # ---- Time-based validation: the test file is the next 3 months, so hold out the last 3. ----
    cut = pd.Timestamp("2026-04-01")
    fit, val = tr[tr.t < cut], tr[tr.t >= cut]
    yv = val.returned.to_numpy()
    rep["split"] = dict(fit_rows=len(fit), val_rows=len(val), val_returns=int(yv.sum()),
                        fit_period="2025-04..2026-03", val_period="2026-04..2026-06")

    scores = {}
    for kind in ("logreg", "gbm"):
        m = make_model(kind).fit(fit, fit.returned)
        scores[kind] = m.predict_proba(val)[:, 1]
    scores["rule_prior_returns"] = val.prior_return_rate.to_numpy() + 0.01 * val.customer_prior_returns
    scores["blend"] = (pd.Series(scores["logreg"]).rank(pct=True) + pd.Series(scores["gbm"]).rank(pct=True)).to_numpy() / 2

    rep["validation"] = {k: dict(roc_auc=round(roc_auc_score(yv, s), 4),
                                 roc_auc_ci95=boot_ci(yv, s, roc_auc_score),
                                 pr_auc=round(average_precision_score(yv, s), 4))
                         for k, s in scores.items()}

    # ---- Why "95% accuracy" is the wrong target ----
    leak_fit = fit.assign(pickup=fit.pickup_scheduled_at.notna().astype(int),
                          rev=(fit.last_service_event_type == "REVERSE_PICKUP").astype(int))
    leak_val = val.assign(pickup=val.pickup_scheduled_at.notna().astype(int),
                          rev=(val.last_service_event_type == "REVERSE_PICKUP").astype(int))
    lm = LogisticRegression().fit(leak_fit[["pickup", "rev"]], leak_fit.returned)
    rep["accuracy_trap"] = dict(
        predict_nobody_returns=round(accuracy_score(yv, np.zeros_like(yv)), 4),
        leaky_model_using_pickup_columns=round(accuracy_score(yv, lm.predict(leak_val[["pickup", "rev"]])), 4),
        note="Pickup/service columns are written after a return is raised; at dispatch they are blank "
             "(test file: NONE/INSTALL_BOOKED only, pickup 100% empty).")

    # ---- Rolling backtests: how much does AUC move quarter to quarter? ----
    bt = []
    for start in ["2025-10-01", "2026-01-01", "2026-04-01"]:
        s, e = pd.Timestamp(start), pd.Timestamp(start) + pd.DateOffset(months=3)
        a, b = tr[tr.t < s], tr[(tr.t >= s) & (tr.t < e)]
        p = make_model("gbm").fit(a, a.returned).predict_proba(b)[:, 1]
        q = make_model("logreg").fit(a, a.returned).predict_proba(b)[:, 1]
        bt.append(dict(quarter=start[:7], n=len(b), returns=int(b.returned.sum()),
                       gbm_auc=round(roc_auc_score(b.returned, p), 4),
                       logreg_auc=round(roc_auc_score(b.returned, q), 4)))
    rep["backtests"] = bt

    # ---- Choose the scorer, then turn scores into an action with rupees attached ----
    chosen = "logreg" if rep["validation"]["logreg"]["roc_auc"] >= rep["validation"]["gbm"]["roc_auc"] - 0.005 else "gbm"
    rep["chosen_model"] = chosen
    pv = scores[chosen]

    # Calibration by decile (does a 0.2 score mean ~20% return?)
    dec = pd.qcut(pv, 10, labels=False, duplicates="drop")
    rep["calibration_deciles"] = (pd.DataFrame({"d": dec, "p": pv, "y": yv}).groupby("d")
                                  .agg(n=("y", "size"), mean_score=("p", "mean"), actual_rate=("y", "mean"))
                                  .round(3).reset_index().to_dict("records"))

    be_call = CALL_COST / (CALL_PREVENTS * RETURN_COST)
    be_call_ritu = CALL_COST / (CALL_PREVENTS * RITU_RETURN_COST)
    months = len(val) / ORDERS_PER_MONTH  # val ~ 3 months of orders
    per_month = lambda d: {k: (round(v / months) if isinstance(v, (int, float)) else v) for k, v in d.items()}
    policies = {
        "call_nobody": call_value(yv, pv, 2.0),
        "call_everyone": call_value(yv, pv, -1.0),
        f"call_if_score>={be_call:.3f}_(Rs1150 break-even)": call_value(yv, pv, be_call),
        f"call_if_score>={be_call_ritu:.3f}_(Rs600 break-even)": call_value(yv, pv, be_call_ritu),
    }
    for top in (0.10, 0.20, 0.30):
        thr = np.quantile(pv, 1 - top)
        policies[f"call_top_{int(top*100)}pct"] = call_value(yv, pv, thr)
    rep["economics"] = dict(
        assumptions=dict(return_cost=RETURN_COST, call_cost=CALL_COST, call_prevents=CALL_PREVENTS,
                         hold_cancel_rate=HOLD_CANCEL, orders_per_month=ORDERS_PER_MONTH),
        break_even_score_for_a_call=round(be_call, 4),
        break_even_score_if_return_cost_600=round(be_call_ritu, 4),
        validation_3_months=policies,
        per_month_at_700_orders={k: per_month(v) for k, v in policies.items()},
        val_orders=len(val), val_months_equiv=round(months, 2),
    )
    # Sensitivity: the 35% comes from one spring pilot; Rs 600 is Ritu's figure.
    sens = []
    for prevents in (0.20, 0.35):
        for cost in (600, RETURN_COST):
            be = CALL_COST / (prevents * cost)
            called = pv >= be
            net = prevents * cost * yv[called].sum() - CALL_COST * called.sum()
            sens.append(dict(call_prevents=prevents, return_cost=cost, threshold=round(be, 3),
                             calls_per_month=round(called.sum() / months),
                             net_per_month=round(net / months)))
    rep["economics"]["sensitivity"] = sens

    # Hold vs call, per flagged order with return probability p (from the policy numbers):
    #   call: saves 0.35*p*1150 for Rs 45.
    #   hold: at best avoids returns only through the 12% who cancel -> 0.12*p*1150, and loses the
    #         sale on 0.12*(1-p) of good orders (lost margin, unknown) plus delivery delay for all.
    rep["hold_vs_call_at_p0.30"] = dict(call_net=round(0.35 * 0.30 * 1150 - 45),
                                        hold_best_case_saving_before_lost_sales=round(0.12 * 0.30 * 1150),
                                        hold_good_orders_cancelled_per_100_holds=round(100 * 0.12 * 0.70, 1))

    # Error analysis on the call list
    val = val.assign(score=pv)
    thr = be_call
    flagged = val[val.score >= thr]
    missed = val[(val.score < thr) & (val.returned == 1)]
    rep["errors"] = dict(
        flagged=len(flagged), flagged_precision=round(flagged.returned.mean(), 3),
        returns_caught=round(flagged.returned.sum() / yv.sum(), 3),
        false_alarm_rate=round(1 - flagged.returned.mean(), 3),
        missed_returns=len(missed),
        missed_profile=dict(first_time_customers=round((missed.customer_prior_orders == 0).mean(), 3),
                            no_prior_returns=round((missed.customer_prior_returns == 0).mean(), 3),
                            prepaid=round(missed.payment_mode.str.startswith("prepaid").mean(), 3)),
        shield_share_of_flagged=round((flagged.shield_member == "Y").mean(), 3),
    )
    # Segment AUCs, to know where the model is weak
    seg = {}
    for col in ("shield_member", "sales_channel", "payment_mode"):
        for v, g in val.groupby(col):
            if g.returned.nunique() == 2 and len(g) > 80:
                seg[f"{col}={v}"] = dict(n=len(g), rate=round(g.returned.mean(), 3),
                                         auc=round(roc_auc_score(g.returned, g.score), 3))
    first = val.customer_prior_orders == 0
    seg["first_order"] = dict(n=int(first.sum()), rate=round(val[first].returned.mean(), 3),
                              auc=round(roc_auc_score(val[first].returned, val[first].score), 3))
    rep["segments"] = seg

    # ---- Final model: refit on all clean history, score the dispatch snapshot ----
    final = make_model(chosen).fit(tr, tr.returned)
    te["score"] = final.predict_proba(te)[:, 1]
    sub = te[["order_id", "score"]].copy()
    sub["score"] = sub.score.round(6)
    ss = pd.read_csv(DATA / "sample_submission.csv")
    assert set(sub.order_id) == set(ss.order_id) and len(sub) == len(ss)
    sub = ss[["order_id"]].merge(sub, on="order_id", how="left")
    sub.to_csv(ROOT / "predictions.csv", index=False)
    rep["test_scoring"] = dict(rows=len(sub), mean_score=round(sub.score.mean(), 4),
                               share_above_call_threshold=round((sub.score >= be_call).mean(), 3),
                               expected_returns=round(sub.score.sum(), 1))
    if chosen == "logreg":
        names = final[0].get_feature_names_out()
        coef = final[-1].coef_[0]
        top = sorted(zip(names, coef), key=lambda x: -abs(x[1]))[:12]
        rep["top_drivers_logreg"] = [(n, round(float(c), 3)) for n, c in top]

    (REPORTS / "metrics.json").write_text(json.dumps(rep, indent=2, default=str))
    print(json.dumps(rep, indent=2, default=str))


if __name__ == "__main__":
    main()
