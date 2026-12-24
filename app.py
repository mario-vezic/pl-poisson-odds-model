import os
import numpy as np
import pandas as pd
from scipy.stats import poisson
from sklearn.linear_model import PoissonRegressor
from sklearn.model_selection import TimeSeriesSplit, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import log_loss
from scipy.optimize import minimize

df = pd.read_csv('C:/Users/Korisnik/Desktop/EPL Website Project/matches_2026_27.csv')

df['date'] = pd.to_datetime(df['date'])
df = df.sort_values(['date', 'home_team']).reset_index(drop=True)
df['match_id'] = df.index

home_cols = [
    "match_id", "date", "week", "home_team", "away_team",
    "home_goals", "away_goals", "home_goals_ht", "away_goals_ht",
    "home_xg", "away_xg", "home_shots", "away_shots",
    "home_shots_on_target", "away_shots_on_target",
    "home_corners", "away_corners", "home_fouls", "away_fouls",
    "home_yellow_cards", "away_yellow_cards", "home_red_cards", "away_red_cards"
]

away_cols = [
    "match_id", "date", "week", "away_team", "home_team",
    "away_goals", "home_goals", "away_goals_ht", "home_goals_ht",
    "away_xg", "home_xg", "away_shots", "home_shots",
    "away_shots_on_target", "home_shots_on_target",
    "away_corners", "home_corners", "away_fouls", "home_fouls",
    "away_yellow_cards", "home_yellow_cards", "away_red_cards", "home_red_cards"
]

shared_names = [
    "match_id", "date", "week", "team", "opponent",
    "gf", "ga", "gf_ht", "ga_ht",
    "xgf", "xga", "shots_f", "shots_a",
    "sot_f", "sot_a", "corners_f", "corners_a",
    "fouls_f", "fouls_a", "yellows_f", "yellows_a", "reds_f", "reds_a"
]

home_df = df[home_cols].copy()
home_df.columns = shared_names
home_df["is_home"] = 1

away_df = df[away_cols].copy()
away_df.columns = shared_names
away_df["is_home"] = 0

team_df = (
    pd.concat([home_df, away_df], ignore_index=True)
    .sort_values(["team", "date", "match_id"])
    .reset_index(drop=True)
)

team_df["rest_days"] = (
    team_df.groupby("team")["date"].diff().dt.days.fillna(7).clip(upper=14)
)

team_df["matches_last_14d"] = (
    team_df.set_index("date")
    .groupby("team")["match_id"]
    .rolling("14D")
    .count()
    .groupby(level=0)
    .shift(1)
    .fillna(0)
    .values
)

stats_cols = [
    "gf", "ga", "gf_ht", "ga_ht",
    "xgf", "xga", "shots_f", "shots_a",
    "sot_f", "sot_a", "corners_f", "corners_a",
    "fouls_f", "fouls_a", "yellows_f", "yellows_a",
    "reds_f", "reds_a"
]

for col in stats_cols:
    span_val = 18 if col in ["reds_f", "reds_a"] else 10
    team_df[f"{col}_ewma"] = (
        team_df.groupby("team")[col]
        .transform(lambda x: x.shift(1).ewm(span=span_val, min_periods=1).mean())
    )

venue_cols = ["xgf", "xga", "gf", "ga", "sot_f", "sot_a"]
for col in venue_cols:
    team_df[f"{col}_venue_ewma"] = (
        team_df.groupby(["team", "is_home"])[col]
        .transform(lambda x: x.shift(1).ewm(span=6, min_periods=1).mean())
    )

team_df["shot_acc_ewma"] = team_df["sot_f_ewma"] / (team_df["shots_f_ewma"] + 1e-5)
team_df["finishing_diff_ewma"] = team_df["gf_ewma"] - team_df["xgf_ewma"]

def compute_opponent_adjusted_ratings(df_matches, lr=0.06, home_adv=0.25):
    teams = pd.unique(df_matches[["home_team", "away_team"]].values.ravel())
    att = {t: 1.35 for t in teams}
    def_weakness = {t: 1.35 for t in teams}

    records = []
    for _, row in df_matches.iterrows():
        h, a = row["home_team"], row["away_team"]

        records.append({
            "match_id": row["match_id"],
            "home_att_rating": att[h],
            "home_def_weakness": def_weakness[h],
            "away_att_rating": att[a],
            "away_def_weakness": def_weakness[a],
        })

        if pd.isna(row["home_xg"]) or pd.isna(row["away_xg"]):
            continue

        exp_h = att[h] * (def_weakness[a] / 1.35) + home_adv
        exp_a = att[a] * (def_weakness[h] / 1.35)

        err_h = row["home_xg"] - exp_h
        err_a = row["away_xg"] - exp_a

        att[h] = max(0.3, att[h] + lr * err_h)
        def_weakness[a] = max(0.3, def_weakness[a] + lr * err_h)
        att[a] = max(0.3, att[a] + lr * err_a)
        def_weakness[h] = max(0.3, def_weakness[h] + lr * err_a)

    return pd.DataFrame(records)

ratings_df = compute_opponent_adjusted_ratings(df)

feature_cols = [
    c for c in team_df.columns
    if "_ewma" in c or c in ["rest_days", "matches_last_14d"]
]

home_feats = team_df[team_df["is_home"] == 1][["match_id"] + feature_cols].add_prefix("home_")
away_feats = team_df[team_df["is_home"] == 0][["match_id"] + feature_cols].add_prefix("away_")

model_df = (
    df.merge(home_feats, left_on="match_id", right_on="home_match_id")
      .merge(away_feats, left_on="match_id", right_on="away_match_id")
      .merge(ratings_df, on="match_id")
)

X_cols = [
    c for c in model_df.columns
    if "_ewma" in c or "_rating" in c or "_weakness" in c
    or "rest_days" in c or "matches_last_14d" in c
]

model_df = (
    model_df[model_df["week"] > 3]
    .dropna(subset=X_cols)
    .sort_values(["date", "match_id"])
    .reset_index(drop=True)
)

def dixon_coles_tau(x, y, lh, la, rho):
    if x == 0 and y == 0:
        return 1.0 - (lh * la * rho)
    elif x == 0 and y == 1:
        return 1.0 + (lh * rho)
    elif x == 1 and y == 0:
        return 1.0 + (la * rho)
    elif x == 1 and y == 1:
        return 1.0 - rho
    return 1.0

def fit_dixon_coles_rho(train_lh, train_la, train_hg, train_ag):
    def neg_log_lik(params):
        rho = params[0]
        ll = 0.0
        for lh, la, hg, ag in zip(train_lh, train_la, train_hg, train_ag):
            tau = dixon_coles_tau(hg, ag, lh, la, rho)
            if tau <= 1e-6:
                return 1e9
            ll += np.log(tau)
        return -ll

    res = minimize(neg_log_lik, x0=[-0.05], bounds=[(-0.25, 0.25)])
    return float(res.x[0])

def match_probs_from_lambdas(lh, la, rho=0.0, max_goals=9):
    h_probs = poisson.pmf(np.arange(max_goals), lh)
    a_probs = poisson.pmf(np.arange(max_goals), la)
    score_matrix = np.outer(h_probs, a_probs)

    for x in [0, 1]:
        for y in [0, 1]:
            score_matrix[x, y] *= dixon_coles_tau(x, y, lh, la, rho)

    p_home = np.tril(score_matrix, -1).sum()
    p_draw = np.trace(score_matrix)
    p_away = np.triu(score_matrix, 1).sum()

    total = p_home + p_draw + p_away
    return p_home / total, p_draw / total, p_away / total

def apply_dynamic_vig(p_h, p_d, p_a, base_margin=0.04, uncertainty_weight=0.025):
    probs = np.array([p_h, p_d, p_a])
    entropy = -np.sum(probs * np.log(probs + 1e-12)) / np.log(3)
    overround = 1.0 + base_margin + uncertainty_weight * (1.0 - entropy)

    vig_probs = probs * overround
    vig_odds = np.round(1.0 / vig_probs, 2)
    return vig_odds, round((overround - 1.0) * 100, 2)

def attach_pricing_columns(target_df, lh_arr, la_arr):
    target_df = target_df.copy()
    target_df["lambda_h"] = lh_arr
    target_df["lambda_a"] = la_arr

    probs = np.array([match_probs_from_lambdas(lh, la, rho=rho_hat) for lh, la in zip(lh_arr, la_arr)])
    target_df["true_p_H"] = probs[:, 0]
    target_df["true_p_D"] = probs[:, 1]
    target_df["true_p_A"] = probs[:, 2]

    target_df["fair_odds_H"] = np.round(1.0 / target_df["true_p_H"], 2)
    target_df["fair_odds_D"] = np.round(1.0 / target_df["true_p_D"], 2)
    target_df["fair_odds_A"] = np.round(1.0 / target_df["true_p_A"], 2)

    vig_results = [apply_dynamic_vig(ph, pd_, pa) for ph, pd_, pa in probs]
    target_df["vig_odds_H"] = [r[0][0] for r in vig_results]
    target_df["vig_odds_D"] = [r[0][1] for r in vig_results]
    target_df["vig_odds_A"] = [r[0][2] for r in vig_results]
    target_df["margin_pct"] = [r[1] for r in vig_results]
    return target_df, probs

completed_df = (
    model_df[model_df["home_goals"].notna()]
    .sort_values(["date", "match_id"])
    .reset_index(drop=True)
)
upcoming_df = (
    model_df[model_df["home_goals"].isna()]
    .sort_values(["date", "match_id"])
    .reset_index(drop=True)
)

split_idx = int(len(completed_df) * 0.8)
train_df = completed_df.iloc[:split_idx]
test_df = completed_df.iloc[split_idx:].copy()

tscv = TimeSeriesSplit(n_splits=5)

pipe_h = Pipeline([("scaler", StandardScaler()), ("model", PoissonRegressor(max_iter=1000))])
pipe_a = Pipeline([("scaler", StandardScaler()), ("model", PoissonRegressor(max_iter=1000))])

param_grid = {"model__alpha": [0.1, 1.0, 5.0, 10.0, 25.0]}

grid_h = GridSearchCV(pipe_h, param_grid, cv=tscv, scoring="neg_mean_poisson_deviance", n_jobs=-1)
grid_a = GridSearchCV(pipe_a, param_grid, cv=tscv, scoring="neg_mean_poisson_deviance", n_jobs=-1)

grid_h.fit(train_df[X_cols], train_df["home_goals"])
grid_a.fit(train_df[X_cols], train_df["away_goals"])

train_lh = grid_h.predict(train_df[X_cols])
train_la = grid_a.predict(train_df[X_cols])
rho_hat = fit_dixon_coles_rho(train_lh, train_la, train_df["home_goals"], train_df["away_goals"])
print(f"Estimated Dixon-Coles rho: {rho_hat:.4f}")

test_lh = grid_h.predict(test_df[X_cols])
test_la = grid_a.predict(test_df[X_cols])
test_df, test_probs = attach_pricing_columns(test_df, test_lh, test_la)

b365_raw = 1.0 / test_df[["B365CH", "B365CD", "B365CA"]].values
b365_fair = b365_raw / b365_raw.sum(axis=1, keepdims=True)

y_true_1x2 = test_df["result"].map({"H": 0, "D": 1, "A": 2}).values

eps = 1e-15
probs_clipped = np.clip(test_probs, eps, 1 - eps)
b365_clipped = np.clip(b365_fair, eps, 1 - eps)

test_df["model_log_loss"] = -np.log(probs_clipped[np.arange(len(y_true_1x2)), y_true_1x2])
test_df["b365_log_loss"] = -np.log(b365_clipped[np.arange(len(y_true_1x2)), y_true_1x2])
test_df["loss_diff"] = test_df["model_log_loss"] - test_df["b365_log_loss"]


y_true_onehot = np.eye(3)[y_true_1x2]
test_df["model_brier"] = np.sum((test_probs - y_true_onehot) ** 2, axis=1)
test_df["b365_brier"] = np.sum((b365_fair - y_true_onehot) ** 2, axis=1)
test_df["brier_diff"] = test_df["model_brier"] - test_df["b365_brier"]
test_df["status"] = "completed"

print(f"Out-of-Sample Model Log-Loss:  {test_df['model_log_loss'].mean():.4f}")
print(f"Out-of-Sample Bet365 Log-Loss: {test_df['b365_log_loss'].mean():.4f}")
print(f"Out-of-Sample Model Brier:     {test_df['model_brier'].mean():.4f}")
print(f"Out-of-Sample Bet365 Brier:    {test_df['b365_brier'].mean():.4f}")

grid_h.fit(completed_df[X_cols], completed_df["home_goals"])
grid_a.fit(completed_df[X_cols], completed_df["away_goals"])

if not upcoming_df.empty:
    up_lh = grid_h.predict(upcoming_df[X_cols])
    up_la = grid_a.predict(upcoming_df[X_cols])
    upcoming_df, _ = attach_pricing_columns(upcoming_df, up_lh, up_la)
    upcoming_df["status"] = "upcoming"
    print(f"\nPriced {len(upcoming_df)} upcoming fixtures for Matchweek {int(upcoming_df['week'].max())}!")
else:
    print("\nNo upcoming fixtures found in input file.")

export_cols = [
    "date", "week", "status", "home_team", "away_team",
    "lambda_h", "lambda_a",
    "true_p_H", "true_p_D", "true_p_A",
    "fair_odds_H", "fair_odds_D", "fair_odds_A",
    "vig_odds_H", "vig_odds_D", "vig_odds_A", "margin_pct",
    "result", "home_goals", "away_goals",
    "B365CH", "B365CD", "B365CA",
    "model_log_loss", "b365_log_loss", "loss_diff",
    "model_brier", "b365_brier", "brier_diff"
]

for col in export_cols:
    if col not in upcoming_df.columns:
        upcoming_df[col] = np.nan

master_df = pd.concat([test_df[export_cols], upcoming_df[export_cols]], ignore_index=True)
master_df["date"] = pd.to_datetime(master_df["date"]).dt.strftime("%Y-%m-%d")
master_df = master_df.sort_values(["week", "date", "home_team"], ascending=[False, True, True])

output_dir = r"C:\Users\Korisnik\Desktop\EPL Website Project\pl-odds-model\data"
os.makedirs(output_dir, exist_ok=True)

output_path = os.path.join(output_dir, "predictions_master.csv")
master_df.to_csv(output_path, index=False)
print(f"Saved {output_path} successfully!")
