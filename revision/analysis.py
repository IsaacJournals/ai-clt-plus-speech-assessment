"""Revision analyses for AI-CLT+ (JEET R1). Re-runs the adopted WavLM+ExtraTrees engine
and the RF/Ridge baselines exactly as in the released notebook, then adds:
 R1.1 adaptive feedback + difficulty trajectory from the ExtraTrees engine
 R1.1 ET bootstrap CIs and subgroup robustness
 R1.2 link between acoustic permutation importance and the ET engine (surrogate)
 R1.3 speaker-level (clustered) paired tests
 R1.6 multi-seed and speaker-grouped CV sensitivity
"""
import json, sys, numpy as np, pandas as pd
from scipy import stats
from scipy.stats import pearsonr, spearmanr
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.inspection import permutation_importance
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

SEED = 42
T = ["accuracy", "completeness", "fluency", "prosodic", "total"]
OUT = {}
meta = pd.read_csv("meta.csv", dtype={"utt_id": str, "speaker": str})
z = np.load("wavlm_emb.npz", allow_pickle=True)
emb = pd.DataFrame(z["emb"]); emb.insert(0, "utt_id", [str(i) for i in z["ids"]])
tr = meta[meta.split == "train"]; te = meta[meta.split == "test"]
trE = tr[["utt_id"] + T].merge(emb, on="utt_id"); teE = te[["utt_id"] + T].merge(emb, on="utt_id")
Etr = trE.drop(columns=["utt_id"] + T).values; Ete = teE.drop(columns=["utt_id"] + T).values
ytr = trE[T].values; yte = teE[T].values
te_info = te.set_index("utt_id").loc[teE.utt_id].reset_index()

def metrics(yt, yp):
    rows = []
    for j, t in enumerate(T):
        rows.append(dict(Target=t, MAE=mean_absolute_error(yt[:, j], yp[:, j]),
                         RMSE=mean_squared_error(yt[:, j], yp[:, j]) ** 0.5,
                         R2=r2_score(yt[:, j], yp[:, j]), r=pearsonr(yt[:, j], yp[:, j])[0],
                         rho=spearmanr(yt[:, j], yp[:, j])[0]))
    return pd.DataFrame(rows)

def et_model(seed=SEED, n=400):
    return MultiOutputRegressor(ExtraTreesRegressor(n_estimators=n, random_state=seed, n_jobs=-1,
                                                    min_samples_leaf=2, max_features=0.7))

MODE = sys.argv[1] if len(sys.argv) > 1 else "et"
if MODE == "feats":
    p_et = pd.read_csv("R_ET_test_predictions.csv", dtype={"utt_id": str})[T].values
    p_et_tr = pd.read_csv("R_ET_train_predictions.csv")[T].values
    OUT = {}
    spk = te_info.speaker.values
if MODE == "et":
  et = et_model(); et.fit(Etr, ytr); p_et = et.predict(Ete); p_et_tr = et.predict(Etr)
  pd.DataFrame(p_et_tr, columns=T).to_csv("R_ET_train_predictions.csv", index=False)
if MODE == "et":
  m_et = metrics(yte, p_et); m_et.to_csv("R_ET_metrics.csv", index=False)
  paper = {"accuracy": (0.840, 1.165, 0.427, .658), "completeness": (0.040, 0.505, 0.025, .451),
           "fluency": (0.671, 0.933, 0.571, .767), "prosodic": (0.698, 0.968, 0.544, .753),
           "total": (0.809, 1.130, 0.468, .691)}
  m_et["paper_MAE"] = [paper[t][0] for t in T]; m_et["paper_r"] = [paper[t][3] for t in T]
  print(m_et.round(4).to_string())
  OUT["et_mean"] = m_et[["MAE", "RMSE", "R2", "r", "rho"]].mean().round(4).to_dict()
  OUT["et_max_abs_dev_MAE"] = float((m_et.MAE - m_et.paper_MAE).abs().max())
  OUT["et_max_abs_dev_r"] = float((m_et.r - m_et.paper_r).abs().max())
  pd.DataFrame(p_et, columns=T).assign(utt_id=teE.utt_id.values).to_csv("R_ET_test_predictions.csv", index=False)

  # ---------- 2. Adaptive feedback with ET (R1.1, R1.5) ----------
  def feedback(s, low=5.5, med=7.5):
      s = dict(zip(T, s)); rec = []
      if s["accuracy"] < low: rec.append("Pronunciation repair")
      if s["fluency"] < low: rec.append("Fluency scaffold")
      if s["prosodic"] < low: rec.append("Prosody practice")
      if s["completeness"] < low: rec.append("Completeness practice")
      overall = np.mean([s[t] for t in T])
      lvl = "Scaffolded" if overall < low else ("Moderate" if overall < med else "Challenging")
      return lvl, (rec or ["Open-ended communicative task"])
  ex = []
  for i in range(10):
      lvl, rec = feedback(p_et[i]); ex.append(dict(utt_id=teE.utt_id[i], **{f"AI_{t}": round(p_et[i, j], 2) for j, t in enumerate(T)},
                                                **{f"H_{t}": yte[i, j] for j, t in enumerate(T)}, level=lvl, feedback=" | ".join(rec)))
  ex = pd.DataFrame(ex); ex.to_csv("R_ET_feedback_examples.csv", index=False); print(ex.to_string())
  # routing agreement on the full test set: rule applied to ET predictions vs to human ratings
  ai_lvl = [feedback(r)[0] for r in p_et]; h_lvl = [feedback(r)[0] for r in yte]
  ai_flag = {t: (p_et[:, j] < 5.5) for j, t in enumerate(T)}; h_flag = {t: (yte[:, j] < 5.5) for j, t in enumerate(T)}
  from sklearn.metrics import cohen_kappa_score, confusion_matrix
  cm = pd.crosstab(pd.Series(h_lvl, name="human"), pd.Series(ai_lvl, name="ET"))
  print(cm)
  OUT["routing"] = dict(agreement=float(np.mean(np.array(ai_lvl) == np.array(h_lvl))),
                        kappa=float(cohen_kappa_score(h_lvl, ai_lvl)),
                        human_levels=pd.Series(h_lvl).value_counts().to_dict(), et_levels=pd.Series(ai_lvl).value_counts().to_dict())
  fl = {}
  for t in ["accuracy", "fluency", "prosodic"]:
      a, h = ai_flag[t], h_flag[t]
      fl[t] = dict(human_low=int(h.sum()), et_low=int(a.sum()), both=int((a & h).sum()),
                   sensitivity=float((a & h).sum() / max(h.sum(), 1)), precision=float((a & h).sum() / max(a.sum(), 1)))
  OUT["remediation_flags"] = fl
  OUT["human_share_below_5.5"] = {t: float((yte[:, j] < 5.5).mean()) for j, t in enumerate(T)}
  OUT["human_share_atleast_7.5"] = {t: float((yte[:, j] >= 7.5).mean()) for j, t in enumerate(T)}
  OUT["human_total_median_test"] = float(np.median(yte[:, 4])); OUT["human_total_median_train"] = float(np.median(ytr[:, 4]))
  # difficulty trajectory (same rule as the paper, first 30 test utterances)
  D = 5.0; traj = []
  for k, sp in enumerate(p_et[:30, 4], 1):
      nd = float(np.clip(D + 0.15 * (sp - 7.0), 1, 10)); traj.append((k, sp, D, nd)); D = nd
  traj = pd.DataFrame(traj, columns=["step", "pred_total", "D_before", "D_after"]); traj.to_csv("R_ET_difficulty.csv", index=False)
  OUT["traj"] = dict(min_pred=float(traj.pred_total.min()), max_pred=float(traj.pred_total.max()), D_final=float(traj.D_after.iloc[-1]))
  plt.figure(figsize=(6.5, 4.2)); plt.plot(traj.step, traj.D_after, marker="o", ms=4)
  plt.xlabel("Interaction step"); plt.ylabel("Task-difficulty index D"); plt.grid(alpha=.25); plt.tight_layout()
  plt.savefig("Fig6_ET_difficulty.png", dpi=300); plt.close()

    # ---------- 3. ET bootstrap CIs (utterance and speaker-cluster) + subgroups ----------
  rng = np.random.default_rng(SEED); n = len(yte)
  spk = te_info.speaker.values; uspk = np.unique(spk); idx_by = {s: np.where(spk == s)[0] for s in uspk}
  boot = []
  for j, t in enumerate(T):
      mu, ru, mc, rc = [], [], [], []
      for _ in range(1000):
          i = rng.integers(0, n, n); mu.append(mean_absolute_error(yte[i, j], p_et[i, j])); ru.append(pearsonr(yte[i, j], p_et[i, j])[0])
      for _ in range(1000):
          ss = rng.choice(uspk, len(uspk)); i = np.concatenate([idx_by[s] for s in ss])
          mc.append(mean_absolute_error(yte[i, j], p_et[i, j])); rc.append(pearsonr(yte[i, j], p_et[i, j])[0])
      q = lambda v: np.percentile(v, [2.5, 97.5])
      boot.append(dict(Target=t, MAE=m_et.MAE[j], MAE_lo=q(mu)[0], MAE_hi=q(mu)[1], r=m_et.r[j], r_lo=q(ru)[0], r_hi=q(ru)[1],
                       MAE_clo=q(mc)[0], MAE_chi=q(mc)[1], r_clo=q(rc)[0], r_chi=q(rc)[1]))
  boot = pd.DataFrame(boot); boot.to_csv("R_ET_bootstrap.csv", index=False); print(boot.round(3).to_string())
  te_info["age_group"] = pd.cut(te_info.age, bins=[0, 12, 17, 200], labels=["Child", "Adolescent", "Adult"])
  sg = []
  for col in ["age_group", "gender"]:
      for g, d in te_info.groupby(col, observed=True):
          i = d.index.values
          sg.append(dict(group=str(g), N=len(i), MAE=mean_absolute_error(yte[i, 4], p_et[i, 4]), r=pearsonr(yte[i, 4], p_et[i, 4])[0]))
  sg = pd.DataFrame(sg); sg.to_csv("R_ET_subgroups.csv", index=False); print(sg.round(3).to_string())

# ---------- 4. Baselines + speaker-level paired tests (R1.3) ----------
have_feats = MODE == "feats"
if have_feats:
    F = pd.read_csv("acoustic_features.csv", dtype={"utt_id": str})
    md = meta.merge(F, on="utt_id")
    FC = [c for c in F.columns if c != "utt_id"]
    trF = md[md.split == "train"]; teF = md[md.split == "test"]
    Xtr = trF[FC].replace([np.inf, -np.inf], np.nan).fillna(0); Xte = teF[FC].replace([np.inf, -np.inf], np.nan).fillna(0)
    assert list(teF.utt_id) == list(teE.utt_id)
    rf = MultiOutputRegressor(RandomForestRegressor(n_estimators=300, random_state=SEED, n_jobs=-1, max_features="sqrt", min_samples_leaf=2))
    rf.fit(Xtr, trF[T].values.astype("float32")); p_rf = rf.predict(Xte)
    rd = MultiOutputRegressor(Pipeline([("s", StandardScaler()), ("m", Ridge(alpha=10.0))])); rd.fit(Xtr, trF[T].values.astype("float32")); p_rd = rd.predict(Xte)
    m_rf = metrics(yte, p_rf); m_rd = metrics(yte, p_rd)
    m_rf.to_csv("R_RF_metrics.csv", index=False); m_rd.to_csv("R_Ridge_metrics.csv", index=False)
    print("RF", m_rf.round(4).to_string()); print("Ridge", m_rd.round(4).to_string())
    st = []
    for name, pb in [("RF", p_rf), ("Ridge", p_rd)]:
        for j, t in enumerate(T):
            e_et = np.abs(yte[:, j] - p_et[:, j]); e_b = np.abs(yte[:, j] - pb[:, j])
            W, p_u = stats.wilcoxon(e_b, e_et)
            d = pd.DataFrame(dict(spk=spk, e_et=e_et, e_b=e_b)).groupby("spk").mean()
            Ws, p_s = stats.wilcoxon(d.e_b, d.e_et)
            st.append(dict(baseline=name, Target=t, base_MAE=e_b.mean(), ET_MAE=e_et.mean(), delta=e_b.mean() - e_et.mean(),
                           p_utt=p_u, p_spk=p_s, n_spk=len(d), spk_ET_better=int((d.e_et < d.e_b).sum())))
    st = pd.DataFrame(st); st.to_csv("R_speaker_level_tests.csv", index=False); print(st.to_string())
    # R1.2 surrogate: which acoustic cues track the ET engine's fluency output?
    j = T.index("fluency")
    sur = RandomForestRegressor(n_estimators=300, random_state=SEED, n_jobs=-1, min_samples_leaf=2, max_features="sqrt")
    sur.fit(Xtr, p_et_tr[:, j])
    pi = permutation_importance(sur, Xte, p_et[:, j], n_repeats=10, random_state=SEED, n_jobs=-1)
    imp = pd.Series(pi.importances_mean, index=FC).sort_values(ascending=False)
    imp.head(10).to_csv("R_surrogate_ET_fluency_importance.csv"); print(imp.head(10))
    OUT["surrogate_fidelity_r2"] = float(r2_score(p_et[:, j], sur.predict(Xte)))
    dur = teF.duration.values
    OUT["spearman_duration"] = dict(human_fluency=float(spearmanr(dur, yte[:, j])[0]), et_fluency=float(spearmanr(dur, p_et[:, j])[0]))
    hum = RandomForestRegressor(n_estimators=300, random_state=SEED, n_jobs=-1, min_samples_leaf=2, max_features="sqrt").fit(Xtr, trF.fluency.values)
    pih = permutation_importance(hum, Xte, teF.fluency.values, n_repeats=10, random_state=SEED, n_jobs=-1)
    ih = pd.Series(pih.importances_mean, index=FC).sort_values(ascending=False)
    OUT["paper_top8_reproduced"] = list(ih.head(8).index); OUT["duration_imp_reproduced"] = float(ih["duration"])
    OUT["surrogate_top8"] = list(imp.head(8).index)
    OUT["top8_overlap"] = len(set(ih.head(8).index) & set(imp.head(8).index))

  # ---------- 5. Seed and split sensitivity (R1.6) ----------
if MODE == "et":
  seeds = []
  for s in [0, 1, 7, 123, 2024]:
      mm = et_model(seed=s); mm.fit(Etr, ytr); seeds.append(metrics(yte, mm.predict(Ete)).assign(seed=s))
  seeds = pd.concat(seeds); seeds.to_csv("R_ET_seeds.csv", index=False)
  OUT["seed_sd"] = seeds.groupby("Target")[["MAE", "r"]].std().round(4).to_dict()
  OUT["seed_mean_RMSE_range"] = [float(seeds.groupby("seed").RMSE.mean().min()), float(seeds.groupby("seed").RMSE.mean().max())]
  OUT["seed_mean_R2_range"] = [float(seeds.groupby("seed").R2.mean().min()), float(seeds.groupby("seed").R2.mean().max())]
  Eall = np.vstack([Etr, Ete]); yall = np.vstack([ytr, yte]); gall = np.concatenate([tr.set_index("utt_id").loc[trE.utt_id].speaker.values, spk])
  cv = []
  for k, (a, b) in enumerate(GroupKFold(n_splits=5).split(Eall, yall, gall)):
      mm = et_model(); mm.fit(Eall[a], yall[a]); cv.append(metrics(yall[b], mm.predict(Eall[b])).assign(fold=k))
  cv = pd.concat(cv); cv.to_csv("R_ET_groupcv.csv", index=False)
  OUT["cv_by_target"] = {t: {k: round(float(cv[cv.Target == t][k].mean()), 3) for k in ["MAE", "RMSE", "R2", "r"]} for t in T}
  OUT["cv_mean"] = {k: [float(cv.groupby("fold")[k].mean().mean()), float(cv.groupby("fold")[k].mean().std())] for k in ["MAE", "RMSE", "R2", "r"]}
json.dump(OUT, open("R_summary.json" if MODE == "et" else "R_summary_feats.json", "w"), indent=1, default=str)
print(json.dumps(OUT, indent=1, default=str))
