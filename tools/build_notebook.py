"""Builds notebooks/football_xt_bangla_report.ipynb (sectioned, self-contained). Run: python tools/build_notebook.py"""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
C = []


def md(s):
    C.append(nbf.v4.new_markdown_cell(s.strip()))


def code(s):
    C.append(nbf.v4.new_code_cell(s.strip()))


md("""
# ⚽ Football xG + Expected Threat (xT) → automatic Bangla match report

Event data → own **xG model** (LightGBM, benchmarked against StatsBomb's xG) → **xT grid** → match analysis
(shot map, xG race, pass networks, xT leaders) → a **Bangla match report + Facebook post** written by an LLM from
**computed facts only**. Every number in the text is checked against those facts.

| Step | What happens |
|---|---|
| Data | **StatsBomb Open Data**, all men's competitions (~3,000 matches). Each competition-season is cached in your bucket |
| xG | distance/angle baseline · **LightGBM** with freeze-frame features (defenders in the shot cone, keeper position) · StatsBomb xG as benchmark, all on held-out matches |
| xT | 16×12 Expected Threat grid (Karun Singh's method) from all passes and carries |
| Match | shot map, xG race, pass networks, players who add the most xT, team stats |
| Report | facts JSON → LLM (Claude / OpenAI-compatible / local Qwen / no-LLM template) → **number check** → one repair round |

**Kaggle settings:** Internet **On** · GPU T4 (needed only for the local LLM) · Add-ons → Google Cloud Services → Cloud Storage.
Optional secret: `ANTHROPIC_API_KEY` (best Bangla) or `OPENAI_API_KEY`. Runtime ≈ 20–30 min the first time, a few minutes after.

*Data: StatsBomb Open Data. Use follows StatsBomb's Public Data User Agreement; always credit StatsBomb.*
""")

md("## 1 · Setup")
code("""
!pip install -q mplsoccer lightgbm tabulate 2>&1 | tail -1
import hashlib, io, json, math, os, re, shutil, time, warnings, zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
from IPython.display import Markdown, display
from mplsoccer import Pitch, VerticalPitch
from requests.adapters import HTTPAdapter
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from urllib3.util.retry import Retry

warnings.filterwarnings("ignore")
pd.set_option("display.precision", 3)
print("lightgbm", lgb.__version__)
""")

md("## 2 · Config\nChange only this cell.")
code("""
CFG = dict(
    project_id="mimic-cxr-training",            # your GCP project (bucket for checkpoints)
    bucket="mimic-cxr-training-mimic-ckpt",     # reused private bucket; prefix keeps projects apart
    prefix="football-xt",
    use_gcs=True,
    gender="male",                              # competitions used to train xG / xT
    competitions=None,                          # None = all of that gender, or e.g. [(43, 106), (55, 282)]
    seed=42,
    # match for the report (looked up by names; first match if not found)
    match=dict(competition="FIFA World Cup", season="2022", home="Argentina", away="France"),
    # LLM: "auto" = Claude if ANTHROPIC_API_KEY secret, else OpenAI-compatible if OPENAI_API_KEY + llm_model,
    #      else local Qwen3-4B on GPU, else a fixed Bangla template (no LLM)
    llm_backend="auto",
    llm_model="",                               # e.g. "claude-sonnet-5-5" or your OpenAI-compatible model name
    openai_base_url="",                         # e.g. Gemini/Groq/OpenRouter OpenAI-compatible endpoint
    local_model="Qwen/Qwen3-4B",
    regenerate_report=False,                    # True = write a new report even if one is saved
)
OUT = Path("outputs").resolve()
for d in ("cache", "models", "results/figures", "report"):
    (OUT / d).mkdir(parents=True, exist_ok=True)
print("outputs ->", OUT)
""")

md("## 3 · Checkpoint store\nGCS bucket when the Kaggle add-on is attached, otherwise a local folder. Downloads, models, "
   "the xT grid and reports are all saved here, so a rerun loads them instead of recomputing.")
code("""
def gcs_credentials():
    if "KAGGLE_USER_SECRETS_TOKEN" not in os.environ:
        return None
    from kaggle_secrets import UserSecretsClient
    if "GCS" in os.environ.get("KAGGLE_KERNEL_INTEGRATIONS", "").upper().split(":"):
        from kaggle_gcp import KaggleKernelCredentials
        from kaggle_secrets import GcpTarget
        return KaggleKernelCredentials(target=GcpTarget.GCS)
    from google.oauth2.credentials import Credentials            # "Google Cloud SDK" add-on
    return Credentials.from_authorized_user_info(json.loads(UserSecretsClient().get_gcloud_credential()))


class Store:
    def __init__(self, cfg):
        self.prefix, self.bucket, self.local = cfg["prefix"], None, OUT / "store"
        if not cfg["use_gcs"]:
            return
        try:
            from google.api_core import exceptions as gexc
            from google.cloud import storage
            client = storage.Client(project=cfg["project_id"], credentials=gcs_credentials())
            b = client.bucket(cfg["bucket"])
            try:
                exists = b.exists()
            except gexc.Forbidden:
                exists = True
            if not exists:
                b.iam_configuration.uniform_bucket_level_access_enabled = True
                b.iam_configuration.public_access_prevention = "enforced"
                b = client.create_bucket(b, location="US")
            self.bucket = b
            print(f"✅ checkpoints -> gs://{cfg['bucket']}/{self.prefix}")
        except Exception as e:
            print(f"⚠️ GCS unavailable ({type(e).__name__}: {str(e)[:150]}) -> local {self.local}")

    def put(self, local, key):
        if self.bucket:
            self.bucket.blob(f"{self.prefix}/{key}").upload_from_filename(str(local), timeout=600)
        else:
            (self.local / key).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(local, self.local / key)

    def get(self, key, local) -> bool:
        Path(local).parent.mkdir(parents=True, exist_ok=True)
        if self.bucket:
            bl = self.bucket.blob(f"{self.prefix}/{key}")
            if not bl.exists():
                return False
            bl.download_to_filename(str(local), timeout=600)
            return True
        src = self.local / key
        if src.exists() and src.resolve() != Path(local).resolve():
            shutil.copy2(src, local)
        return src.exists()


store = Store(CFG)
""")

md("## 4 · Download StatsBomb Open Data (resumable)\nEach competition-season becomes one shard (shots, passes/carries, "
   "matches) in the bucket. A rerun only downloads shards that are missing.")
code("""
BASE = "https://raw.githubusercontent.com/statsbomb/open-data/master/data"
HTTP = requests.Session()
HTTP.mount("https://", HTTPAdapter(pool_maxsize=32, max_retries=Retry(total=6, backoff_factor=1,
                                                                     status_forcelist=(429, 500, 502, 503, 504))))


def get_json(path):
    r = HTTP.get(f"{BASE}/{path}", timeout=90)
    r.raise_for_status()
    return r.json()


POSTS = ((120.0, 36.0), (120.0, 44.0))
SET_PIECES = {"Corner", "Free Kick", "Throw-in", "Goal Kick", "Kick Off"}


def _in_triangle(p, a, b, c):
    def s(p1, p2, p3):
        return (p1[0] - p3[0]) * (p2[1] - p3[1]) - (p2[0] - p3[0]) * (p1[1] - p3[1])
    d1, d2, d3 = s(p, a, b), s(p, b, c), s(p, c, a)
    return not ((d1 < 0 or d2 < 0 or d3 < 0) and (d1 > 0 or d2 > 0 or d3 > 0))


def shot_features(e, passes):
    s, (x, y) = e["shot"], e["location"][:2]
    ff = s.get("freeze_frame") or []
    opp = [p["location"] for p in ff if not p["teammate"] and p.get("position", {}).get("name") != "Goalkeeper"]
    gk = next((p["location"] for p in ff if not p["teammate"] and p.get("position", {}).get("name") == "Goalkeeper"), None)
    a1 = math.atan2(POSTS[0][1] - y, POSTS[0][0] - x)
    a2 = math.atan2(POSTS[1][1] - y, POSTS[1][0] - x)
    kp = passes.get(s.get("key_pass_id"), {})
    assist = ("cross" if kp.get("cross") else "through_ball" if kp.get("technique", {}).get("name") == "Through Ball"
              else "cut_back" if kp.get("cut_back") else kp.get("height", {}).get("name", "none") if kp else "none")
    return dict(
        x=x, y=y, distance=math.hypot(120 - x, 40 - y), angle=abs(a2 - a1),
        body=s.get("body_part", {}).get("name", "Other"), technique=s.get("technique", {}).get("name", "Normal"),
        stype=s.get("type", {}).get("name", "Open Play"), pattern=e.get("play_pattern", {}).get("name", "Regular Play"),
        assist=assist, under_pressure=int(bool(e.get("under_pressure"))), first_time=int(bool(s.get("first_time"))),
        one_on_one=int(bool(s.get("one_on_one"))), open_goal=int(bool(s.get("open_goal"))),
        follows_dribble=int(bool(s.get("follows_dribble"))), has_ff=int(bool(ff)),
        n_def_cone=sum(_in_triangle(o, (x, y), *POSTS) for o in opp) if ff else np.nan,
        n_def_3=sum(math.hypot(o[0] - x, o[1] - y) < 3 for o in opp) if ff else np.nan,
        gk_dist_goal=math.hypot(120 - gk[0], 40 - gk[1]) if gk else np.nan,
        gk_in_cone=int(_in_triangle(gk, (x, y), *POSTS)) if gk else np.nan,
    )


def parse_match(mid):
    ev = get_json(f"events/{mid}.json")
    passes = {e["id"]: e["pass"] for e in ev if e["type"]["name"] == "Pass"}
    shots, moves = [], []
    for e in ev:
        t = e["type"]["name"]
        if t == "Shot" and e.get("location"):
            s = e["shot"]
            shots.append(dict(match_id=mid, period=e["period"], minute=e["minute"], team_id=e["team"]["id"],
                              goal=int(s.get("outcome", {}).get("name") == "Goal"), sb_xg=s.get("statsbomb_xg", np.nan),
                              **shot_features(e, passes)))
        elif t in ("Pass", "Carry") and e.get("location") and e["period"] <= 4:
            p = e.get("pass") or e.get("carry")
            if not p or not p.get("end_location"):
                continue
            ptype = p.get("type", {}).get("name") if t == "Pass" else None
            moves.append((mid, e["team"]["id"], e["period"], *e["location"][:2], *p["end_location"][:2],
                          int(t == "Carry"), int("outcome" not in p), int(ptype not in SET_PIECES)))
    return shots, moves


def build_shard(cid, sid):
    key = f"data/shards/{cid}_{sid}"
    loc = OUT / "cache" / f"{cid}_{sid}"
    if all(store.get(f"{key}/{n}.parquet", loc / f"{n}.parquet") for n in ("matches", "shots", "moves")):
        return "cached"
    ms = get_json(f"matches/{cid}/{sid}.json")
    with ThreadPoolExecutor(16) as ex:
        parts = list(ex.map(parse_match, [m["match_id"] for m in ms]))
    loc.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([s for p in parts for s in p[0]]).to_parquet(loc / "shots.parquet", index=False)
    pd.DataFrame([m for p in parts for m in p[1]], columns=["match_id", "team_id", "period", "x0", "y0", "x1", "y1",
                                                           "carry", "success", "open_play"]).astype(
        {"x0": "float32", "y0": "float32", "x1": "float32", "y1": "float32", "carry": "int8", "success": "int8",
         "open_play": "int8", "period": "int8"}).to_parquet(loc / "moves.parquet", index=False)
    pd.DataFrame([dict(match_id=m["match_id"], competition_id=cid, season_id=sid, date=m["match_date"],
                       home=m["home_team"]["home_team_name"], away=m["away_team"]["away_team_name"],
                       home_id=m["home_team"]["home_team_id"], away_id=m["away_team"]["away_team_id"],
                       home_score=m["home_score"], away_score=m["away_score"],
                       stage=m.get("competition_stage", {}).get("name", "")) for m in ms]).to_parquet(
        loc / "matches.parquet", index=False)
    for n in ("shots", "moves", "matches"):                      # matches last = commit marker
        store.put(loc / f"{n}.parquet", f"{key}/{n}.parquet")
    return "downloaded"


comps = pd.DataFrame(get_json("competitions.json"))
comps = comps[comps.competition_gender == CFG["gender"]]
if CFG["competitions"]:
    comps = comps[[(c, s) in set(map(tuple, CFG["competitions"])) for c, s in zip(comps.competition_id, comps.season_id)]]
status, t0 = {}, time.time()
for i, r in enumerate(comps.itertuples(), 1):
    status[(r.competition_id, r.season_id)] = st = build_shard(r.competition_id, r.season_id)
    if st == "downloaded":
        print(f"[{i}/{len(comps)}] {r.competition_name} {r.season_name}: downloaded ({time.time() - t0:.0f}s)")
n_cached = sum(v == "cached" for v in status.values())
print(f"✅ {len(status)} competition-seasons | {n_cached} loaded from the checkpoint, {len(status) - n_cached} downloaded now")


def load(name):
    return pd.concat([pd.read_parquet(OUT / "cache" / f"{c}_{s}" / f"{name}.parquet") for c, s in status], ignore_index=True)


matches, shots, moves = load("matches"), load("shots"), load("moves")
names = comps.set_index(["competition_id", "season_id"])
overview = matches.groupby(["competition_id", "season_id"]).size().rename("matches").to_frame().join(
    shots.merge(matches[["match_id", "competition_id", "season_id"]]).groupby(["competition_id", "season_id"]).size().rename("shots"))
overview.index = [f"{names.loc[i, 'competition_name']} {names.loc[i, 'season_name']}" for i in overview.index]
print(f"{len(matches):,} matches | {len(shots):,} shots | {len(moves):,} passes + carries")
overview.sort_values("matches", ascending=False).head(15)
""")

md("## 5 · Shot data + split by match\nPenalties get a fixed xG (their training-set conversion rate); the models learn all other "
   "shots. Matches are split 80/10/10, so every shot of a match is in one split only.")
code("""
CATS = ["body", "technique", "stype", "pattern", "assist"]
NUM = ["x", "y", "distance", "angle", "under_pressure", "first_time", "one_on_one", "open_goal", "follows_dribble",
       "has_ff", "n_def_cone", "n_def_3", "gk_dist_goal", "gk_in_cone"]
b = shots.match_id.map(lambda m: int(hashlib.md5(str(m).encode()).hexdigest(), 16) % 100)
shots["split"] = np.select([b < 80, b < 90], ["train", "val"], "test")
shots["penalty"] = (shots.stype == "Penalty").astype(int)
sh = shots[(shots.penalty == 0) & (shots.period <= 4)].copy()
PEN_XG = float(shots[(shots.penalty == 1) & (shots.period <= 4) & (shots.split == "train")].goal.mean())
PEN_XG = PEN_XG if PEN_XG == PEN_XG else 0.76                   # no training penalties -> usual conversion rate
CAT_LEVELS = {c: sorted(sh[c].astype(str).unique()) for c in CATS}


def X_of(d):
    X = d[NUM].astype(float).copy()
    for c in CATS:
        X[c] = pd.Categorical(d[c].astype(str), categories=CAT_LEVELS[c])
    return X


tr, va, te = (sh[sh.split == s] for s in ("train", "val", "test"))
print(f"penalty xG = {PEN_XG:.3f} (from {int(((shots.penalty == 1) & (shots.split == 'train')).sum())} training penalties)")
pd.DataFrame({s: {"shots": len(d), "goals": int(d.goal.sum()), "goal rate": d.goal.mean(), "matches": d.match_id.nunique()}
              for s, d in (("train", tr), ("val", va), ("test", te))}).T
""")

md("## 6 · Train xG (resumable)\n- **Baseline:** logistic regression on distance + angle + header.\n"
   "- **LightGBM:** all features, early stopping on the validation matches. The model and its per-round validation "
   "log-loss are saved to the bucket; a rerun loads them and shows the saved history (★ = best round).")
code("""
fp = hashlib.md5((str(len(sh)) + str(sorted(status)) + str(int(sh.goal.sum()))).encode()).hexdigest()[:8]
MKEY = f"models/xg_lgbm_{fp}"
mloc, hloc = OUT / "models/xg_lgbm.txt", OUT / "models/xg_lgbm_history.json"
if store.get(f"{MKEY}.txt", mloc) and store.get(f"{MKEY}_history.json", hloc):
    xg_model = lgb.Booster(model_file=str(mloc))
    hist = json.loads(hloc.read_text())
    print(f"↻ loaded xG model from checkpoint ({hist['best_iteration']} rounds) -> nothing to retrain")
    src = "checkpoint"
else:
    ev = {}
    params = dict(objective="binary", learning_rate=0.03, num_leaves=31, min_data_in_leaf=80, feature_fraction=0.8,
                  bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, seed=CFG["seed"])
    dtr = lgb.Dataset(X_of(tr), tr.goal, categorical_feature=CATS, free_raw_data=False)
    dva = lgb.Dataset(X_of(va), va.goal, reference=dtr, categorical_feature=CATS)
    xg_model = lgb.train(params, dtr, 3000, valid_sets=[dtr, dva], valid_names=["train", "val"],
                         callbacks=[lgb.early_stopping(150, verbose=False), lgb.record_evaluation(ev), lgb.log_evaluation(250)])
    xg_model.save_model(str(mloc), num_iteration=xg_model.best_iteration)
    hist = {"best_iteration": xg_model.best_iteration, "train": ev["train"]["binary_logloss"],
            "val": ev["val"]["binary_logloss"], "pen_xg": PEN_XG, "cat_levels": CAT_LEVELS}
    hloc.write_text(json.dumps(hist))
    store.put(mloc, f"{MKEY}.txt"); store.put(hloc, f"{MKEY}_history.json")
    src = "this session"
    print(f"✅ trained: best round {xg_model.best_iteration}")
steps = sorted(set(np.linspace(1, len(hist["val"]), 12).astype(int)) | {hist["best_iteration"]})
history = pd.DataFrame({"round": steps, "train_logloss": [hist["train"][s - 1] for s in steps],
                        "val_logloss": [hist["val"][s - 1] for s in steps]})
history["best"] = np.where(history["round"] == hist["best_iteration"], "★", "")
history["source"] = src
display(history)

base_cols = ["distance", "angle"]
lr = LogisticRegression(max_iter=1000).fit(np.c_[tr[base_cols], tr.body.eq("Head")], tr.goal)


def xg_predict(d):
    \"\"\"Our xG for any shot table (penalties -> fixed penalty xG).\"\"\"
    p = xg_model.predict(X_of(d))
    return np.where(d.stype.eq("Penalty"), PEN_XG, p)
""")

md("## 7 · How good is our xG? (held-out matches)\nLower log-loss / Brier is better. StatsBomb's own xG is a strong "
   "commercial model, so getting close to it is the goal.")
code("""
P = {"Distance + angle (logistic)": lr.predict_proba(np.c_[te[base_cols], te.body.eq("Head")])[:, 1],
     "LightGBM (ours)": xg_model.predict(X_of(te)),
     "StatsBomb xG (benchmark)": te.sb_xg.fillna(te.sb_xg.mean()).clip(1e-4, 1 - 1e-4).values}
xg_eval = pd.DataFrame({m: {"log loss": log_loss(te.goal, p), "Brier": brier_score_loss(te.goal, p),
                            "AUROC": roc_auc_score(te.goal, p), "mean xG": p.mean(), "goal rate": te.goal.mean()}
                        for m, p in P.items()}).T
fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
for m, p in P.items():
    q = pd.qcut(p, 10, duplicates="drop")
    c = pd.DataFrame({"p": p, "y": te.goal.values}).groupby(q, observed=True).mean()
    ax[0].plot(c.p, c.y, marker="o", label=m)
ax[0].plot([0, .8], [0, .8], "k--", lw=.8); ax[0].set(title="Calibration (test matches)", xlabel="predicted xG", ylabel="goal rate")
ax[0].legend(fontsize=8); ax[0].grid(alpha=.3)
imp = pd.Series(xg_model.feature_importance("gain"), index=xg_model.feature_name()).sort_values()
imp.tail(12).plot.barh(ax=ax[1], color="#2a9d8f"); ax[1].set_title("LightGBM feature importance (gain)")
plt.tight_layout(); plt.savefig(OUT / "results/figures/xg_model.png", dpi=120); plt.show()
print(f"test: {len(te):,} non-penalty shots from {te.match_id.nunique()} unseen matches")
xg_eval
""")

md("## 8 · Expected Threat (xT) grid\nThe pitch is split into 16×12 zones. For every zone: how often the team shoots vs moves "
   "the ball, the chance a shot scores, and where successful moves go. Solving these together gives the value of having "
   "the ball in each zone. Saved to the bucket.")
code("""
NX, NY = 16, 12


def zone(x, y):
    ix = np.clip((np.asarray(x) / (120 / NX)).astype(int), 0, NX - 1)
    iy = np.clip((np.asarray(y) / (80 / NY)).astype(int), 0, NY - 1)
    return iy * NX + ix


XT_KEY = f"models/xt_grid_{fp}.npy"
xt_loc = OUT / "models/xt_grid.npy"
if store.get(XT_KEY, xt_loc):
    XT = np.load(xt_loc)
    print("↻ loaded xT grid from checkpoint")
else:
    mv = moves[moves.open_play == 1]
    s_op = shots[(shots.stype == "Open Play") & (shots.period <= 4)]
    z0, z1 = zone(mv.x0, mv.y0), zone(mv.x1, mv.y1)
    n_move = np.bincount(z0, minlength=NX * NY).astype(float)
    zs = zone(s_op.x, s_op.y)
    n_shot = np.bincount(zs, minlength=NX * NY).astype(float)
    n_goal = np.bincount(zs, weights=s_op.goal, minlength=NX * NY)
    ok = mv.success.values == 1
    T = np.zeros((NX * NY, NX * NY))
    np.add.at(T, (z0[ok], z1[ok]), 1)
    T /= np.maximum(n_move, 1)[:, None]                          # failed moves -> possession lost (value 0)
    tot = np.maximum(n_shot + n_move, 1)
    s_prob, m_prob, g_prob = n_shot / tot, n_move / tot, np.where(n_shot > 0, n_goal / np.maximum(n_shot, 1), 0)
    xt = np.zeros(NX * NY)
    for it in range(100):
        new = s_prob * g_prob + m_prob * (T @ xt)
        if np.abs(new - xt).max() < 1e-7:
            break
        xt = new
    XT = new.reshape(NY, NX)
    np.save(xt_loc, XT); store.put(xt_loc, XT_KEY)
    print(f"✅ xT converged after {it + 1} iterations from {len(mv):,} moves and {len(s_op):,} shots")
pitch = Pitch(pitch_type="statsbomb", line_zorder=2)
fig, ax = pitch.draw(figsize=(10, 6.5))
bs = pitch.bin_statistic(np.array([0.0]), np.array([0.0]), statistic="count", bins=(NX, NY))
bs["statistic"] = XT
hm = pitch.heatmap(bs, ax=ax, cmap="YlOrRd", edgecolors="#ffffff55")
pitch.label_heatmap(bs, ax=ax, str_format="{:.2f}", fontsize=7, color="black", ha="center", va="center")
ax.set_title("Expected Threat: value of having the ball in each zone (attacking →)", fontsize=12)
plt.savefig(OUT / "results/figures/xt_grid.png", dpi=120, bbox_inches="tight"); plt.show()
""")

md("## 9 · Pick the match")
code("""
mm = matches.merge(comps[["competition_id", "season_id", "competition_name", "season_name"]])
q = CFG["match"]
hit = mm[(mm.competition_name == q["competition"]) & (mm.season_name == q["season"]) &
         (mm.home == q["home"]) & (mm.away == q["away"])]
M = (hit if len(hit) else mm).iloc[0]
if not len(hit):
    print("⚠️ match not found -> using", M.home, "vs", M.away)
MID = int(M.match_id)
EV = get_json(f"events/{MID}.json")
LINEUPS = get_json(f"lineups/{MID}.json")
print(f"{M.competition_name} {M.season_name} · {M.stage} · {M.date}: {M.home} {M.home_score}-{M.away_score} {M.away}"
      f" | {len(EV):,} events")
""")

md("## 10 · Match analysis\nShots with our xG, goals, shoot-out, team stats and the players whose passes and carries "
   "added the most xT.")
code("""
pos = {}
for t in LINEUPS:
    for p in t["lineup"]:
        pos[p["player_id"]] = dict(name=p["player_name"], nick=p.get("player_nickname") or p["player_name"],
                                   number=p.get("jersey_number"), team=t["team_name"])
nick = lambda pid: pos.get(pid, {}).get("nick", str(pid))
teams = [M.home, M.away]
passes_by_id = {e["id"]: e["pass"] for e in EV if e["type"]["name"] == "Pass"}
passer = {e["id"]: e["player"]["id"] for e in EV if e["type"]["name"] == "Pass" and e.get("player")}
srows = []
for e in EV:
    if e["type"]["name"] == "Shot":
        s = e["shot"]
        srows.append(dict(idx=e["index"], team=e["team"]["name"], player=nick(e["player"]["id"]), minute=e["minute"],
                          period=e["period"],
                          outcome=s.get("outcome", {}).get("name"), sb_xg=s.get("statsbomb_xg"),
                          goal=int(s.get("outcome", {}).get("name") == "Goal"),
                          assist_by=nick(passer[s["key_pass_id"]]) if s.get("key_pass_id") in passer else None,
                          **shot_features(e, passes_by_id)))
S = pd.DataFrame(srows)
S["xg"] = xg_predict(S)
inplay, shootout = S[S.period <= 4].copy(), S[S.period == 5]
own = [dict(team=e["team"]["name"], minute=e["minute"], player=nick(e["player"]["id"]) if e.get("player") else "")
       for e in EV if e["type"]["name"] == "Own Goal For"]
goals = [dict(minute=int(r.minute) + 1, team=r.team, scorer=r.player,             # +1: broadcast minute (22:30 -> 23')
              assist=r.assist_by if isinstance(r.assist_by, str) else None,
              penalty=r.stype == "Penalty", xg=round(float(r.xg), 2))
         for r in inplay[inplay.goal == 1].itertuples()] + \\
        [dict(minute=o["minute"] + 1, team=o["team"], scorer="own goal", assist=None, penalty=False, xg=None) for o in own]
goals = sorted(goals, key=lambda g: g["minute"])
score = {t: sum(g["team"] == t for g in goals) for t in teams}
pens = {t: int(shootout[shootout.team == t].goal.sum()) for t in teams} if len(shootout) else None

P_ = [e for e in EV if e["type"]["name"] == "Pass" and e["period"] <= 4]
ok_pass = lambda e: "outcome" not in e["pass"]
stats = {t: {
    "goals": score[t], "shots": int((inplay.team == t).sum()),
    "on target": int(inplay[(inplay.team == t) & inplay.outcome.isin(["Goal", "Saved", "Saved To Post"])].shape[0]),
    "xG (ours)": round(float(inplay[inplay.team == t].xg.sum()), 2),
    "xG (StatsBomb)": round(float(inplay[inplay.team == t].sb_xg.sum()), 2),
    "big chances (xG≥0.3)": int(((inplay.team == t) & (inplay.xg >= 0.3)).sum()),
    "passes": sum(e["team"]["name"] == t for e in P_),
    "pass accuracy %": round(100 * float(np.mean([ok_pass(e) for e in P_ if e["team"]["name"] == t])), 1),
    "share of passes %": round(100 * sum(e["team"]["name"] == t for e in P_) / max(len(P_), 1), 1),
} for t in teams}
team_stats = pd.DataFrame(stats)

xt_flat = XT.ravel()
xt_rows = []
for e in EV:
    t = e["type"]["name"]
    if t in ("Pass", "Carry") and e["period"] <= 4 and e.get("location"):
        p = e.get("pass") or e.get("carry")
        if t == "Pass" and ("outcome" in p or p.get("type", {}).get("name") in SET_PIECES):
            continue
        (x0, y0), (x1, y1) = e["location"][:2], p["end_location"][:2]
        xt_rows.append(dict(team=e["team"]["name"], player=nick(e["player"]["id"]), kind=t,
                            xt=float(xt_flat[zone(x1, y1)] - xt_flat[zone(x0, y0)])))
XTP = pd.DataFrame(xt_rows)
xt_top = (XTP.groupby(["team", "player"]).xt.agg(["sum", "count"]).rename(columns={"sum": "xT added", "count": "actions"})
          .reset_index().sort_values("xT added", ascending=False))
xt_top["xT added"] = xt_top["xT added"].round(3)
print("Score:", " - ".join(f"{t} {score[t]}" for t in teams), f"| shoot-out {pens}" if pens else "")
display(pd.DataFrame(goals))
display(team_stats)
xt_top.groupby("team").head(5)
""")

md("## 11 · Match figures\nShot map (size = our xG), xG race, pass networks of the starting XIs.")
code("""
COL = {M.home: "#5aa9e6", M.away: "#e63946"}
fig, axes = plt.subplots(1, 2, figsize=(16, 6), gridspec_kw={"width_ratios": [1.15, 1]})
pitch = Pitch(pitch_type="statsbomb", pitch_color="#0b3d2e", line_color="#c7d5cc")
pitch.draw(ax=axes[0])
for t in teams:
    d = inplay[inplay.team == t]
    x = d.x if t == M.away else 120 - d.x                        # home attacks left, away attacks right
    y = d.y if t == M.away else 80 - d.y
    pitch.scatter(x, y, s=d.xg * 900 + 20, c=np.where(d.goal == 1, COL[t], "none"), edgecolors=COL[t], lw=1.8,
                  ax=axes[0], label=f"{t}: {len(d)} shots, xG {d.xg.sum():.2f}")
axes[0].legend(loc="lower center", ncol=2, fontsize=9, facecolor="#0b3d2e", labelcolor="white")
axes[0].set_title("Shot map (filled = goal, size = xG)", fontsize=12)
inplay["clock"] = inplay.sort_values("idx").minute.cummax() + 1   # monotonic clock (stoppage time overlaps)
for t in teams:
    d = inplay[inplay.team == t].sort_values("idx")
    axes[1].step([0] + d.clock.tolist() + [max(120 if inplay.period.max() > 2 else 90, int(inplay.clock.max()))],
                 [0] + d.xg.cumsum().tolist() + [d.xg.sum()], where="post", color=COL[t], lw=2.5, label=t)
axes[1].set_ylim(0, max(inplay.groupby("team").xg.sum().max() * 1.1, 1))
for t in teams:
    for g in [g for g in goals if g["team"] == t]:
        axes[1].axvline(g["minute"], color=COL[t], ls=":", lw=1)
        axes[1].text(g["minute"], axes[1].get_ylim()[1] * 0.02 + 0.05, f" {g['scorer'].split()[-1]} {g['minute']}'",
                     rotation=90, color=COL[t], fontsize=8, va="bottom")
axes[1].set(title="xG race (dotted = goal)", xlabel="minute", ylabel="cumulative xG"); axes[1].legend(); axes[1].grid(alpha=.3)
plt.tight_layout(); plt.savefig(OUT / "results/figures/shots_xg_race.png", dpi=120); plt.show()


def pass_network(team, ax):
    subs = [e["minute"] for e in EV if e["type"]["name"] == "Substitution" and e["team"]["name"] == team]
    until = min(subs) if subs else 200
    xi = next(e for e in EV if e["type"]["name"] == "Starting XI" and e["team"]["name"] == team)
    ids = {p["player"]["id"] for p in xi["tactics"]["lineup"]}
    pp = [e for e in P_ if e["team"]["name"] == team and ok_pass(e) and e["minute"] < until
          and e["player"]["id"] in ids and e["pass"].get("recipient", {}).get("id") in ids]
    loc = pd.DataFrame([(e["player"]["id"], *e["location"][:2]) for e in pp] +
                       [(e["pass"]["recipient"]["id"], *e["pass"]["end_location"][:2]) for e in pp], columns=["pid", "x", "y"])
    avg = loc.groupby("pid").agg(x=("x", "mean"), y=("y", "mean"), n=("x", "size"))
    pairs = pd.Series([tuple(sorted((e["player"]["id"], e["pass"]["recipient"]["id"]))) for e in pp]).value_counts()
    pairs = pairs[pairs >= 3]
    pitch = Pitch(pitch_type="statsbomb", pitch_color="#0b3d2e", line_color="#c7d5cc")
    pitch.draw(ax=ax)
    for (a, b), n in pairs.items():
        pitch.lines(avg.x[a], avg.y[a], avg.x[b], avg.y[b], lw=n / pairs.max() * 9, color=COL[team], alpha=.55, ax=ax, zorder=1)
    pitch.scatter(avg.x, avg.y, s=avg.n * 9, color=COL[team], edgecolors="white", lw=1.5, ax=ax, zorder=2)
    for pid, r in avg.iterrows():
        pitch.annotate(pos.get(pid, {}).get("number", ""), (r.x, r.y), ax=ax, ha="center", va="center", color="white",
                       fontsize=9, weight="bold", zorder=3)
    ax.set_title(f"{team}: pass network until minute {until} ({len(pp)} passes, lines ≥ 3)", fontsize=11)
    top = pairs.head(3)
    return [dict(team=team, players=f"{nick(a)} ↔ {nick(b)}", passes=int(n)) for (a, b), n in top.items()]


fig, axes = plt.subplots(1, 2, figsize=(16, 5.5))
top_pairs = pass_network(M.home, axes[0]) + pass_network(M.away, axes[1])
plt.tight_layout(); plt.savefig(OUT / "results/figures/pass_networks.png", dpi=120); plt.show()
pd.DataFrame(top_pairs)
""")

md("## 12 · Facts for the report\nThe LLM gets **only this JSON**. Every number in the Bangla text must come from here.")
code("""
def r2(v):
    return None if v is None or (isinstance(v, float) and np.isnan(v)) else round(float(v), 2)


facts = {
    "competition": f"{M.competition_name} {M.season_name}", "stage": M.stage, "date": M.date,
    "home": M.home, "away": M.away, "score": score, "penalty_shootout": pens, "goals": goals,
    "team_stats": stats,
    "top_xt_players": [dict(team=r["team"], player=r["player"], xt_added=r2(r["xT added"]))
                       for r in xt_top.groupby("team").head(3).to_dict("records")],
    "best_chances": [dict(team=r.team, player=r.player, minute=int(r.minute) + 1, xg=r2(r.xg), outcome=r.outcome)
                     for r in inplay.sort_values("xg", ascending=False).head(5).itertuples()],
    "top_pass_pairs": top_pairs,
    "data_note": "xG = our LightGBM model; xT = Expected Threat added by successful passes and carries.",
}
(OUT / "report/facts.json").write_text(json.dumps(facts, ensure_ascii=False, indent=1, default=str))
print(json.dumps(facts, ensure_ascii=False, indent=1, default=str)[:3000])
""")

md("## 13 · Bangla report (LLM) + number check\nThe text is checked: every number must appear in the facts (Bangla "
   "digits are converted first). If something is unsupported, the model gets one repair round with the list. "
   "A saved report for this match is loaded on rerun (`regenerate_report=True` to write a new one).")
code(r'''
BN = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")
SYSTEM = ("You are a Bangladeshi football analyst writing for a Bengali football page. Write ONLY in Bangla (Bengali "
          "script). Use ONLY the facts in the JSON the user gives; never add numbers, events, players or history that "
          "are not in it. Player names in Bangla script, with the English name in brackets the first time.")
TASK = """নিচের facts JSON থেকে দুটি জিনিস লেখো:
1) একটি ম্যাচ রিপোর্ট (Markdown, 350-500 শব্দ) এই অংশগুলোতে: # শিরোনাম, ## এক নজরে, ## ম্যাচের গল্প (গোল ও মিনিট),
## পরিসংখ্যানে ম্যাচ (xG, শট, পাস; xG মানে গোলের সম্ভাবনার যোগফল - এক লাইনে বুঝিয়ে দাও), ## কারা বল এগিয়ে নিয়েছে (xT),
## শেষ কথা।
2) তারপর ঠিক এই লাইনটি লেখো: =====FACEBOOK=====
তারপর একটি ফেসবুক পোস্ট (৮০-১২০ শব্দ, ২-৪টি ইমোজি, শেষে ৩-৫টি হ্যাশট্যাগ)।
সংখ্যা ঠিক JSON-এর মতো রাখো (দশমিক সহ)। JSON:
"""


def allowed_numbers(obj):
    out = set()

    def walk(v):
        if isinstance(v, dict):
            [walk(x) for x in v.values()]; [walk(k) for k in v.keys()]
        elif isinstance(v, (list, tuple)):
            [walk(x) for x in v]
        elif isinstance(v, bool) or v is None:
            return
        elif isinstance(v, (int, float, np.integer, np.floating)):
            f = float(v)
            if f != f:
                return
            out.update({f"{f:g}", f"{round(f, 2):g}", f"{round(f, 1):g}", str(int(round(f)))})
        elif isinstance(v, str):
            out.update(re.findall(r"\d+(?:\.\d+)?", v))
    walk(obj)
    return out | {"0", "1", "2", "11", "45", "90", "120"}           # halves, match length, starting XI


def check_numbers(text, facts):
    nums = re.findall(r"\d+(?:\.\d+)?", text.translate(BN))
    ok = allowed_numbers(facts)
    bad = sorted({n for n in nums if n not in ok and f"{float(n):g}" not in ok})
    return {"numbers": len(nums), "unsupported": bad, "passed": not bad}


def secret(name):
    try:
        from kaggle_secrets import UserSecretsClient
        return UserSecretsClient().get_secret(name)
    except Exception:
        return os.environ.get(name)


def pick_backend():
    b = CFG["llm_backend"]
    if b != "auto":
        return b
    if secret("ANTHROPIC_API_KEY"):
        return "anthropic"
    if secret("OPENAI_API_KEY") and CFG["llm_model"]:
        return "openai"
    import torch
    return "local" if torch.cuda.is_available() else "template"


_local = {}


def _ensure(pkg):
    import importlib, subprocess, sys
    try:
        importlib.import_module(pkg)
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", pkg], check=True)


def llm(system, user, backend):
    if backend == "anthropic":
        _ensure("anthropic")
        import anthropic
        c = anthropic.Anthropic(api_key=secret("ANTHROPIC_API_KEY"))
        r = c.messages.create(model=model_name, max_tokens=3000, system=system,
                              messages=[{"role": "user", "content": user}])
        return "".join(b.text for b in r.content if b.type == "text")
    if backend == "openai":
        _ensure("openai")
        from openai import OpenAI
        c = OpenAI(api_key=secret("OPENAI_API_KEY"), base_url=CFG["openai_base_url"] or None)
        r = c.chat.completions.create(model=CFG["llm_model"], temperature=0.4, max_tokens=3000,
                                      messages=[{"role": "system", "content": system}, {"role": "user", "content": user}])
        return r.choices[0].message.content
    if backend == "local":
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        if not _local:
            _local["tok"] = AutoTokenizer.from_pretrained(CFG["local_model"])
            _local["m"] = AutoModelForCausalLM.from_pretrained(CFG["local_model"], dtype=torch.float16, device_map="auto")
        tok, m = _local["tok"], _local["m"]
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        try:
            ids = tok.apply_chat_template(msgs, add_generation_prompt=True, enable_thinking=False, return_tensors="pt")
        except TypeError:
            ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt")
        ids = (ids["input_ids"] if hasattr(ids, "keys") else ids).to(m.device)
        out = m.generate(ids, max_new_tokens=1800, do_sample=True, temperature=0.6, top_p=0.9, repetition_penalty=1.05)
        return re.sub(r"<think>.*?</think>", "", tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True), flags=re.S)
    return template_report(facts)


def template_report(f):
    """Fixed Bangla text filled from the facts (used when no LLM is available)."""
    h, a = f["home"], f["away"]
    s, ts = f["score"], f["team_stats"]
    g = "\n".join(f"- {x['minute']}' {x['scorer']} ({x['team']})" + (" - পেনাল্টি" if x["penalty"] else "") for x in f["goals"])
    so = f" টাইব্রেকারে ফল {h} {f['penalty_shootout'][h]} - {f['penalty_shootout'][a]} {a}।" if f["penalty_shootout"] else ""
    xt = "\n".join(f"- {x['player']} ({x['team']}): xT {x['xt_added']}" for x in f["top_xt_players"])
    rep = (f"# {h} {s[h]} - {s[a]} {a}\n\n## এক নজরে\n{f['competition']} ({f['stage']}, {f['date']})-এ {h} ও {a} "
           f"{s[h]}-{s[a]} গোলে খেলা শেষ করে।{so}\n\n## গোলগুলো\n{g or '- কোনো গোল হয়নি'}\n\n## পরিসংখ্যানে ম্যাচ\n"
           f"xG (গোলের সম্ভাবনার যোগফল): {h} {ts[h]['xG (ours)']}, {a} {ts[a]['xG (ours)']}। শট: {h} {ts[h]['shots']}, "
           f"{a} {ts[a]['shots']}। পাসের নির্ভুলতা: {h} {ts[h]['pass accuracy %']}%, {a} {ts[a]['pass accuracy %']}%।\n\n"
           f"## কারা বল এগিয়ে নিয়েছে (xT)\n{xt}\n\n## শেষ কথা\nসংখ্যাগুলো আমাদের নিজস্ব xG ও xT মডেল থেকে হিসাব করা।")
    fb = (f"⚽ {h} {s[h]} - {s[a]} {a}!{so} xG: {h} {ts[h]['xG (ours)']} বনাম {a} {ts[a]['xG (ours)']}। "
          f"বিস্তারিত বিশ্লেষণ পড়ুন 👇\n#ফুটবল #{h.replace(' ', '')} #{a.replace(' ', '')}")
    return rep + "\n=====FACEBOOK=====\n" + fb


backend = pick_backend()
model_name = {"anthropic": CFG["llm_model"] or "claude-sonnet-5-5", "openai": CFG["llm_model"],
              "local": CFG["local_model"]}.get(backend, "template")
RKEY = f"reports/{MID}_{backend}_{model_name.replace('/', '_')}.json"
rloc = OUT / "report/report.json"
if not CFG["regenerate_report"] and store.get(RKEY, rloc):
    R = json.loads(rloc.read_text())
    print(f"↻ loaded the saved report from checkpoint ({R['backend']}, check passed: {R['check']['passed']})")
else:
    user = TASK + json.dumps(facts, ensure_ascii=False, default=str)
    t0 = time.time()
    text = llm(SYSTEM, user, backend)
    chk, repaired = check_numbers(text, facts), False
    if not chk["passed"] and backend != "template":
        fix = (f"এই সংখ্যাগুলো facts JSON-এ নেই: {', '.join(chk['unsupported'])}। এগুলো বাদ দাও বা JSON-এর সঠিক সংখ্যা "
               f"বসাও, বাকি লেখা একই রাখো। পুরো লেখাটা (FACEBOOK অংশসহ) আবার দাও।\n\nআগের লেখা:\n{text}")
        text, repaired = llm(SYSTEM, user + "\n\n" + fix, backend), True
        chk = check_numbers(text, facts)
    report, _, fb = text.partition("=====FACEBOOK=====")
    R = {"backend": backend, "model": model_name,
         "report": report.strip(), "facebook": fb.strip(), "check": chk, "repaired": repaired,
         "seconds": round(time.time() - t0, 1), "match_id": MID}
    rloc.write_text(json.dumps(R, ensure_ascii=False, indent=1))
    store.put(rloc, RKEY)
    print(f"✅ report written with {backend} in {R['seconds']}s | numbers checked: {chk['numbers']}, "
          f"unsupported: {chk['unsupported'] or 'none'}{' (after 1 repair)' if repaired else ''}")
(OUT / "report/match_report_bn.md").write_text(R["report"] + "\n\n---\n*Data: StatsBomb Open Data · xG/xT: own models*\n",
                                              encoding="utf-8")
(OUT / "report/facebook_post_bn.txt").write_text(R["facebook"], encoding="utf-8")
display(Markdown(R["report"]))
print("\n---- Facebook post ----\n" + R["facebook"])
''')

md("## 14 · Save results + zip for GitHub\nPacks the model, xT grid, figures, tables and the Bangla report into "
   "**`results_for_github.zip`** (Output tab → download → unzip into the repo).")
code('''
summary = {"data": {"competition_seasons": len(status), "matches": len(matches), "shots": len(shots), "moves": len(moves)},
           "xg_test": xg_eval.reset_index(names="model").to_dict("records"), "penalty_xg": PEN_XG,
           "xg_best_round": hist["best_iteration"], "match": {"id": MID, "home": M.home, "away": M.away, "score": score,
           "shootout": pens}, "report": {k: R[k] for k in ("backend", "model", "check", "repaired")}}
(OUT / "results/results.json").write_text(json.dumps(summary, indent=2, default=str, ensure_ascii=False))
with open(OUT / "results/RESULTS.md", "w", encoding="utf-8") as f:
    f.write(f"## Data\\n\\n{len(status)} competition-seasons · {len(matches):,} matches · {len(shots):,} shots\\n\\n")
    f.write("## xG on held-out matches\\n\\n" + xg_eval.to_markdown(floatfmt=".4f"))
    f.write(f"\\n\\n## Match: {M.home} {score[M.home]}-{score[M.away]} {M.away}\\n\\n" + team_stats.to_markdown())
    f.write("\\n\\n### Top xT added\\n\\n" + xt_top.groupby("team").head(5).to_markdown(index=False) + "\\n")
xt_top.to_csv(OUT / "results/xt_players.csv", index=False)
history.to_csv(OUT / "results/xg_training_history.csv", index=False)

need = ["models/xg_lgbm.txt", "models/xt_grid.npy", "report/match_report_bn.md", "report/facts.json", "results/RESULTS.md"]
missing = [f for f in need if not (OUT / f).exists()]
assert not missing, f"missing: {missing} -> run the sections above first"
gh = Path.cwd() / "results_for_github.zip"
with zipfile.ZipFile(gh, "w", zipfile.ZIP_DEFLATED) as z:
    for sub in ("models", "results", "report"):
        for p in sorted((OUT / sub).rglob("*")):
            if p.is_file():
                z.write(p, p.relative_to(OUT).as_posix())
with zipfile.ZipFile(gh) as z:
    assert z.testzip() is None, "zip is corrupt"
    zn = z.namelist()
for p in [p for sub in ("models", "results", "report") for p in (OUT / sub).rglob("*") if p.is_file()]:
    store.put(p, f"final/{p.relative_to(OUT).as_posix()}")
print(f"✅ {gh.name}: {len(zn)} files, {gh.stat().st_size / 1e6:.1f} MB  (also in the bucket under final/)")
for folder in ("models", "results", "report"):
    print(f"   {folder + '/':9s}", ", ".join(n.split("/", 1)[1] for n in zn if n.startswith(folder + "/")))
''')


def main():
    nb = nbf.v4.new_notebook()
    nb.cells = C
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    out = ROOT / "notebooks/football_xt_bangla_report.ipynb"
    out.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, out)
    print("wrote", out, f"({len(C)} cells)")


if __name__ == "__main__":
    main()
