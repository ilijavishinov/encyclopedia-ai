"""Randomized controlled trials: why a coin flip beats expert judgement.

Runs the same study twice on the same kind of patients: once the doctors choose
who gets the drug, once a coin flip decides. Only the coin gives the right answer.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm

# --- knobs (same as on the page) ---------------------------------------
PREFERENCE = 1.0   # > 0: doctors give the drug to sicker patients, < 0: to healthier ones
EFFECT = 5.0       # true effect of the drug (points on the recovery score)
N = 200            # patients per study
NOT_TAKING = 0.0   # share of patients assigned to the drug who do not take it (0 to 0.6)
STUDIES = 600
SEED = 1

TRAITS = {"age": 0.35, "severity": 0.6, "smoking": 0.25, "blood pressure": 0.2,
          "frailty (hidden)": 0.5, "genes (hidden)": 0.4}
weights = np.array(list(TRAITS.values()))
weights /= np.linalg.norm(weights)   # so that the total risk has variance 1
rng = np.random.default_rng(SEED)


def run_studies(count):
    """Simulate `count` studies with N patients each. All arrays are (count, N[, traits])."""
    traits = rng.normal(size=(count, N, len(weights)))
    risk = traits @ weights
    untreated = 50 - 8 * risk + rng.normal(0, 6, risk.shape)   # outcome without the drug

    # design 1: the doctor decides, looking at how ill the patient is
    chosen = rng.random(risk.shape) < 1 / (1 + np.exp(-1.7 * PREFERENCE * risk))
    # design 2: a coin flip decides; patients at high risk are more likely to stop taking the drug
    coin = rng.random(risk.shape) < 0.5
    reluctance = 0.7 * risk + 0.714 * rng.normal(size=risk.shape)
    takes = coin & (reluctance < norm.ppf(1 - NOT_TAKING))
    return dict(traits=traits, chosen=chosen, coin=coin, takes=takes,
                y_chosen=untreated + EFFECT * chosen, y_coin=untreated + EFFECT * takes)


def difference(y, group):
    """Mean of y inside the group minus mean outside, one number per study."""
    return (y * group).sum(1) / group.sum(1) - (y * ~group).sum(1) / (~group).sum(1)


# --- compute ------------------------------------------------------------
s = run_studies(STUDIES)
doctors = difference(s["y_chosen"], s["chosen"])
randomized = difference(s["y_coin"], s["coin"])            # intention to treat: as assigned
as_treated = difference(s["y_coin"], s["takes"])           # by what patients really took
uptake = (s["takes"].sum(1) / s["coin"].sum(1))
compliers = randomized / uptake

# balance in the first study, trait by trait (traits have standard deviation 1)
balance = {name: [difference(s["traits"][:1, :, j], s[name][:1])[0] for j in range(len(weights))]
           for name in ("chosen", "coin")}
y, coin = s["y_coin"][0], s["coin"][0]
se = np.sqrt(y[coin].var() / coin.sum() + y[~coin].var() / (~coin).sum())

# --- draw ---------------------------------------------------------------
fig, (top, bottom) = plt.subplots(2, 1, figsize=(9, 7), layout="constrained")
rows = np.arange(len(weights))[::-1]
band = 1.96 * 2 / np.sqrt(N)
top.axvspan(-band, band, color="C0", alpha=0.1, label="95% chance range for a coin flip")
top.axvline(0, color="0.5", lw=1)
top.plot(balance["chosen"], rows, "o", color="C1", ms=8, label="doctors choose")
top.plot(balance["coin"], rows, "o", color="C0", ms=8, label="coin flip (same patients)")
top.set(title="balance in one study", xlabel="treated minus untreated (standard deviations)")
top.set_yticks(rows, TRAITS)
top.legend(loc="upper left", bbox_to_anchor=(1, 1))

groups = [(doctors, "C1", "doctors choose"), (randomized, "C0", "randomized")]
if NOT_TAKING > 0:
    groups.append((as_treated, "C6", "randomized, compared as treated"))
everything = np.concatenate([g[0] for g in groups] + [[0, EFFECT]])
bins = np.linspace(everything.min() - 1, everything.max() + 1, 71)
for values, color, label in groups:
    bottom.hist(values, bins, color=color, alpha=0.55, rwidth=0.9, label=label)
bottom.axvline(0, color="0.5", lw=1)
bottom.axvline(EFFECT, color="C2", lw=2.2, ls="--", label="true effect")
bottom.set(title=f"{STUDIES} repeated studies", xlabel="estimated effect (positive = drug helps)", yticks=[])
bottom.legend(loc="upper left", bbox_to_anchor=(1, 1))

print(f"true effect                        {EFFECT:.1f}")
print(f"first study, doctors choose        {doctors[0]:.1f}")
print(f"first study, randomized            {randomized[0]:.1f} ± {1.96 * se:.1f}")
print(f"average of {STUDIES}, doctors choose     {doctors.mean():.1f}")
print(f"average of {STUDIES}, randomized         {randomized.mean():.1f}   (spread {randomized.std():.2f})")
if NOT_TAKING > 0:
    print(f"average, compared as treated       {as_treated.mean():.1f}")
    print(f"average, ITT divided by uptake     {compliers.mean():.1f}")
plt.show()
