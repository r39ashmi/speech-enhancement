"""Retrain one loss (seed 0) and write listening samples. usage: make_samples.py LOSS"""
import sys, os, numpy as np, torch, soundfile as sf
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import selib as L
name = sys.argv[1]; steps = 1200; seed = 0
out = f"{L.ROOT}/results/samples"; os.makedirs(out, exist_ok=True)
torch.set_num_threads(2); torch.manual_seed(seed); rng = np.random.RandomState(seed)
cl_tr, cl_te, nz_tr, nz_te = L.load_cache(); tset = L.test_set(cl_te, nz_te)
model = L.CRN(); cfg = L.LOSSES[name]
opt = torch.optim.Adam(model.parameters(), 2e-3)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-3, total_steps=steps, pct_start=0.1)
for it in range(steps):
    model.train(); x, y = L.train_batch(cl_tr, nz_tr, rng, 12)
    Se = model(L.stft(x)); loss = L.compute_loss(cfg, Se, L.stft(y), L.istft(Se, x.shape[1]), y)
    opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0); opt.step(); sched.step()
    if it % 200 == 0: print(name, it, round(loss.item(), 4), flush=True)
torch.save(model.state_dict(), f"{out}/{name}_model.pt")
model.eval(); G = 4.0   # common gain so files are audible (inputs were normalised to RMS 0.05)
from pesq import pesq
rows = []
with torch.no_grad():
    for cond, tag in [("-5dB dry", "m5dB_dry"), ("5dB reverb", "p5dB_reverb")]:
        for k in (0, 5, 10):
            noisy, tgt = tset[cond][k]
            est = L.istft(model(L.stft(torch.from_numpy(noisy)[None])), len(noisy))[0].numpy()
            base = f"{tag}_utt{k}"
            if name == "R0":   # write the shared references once
                sf.write(f"{out}/{base}__0_noisy.wav", np.clip(noisy * G, -.99, .99), L.SR)
                sf.write(f"{out}/{base}__1_target.wav", np.clip(tgt * G, -.99, .99), L.SR)
            sf.write(f"{out}/{base}__2_{name}.wav", np.clip(est * G, -.99, .99), L.SR)
            rows.append(f"{base},{name},{pesq(L.SR, tgt, est, 'wb'):.3f},{pesq(L.SR, tgt, noisy, 'wb'):.3f}")
open(f"{out}/scores_{name}.csv", "w").write("\n".join(rows) + "\n")
print("done", name)
