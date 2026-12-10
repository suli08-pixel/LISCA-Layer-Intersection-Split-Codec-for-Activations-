"""График спектра собственных чисел Σ для KV-кэша (K14, Qwen2.5-1.5B) + WF-аллокация.
Задача Кости 08.12.2026 21:04. Дамп/статистика — идентично t9_kv_codec.py (те же N=512, тот же trim MP).
Выход: reports/k14_spectrum_wf_2026-12-08.png
"""
import math, os, sys, time
import torch

torch.set_grad_enabled(False)
torch.set_num_threads(2)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from t9_kv_codec import MODEL, WT, KL, N_CAL, wt2_text, wf_q  # переиспользуем окружение T9

CLAMP = 1e-12
def log(*a): print("[plot]", time.strftime("%H:%M:%S"), *a, flush=True)

def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL)
    mdl = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32)
    mdl.eval()
    text = wt2_text()
    toks = tok(text[:500000], return_tensors="pt")["input_ids"][0][:N_CAL].unsqueeze(0)
    cap = {}
    m_k = mdl.model.layers[KL].self_attn.k_proj
    of = m_k.forward
    def fwd(x, *a, **kw):
        out = of(x, *a, **kw)
        if "k" not in cap:
            cap["k"] = out.reshape(-1, out.shape[-1]).detach().clone()
        return out
    m_k.forward = fwd
    with torch.no_grad():
        mdl(input_ids=toks)
    A = cap["k"].float()
    n, d = A.shape
    Ac = A - A.mean(0, keepdim=True)
    lam = torch.linalg.eigvalsh((Ac.T @ Ac) / n).flip(0).double().clamp(min=CLAMP)
    sig_t = float(lam[int(lam.numel() * 0.05):].mean())
    gam = d / n
    edge = sig_t * (1 + math.sqrt(gam)) ** 2
    cnt = int((lam > edge).sum())
    log(f"signal={cnt} edge={edge:.3e} lam0={lam[0]:.3e} sig_t={sig_t:.3e}")

    # WF-аллокация при бюджете 2048 бит/токен (судебный бюджет T9)
    cal = {"lam": lam, "V": torch.linalg.eigh((Ac.T @ Ac) / n)[1].flip(1)}
    lo, hi = float(lam.min()), float(lam.max()) * 4
    for _ in range(60):
        step = math.sqrt(lo * hi)
        bits = (0.5 * torch.log2(12.0 * lam / (step * step))).clamp(min=0).round()
        if float(bits.sum()) > 2048: lo = step
        else: hi = step
    log(f"WF bits sum={float(bits.sum()):.0f} nonzero={int((bits>0).sum())}")
    top = int(bits[:cnt].sum()); total = int(bits.sum())
    log(f"top{cnt} share={100.0*top/total:.1f}% of bits; tail max_bits={int(bits[cnt:].max())}")
    share = 100.0 * top / total

    def wf_bits(budget):
        lo2, hi2 = float(lam.min()), float(lam.max()) * 4
        for _ in range(60):
            s2 = math.sqrt(lo2 * hi2)
            b2 = (0.5 * torch.log2(12.0 * lam / (s2 * s2))).clamp(min=0).round()
            if float(b2.sum()) > budget: lo2 = s2
            else: hi2 = s2
        s2 = math.sqrt(lo2 * hi2)
        return (0.5 * torch.log2(12.0 * lam / (s2 * s2))).clamp(min=0).round().long()
    bits_lo = wf_bits(448)  # ~пол формулы: 438 бит/токен
    log(f"WF@448: sum={int(bits_lo.sum())} nonzero={int((bits_lo>0).sum())} (signal={cnt})")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    xs = list(range(1, lam.numel() + 1))
    ys = lam.tolist()
    fig, ax = plt.subplots(figsize=(11, 6), dpi=150)
    ax.semilogy(xs, ys, "o", ms=4, color="#b33", mec="#722", label="λ_i — энергия направления")
    ax.axhline(edge, color="#666", ls="--", lw=1.2, label=f"MP-край шума (trim σ²) = {edge:.2f}")
    ax.axvline(cnt + 0.5, color="#070", ls="-", lw=1.4)
    ax.axvspan(cnt + 0.5, lam.numel(), color="#0a0", alpha=0.07)
    ax.axvspan(0.5, cnt + 0.5, color="#f80", alpha=0.07)
    ax.annotate(f"Сигнал: {cnt} пиков\n(37 из 256 направлений)",
                xy=(cnt, float(lam[cnt - 1])), xytext=(cnt + 55, float(lam[0]) * 0.55),
                fontsize=12, color="#a40",
                arrowprops=dict(arrowstyle="->", color="#a40"))
    ax.annotate(f"У пола (448 бит/токен) WF оставляет биты\nлишь на {int((bits_lo>0).sum())} направлениях — пиках;\nшум ниже ватерлинии = 0 бит",
                xy=(180, edge * 0.4), fontsize=11, color="#a0a")
    ax.set_xlabel("Индекс направления (собств. векторы Σ, по убыванию энергии)")
    ax.set_ylabel("Энергия λ_i (log scale)")
    ax.set_title("Спектр К-кэша слоя 14 (Qwen2.5-1.5B, N=512): 37 сигнальных пиков, остальное — шум Марченка–Пастура\n"
                 f"WF при бюджете 2048 бит/токен льёт {share:.0f}% битов в 37 пиков; пол формулы = 438 бит/токен; dPPL = −0.000%")
    ax2 = ax.twinx()
    ax2.step(xs, bits.tolist(), where="post", color="#06c", lw=1.1, alpha=0.8, label="бит WF @2048 бит/токен (правая ось)")
    ax2.step(xs, bits_lo.tolist(), where="post", color="#a0a", lw=1.4, alpha=0.9, ls="--", label="бит WF @448 = у пола формулы (правая ось)")
    ax2.set_ylabel("биты water-filling на направление", color="#06c")
    ax2.set_ylim(0, max(16, float(bits.max()) + 2))
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=9)
    ax.grid(alpha=0.25, which="both")
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "reports", "k14_spectrum_wf_2026-12-08.png")
    out = os.path.abspath(out)
    fig.savefig(out, bbox_inches="tight")
    log(f"saved {out}")
    print("PLOTCOMPLETE", cnt, float(lam[0]), edge)

if __name__ == "__main__":
    main()
